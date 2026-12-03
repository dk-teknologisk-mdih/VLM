# pylint: disable=W1203, W0718

"""VLM pipeline orchestrator.

Implements the full 12-step workflow as a state machine:
  1. RUN_GUI              -> get user input
  2. PLAN_TRAJECTORY      -> VLM planning for the active task (see tasks/)
  3. GENERATE_CODE        -> LLM generates robot code (or fixes it)
  4. SAVE_MODULE          -> write the generated module file
  5. VALIDATE_IN_SIMULATION / FIX_SYNTAX_ERRORS
  6. SIMULATE             -> start the selected simulator + wait for completion
  7. HUMAN_REVIEW
  8. TRANSFER_TO_ROBOT    -> copy .mod to FTP share
  9. SEND_LOAD            -> LOAD + wait LOAD_OK
 10. SEND_START           -> START + wait DONE
 11. CLEANUP              -> done
 12. run_continuous loops back to step 1
"""

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from .config import Config, State
from .human_review import ask_human_review_with_feedback, ask_skip_validation
from .llm.registry import get_codegen_backend
from .pipeline_events import PipelineEvents, QueueLogHandler
from .robots.registry import get_robot_backend
from .tasks.common import add_depth_to_detections, convert_plan_to_3d, extract_code_block
from .tasks.path_inspection.pipeline import (_CALIB_FILE, WaypointOrderingError,
                                            WaypointVerificationError)
from .tasks.registry import get_task_backend

# Late-imported (inside methods) to avoid pulling the GUI deps unless used:
#   from GUI_VLM_input import get_user_input

logger = logging.getLogger("orchestrator")

# Written by capture_realsense_image() during the same run as the pixel plan.
_SAVED_DEPTH_FILE = Path("VLM_output/0_raw_realsense_capture_depth.txt")


def _normalize_loaded_plan(loaded):
    if isinstance(loaded, dict):
        return loaded.get("plan_data", loaded)
    if isinstance(loaded, list) and all(
        isinstance(item, dict)
        and isinstance(item.get("point"), list)
        and len(item["point"]) >= 2
        for item in loaded
    ):
        # Pixel plan ([y_norm, x_norm] on 0-1000): convert exactly like the live pipeline.
        if any(len(item["point"]) < 3 for item in loaded):
            depth_image = np.loadtxt(_SAVED_DEPTH_FILE, dtype=np.int32)
            image_size = (depth_image.shape[1], depth_image.shape[0])
            add_depth_to_detections(loaded, depth_image, image_size, hardcoded=False)
        with open(_CALIB_FILE, encoding="utf-8") as f:
            intrinsics = json.load(f)["camera_intrinsics"]
        plan_pixel = [{
            "step": 1,
            "action": "inspect",
            "trajectory": [
                {"point": item["point"], "label": item.get("label", "inspect_point")}
                for item in loaded
            ],
        }]
        return convert_plan_to_3d(
            None, plan_pixel, (intrinsics["width"], intrinsics["height"]),
            None, None, intrinsics=intrinsics)
    return loaded


class VLMOrchestrator:
    """State machine driving GUI -> VLM -> LLM -> simulation backend -> robot."""

    def __init__(
        self,
        config: Config,
        gui_config: dict | None = None,
        events: PipelineEvents | None = None,
    ):
        self.config = config
        if config.vlm_plan_file is not None:
            self.state = State.PLAN_TRAJECTORY
        elif config.code_file is not None:
            self.state = State.GENERATE_CODE
        else:
            self.state = State.RUN_GUI if gui_config is None else State.PLAN_TRAJECTORY
        self.gui_config: dict | None = gui_config
        self.events = events
        self._log_handler: QueueLogHandler | None = None
        if events is not None:
            self._log_handler = QueueLogHandler(events)
            self._log_handler.setFormatter(
                logging.Formatter("%(levelname)s %(message)s"))
            logger.addHandler(self._log_handler)

        # Runtime artefacts
        self.plan_data = None
        self.current_prompt: str = ""
        self.current_code: str = ""        # extracted source used for retries
        self.current_raw_code: str = ""    # raw LLM reply (with fences)
        self.validation_code: str = ""
        self.execution_code: str = ""
        self.error_message: str = ""
        self.attempt: int = 0

        self.robot_backend = get_robot_backend(config.robot_type, config)
        self.codegen_backend = get_codegen_backend(config.llm_backend, config)
        self.task_backend = get_task_backend(config.task_type, config)

        config.local_output_dir.mkdir(parents=True, exist_ok=True)
        try:
            config.ftp_shared_dir.mkdir(parents=True, exist_ok=True)
        except (OSError, PermissionError) as e:
            logger.warning(
                f"Could not ensure FTP shared dir {config.ftp_shared_dir}: {e}")

    # ------------------------------------------------------------------
    def run(self):
        """ 
        Run one cycle of the pipeline, from GUI to robot execution. 
        """
        logger.info("=" * 60)
        logger.info("VLM Orchestrator starting")
        logger.info("=" * 60)

        handlers = {
            State.RUN_GUI: self._state_run_gui,
            State.PLAN_TRAJECTORY: self._state_plan_task,
            State.GENERATE_CODE: self._state_generate_code,
            State.SAVE_MODULE: self._state_save_module,
            State.VALIDATE_IN_SIMULATION: self._state_validate,
            State.FIX_SYNTAX_ERRORS: self._state_fix_syntax,
            State.SIMULATE: self._state_simulate,
            State.HUMAN_REVIEW: self._state_human_review,
            State.TRANSFER_TO_ROBOT: self._state_transfer,
            State.SEND_LOAD: self._state_send_load,
            State.SEND_START: self._state_send_start,
            State.CLEANUP: self._state_cleanup,
        }

        while self.state not in (State.DONE, State.ERROR):
            if self.events is not None:
                if self.events.stop_requested():
                    logger.info("Stop requested; ending cycle.")
                    self.state = State.CLEANUP
                self.events.state_changed(self.state.name, self.attempt)
            logger.info(f"State: {self.state.name}")
            handler = handlers.get(self.state)
            if handler is None:
                logger.error(f"No handler for state {self.state}")
                self.state = State.ERROR
                break
            handler()

        if self.state == State.DONE:
            logger.info("Pipeline cycle completed successfully.")
            if self.events is not None:
                self.events.cycle_done()
        else:
            logger.error(
                f"Pipeline ended in error. Last error: {self.error_message}")
            if self.events is not None:
                self.events.cycle_error(self.error_message)

        # Detach log handler so we don't accumulate handlers across cycles
        if self._log_handler is not None:
            logger.removeHandler(self._log_handler)
            self._log_handler = None

    # ---- State handlers ----------------------------------------------

    def _state_run_gui(self):
        from .gui import get_user_input  # pylint: disable=C0415
        logger.info("Launching GUI for user input...")
        self.gui_config = get_user_input(display_name=self.config.display_name)
        if self.gui_config is None:
            logger.info("User cancelled the GUI.")
            self.state = State.DONE
            return
        logger.info(f"GUI configuration: {self.gui_config}")
        self.state = State.PLAN_TRAJECTORY

    def _state_plan_task(self):
        if self.config.vlm_plan_file is not None:
            try:
                loaded = yaml.safe_load(
                    self.config.vlm_plan_file.read_text(encoding="utf-8"))
                self.plan_data = _normalize_loaded_plan(loaded)
            except (OSError, ValueError, KeyError, yaml.YAMLError) as e:
                self.error_message = f"Failed to load VLM plan file: {e}"
                logger.error(self.error_message)
                self.state = State.ERROR
                return
            if not self.plan_data:
                self.error_message = "VLM plan file did not contain any plan data."
                logger.error(self.error_message)
                self.state = State.ERROR
                return
            logger.info(f"Loaded VLM plan from {self.config.vlm_plan_file}")
            self.state = State.GENERATE_CODE
            return

        if not self.config.api_key or not self.config.base_url:
            self.error_message = "API_KEY / BASE_URL not set in environment."
            logger.error(self.error_message)
            self.state = State.ERROR
            return
        logger.info(f"Running VLM planning for task {self.config.task_type!r}...")
        try:
            result = self.task_backend.plan(
                self.config.api_key, self.config.base_url,
                gui_config=self.gui_config, vision_backend=self.config.vision_backend,
            )
        except (WaypointVerificationError, WaypointOrderingError) as error:
            self.error_message = str(error)
            logger.error(self.error_message)
            self.state = State.ERROR
            return
        if not result:
            self.error_message = "Task planning returned no result."
            self.state = State.ERROR
            return
        self.plan_data = result["plan_data"]
        self.state = State.GENERATE_CODE

    def _state_generate_code(self):
        self.attempt += 1
        if self.attempt > self.config.max_retry_attempts:
            logger.error("Max retry attempts reached.")
            self.state = State.ERROR
            return

        if self.config.code_file is not None and self.attempt == 1:
            try:
                loaded_code = self.config.code_file.read_text(encoding="utf-8")
            except OSError as e:
                self.error_message = f"Failed to load code file: {e}"
                logger.error(self.error_message)
                self.state = State.ERROR
                return
            self.current_raw_code = loaded_code
            self.current_code = extract_code_block(loaded_code)
            if not self.current_code:
                self.error_message = "Code file was empty."
                logger.error(self.error_message)
                self.state = State.ERROR
                return
            if self.plan_data is not None:
                self.current_prompt = self.task_backend.build_prompt(
                    self.plan_data,
                    robot_type=self.config.robot_type,
                    code_language=self.config.code_language,
                    task_description_file=self.config.task_description_file,
                    best_practices_file=self.config.best_practices_file,
                )
            logger.info(f"Loaded robot code from {self.config.code_file}")
            self.state = State.SAVE_MODULE
            return

        if self.config.code_file is not None:
            if not self.config.api_key or not self.config.base_url:
                self.error_message = (
                    "API_KEY / BASE_URL must be set to auto-fix code after "
                    "a --code-file validation failure."
                )
                logger.error(self.error_message)
                self.state = State.ERROR
                return
            logger.info(
                f"Fixing code from {self.config.code_file} "
                f"(attempt {self.attempt}/{self.config.max_retry_attempts})..."
            )
        else:
            logger.info(
                f"Generating code (attempt {self.attempt}/{self.config.max_retry_attempts})..."
            )

        if self.attempt == 1:
            prompt = self.task_backend.build_prompt(
                self.plan_data,
                robot_type=self.config.robot_type,
                code_language=self.config.code_language,
                task_description_file=self.config.task_description_file,
                best_practices_file=self.config.best_practices_file,
            )
            self.current_prompt = prompt
            generated = self.codegen_backend.generate_code(
                prompt, events=self.events,
            )
        else:
            generated = self.codegen_backend.fix_code(
                self.current_raw_code or self.current_code,
                self.error_message,
                self.current_prompt,
                robot_type=self.config.robot_type,
                code_language=self.config.code_language,
                events=self.events,
            )

        if not generated:
            self.error_message = "LLM returned empty code."
            logger.error(self.error_message)
            self.state = State.ERROR
            return

        self.current_raw_code = generated
        self.current_code = extract_code_block(generated)
        logger.info("Code generated successfully.")
        self.state = State.SAVE_MODULE

    def _state_save_module(self):
        local_path = self.config.local_output_dir / self.config.module_filename
        try:
            preparer = self.robot_backend.module_preparer
            validation_code = preparer.prepare_for_validation(self.current_code)
            execution_code = preparer.prepare_for_execution(self.current_code)
            local_path.write_text(execution_code, encoding="utf-8")
            self.validation_code = validation_code
            self.execution_code = execution_code
            logger.info(f"Module saved to {local_path}")
        except (IOError, ValueError) as e:
            self.error_message = f"Failed to prepare or save module: {e}"
            logger.error(self.error_message)
            self.state = State.ERROR
            return

        if self.config.use_simulation_validation:
            self.state = State.VALIDATE_IN_SIMULATION
        else:
            self.state = State.TRANSFER_TO_ROBOT

    def _state_validate(self):
        verifier = self.robot_backend.syntax_verifier
        if not verifier.is_connected():
            if not verifier.connect():
                if self.events is not None:
                    skip = self.events.request_skip_validation()
                else:
                    skip = ask_skip_validation()
                if skip:
                    logger.warning(
                        "Robot backend not available. User chose to skip validation.")
                    self.state = State.TRANSFER_TO_ROBOT
                else:
                    logger.error(
                        "Robot backend not available. User chose to abort.")
                    self.error_message = "Robot backend not available and user declined to skip validation."
                    self.state = State.ERROR
                return

        syntax_ok, error_msg = verifier.verify(self.validation_code)
        if syntax_ok:
            logger.info("Syntax validation passed.")
            self.state = State.SIMULATE
        else:
            logger.warning(f"Syntax errors: {error_msg}")
            self.error_message = self.robot_backend.error_describer.describe_error(error_msg)
            self.state = State.FIX_SYNTAX_ERRORS

    def _state_fix_syntax(self):
        self.state = State.GENERATE_CODE

    def _state_simulate(self):
        simulator = self.robot_backend.simulator
        if not simulator.start_simulation():
            self.error_message = "Failed to start simulation."
            logger.error(self.error_message)
            self.state = State.ERROR
            return

        success, errors = simulator.wait_for_simulation_complete()
        simulator.stop_simulation()
        if success:
            logger.info("Simulation completed successfully.")
            if self.config.require_human_review:
                self.state = State.HUMAN_REVIEW
            else:
                self.state = State.TRANSFER_TO_ROBOT
        else:
            logger.warning(f"Simulation failed: {errors}")
            self.error_message = (
                f"Simulation error: "
                f"{self.robot_backend.error_describer.describe_error(errors)}"
            )
            self.state = State.FIX_SYNTAX_ERRORS

    def _state_human_review(self):
        if self.events is not None:
            approved, feedback = self.events.request_human_review()
        else:
            approved, feedback = ask_human_review_with_feedback()
        if approved:
            logger.info("Human approved the simulation.")
            self.state = State.TRANSFER_TO_ROBOT
        else:
            logger.info(
                f"Human rejected the simulation. Feedback: {feedback!r}")
            self.error_message = (
                "Human review: the simulation behaviour was wrong.\n"
                f"User feedback: {feedback or '(none provided)'}"
            )
            self.state = State.GENERATE_CODE

    def _state_transfer(self):
        src = self.config.local_output_dir / self.config.module_filename
        dst = self.config.ftp_shared_dir / self.config.module_filename
        try:
            shutil.copy2(str(src), str(dst))
            logger.info(f"Module copied to FTP share: {dst}")
            self.state = State.SEND_LOAD
        except (IOError, OSError) as e:
            self.error_message = f"Failed to copy module to FTP share: {e}"
            logger.error(self.error_message)
            self.state = State.ERROR

    def _state_send_load(self):
        executor = self.robot_backend.executor
        if not executor.is_connected():
            if not executor.connect():
                self.error_message = "Cannot connect to robot."
                logger.error(self.error_message)
                self.state = State.ERROR
                return

        success, message = executor.load_module(self.config.module_filename)
        if success:
            self.state = State.SEND_START
            return

        logger.error(f"Load failed: {message}")
        self.error_message = f"Robot load error: {message}"
        # Robot-side syntax/link errors -> try LLM fix
        if message in ("SYNTAX_ERROR", "LINK_ERROR"):
            self.state = State.GENERATE_CODE
        else:
            self.state = State.ERROR

    def _state_send_start(self):
        success, message = self.robot_backend.executor.start_execution()
        if success:
            self.state = State.CLEANUP
        else:
            self.error_message = f"Robot execution error: {message}"
            logger.error(self.error_message)
            self.state = State.ERROR

    def _state_cleanup(self):
        logger.info("Cycle complete. Cleaning up.")
        self.state = State.DONE

    # ------------------------------------------------------------------
    def shutdown(self):
        """Clean up resources."""
        logger.info("Shutting down orchestrator...")
        self.robot_backend.executor.disconnect()


def run_continuous(config: Config, gui_config: dict | None = None):
    """Run the orchestrator in a loop. Each cycle re-opens the GUI.

    If `gui_config` is supplied, it is used only for the first cycle (useful
    for `--from-file` debugging); subsequent cycles re-run the GUI.
    """
    cycle = 0
    initial_gui = gui_config
    while True:
        cycle += 1
        logger.info("\n" + "=" * 60)
        logger.info(f"CYCLE {cycle}")
        logger.info("=" * 60)

        orch = VLMOrchestrator(
            config, gui_config=initial_gui if cycle == 1 else None)
        try:
            orch.run()
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
            orch.shutdown()
            break
        except Exception as e:
            logger.exception(f"Unexpected error in cycle {cycle}: {e}")
        finally:
            orch.shutdown()

        logger.info(
            f"Waiting {config.cycle_delay_seconds}s before next cycle...")
        try:
            time.sleep(config.cycle_delay_seconds)
        except KeyboardInterrupt:
            logger.info("Interrupted while waiting.")
            break
