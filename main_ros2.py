"""ROS2 client for the bike path-inspection pipeline.

Runs the same flow as `main.py --task-type path_inspection`, but every step is
an action goal sent to the already running `vlm_skill_hub` lifecycle node:
capture -> VLM waypoints (detect/verify/order/route review) -> 3D plan ->
LLM code (with fix retries) -> syntax check + simulation -> human review ->
transfer / load / start on the robot.

Prerequisites (in this shell):
  source /opt/ros/<distro>/setup.bash && source install/setup.bash
  ros2 lifecycle set /vlm_skill_hub configure
  ros2 lifecycle set /vlm_skill_hub activate

Usage:
  python main_ros2.py
  python main_ros2.py --image-path bike.png --no-simulation --no-human-review
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.parameter import parameter_value_to_python
from sensor_msgs.msg import Image
from vlm_skill_hub_msgs.action import (AddDepthToDetections, AskSkipValidation,
                                       BuildCodePrompt, CaptureImage,
                                       ConnectRobot, ConvertPlanTo3d,
                                       DescribeError, DetectInspectionWaypoints,
                                       DrawPoints, FixRobotCode,
                                       GenerateRobotCode, HumanReview,
                                       LoadModuleOnRobot,
                                       OrderInspectionWaypoints, PrepareModule,
                                       Simulate, StartExecution,
                                       TransferModule,
                                       VerifyInspectionWaypoints,
                                       VerifyOrderedInspectionPath,
                                       VerifySyntax)

from vlm_programming_orchestrator import Config
from vlm_programming_orchestrator.ros2.conversions import \
    _intrinsics_dict_to_msg
from vlm_programming_orchestrator.tasks.common import load_prompt_template
from vlm_programming_orchestrator.tasks.path_inspection.pipeline import (
    _CALIB_FILE, _DEFAULT_TARGET_OBJECT, _PROMPTS_DIR, _STANDOFF_MM)

logger = logging.getLogger("main_ros2")

SERVER_WAIT_SECONDS = 10.0
RETRYABLE_LOAD_REPLIES = ("SYNTAX_ERROR", "LINK_ERROR")


class PipelineError(RuntimeError):
    """A pipeline step failed and the cycle cannot continue."""


class SkillHubClient:
    """Sends typed action goals to the skill hub node and waits for results."""

    def __init__(self, node, hub_name):
        self.node = node
        self.hub_name = hub_name
        self._clients = {}
        self._goal_count = 0

    def call(self, action_type, skill_name, **fields):
        client = self._clients.get(skill_name)
        if client is None:
            client = ActionClient(self.node, action_type, f"{self.hub_name}/{skill_name}")
            self._clients[skill_name] = client
        if not client.wait_for_server(timeout_sec=SERVER_WAIT_SECONDS):
            raise PipelineError(
                f"Action /{self.hub_name}/{skill_name} is not available. Is the node "
                f"active? Try: ros2 lifecycle set /{self.hub_name} configure && "
                f"ros2 lifecycle set /{self.hub_name} activate")

        self._goal_count += 1
        goal = action_type.Goal(id=f"{skill_name}_{self._goal_count}", timeout=0.0, **fields)
        logger.info("-> %s", skill_name)
        send_future = client.send_goal_async(
            goal, feedback_callback=lambda msg: logger.debug(
                "   %s: %s", skill_name, msg.feedback.message))
        rclpy.spin_until_future_complete(self.node, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise PipelineError(f"{skill_name} goal was rejected")

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, result_future)
        response = result_future.result()
        result = response.result
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise PipelineError(
                f"{skill_name} goal ended with status {response.status} (6 = aborted) and no "
                f"result; see the /{self.hub_name} node window for the traceback")
        if not result.success:
            raise PipelineError(f"{skill_name} failed: {result.message}: {result.error_message}")
        logger.info("<- %s (%.1f s)", skill_name, result.elapsed_time)
        return result

    def get_parameters(self, names):
        client = self.node.create_client(GetParameters, f"{self.hub_name}/get_parameters")
        if not client.wait_for_service(timeout_sec=SERVER_WAIT_SECONDS):
            raise PipelineError(f"Node /{self.hub_name} is not running")
        future = client.call_async(GetParameters.Request(names=names))
        rclpy.spin_until_future_complete(self.node, future)
        return {
            name: parameter_value_to_python(value)
            for name, value in zip(names, future.result().values)
        }


def plan_inspection_path(hub, image_path, target_object, vlm_prompt_file,
                         max_attempts, fixed_depth_mm):
    """Action-based counterpart of `tasks.path_inspection.pipeline.plan_inspection_path`."""
    capture = hub.call(CaptureImage, "capture_image",
                       image_path=str(image_path) if image_path else "")
    image = capture.image
    image_size = json.dumps([image.width, image.height])

    detect_prompt = load_prompt_template(
        vlm_prompt_file or os.path.join(_PROMPTS_DIR, "vlm_detect_path.txt"),
        target_object=target_object)

    feedback = ""
    rejected_overlay = Image()
    for cycle in range(1, max_attempts + 1):
        artifact_prefix = (
            "1_inspection_path" if cycle == 1 else f"1_inspection_path_cycle_{cycle}")
        logger.info("Generating inspection waypoints: cycle %s/%s", cycle, max_attempts)
        waypoints = json.loads(hub.call(
            DetectInspectionWaypoints, "detect_inspection_waypoints",
            image=image, detect_prompt=detect_prompt, feedback=feedback,
            rejected_overlay=rejected_overlay,
            save_path=f"{artifact_prefix}_initial.yaml").waypoints or "null")
        if not waypoints:
            if cycle == 1:
                raise PipelineError(f"Could not detect any waypoints for {target_object}")
            feedback += "\nRegeneration returned no waypoints; provide a complete nonempty list."
            continue

        waypoints = hub.call(
            VerifyInspectionWaypoints, "verify_inspection_waypoints",
            image=image, waypoints=json.dumps(waypoints), detect_prompt=detect_prompt,
            max_attempts=max_attempts, artifact_prefix=artifact_prefix).waypoints
        waypoints = hub.call(
            OrderInspectionWaypoints, "order_inspection_waypoints",
            image=image, waypoints=waypoints, detect_prompt=detect_prompt,
            artifact_prefix=artifact_prefix).waypoints
        review = hub.call(
            VerifyOrderedInspectionPath, "verify_ordered_inspection_path",
            image=image, waypoints=waypoints, detect_prompt=detect_prompt, cycle=cycle)
        feedback, rejected_overlay = review.feedback, review.overlay
        if review.accepted:
            break
        logger.warning("Inspection route rejected; regenerating waypoints. %s", feedback)
    else:
        raise PipelineError(
            f"Inspection arrow path was not accepted after {max_attempts} generation "
            f"cycle(s). Last feedback: {feedback}")

    hub.call(DrawPoints, "draw_points", image=image, points=waypoints,
             output_path="1_inspection_path.png", show_order=True)
    os.makedirs("VLM_output", exist_ok=True)
    with open("VLM_output/1_inspection_path_pixel.yaml", "w", encoding="utf-8") as output:
        yaml.safe_dump(json.loads(waypoints), output, sort_keys=False)

    # A file image has no depth, so every waypoint gets the fixed depth instead.
    waypoints = json.loads(hub.call(
        AddDepthToDetections, "add_depth_to_detections",
        detections=waypoints, depth_image=capture.depth_image, image_size=image_size,
        hardcoded=bool(image_path), hardcoded_depth_mm=float(fixed_depth_mm),
        depth_mm_offset_from_object=float(_STANDOFF_MM)).detections)

    plan_pixel = [{
        "step": 1,
        "action": "inspect",
        "trajectory": [
            {"point": wp["point"], "label": wp.get("label", "inspect_point")}
            for wp in waypoints
        ],
    }]
    with open(_CALIB_FILE, encoding="utf-8") as calib:
        intrinsics = json.load(calib)["camera_intrinsics"]
    plan_data = json.loads(hub.call(
        ConvertPlanTo3d, "convert_plan_to_3d",
        plan_pixel=json.dumps(plan_pixel), image_size=image_size,
        depth_intrinsic=capture.depth_intrinsic,
        intrinsics=_intrinsics_dict_to_msg(intrinsics)).plan_data)

    logger.info("Planned inspection path with %s waypoints for %s",
                len(waypoints), target_object)
    return plan_data


def validate_module(hub, validation_code, require_human_review):
    """Return an error message to feed back to the LLM, or None to proceed to the robot."""
    syntax = hub.call(VerifySyntax, "verify_syntax", validation_code=validation_code)
    if not syntax.connected:
        if hub.call(AskSkipValidation, "ask_skip_validation").skip:
            logger.warning("Robot backend not available. User chose to skip validation.")
            return None
        raise PipelineError(
            "Robot backend not available and user declined to skip validation.")
    if not syntax.ok:
        logger.warning("Syntax errors: %s", syntax.error)
        return hub.call(DescribeError, "describe_error", raw_error=syntax.error).description

    sim = hub.call(Simulate, "simulate")
    if not sim.started:
        raise PipelineError(sim.error)
    if not sim.ok:
        logger.warning("Simulation failed: %s", sim.error)
        description = hub.call(DescribeError, "describe_error", raw_error=sim.error).description
        return f"Simulation error: {description}"
    logger.info("Simulation completed successfully.")

    if require_human_review:
        review = hub.call(HumanReview, "human_review")
        if not review.approved:
            logger.info("Human rejected the simulation. Feedback: %r", review.feedback)
            return ("Human review: the simulation behaviour was wrong.\n"
                    f"User feedback: {review.feedback or '(none provided)'}")
    return None


def generate_and_deploy(hub, config, plan_data):
    """Action-based counterpart of the orchestrator's GENERATE_CODE..SEND_START states."""
    prompt = hub.call(
        BuildCodePrompt, "build_code_prompt",
        plan_data=json.dumps(plan_data), robot_type=config.robot_type,
        code_language=config.code_language,
        task_description_file=config.task_description_file,
        best_practices_file=config.best_practices_file).prompt

    config.local_output_dir.mkdir(parents=True, exist_ok=True)
    # Absolute so the node writes here regardless of its working directory.
    module_path = (config.local_output_dir / config.module_filename).resolve()
    raw_code = code = error_message = ""
    for attempt in range(1, config.max_retry_attempts + 1):
        logger.info("Generating code (attempt %s/%s)...", attempt, config.max_retry_attempts)
        if attempt == 1:
            generated = hub.call(GenerateRobotCode, "generate_robot_code", prompt=prompt)
        else:
            generated = hub.call(
                FixRobotCode, "fix_robot_code",
                code=raw_code or code, error_message=error_message, original_prompt=prompt,
                robot_type=config.robot_type, code_language=config.code_language)
        if not generated.raw_code:
            raise PipelineError("LLM returned empty code.")
        raw_code, code = generated.raw_code, generated.code

        module = hub.call(PrepareModule, "prepare_module",
                          code=code, output_path=str(module_path))
        logger.info("Module saved to %s", module_path)

        if config.use_simulation_validation:
            error_message = validate_module(
                hub, module.validation_code, config.require_human_review)
            if error_message:
                continue

        destination = hub.call(
            TransferModule, "transfer_module", module_path=str(module_path),
            destination_dir=str(config.ftp_shared_dir)).destination_path
        logger.info("Module copied to FTP share: %s", destination)

        if not hub.call(ConnectRobot, "connect_robot").connected:
            raise PipelineError("Cannot connect to robot.")
        load = hub.call(LoadModuleOnRobot, "load_module_on_robot",
                        module_filename=config.module_filename)
        if not load.ok:
            error_message = f"Robot load error: {load.reply}"
            logger.error(error_message)
            if load.reply in RETRYABLE_LOAD_REPLIES:
                continue
            raise PipelineError(error_message)

        start = hub.call(StartExecution, "start_execution")
        if not start.ok:
            raise PipelineError(f"Robot execution error: {start.reply}")
        return

    raise PipelineError(f"Max retry attempts reached. Last error: {error_message}")


def main():
    """Parse command-line arguments and run one path-inspection cycle over ROS2 actions."""
    parser = argparse.ArgumentParser(description="VLM -> Robot path inspection over ROS2 actions")
    parser.add_argument("--node-name", default="vlm_skill_hub",
                        help="Name of the running skill hub node (default: vlm_skill_hub).")
    parser.add_argument("--image-path", type=Path, default=None,
                        help="Use this image instead of a live camera capture (fixed depth).")
    parser.add_argument("--fixed-depth-mm", type=float, default=990.0,
                        help="Waypoint depth used with --image-path (default: 990).")
    parser.add_argument("--target-object", default=_DEFAULT_TARGET_OBJECT,
                        help=f"Object to inspect (default: {_DEFAULT_TARGET_OBJECT!r}).")
    parser.add_argument("--vlm-prompt-file", type=Path, default=None,
                        help="Override the default VLM detection prompt template.")
    parser.add_argument("--vlm-verification-max-attempts", type=int, default=None,
                        help="Maximum generation cycles and waypoint review calls.")
    parser.add_argument("--no-simulation", action="store_true",
                        help="Skip syntax validation and simulation.")
    parser.add_argument("--no-human-review", action="store_true",
                        help="Skip the human review step.")
    parser.add_argument("--ftp-dir", type=Path, default=None,
                        help="Override the robot program share directory.")
    args = parser.parse_args()
    if (args.vlm_verification_max_attempts is not None
            and args.vlm_verification_max_attempts < 1):
        parser.error("--vlm-verification-max-attempts must be a positive integer")
    if args.image_path is not None:
        if not args.image_path.is_file():
            parser.error(f"input image not found: {args.image_path}")
        args.image_path = args.image_path.resolve()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rclpy.init()
    node = rclpy.create_node("vlm_path_inspection_client")
    hub = SkillHubClient(node, args.node_name)
    try:
        params = hub.get_parameters(
            ["robot_type", "task_type", "ftp_dir", "use_simulation_validation"])
        # The node builds the LLM prompt with its own task backend.
        if params["task_type"] != "path_inspection":
            raise PipelineError(
                f"/{args.node_name} has task_type={params['task_type']!r}; restart it with "
                "params.yaml (task_type: path_inspection) or set the parameter and reconfigure")
        config = Config(robot_type=params["robot_type"])
        config.use_simulation_validation = (
            params["use_simulation_validation"] and not args.no_simulation)
        config.require_human_review = not args.no_human_review
        if args.ftp_dir or params["ftp_dir"]:
            config.ftp_shared_dir = Path(args.ftp_dir or params["ftp_dir"])
        if args.vlm_verification_max_attempts is not None:
            config.vlm_verification_max_attempts = args.vlm_verification_max_attempts
        logger.info("Robot: %s (%s), simulation: %s, human review: %s",
                    config.robot_type, config.code_language,
                    config.use_simulation_validation, config.require_human_review)

        plan_data = plan_inspection_path(
            hub, args.image_path, args.target_object, args.vlm_prompt_file,
            config.vlm_verification_max_attempts, args.fixed_depth_mm)
        generate_and_deploy(hub, config, plan_data)
        logger.info("Pipeline cycle completed successfully.")
        return 0
    except PipelineError as error:
        logger.error("Pipeline ended in error: %s", error)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
