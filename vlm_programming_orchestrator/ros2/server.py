"""Lifecycle node that serves every registered skill as a typed action.

Python counterpart of the C++ `renee_skill_hub`. Start it with
`ros2 launch vlm_skill_hub vlm_skill_hub.launch.py` (or `python -m
vlm_programming_orchestrator.ros2.server`), then:
    ros2 lifecycle set /vlm_skill_hub configure   # reads parameters
    ros2 lifecycle set /vlm_skill_hub activate    # creates the action servers

Each skill `foo_bar` is served at `<node_name>/foo_bar` with type
`vlm_skill_hub_msgs/action/FooBar`. Skills run one at a time because they
share the camera and robot; a goal can only be cancelled before it starts.
"""

import importlib
import logging
import threading
import time
import traceback
from functools import partial
from pathlib import Path

import rclpy
from dotenv import load_dotenv
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, State, TransitionCallbackReturn

from ..config import Config
from ..llm.registry import get_codegen_backend
from ..robots.registry import get_robot_backend
from ..skills.base import SkillSpec, list_skills
from ..tasks.registry import get_task_backend
from ..vision.registry import get_detector_backend
from .conversions import goal_to_kwargs, outputs_to_result
from .interfaces import (
    ERROR_CANCELLED, ERROR_EXECUTION, ERROR_INVALID_GOAL, ERROR_NONE, ERROR_TIMEOUT,
    PACKAGE, action_name)

_ROBOT_RESOURCES = ("executor", "simulator", "syntax_verifier", "module_preparer", "error_describer")


class SkillResources:
    """Builds the backends passed to skills as resource arguments, on first use."""

    def __init__(self, config: Config, use_realsense: bool = True):
        self.config = config
        self.use_realsense = use_realsense
        self._cache: dict[str, object] = {}

    def get(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._create(name)
        return self._cache[name]

    def _create(self, name: str):
        config = self.config
        if name == "events":
            return None
        if name == "detector":
            return get_detector_backend(
                config.vision_backend, config.api_key,
                exposure=config.exposure, contrast=70, brightness_target=20,
                model_id=config.vlm_model, use_realsense=self.use_realsense)
        if name == "task_backend":
            return get_task_backend(config.task_type, config)
        if name == "codegen_backend":
            return get_codegen_backend(config.llm_backend, config)
        if name == "robot_backend":
            return get_robot_backend(config.robot_type, config)
        if name in _ROBOT_RESOURCES:
            return getattr(self.get("robot_backend"), name)
        raise KeyError(f"No factory for skill resource {name!r}")

    def close(self) -> None:
        executor = self._cache.get("executor")
        if executor is not None:
            executor.disconnect()


class VlmSkillHub(LifecycleNode):
    def __init__(self, node_name: str = "vlm_skill_hub_node"):
        super().__init__(node_name)
        defaults = Config()
        # Declared once here so configure -> cleanup -> configure does not redeclare.
        for name, default in (
            ("robot_type", defaults.robot_type),
            ("task_type", defaults.task_type),
            ("llm_backend", defaults.llm_backend),
            ("vision_backend", defaults.vision_backend),
            ("robot_ip", ""),
            ("ftp_dir", ""),
            ("use_realsense", True),
            ("use_simulation_validation", defaults.use_simulation_validation),
        ):
            self.declare_parameter(name, default)
        self.resources: SkillResources | None = None
        self._servers: list[ActionServer] = []
        self._callback_group = ReentrantCallbackGroup()
        self._execution_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._running: set[bytes] = set()

    # ----- State transitions -----
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("Retrieving parameters...")
        try:
            self.resources = SkillResources(self._build_config(), self._param("use_realsense"))
        except Exception:  # pylint: disable=broad-except
            self.get_logger().error(f"Error retrieving parameters:\n{traceback.format_exc()}")
            return TransitionCallbackReturn.ERROR
        self.get_logger().info("Node configured")
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        try:
            actions = importlib.import_module(f"{PACKAGE}.action")
        except ImportError:
            self.get_logger().error(f"Cannot import {PACKAGE}; build and source it first")
            return TransitionCallbackReturn.FAILURE
        for spec in list_skills():
            action_type = getattr(actions, spec.name, None)
            if action_type is None:
                self.get_logger().warning(
                    f"No {PACKAGE}/action/{spec.name}; regenerate and rebuild the interfaces")
                continue
            self._servers.append(ActionServer(
                self, action_type, action_name(spec, self.get_name()),
                execute_callback=partial(self._execute, spec, action_type),
                goal_callback=partial(self._goal_cb, spec),
                cancel_callback=partial(self._cancel_cb, spec),
                callback_group=self._callback_group,
            ))
            self.get_logger().info(f"'{spec.display_name}' action active")
        self.get_logger().info("Node activated")
        return super().on_activate(state)

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self._destroy_servers()
        self.get_logger().info("Node deactivated")
        return super().on_deactivate(state)

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.close_resources()
        self.get_logger().info("Node cleaned up")
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self._destroy_servers()
        self.close_resources()
        self.get_logger().info("Node shutdown")
        return TransitionCallbackReturn.SUCCESS

    def _param(self, name: str):
        return self.get_parameter(name).value

    def _build_config(self) -> Config:
        config = Config(robot_type=self._param("robot_type"))
        config.task_type = self._param("task_type")
        config.llm_backend = self._param("llm_backend")
        config.vision_backend = self._param("vision_backend")
        config.use_simulation_validation = self._param("use_simulation_validation")
        robot_ip = self._param("robot_ip")
        if robot_ip:
            if config.robot_type == "UR":
                config.ur_robot_ip = robot_ip
            else:
                config.robot_ip = robot_ip
        if self._param("ftp_dir"):
            config.ftp_shared_dir = Path(self._param("ftp_dir"))
        return config

    def _destroy_servers(self) -> None:
        for server in self._servers:
            server.destroy()
        self._servers.clear()

    def close_resources(self) -> None:
        if self.resources is not None:
            self.resources.close()
            self.resources = None

    # ----- Action callbacks -----
    def _goal_cb(self, spec: SkillSpec, goal) -> GoalResponse:
        self.get_logger().info(
            f"'{spec.display_name.upper()}' - Received goal request with ID {goal.id}")
        return GoalResponse.ACCEPT

    def _cancel_cb(self, spec: SkillSpec, goal_handle) -> CancelResponse:
        self.get_logger().info(f"'{spec.display_name.upper()}' - Received request to cancel goal")
        with self._state_lock:
            if bytes(goal_handle.goal_id.uuid) in self._running:
                self.get_logger().warning("Skill already running; it cannot be interrupted")
                return CancelResponse.REJECT
        return CancelResponse.ACCEPT

    def _publish_feedback(self, goal_handle, action_type, message, start_time, percentage):
        feedback = action_type.Feedback()
        feedback.id = goal_handle.request.id
        feedback.message = message
        feedback.elapsed_time = time.monotonic() - start_time
        feedback.completed_percentage = percentage
        goal_handle.publish_feedback(feedback)

    def _fill_result(self, result, goal, success, message, error_code, error_message, start_time):
        result.id = goal.id
        result.success = success
        result.message = message
        result.error_code = error_code
        result.error_message = error_message
        result.elapsed_time = time.monotonic() - start_time
        return result

    def _execute(self, spec: SkillSpec, action_type, goal_handle):
        goal = goal_handle.request
        label = spec.display_name.upper()
        result = action_type.Result()
        goal_key = bytes(goal_handle.goal_id.uuid)
        start_time = time.monotonic()
        with self._execution_lock:
            with self._state_lock:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    return self._fill_result(result, goal, False, f"{label} cancelled",
                                             ERROR_CANCELLED, "Cancelled before the skill started",
                                             start_time)
                self._running.add(goal_key)
            try:
                success, message, error_code, error_message = self._run_skill(
                    spec, action_type, goal_handle, result, start_time)
            finally:
                with self._state_lock:
                    self._running.discard(goal_key)
        # rclpy fixes the severity per call site, so info and error need separate lines.
        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(f"{message}: {error_message}")
        # Like the C++ hub, failures are reported through `success`/`error_code`, not abort().
        goal_handle.succeed()
        return self._fill_result(result, goal, success, message, error_code, error_message, start_time)

    def _run_skill(self, spec, action_type, goal_handle, result, start_time):
        goal = goal_handle.request
        label = spec.display_name.upper()
        self._publish_feedback(goal_handle, action_type, f"{label} started", start_time, 0.0)
        try:
            kwargs = goal_to_kwargs(spec, goal)
        except (ValueError, TypeError) as error:
            return False, f"{label} received an invalid goal", ERROR_INVALID_GOAL, str(error)
        try:
            kwargs.update({name: self.resources.get(name) for name in spec.resources})
            outputs_to_result(spec, spec.call(**kwargs), result)
        except Exception as error:  # pylint: disable=broad-except
            self.get_logger().error(traceback.format_exc())
            return False, f"{label} failed", ERROR_EXECUTION, f"{type(error).__name__}: {error}"
        elapsed = time.monotonic() - start_time
        self._publish_feedback(goal_handle, action_type, f"{label} finished", start_time, 100.0)
        if goal.timeout > 0 and elapsed > goal.timeout:
            return (False, f"{label} exceeded its timeout", ERROR_TIMEOUT,
                    f"Took {elapsed:.1f} s, timeout was {goal.timeout:.1f} s")
        return True, f"{label} successfully executed", ERROR_NONE, ""


def main(args=None):
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rclpy.init(args=args)
    node = VlmSkillHub()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_resources()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
