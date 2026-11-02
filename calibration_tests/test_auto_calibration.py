from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from CameraCalibration.UR_camera_robot_calibration import (
    calibrate, solve_calibration, start_camera, ur_pose_to_matrix,
)
from CameraCalibration.UR_auto_camera_robot_calibration import (
    GuardedRobot, build_robot_script, callback_pose, capture_sample, collect_automatically,
    coverage_status, duplicate_pose, generate_candidates, main, make_parser, parse_callback,
    poses_match, quality_frame, save_sample, step_toward, validate_args,
)
from types import SimpleNamespace
from scipy.spatial.transform import Rotation


def arguments(**overrides):
    args = make_parser().parse_args([
        "--bounds", "0.2", "0.4", "0.3", "0.5", "0.4", "0.6",
        "--tilt-deg", "15", "15", "0",
        "--reference-pose", "0.3", "0.4", "0.5", "1.6", "0.6", "-0.8",
    ])
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


class CalibrationSolverTests(unittest.TestCase):
    def test_synthetic_eye_to_hand(self):
        generator = np.random.default_rng(42)
        camera = ur_pose_to_matrix([0.3, -0.2, 0.4, 0.3, -0.5, 0.1])
        mounting = ur_pose_to_matrix([0.02, 0.03, 0.1, 0.2, 0.1, -0.3])
        robots = [ur_pose_to_matrix(generator.uniform(-0.7, 0.7, 6)) for _ in range(30)]
        boards = [np.linalg.inv(camera) @ robot @ mounting for robot in robots]
        best, candidates = solve_calibration(robots, boards)
        np.testing.assert_allclose(best["T_base_cam"], camera, atol=1e-7)
        self.assertLess(best["translation_rms_mm"], 1e-5)
        self.assertTrue(candidates)

    def test_failed_or_nonfinite_methods_cannot_succeed(self):
        with patch("cv2.calibrateHandEye", return_value=(np.full((3, 3), np.nan), np.zeros((3, 1)))):
            with self.assertRaisesRegex(ValueError, "No hand-eye"):
                solve_calibration([np.eye(4)] * 3, [np.eye(4)] * 3)

    def test_unpaired_or_insufficient_samples_rejected(self):
        with self.assertRaisesRegex(ValueError, "paired"):
            solve_calibration([np.eye(4)] * 2, [np.eye(4)] * 3)

    def test_existing_calibrate_command_writes_compatible_result(self):
        generator = np.random.default_rng(7)
        poses = generator.uniform(-0.7, 0.7, (25, 6))
        camera = ur_pose_to_matrix([0.3, -0.2, 0.4, 0.3, -0.5, 0.1])
        mounting = ur_pose_to_matrix([0.02, 0.03, 0.1, 0.2, 0.1, -0.3])
        estimates = [(np.linalg.inv(camera) @ ur_pose_to_matrix(pose) @ mounting, {}) for pose in poses]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            intrinsics = {"fx": 900, "fy": 900, "ppx": 640, "ppy": 360, "coeffs": [0] * 5}
            (directory / "camera_intrinsics.json").write_text(json.dumps(intrinsics), encoding="utf-8")
            samples = [{"image": f"image_{index:03d}.png", "tcp_pose": pose.tolist()}
                       for index, pose in enumerate(poses)]
            (directory / "poses.json").write_text(json.dumps(samples), encoding="utf-8")
            with patch("cv2.imread", return_value=np.zeros((20, 20), dtype=np.uint8)), \
                    patch("CameraCalibration.UR_camera_robot_calibration.estimate_board_pose", side_effect=estimates), \
                    redirect_stdout(io.StringIO()):
                calibrate(arguments(output_dir=str(directory)))
            result = json.loads((directory / "T_base_cam.json").read_text())
            np.testing.assert_allclose(result["T_base_cam"], camera, atol=1e-7)
            self.assertEqual(result["num_samples"], 25)
            self.assertEqual(result["board"]["square_length_m"], 0.032)


class MotionPlanningTests(unittest.TestCase):
    def test_candidates_are_bounded_and_compose_rotations(self):
        reference = np.array([0.3, 0.4, 0.5, 1.6, 0.6, -0.8])
        candidates = generate_candidates(reference, [0.2, 0.4, 0.3, 0.5, 0.4, 0.6], [15, 15, 0])
        self.assertTrue(all(np.all(pose[:3] >= [0.2, 0.3, 0.4])
                            and np.all(pose[:3] <= [0.4, 0.5, 0.6]) for pose in candidates))
        relative = (Rotation.from_rotvec(reference[3:]).inv()
                    * Rotation.from_rotvec(np.asarray(candidates)[:, 3:])).as_rotvec()
        self.assertLessEqual(np.rad2deg(np.abs(relative[:, 0]).max()), 15 + 1e-9)
        self.assertLessEqual(np.rad2deg(np.abs(relative[:, 1]).max()), 15 + 1e-9)
        self.assertGreater(np.rad2deg(np.ptp(relative[:, 0])), 20)
        self.assertGreater(np.rad2deg(np.ptp(relative[:, 1])), 20)
        self.assertLess(np.ptp(relative[:, 2]), 0.2)

    def test_invalid_reference_rejected(self):
        with self.assertRaises(ValueError):
            generate_candidates([1, 2, 3, 0, 0, 0], [0, 0.5] * 3, [15, 15, 0])

    def test_guarded_motion_uses_checked_joints_and_waits_for_permit(self):
        args = SimpleNamespace(callback_host="192.168.1.2", callback_port=50010,
                               joint_acceleration=0.2, joint_speed=0.1, max_joint_step_deg=25)
        script = build_robot_script([0.3, 0.4, 0.5, 0, 0, 0], args, "test", 7, True)
        self.assertLess(script.index("get_inverse_kin_has_solution"), script.index("get_inverse_kin("))
        self.assertLess(script.index("is_within_safety_limits(solution)"), script.index("movej("))
        self.assertLess(script.index("socket_read_ascii_float"), script.index("movej("))
        self.assertIn("movej(solution", script)
        self.assertNotIn("abs(", script)
        self.assertNotIn("\n    return\n", script)
        self.assertEqual(script.splitlines()[-1], "end")
        self.assertTrue(all(line.startswith(" ") for line in script.splitlines()[1:-1]))
        self.assertNotIn("\ncalibration_target()", script)
        self.assertNotIn("movej(", build_robot_script([0.3, 0.4, 0.5, 0, 0, 0], args, "test", 7, False))

    def test_long_moves_are_split_without_axis_angle_addition(self):
        args = arguments()
        current = np.array(args.reference_pose)
        target = current.copy()
        target[:3] += [0.1, 0.1, 0.1]
        target[3:] = (Rotation.from_rotvec(current[3:]) * Rotation.from_euler("x", 25, degrees=True)).as_rotvec()
        from CameraCalibration.UR_auto_camera_robot_calibration import pose_distance
        step = step_toward(current, target, args)
        distance, rotation = pose_distance(current, step)
        self.assertLessEqual(distance, args.max_translation_step + 1e-12)
        self.assertLessEqual(np.rad2deg(rotation), args.max_orientation_step_deg + 1e-12)
        self.assertFalse(poses_match(step, target))

    def test_callback_identity_and_finite_values(self):
        self.assertEqual(parse_callback(b"abc|7|REJECTED|IK\n", "abc", 7), ("REJECTED", "IK"))
        for line in (b"abc|6|DONE|[]", b"wrong|7|DONE|[]", b"abc|7|UNKNOWN|"):
            with self.assertRaises(RuntimeError):
                parse_callback(line, "abc", 7)
        np.testing.assert_array_equal(callback_pose("p[1,2,3,0,0,0]"), [1, 2, 3, 0, 0, 0])
        self.assertTrue(poses_match([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 2 * np.pi]))


class CoverageAndCliTests(unittest.TestCase):
    def test_coverage_requires_space_rotations_image_bins_and_count(self):
        args = arguments()
        candidates = generate_candidates(args.reference_pose, args.bounds, args.tilt_deg)
        samples = [{"tcp_pose": pose.tolist(), "image_bin": [index % 2, (index // 2) % 2]}
                   for index, pose in enumerate(candidates)]
        self.assertTrue(coverage_status(samples, args.reference_pose, args)["good"])
        self.assertFalse(coverage_status(samples[:3], args.reference_pose, args)["good"])
        for sample in samples:
            sample["tcp_pose"][2] = sample["tcp_pose"][0] + 0.2
        self.assertFalse(coverage_status(samples, args.reference_pose, args)["good"])
        samples = [{"tcp_pose": pose.tolist(), "image_bin": [index % 2, (index // 2) % 2]}
                   for index, pose in enumerate(candidates)]
        for sample in samples:
            sample["tcp_pose"][3:] = args.reference_pose[3:]
        self.assertFalse(coverage_status(samples, args.reference_pose, args)["good"])
        for sample, pose in zip(samples, candidates):
            sample["tcp_pose"] = pose.tolist()
            sample["image_bin"] = [0, 0]
        self.assertFalse(coverage_status(samples, args.reference_pose, args)["good"])

    def test_argument_guards(self):
        validate_args(arguments())
        for overrides in ({"joint_speed": 0.3}, {"joint_acceleration": 1}, {"max_joint_step_deg": 50},
                          {"bounds": [0, 0] * 3}, {"tilt_deg": [15, 0, 0]},
                          {"max_duration": float("nan")}, {"execute": True},
                          {"min_samples": 3}, {"min_corners": 30}, {"image_bins": 10},
                          {"preflight_only": True}):
            with self.subTest(overrides=overrides), self.assertRaises((ValueError, OSError)):
                validate_args(arguments(**overrides))

    def test_offline_dry_run_never_opens_hardware(self):
        command = ["--bounds", "0.2", "0.4", "0.3", "0.5", "0.4", "0.6",
                   "--tilt-deg", "15", "15", "0", "--reference-pose", "0.3", "0.4", "0.5", "1.6", "0.6", "-0.8"]
        with patch("socket.create_connection", side_effect=AssertionError("network used")), \
                patch("CameraCalibration.UR_auto_camera_robot_calibration.start_camera",
                      side_effect=AssertionError("camera used")), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(command), 0)
        self.assertEqual(json.loads(output.getvalue())["mode"], "offline_dry_run")


class ControllerProtocolTests(unittest.TestCase):
    def robot(self):
        robot = GuardedRobot(arguments())
        robot.health = MagicMock()
        robot.token, robot.request_id = "test", 8
        return robot

    def connection(self, states):
        connection = MagicMock()
        connection.recv.side_effect = [("\n".join("test|8|" + state for state in states) + "\n").encode("ascii"), b""]
        return connection

    def test_rejected_targets_never_receive_movement_permit(self):
        for reason in ("IK", "POSE_SAFETY", "JOINT_SAFETY", "JOINT_STEP"):
            robot = self.robot()
            connection = self.connection(["READY|p[0,0,0,0,0,0]", "REJECTED|" + reason])
            self.assertEqual(robot.handle_callback(connection, time.monotonic() + 1), (False, reason))
            connection.sendall.assert_called_once_with(b"(-8)")

    def test_completion_requires_ordered_correlated_done(self):
        robot = self.robot()
        connection = self.connection(["READY|p[0,0,0,0,0,0]", "CHECKED|", "MOVING|", "DONE|p[1,2,3,0,0,0]"])
        accepted, pose = robot.handle_callback(connection, time.monotonic() + 1)
        self.assertTrue(accepted)
        np.testing.assert_array_equal(pose, [1, 2, 3, 0, 0, 0])
        self.assertEqual([call.args[0] for call in connection.sendall.call_args_list], [b"(8)", b"(-8)"])
        for states in (["READY|p[0,0,0,0,0,0]", "CHECKED|", "MOVING|"],
                       ["DONE|p[0,0,0,0,0,0]"],
                       ["READY|p[0,0,0,0,0,0]", "READY|p[0,0,0,0,0,0]"]):
            with self.subTest(states=states), self.assertRaises(RuntimeError):
                self.robot().handle_callback(self.connection(states), time.monotonic() + 1)

    def test_active_tcp_change_blocks_permit(self):
        robot = self.robot()
        robot.tcp = np.zeros(6)
        connection = self.connection(["READY|p[0,0,0.2,0,0,0]", "CHECKED|"])
        with self.assertRaisesRegex(RuntimeError, "TCP changed"):
            robot.handle_callback(connection, time.monotonic() + 1)
        connection.sendall.assert_not_called()

    def test_callback_reset_identifies_endpoint_and_expected_state(self):
        robot = self.robot()
        robot.args.robot_ip = "192.168.1.3"
        robot.args.callback_host = "192.168.1.10"
        connection = MagicMock()
        connection.recv.side_effect = ConnectionResetError(10054, "Connection forcibly closed")
        with self.assertRaisesRegex(RuntimeError, r"callback .*50010.*waiting for READY"):
            robot.handle_callback(connection, time.monotonic() + 1)
        connection.sendall.assert_not_called()

    def test_transaction_reads_command_stream_and_requires_done(self):
        robot = self.robot()
        robot.args.robot_ip = "192.168.1.3"
        robot.args.callback_host = "192.168.1.10"
        robot.request_id = 7
        robot.dashboard = MagicMock()
        robot.dashboard.program_state.return_value = "STOPPED"
        robot.listener = MagicMock()
        robot.wait_stopped = MagicMock()
        connection = self.connection(["READY|p[0,0,0,0,0,0]", "CHECKED|", "MOVING|", "DONE|p[1,2,3,0,0,0]"])
        connection.__enter__.return_value = connection
        robot.listener.accept.return_value = (connection, ("192.168.1.3", 12345))
        command = MagicMock()
        command.__enter__.return_value = command
        command.recv.side_effect = [b"x" * 40, b"x" * 39]
        with patch("socket.create_connection", return_value=command):
            accepted, _ = robot.transact([1, 2, 3, 0, 0, 0], move=False)
        self.assertTrue(accepted)
        self.assertEqual(command.recv.call_args_list[0].args, (79,))
        self.assertEqual(command.recv.call_args_list[1].args, (39,))
        program = command.sendall.call_args.args[0]
        self.assertTrue(program.endswith(b"\nend\n"))
        self.assertNotIn(b"movej(", program)
        self.assertFalse(robot.owns_program)

    def test_command_reset_reports_stage_without_accepting_callback(self):
        robot = self.robot()
        robot.args.robot_ip = "192.168.1.3"
        robot.args.callback_host = "192.168.1.10"
        robot.dashboard = MagicMock()
        robot.dashboard.program_state.return_value = "STOPPED"
        robot.listener = MagicMock()
        command = MagicMock()
        command.__enter__.return_value = command
        command.recv.side_effect = ConnectionResetError(10054, "Connection forcibly closed")
        with patch("socket.create_connection", return_value=command):
            with self.assertRaisesRegex(RuntimeError, r"reading command-interface telemetry.*30002"):
                robot.transact([1, 2, 3, 0, 0, 0], move=False)
        robot.listener.accept.assert_not_called()
        self.assertTrue(robot.owns_program)

    def test_safety_and_monitor_failure_abort(self):
        robot = GuardedRobot(arguments())
        robot.messages = MagicMock()
        robot.dashboard = MagicMock()
        robot.messages.is_healthy.return_value = False
        with self.assertRaisesRegex(RuntimeError, "monitor"):
            robot.health()
        robot.messages.is_healthy.return_value = True
        robot.messages.errors.return_value = []
        robot.dashboard.safety_status.return_value = "PROTECTIVE_STOP"
        with self.assertRaisesRegex(RuntimeError, "safety"):
            robot.health()
        robot.dashboard.safety_status.return_value = "NORMAL"
        robot.dashboard.robot_mode.return_value = "RUNNING"
        robot.dashboard.program_state.return_value = "PLAYING"
        with self.assertRaisesRegex(RuntimeError, "external program"):
            robot.health()

    def test_fault_cleanup_never_unlocks_or_homes(self):
        robot = GuardedRobot(arguments())
        robot.messages, robot.dashboard = MagicMock(), MagicMock()
        robot.dashboard.stop.return_value = "Stopped"
        robot.owns_program = True
        robot.close()
        robot.dashboard.stop.assert_called_once()
        robot.dashboard.unlock_protective_stop.assert_not_called()
        robot.dashboard.close_popup.assert_not_called()
        robot.dashboard.play.assert_not_called()


class CaptureTests(unittest.TestCase):
    def test_camera_warmup_timeout_releases_pipeline(self):
        pipeline = MagicMock()
        pipeline.wait_for_frames.side_effect = RuntimeError("Frame didn't arrive within 5000")
        with patch("CameraCalibration.UR_camera_robot_calibration.rs.pipeline", return_value=pipeline), \
                patch("CameraCalibration.UR_camera_robot_calibration.rs.config"):
            with self.assertRaisesRegex(RuntimeError, "Frame didn't arrive"):
                start_camera()
        pipeline.stop.assert_called_once()

    def test_real_rendered_new_board_quality_and_blank_image(self):
        args = arguments()
        from CameraCalibration.UR_camera_robot_calibration import make_board
        board, detector = make_board(args)
        image = cv2.cvtColor(board.generateImage((500, 700), marginSize=30), cv2.COLOR_GRAY2BGR)
        matrix = np.array([[900, 0, 250], [0, 900, 350], [0, 0, 1]], dtype=float)
        estimate = quality_frame(image, board, detector, matrix, np.zeros(5), args)
        self.assertIsNotNone(estimate)
        self.assertEqual(estimate[1]["corners"], 24)
        self.assertIsNone(quality_frame(np.zeros_like(image), board, detector, matrix, np.zeros(5), args))

    def test_capture_flushes_frames_brackets_pose_and_checks_tcp(self):
        args = arguments()
        robot = MagicMock()
        pose = np.array(args.reference_pose)
        robot.stationary_pose.return_value = pose
        robot.actual_pose.return_value = pose
        robot.transact.return_value = (True, pose)
        color = MagicMock()
        color.get_frame_number.side_effect = range(9)
        color.get_data.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        pipeline = MagicMock()
        pipeline.wait_for_frames.return_value.get_color_frame.return_value = color
        with patch("CameraCalibration.UR_auto_camera_robot_calibration.quality_frame",
                   return_value=(np.eye(4), {"sharpness": 100})) as quality:
            result = capture_sample(robot, pipeline, None, None, None, None, args, pose)
        self.assertIsNotNone(result)
        self.assertEqual(pipeline.wait_for_frames.call_count, 9)
        self.assertEqual(quality.call_count, 3)
        robot.transact.assert_called_once_with(pose, move=False)

    def test_stale_frames_fail_before_saving(self):
        robot, pipeline = MagicMock(), MagicMock()
        robot.stationary_pose.return_value = np.zeros(6)
        pipeline.wait_for_frames.return_value.get_color_frame.return_value.get_frame_number.return_value = 10
        with self.assertRaisesRegex(RuntimeError, "stale"):
            capture_sample(robot, pipeline, None, None, None, None, arguments(), np.zeros(6))

    def test_failed_image_write_and_duplicate_pose(self):
        samples = []
        with tempfile.TemporaryDirectory() as temporary, patch("cv2.imwrite", return_value=False):
            with self.assertRaises(OSError):
                save_sample(Path(temporary), samples, np.zeros((2, 2, 3)), np.zeros(6), {})
            self.assertFalse(samples)
            self.assertFalse((Path(temporary) / "poses.json").exists())
        self.assertTrue(duplicate_pose(np.zeros(6), [{"tcp_pose": np.zeros(6)}]))
        near = [{"tcp_pose": [0.02, 0, 0, 0, 0, np.deg2rad(5)]}]
        self.assertTrue(duplicate_pose(np.zeros(6), near))
        self.assertFalse(duplicate_pose(np.zeros(6), [{"tcp_pose": [0.05, 0, 0, 0, 0, 0]}]))
        self.assertFalse(duplicate_pose(np.zeros(6), [{"tcp_pose": [0, 0, 0, 0, 0, np.deg2rad(12)]}]))


class CollectionWorkflowTests(unittest.TestCase):
    def run_session(self, directory, residual=1, preflight=False, abort=False, goals=None):
        args = arguments(output_dir=str(directory), preflight_only=preflight, max_attempts=200)
        pose = np.array(args.reference_pose)
        robot = MagicMock()
        robot.stationary_pose.side_effect = lambda target=None: pose.copy() if target is None else target.copy()
        robot.tcp, robot.firmware = np.zeros(6), "URSoftware 5.test"
        robot.transact.return_value = (True, pose)
        if abort:
            robot.transact.side_effect = [(True, pose), RuntimeError("Lost telemetry")]
        intrinsics = {"width": 1280, "height": 720, "fx": 900, "fy": 900,
                      "ppx": 640, "ppy": 360, "coeffs": [0] * 5}
        candidates = goals or [pose + [0, -0.09 + index * 0.04, 0, 0.1, 0, 0] for index in range(28)]
        self.captured_targets = []
        def capture(*positional):
            target = positional[-1]
            self.captured_targets.append(target)
            return (np.zeros((20, 20, 3), dtype=np.uint8), np.eye(4),
                    {"image_bin": [0, 0], "sharpness": 100}, target)
        def coverage(samples, *_):
            return {"good": len(samples) >= 25, "xyz_fraction": [1, 1, 1], "image_bins": 4}
        best = {"T_base_cam": np.eye(4).tolist(), "method": "PARK", "num_samples": 25,
                "translation_rms_mm": residual, "rotation_rms_deg": 1}
        pipeline = MagicMock()
        with patch("CameraCalibration.UR_auto_camera_robot_calibration.generate_candidates", return_value=candidates), \
                patch("CameraCalibration.UR_auto_camera_robot_calibration.choose_candidate",
                      side_effect=lambda candidates, *_, **__: len(candidates) - 1), \
                patch("CameraCalibration.UR_auto_camera_robot_calibration.capture_sample", side_effect=capture), \
                patch("CameraCalibration.UR_auto_camera_robot_calibration.coverage_status", side_effect=coverage), \
                patch("CameraCalibration.UR_auto_camera_robot_calibration.solve_calibration", return_value=(best, [best])), \
                redirect_stdout(io.StringIO()):
            code = collect_automatically(args, robot_factory=lambda _: robot,
                                         camera_factory=lambda: (pipeline, intrinsics))
        return code, robot, pipeline

    def test_intermediate_waypoints_are_not_captured(self):
        reference = np.array(arguments().reference_pose)
        goal = reference + [0.1, 0, 0, 0, 0, 0]
        with tempfile.TemporaryDirectory() as temporary:
            self.run_session(Path(temporary), goals=[goal])
            self.assertEqual(len(self.captured_targets), 2)  # reference + final goal
            np.testing.assert_allclose(self.captured_targets[-1], goal)

    def test_success_writes_compatible_result_and_stops_at_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            code, robot, pipeline = self.run_session(directory)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads((directory / "session.json").read_text())["status"], "success")
            self.assertEqual(len(json.loads((directory / "poses.json").read_text())), 25)
            result = json.loads((directory / "T_base_cam.json").read_text())
            self.assertEqual(result["board"]["dict"], "DICT_6X6_250")
            robot.close.assert_called_once()
            pipeline.stop.assert_called_once()

    def test_high_residual_never_publishes_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            code, _, _ = self.run_session(directory, residual=20)
            self.assertEqual(code, 2)
            self.assertFalse((directory / "T_base_cam.json").exists())
            self.assertEqual(json.loads((directory / "session.json").read_text())["status"], "incomplete")

    def test_fault_preserves_accepted_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            code, robot, _ = self.run_session(directory, abort=True)
            self.assertEqual(code, 1)
            self.assertEqual(len(json.loads((directory / "poses.json").read_text())), 1)
            self.assertIn("Lost telemetry", json.loads((directory / "session.json").read_text())["reason"])
            robot.close.assert_called_once()

    def test_preflight_sends_no_motion_transactions(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            code, robot, _ = self.run_session(directory, preflight=True)
            self.assertEqual(code, 0)
            self.assertEqual(robot.transact.call_count, 1)
            self.assertFalse(robot.transact.call_args.kwargs["move"])
            self.assertFalse((directory / "poses.json").exists())

    def test_existing_session_refused_without_connections(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "poses.json").write_text("[]", encoding="utf-8")
            factory = MagicMock()
            with self.assertRaisesRegex(ValueError, "new or empty"):
                collect_automatically(arguments(output_dir=str(directory)), robot_factory=factory)
            factory.assert_not_called()


@unittest.skipUnless(os.environ.get("VLM_TEST_URCONTROL") == "1", "Set VLM_TEST_URCONTROL=1 for local Docker compilation")
class URControlCompilationTests(unittest.TestCase):
    def test_generated_programs_compile(self):
        from vlm_programming_orchestrator.robots.ur.validate_urscript import validate_script
        args = arguments(callback_host="127.0.0.1")
        with tempfile.TemporaryDirectory() as temporary:
            for move in (False, True):
                with self.subTest(move=move):
                    path = Path(temporary) / ("motion.script" if move else "preflight.script")
                    path.write_text(build_robot_script(args.reference_pose, args, "test", 1, move), encoding="ascii")
                    code, message = validate_script(path, robot="UR10", timeout=15)
                    self.assertEqual(code, 0, message)


if __name__ == "__main__":
    unittest.main()