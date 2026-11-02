"""Bounded, supervised UR10e eye-to-hand calibration collection.

Default operation is an OFFLINE dry-run. Example (illustrative bounds only):
    python -m CameraCalibration.UR_auto_camera_robot_calibration \
        --bounds 0.25 0.45 0.30 0.50 0.25 0.45 --tilt-deg 15 15 10 \
        --reference-pose 0.35 0.40 0.35 1.67 0.65 -0.87

Live operation requires --execute --confirm-clearance --robot-ip ROBOT_IP
and --callback-host PC_LAN_IP. Position the new board manually before launch.
Use --preflight-only with the live options for a no-motion controller check.
Preflight also writes a session; use a different --output-dir for collection.
Windows Firewall must allow the robot to reach --callback-port on this PC.

Bounds constrain requested TCP endpoints, NOT the swept arm, board or cables.
IK/safety-limit checks are not collision checking or an emergency-stop system.
Approve the entire swept region, verify payload/TCP, keep the pendant available,
and first commission a tiny region at low speed. Never use camera FOV alone as
clearance proof. No protective-stop unlocking, recovery or homing is performed.
The camera and board mounting must stay fixed throughout a run. Residual RMS
is internal consistency, not absolute accuracy; validate independently afterward.
"""

import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import secrets
import socket
import sys
import time
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from CameraCalibration.UR_camera_robot_calibration import (
    estimate_board_pose, intrinsics_to_cv, make_board, read_tcp_pose,
    solve_calibration, start_camera, ur_pose_to_matrix,
)
from vlm_programming_orchestrator.robots.ur.client_interface import RobotMessageListener
from vlm_programming_orchestrator.robots.ur.dashboard_client import DashboardClient


def finite_pose(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Expected six finite pose values")
    return pose


def pose_distance(first, second):
    first, second = finite_pose(first), finite_pose(second)
    rotation = Rotation.from_rotvec(first[3:]).inv() * Rotation.from_rotvec(second[3:])
    return float(np.linalg.norm(first[:3] - second[:3])), float(rotation.magnitude())


def poses_match(first, second, translation=0.001, angle=np.deg2rad(0.5)):
    distance, rotation = pose_distance(first, second)
    return distance <= translation and rotation <= angle


def step_toward(current, target, args):
    current, target = finite_pose(current), finite_pose(target)
    distance, angle = pose_distance(current, target)
    fraction = min(1.0, args.max_translation_step / max(distance, 1e-12),
                   np.deg2rad(args.max_orientation_step_deg) / max(angle, 1e-12))
    start = Rotation.from_rotvec(current[3:])
    relative = start.inv() * Rotation.from_rotvec(target[3:])
    orientation = start * Rotation.from_rotvec(relative.as_rotvec() * fraction)
    return np.concatenate((current[:3] + (target[:3] - current[:3]) * fraction,
                           orientation.as_rotvec()))


def generate_candidates(reference, bounds, tilt_deg, n_candidates=150):
    reference = finite_pose(reference)
    limits = np.asarray(bounds, dtype=float).reshape(3, 2)
    if (not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1])
            or np.any(reference[:3] < limits[:, 0]) or np.any(reference[:3] > limits[:, 1])):
        raise ValueError("XYZ bounds must be increasing and contain the reference TCP")
    tilt = np.asarray(tilt_deg, dtype=float)
    if tilt.shape != (3,) or not np.isfinite(tilt).all() or np.any(tilt < 0):
        raise ValueError("Tilt limits must be three finite nonnegative angles")
    reference_rotation = Rotation.from_rotvec(reference[3:])
    unit = qmc.Halton(d=6, scramble=True, seed=0).random(n_candidates)
    positions = limits[:, 0] + unit[:, :3] * (limits[:, 1] - limits[:, 0])
    offsets = (2 * unit[:, 3:] - 1) * tilt
    rotations = reference_rotation * Rotation.from_euler("xyz", offsets, degrees=True)
    candidates = [reference.copy()]
    seen = {tuple(np.round(reference, 12))}
    for position, rotation in zip(positions, rotations):
        pose = np.concatenate((position, rotation.as_rotvec()))
        key = tuple(np.round(pose, 12))
        if key not in seen:
            seen.add(key)
            candidates.append(pose)
    return candidates


def coverage_status(samples, reference, args):
    if not samples:
        return {"good": False, "samples": 0, "xyz_fraction": [0.0] * 3,
                "rotation_span_deg": [0.0] * 3, "rotation_second_singular": 0.0,
            "spatial_third_singular": 0.0, "image_bins": 0}
    poses = np.asarray([sample["tcp_pose"] for sample in samples])
    limits = np.asarray(args.bounds).reshape(3, 2)
    extent = np.ptp(poses[:, :3], axis=0) / np.diff(limits, axis=1).ravel()
    relative = (Rotation.from_rotvec(reference[3:]).inv()
                * Rotation.from_rotvec(poses[:, 3:])).as_rotvec()
    span = np.rad2deg(np.ptp(relative, axis=0))
    singular = np.linalg.svd(relative - relative.mean(axis=0), compute_uv=False)
    excitation = float(singular[1] / np.sqrt(len(samples))) if len(singular) > 1 else 0.0
    normalized_position = poses[:, :3] / np.diff(limits, axis=1).ravel()
    spatial_singular = np.linalg.svd(normalized_position - normalized_position.mean(axis=0), compute_uv=False)
    spatial_excitation = float(spatial_singular[2] / np.sqrt(len(samples))) if len(spatial_singular) > 2 else 0.0
    bins = {tuple(sample["image_bin"]) for sample in samples}
    good = (len(samples) >= args.min_samples and np.all(extent >= args.coverage_fraction)
            and np.count_nonzero(span >= args.rotation_span_deg) >= 2
            and excitation >= np.deg2rad(3) and spatial_excitation >= 0.03 and len(bins) >= args.image_bins)
    return {"good": bool(good), "samples": len(samples), "xyz_fraction": extent.tolist(),
            "rotation_span_deg": span.tolist(), "rotation_second_singular": excitation,
            "spatial_third_singular": spatial_excitation, "image_bins": len(bins)}


def choose_candidate(candidates, current, samples, reference, args, cautious=False):
    scale = np.diff(np.asarray(args.bounds).reshape(3, 2), axis=1).ravel()
    def score(candidate):
        distance, rotation = pose_distance(current, candidate)
        novelty = 0.0
        if samples:
            previous = np.asarray([sample["tcp_pose"] for sample in samples])
            old_span = np.ptp(previous[:, :3], axis=0) / scale
            new_span = np.ptp(np.vstack((previous[:, :3], candidate[:3])), axis=0) / scale
            novelty = float(np.sum(np.minimum(new_span, args.coverage_fraction)
                                   - np.minimum(old_span, args.coverage_fraction)))
            relative = Rotation.from_rotvec(reference[3:]).inv()
            old_angles = np.rad2deg((relative * Rotation.from_rotvec(previous[:, 3:])).as_rotvec())
            new_angle = np.rad2deg((relative * Rotation.from_rotvec(candidate[3:])).as_rotvec())
            novelty += float(np.sum(np.minimum(np.ptp(np.vstack((old_angles, new_angle)), axis=0),
                                               args.rotation_span_deg)
                                    - np.minimum(np.ptp(old_angles, axis=0), args.rotation_span_deg))
                             / args.rotation_span_deg)
        travel = distance / float(np.linalg.norm(scale)) + rotation
        return (0 if cautious else novelty) - 0.25 * travel
    return max(range(len(candidates)), key=lambda index: score(candidates[index]))


def build_robot_script(target, args, token, request_id, move):
    target = finite_pose(target)
    prefix = f"{token}|{request_id}|"
    motion = (f"    movej(solution, a={args.joint_acceleration:.9f}, "
              f"v={args.joint_speed:.9f}, r=0)\n") if move else ""
    return f'''def calibration_target():
  def report(state, payload):
    socket_send_line(str_cat("{prefix}", str_cat(state, str_cat("|", payload))), "calib")
  end
    def finish(state, payload):
        report(state, payload)
        receipt = socket_read_ascii_float(1, "calib", 2.0)
        if receipt[0] != 1:
            textmsg("Calibration result was not acknowledged")
        elif receipt[1] != -{request_id}:
            textmsg("Calibration result acknowledgement did not match")
        end
        socket_close("calib")
    end
  if not socket_open("{args.callback_host}", {args.callback_port}, "calib"):
    textmsg(1)
    return 0
  end
  textmsg(2)
  tcp_offset = get_tcp_offset()
  report("READY", to_str(tcp_offset))
  textmsg(3)
  target = p{target.tolist()}
  near = get_actual_joint_positions()
  textmsg(4)
  if not get_inverse_kin_has_solution(target, near):
    textmsg(5)
    finish("REJECTED", "IK")
    return 0
  end
  textmsg(6)
  solution = get_inverse_kin(target, near)
  textmsg(7)
  if not is_within_safety_limits(target, near):
    textmsg(8)
    finish("REJECTED", "POSE_SAFETY")
    return 0
  end
  textmsg(9)
  if not is_within_safety_limits(solution):
    textmsg(10)
    finish("REJECTED", "JOINT_SAFETY")
    return 0
  end
  textmsg(11)
  joint_index = 0
  while joint_index < 6:
    textmsg(12)
    joint_delta = solution[joint_index] - near[joint_index]
    if joint_delta > {np.deg2rad(args.max_joint_step_deg):.9f} or joint_delta < -{np.deg2rad(args.max_joint_step_deg):.9f}:
      textmsg(13)
    finish("REJECTED", "JOINT_STEP")
      return 0
    end
    textmsg(14)
    joint_index = joint_index + 1
  end
  textmsg(15)
  report("CHECKED", "")
  permit = socket_read_ascii_float(1, "calib", 2.0)
  textmsg(16)
  if permit[0] != 1:
    finish("ERROR", "NO_PERMIT")
  elif permit[1] != {request_id}:
    finish("ERROR", "BAD_PERMIT")
  else:
    report("MOVING", "")
{motion}    if pose_dist(tcp_offset, get_tcp_offset()) > 0.000001:
            finish("ERROR", "TCP_CHANGED")
        else:
            finish("DONE", to_str(get_actual_tcp_pose()))
        end
  end
end
'''


def parse_callback(line, token, request_id):
    parts = line.decode("ascii").strip().split("|", 3)
    if len(parts) != 4 or parts[0] != token or parts[1] != str(request_id):
        raise RuntimeError("Invalid, stale or uncorrelated robot callback")
    state, payload = parts[2:]
    if state not in {"READY", "CHECKED", "MOVING", "DONE", "REJECTED", "ERROR"}:
        raise RuntimeError("Unknown robot callback state")
    return state, payload


def callback_pose(payload):
    return finite_pose(ast.literal_eval(payload.removeprefix("p")))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    temporary.replace(path)


class GuardedRobot:
    def __init__(self, args):
        self.args = args
        self.dashboard = DashboardClient(args.robot_ip, timeout=1.0)
        self.messages = RobotMessageListener(args.robot_ip, 30002, connect_timeout=2.0)
        self.listener = None
        self.token = secrets.token_hex(16)
        self.request_id = 0
        self.tcp = None
        self.owns_program = False
        self.deadline = time.monotonic() + args.max_duration
        self.firmware = ""
        self.transaction_stage = "not started"

    def connect(self):
        if not self.dashboard.connect():
            raise RuntimeError("Dashboard connection failed")
        if self.dashboard.send("is in remote control").strip().lower() != "true":
            raise RuntimeError("UR10e must be in Remote Control mode")
        self.firmware = self.dashboard.send("PolyscopeVersion")
        if not self.firmware.startswith("URSoftware "):
            raise RuntimeError(f"Unexpected PolyScope version: {self.firmware!r}")
        if self.dashboard.program_state() != "STOPPED":
            raise RuntimeError("Stop the current program manually before collection")
        self.messages.start()
        self.health()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind((self.args.callback_bind, self.args.callback_port))
        self.listener.listen(1)
        self.listener.settimeout(0.1)

    def health(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Maximum session duration reached")
        if not self.messages.is_healthy():
            raise RuntimeError("Robot error monitor unavailable or disconnected")
        if self.messages.errors():
            raise RuntimeError("Controller error: " + "; ".join(self.messages.errors()))
        if self.dashboard.safety_status() != "NORMAL":
            raise RuntimeError("Controller safety status is not NORMAL; operator intervention required")
        if self.dashboard.robot_mode() != "RUNNING":
            raise RuntimeError("Robot is not powered and RUNNING")
        state = self.dashboard.program_state()
        if state not in {"STOPPED", "PLAYING"}:
            raise RuntimeError("Controller program paused or state unknown")
        if state == "PLAYING" and not self.owns_program:
            raise RuntimeError("Unexpected external program started during collection")

    def wait(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            self.health()
            time.sleep(min(0.05, max(0, end - time.monotonic())))

    def actual_pose(self):
        self.health()
        return finite_pose(read_tcp_pose(self.args.robot_ip))

    def stationary_pose(self, target=None):
        end = time.monotonic() + self.args.move_timeout
        previous = self.actual_pose()
        stable = 0
        while time.monotonic() < end:
            self.wait(0.1)
            current = self.actual_pose()
            stable = stable + 1 if poses_match(previous, current, 0.0002, np.deg2rad(0.1)) else 0
            if stable >= 3:
                if target is not None and not poses_match(current, target):
                    raise RuntimeError("Actual TCP does not match the confirmed target")
                return current
            previous = current
        raise TimeoutError("Robot did not settle")

    def wait_stopped(self, deadline):
        while time.monotonic() < deadline:
            self.health()
            if self.dashboard.program_state() == "STOPPED":
                return
            time.sleep(0.05)
        raise TimeoutError("Controller did not finish its confirmed program")

    def handle_callback(self, connection, deadline):
        buffer = b""
        expected = "READY"
        while time.monotonic() < deadline:
            self.health()
            try:
                chunk = connection.recv(4096)
            except socket.timeout:
                continue
            except OSError as error:
                raise RuntimeError(
                    f"Robot callback {self.args.robot_ip} -> {self.args.callback_host}:"
                    f"{self.args.callback_port} failed while waiting for {expected}: {error}. "
                    "Check the controller Log for script/runtime errors; no automatic retry performed."
                ) from error
            if not chunk:
                raise RuntimeError("Callback disconnected without a terminal result")
            buffer += chunk
            if len(buffer) > 8192:
                raise RuntimeError("Oversized callback")
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                state, payload = parse_callback(line, self.token, self.request_id)
                if state == "ERROR":
                    raise RuntimeError(f"Controller rejected handshake: {payload}")
                if state == "REJECTED" and expected == "CHECKED":
                    if payload not in {"IK", "POSE_SAFETY", "JOINT_SAFETY", "JOINT_STEP"}:
                        raise RuntimeError("Unknown controller rejection")
                    connection.sendall(f"(-{self.request_id})".encode("ascii"))
                    return False, payload
                if state != expected:
                    raise RuntimeError(f"Out-of-order callback: expected {expected}, got {state}")
                if state == "READY":
                    tcp = callback_pose(payload)
                    if self.tcp is not None and not poses_match(tcp, self.tcp, 1e-6, 1e-5):
                        raise RuntimeError("Active TCP changed during the session")
                    self.tcp = tcp
                    expected = "CHECKED"
                elif state == "CHECKED":
                    self.health()
                    connection.sendall(f"({self.request_id})".encode("ascii"))
                    expected = "MOVING"
                elif state == "MOVING":
                    expected = "DONE"
                elif state == "DONE":
                    if buffer.strip():
                        raise RuntimeError("Unexpected data after DONE")
                    pose = callback_pose(payload)
                    connection.sendall(f"(-{self.request_id})".encode("ascii"))
                    return True, pose
        raise TimeoutError("No correlated DONE acknowledgement before deadline")

    def transact(self, target, move=True):
        self.health()
        if self.dashboard.program_state() != "STOPPED":
            raise RuntimeError("Refusing to replace an active controller program")
        self.request_id += 1
        script = build_robot_script(target, self.args, self.token, self.request_id, move)
        deadline = min(self.deadline, time.monotonic() + self.args.move_timeout)
        self.transaction_stage = "connecting to command interface"
        try:
            with socket.create_connection((self.args.robot_ip, 30002), timeout=2.0) as command:
                self.owns_program = True
                self.transaction_stage = "sending URScript"
                command.sendall(script.encode("ascii"))
                self.transaction_stage = "reading command-interface telemetry"
                received = 0
                while received < 79:
                    chunk = command.recv(79 - received)
                    if not chunk:
                        raise RuntimeError("Command interface closed before telemetry was received")
                    received += len(chunk)
                self.transaction_stage = "waiting for robot callback"
                while time.monotonic() < deadline:
                    self.health()
                    try:
                        connection, peer = self.listener.accept()
                    except socket.timeout:
                        continue
                    with connection:
                        if peer[0] != self.args.robot_ip:
                            raise RuntimeError("Callback arrived from an unexpected host")
                        connection.settimeout(0.1)
                        self.transaction_stage = "processing robot callback"
                        accepted, result = self.handle_callback(connection, deadline)
                    self.transaction_stage = "waiting for controller program to stop"
                    self.wait_stopped(deadline)
                    self.owns_program = False
                    if accepted and not poses_match(result, target):
                        raise RuntimeError("DONE pose differs from target")
                    self.transaction_stage = "finished"
                    return accepted, result
        except OSError as error:
            raise RuntimeError(
                f"URScript request {self.request_id} failed during {self.transaction_stage} "
                f"(command interface {self.args.robot_ip}:30002; "
                f"callback {self.args.callback_host}:{self.args.callback_port}): {error}"
            ) from error
        raise TimeoutError("Robot callback timed out (check callback host/firewall and firmware APIs)")

    def close(self):
        if self.owns_program:
            try:
                response = self.dashboard.stop()
                if not response.lower().startswith("stopped"):
                    print(f"WARNING: stop response {response!r}; use the pendant.", file=sys.stderr)
            except (OSError, RuntimeError):
                print("WARNING: stop was not acknowledged; use the robot pendant.", file=sys.stderr)
        self.messages.stop()
        if self.listener is not None:
            self.listener.close()
        self.dashboard.disconnect()


def quality_frame(frame, board, detector, matrix, distortion, args):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    estimate = estimate_board_pose(gray, board, detector, matrix, distortion, args.min_corners)
    if estimate is None:
        return None
    transform, quality = estimate
    points = quality.pop("image_points")
    height, width = gray.shape
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    if (np.any(minimum < args.border_px)
            or np.any(maximum > [width - args.border_px, height - args.border_px])):
        return None
    region = gray[int(minimum[1]):int(maximum[1]) + 1, int(minimum[0]):int(maximum[0]) + 1]
    sharpness = float(cv2.Laplacian(region, cv2.CV_64F).var())
    if quality["reprojection_rms_px"] > args.max_reprojection_px or sharpness < args.min_sharpness:
        return None
    quality["sharpness"] = sharpness
    quality["image_bin"] = np.minimum((points.mean(axis=0) / [width, height] * 3).astype(int), 2).tolist()
    return transform, quality


def capture_sample(robot, pipeline, board, detector, matrix, distortion, args, target):
    before = robot.stationary_pose(target)
    robot.wait(args.settle_seconds)
    previous_number = None
    best = None
    for frame_index in range(9):
        robot.health()
        frames = pipeline.wait_for_frames(1000)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("Camera returned no color frame")
        number = color.get_frame_number()
        if previous_number is not None and number <= previous_number:
            raise RuntimeError("Camera returned stale frames")
        previous_number = number
        if frame_index < 6:
            continue
        frame = np.asanyarray(color.get_data()).copy()
        estimate = quality_frame(frame, board, detector, matrix, distortion, args)
        if estimate is not None and (best is None or estimate[1]["sharpness"] > best[2]["sharpness"]):
            best = (frame, *estimate)
    after = robot.actual_pose()
    if not poses_match(before, after, 0.0002, np.deg2rad(0.1)) or not poses_match(after, target):
        raise RuntimeError("Robot moved or target mismatch during capture")
    if best is None:
        return None
    accepted, reason = robot.transact(after, move=False)
    if not accepted:
        raise RuntimeError(f"Post-capture TCP/pose verification failed: {reason}")
    frame, transform, quality = best
    return frame, transform, quality, after


def duplicate_pose(pose, samples, translation=0.03, angle_deg=8.0):
    return any(poses_match(pose, sample["tcp_pose"], translation, np.deg2rad(angle_deg))
               for sample in samples)


def save_sample(directory, samples, frame, pose, quality):
    name = f"image_{len(samples):03d}.png"
    image_path = directory / "images" / name
    if image_path.exists():
        raise FileExistsError(f"Refusing to overwrite {image_path}")
    if not cv2.imwrite(str(image_path), frame):
        raise OSError("Camera image could not be saved")
    sample = {"image": name, "tcp_pose": finite_pose(pose).tolist(), **quality}
    atomic_json(directory / "poses.json", [*samples, sample])
    samples.append(sample)


def calibration_result(best, args, intrinsics):
    return {**best,
            "description": "T_base_cam: RealSense color optical frame -> UR base frame (meters)",
            "board": {"type": "charuco", "dict": args.dict, "squares_x": args.squares_x,
                      "squares_y": args.squares_y, "square_length_m": args.square_length,
                      "marker_length_m": args.marker_length, "legacy": args.legacy},
            "camera_intrinsics": intrinsics,
            "rotation_rms_reference": "first accepted sample",
            "calibrated_on": datetime.now().isoformat()}


def collect_automatically(args, robot_factory=GuardedRobot, camera_factory=start_camera):
    directory = Path(args.output_dir)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Output directory must be new or empty; do not mix calibration sessions")
    (directory / "images").mkdir(parents=True, exist_ok=True)
    robot = robot_factory(args)
    pipeline = None
    samples, robot_transforms, board_transforms = [], [], []
    rejected = []
    summary = {"status": "aborted", "attempts": 0, "samples": 0,
               "configuration": vars(args), "started_on": datetime.now().isoformat()}
    try:
        robot.connect()
        reference = robot.stationary_pose()
        candidates = generate_candidates(reference, args.bounds, args.tilt_deg)
        summary.update(reference_pose=reference.tolist(), firmware=robot.firmware)
        accepted, reason = robot.transact(reference, move=False)
        if not accepted:
            raise RuntimeError(f"No-motion preflight rejected reference: {reason}")
        summary["active_tcp"] = robot.tcp.tolist()
        board, detector = make_board(args)
        pipeline, intrinsics = camera_factory()
        if (intrinsics["width"], intrinsics["height"]) != (1280, 720):
            raise RuntimeError("Unexpected camera resolution")
        matrix, distortion = intrinsics_to_cv(intrinsics)
        atomic_json(directory / "camera_intrinsics.json", intrinsics)
        summary["camera_intrinsics"] = intrinsics
        atomic_json(directory / "session.json", {**summary, "status": "preflight"})
        captured = capture_sample(robot, pipeline, board, detector, matrix, distortion, args, reference)
        if captured is None:
            raise RuntimeError("Starting board fails detection/quality checks; verify board layout and mounting")
        if args.preflight_only:
            summary.update(status="preflight_passed", reason="No motion commanded; board and controller checked")
            return 0
        frame, transform, quality, actual = captured
        save_sample(directory, samples, frame, actual, quality)
        robot_transforms.append(ur_pose_to_matrix(actual))
        board_transforms.append(transform)
        summary["coverage"] = coverage_status(samples, reference, args)
        atomic_json(directory / "session.json", {**summary, "samples": len(samples), "status": "collecting"})
        current = actual
        failures = 0
        best = None
        while candidates and summary["attempts"] < args.max_attempts:
            robot.health()
            selection_origin = finite_pose(samples[-1]["tcp_pose"]) if failures else current
            index = choose_candidate(candidates, selection_origin, samples, reference, args, cautious=failures > 0)
            goal = candidates.pop(index)
            if duplicate_pose(goal, samples):
                continue
            target = step_toward(current, goal, args)
            summary["attempts"] += 1
            print(f"Attempt {summary['attempts']}: target {np.round(target, 4).tolist()}", flush=True)
            accepted, reason = robot.transact(target)
            if not accepted:
                rejected.append({"target": target.tolist(), "reason": str(reason)})
                atomic_json(directory / "rejections.json", rejected)
                continue
            current = robot.stationary_pose(target)
            if not poses_match(target, goal, 1e-8, 1e-8):
                candidates.append(goal)
                continue
            captured = capture_sample(robot, pipeline, board, detector, matrix, distortion, args, target)
            if captured is None:
                rejected.append({"target": target.tolist(), "reason": "board image failed quality checks"})
                atomic_json(directory / "rejections.json", rejected)
                failures += 1
                if failures >= args.max_visibility_failures:
                    summary["reason"] = "Consecutive visibility/quality failure limit reached"
                    break
                continue
            failures = 0
            frame, transform, quality, actual = captured
            if duplicate_pose(actual, samples):
                rejected.append({"target": target.tolist(), "reason": "duplicate accepted pose"})
                atomic_json(directory / "rejections.json", rejected)
                continue
            save_sample(directory, samples, frame, actual, quality)
            robot_transforms.append(ur_pose_to_matrix(actual))
            board_transforms.append(transform)
            status = coverage_status(samples, reference, args)
            summary["coverage"] = status
            print(f"Accepted {len(samples)}; XYZ coverage {np.round(status['xyz_fraction'], 2).tolist()}; "
                  f"image bins {status['image_bins']}", flush=True)
            if status["good"]:
                try:
                    best, _ = solve_calibration(robot_transforms, board_transforms,
                                                args.translation_rms_mm, args.rotation_rms_deg)
                    summary["calibration"] = best
                except ValueError as error:
                    summary["calibration_error"] = str(error)
                    continue
                print(f"Consistency: {best['translation_rms_mm']:.2f} mm, "
                      f"{best['rotation_rms_deg']:.2f} deg", flush=True)
                if (best["translation_rms_mm"] <= args.translation_rms_mm
                        and best["rotation_rms_deg"] <= args.rotation_rms_deg):
                    atomic_json(directory / "T_base_cam.json", calibration_result(best, args, intrinsics))
                    summary.update(status="success", reason="Coverage and consistency thresholds met")
                    return 0
            atomic_json(directory / "session.json", {**summary, "samples": len(samples), "status": "collecting"})
        summary.update(status="incomplete", reason=summary.get("reason", "Candidate or attempt limit reached"))
        return 2
    except KeyboardInterrupt:
        summary["reason"] = "Interrupted by operator"
        return 130
    except Exception as error:
        summary["reason"] = str(error)
        summary["traceback"] = traceback.format_exc()
        return 1
    finally:
        try:
            robot.close()
        finally:
            try:
                if pipeline is not None:
                    pipeline.stop()
            finally:
                summary.update(samples=len(samples), finished_on=datetime.now().isoformat())
                atomic_json(directory / "rejections.json", rejected)
                atomic_json(directory / "session.json", summary)
                print(f"{summary['status']}: {summary.get('reason', 'unknown')}. Data: {directory}", flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="enable live robot/camera connections")
    parser.add_argument("--preflight-only", action="store_true", help="live checks, no motion or calibration")
    parser.add_argument("--confirm-clearance", action="store_true", help="operator approves full swept region")
    parser.add_argument("--robot-ip", help="numeric IPv4 address of the UR10e")
    parser.add_argument("--callback-host", help="numeric PC LAN IPv4 address reachable from the robot")
    parser.add_argument("--callback-bind", default="0.0.0.0")
    parser.add_argument("--callback-port", type=int, default=50010)
    parser.add_argument("--bounds", type=float, nargs=6, required=True,
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"), help="base-frame metres")
    parser.add_argument("--tilt-deg", type=float, nargs=3, required=True, metavar=("RX", "RY", "RZ"),
                        help="maximum +/- local tool-axis offsets from the starting orientation")
    parser.add_argument("--reference-pose", type=float, nargs=6, help="offline dry-run only; metres/axis-angle rad")
    parser.add_argument("--output-dir", default="UR_eye_to_hand_calib_auto")
    parser.add_argument("--joint-speed", type=float, default=0.1, help="rad/s, capped at 0.25")
    parser.add_argument("--joint-acceleration", type=float, default=0.2, help="rad/s^2, capped at 0.5")
    parser.add_argument("--max-joint-step-deg", type=float, default=25.0)
    parser.add_argument("--max-translation-step", type=float, default=0.025, help="metres per guarded move, capped at 0.05")
    parser.add_argument("--max-orientation-step-deg", type=float, default=10.0, help="degrees per guarded move, capped at 15")
    parser.add_argument("--min-samples", type=int, default=25)
    parser.add_argument("--coverage-fraction", type=float, default=0.8)
    parser.add_argument("--rotation-span-deg", type=float, default=20.0)
    parser.add_argument("--image-bins", type=int, default=4, help="required board-centroid bins in a 3x3 grid")
    parser.add_argument("--translation-rms-mm", type=float, default=5.0)
    parser.add_argument("--rotation-rms-deg", type=float, default=2.0)
    parser.add_argument("--max-attempts", type=int, default=500)
    parser.add_argument("--max-duration", type=float, default=1800)
    parser.add_argument("--move-timeout", type=float, default=45)
    parser.add_argument("--max-visibility-failures", type=int, default=5)
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--min-corners", type=int, default=12)
    parser.add_argument("--max-reprojection-px", type=float, default=1.5)
    parser.add_argument("--min-sharpness", type=float, default=50.0)
    parser.add_argument("--border-px", type=float, default=20)
    parser.add_argument("--dict", default="DICT_6X6_250", choices=["DICT_6X6_250"])
    parser.add_argument("--squares-x", type=int, default=5)
    parser.add_argument("--squares-y", type=int, default=7)
    parser.add_argument("--square-length", type=float, default=0.032)
    parser.add_argument("--marker-length", type=float, default=0.025)
    parser.add_argument("--no-legacy", dest="legacy", action="store_false")
    return parser


def validate_args(args):
    for name in ("joint_speed", "joint_acceleration", "max_joint_step_deg", "min_samples",
                 "max_translation_step", "max_orientation_step_deg",
                 "coverage_fraction", "rotation_span_deg", "translation_rms_mm", "rotation_rms_deg",
                 "max_attempts", "max_duration", "move_timeout", "max_visibility_failures",
                 "settle_seconds", "min_corners", "max_reprojection_px", "min_sharpness", "border_px",
                 "square_length", "marker_length"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
    limits = np.asarray(args.bounds).reshape(3, 2)
    tilt = np.asarray(args.tilt_deg)
    if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Bounds must be finite increasing XYZ pairs")
    if (not np.isfinite(tilt).all() or np.any(tilt < 0) or np.any(tilt > 30)
            or np.count_nonzero(tilt * 2 >= args.rotation_span_deg) < 2):
        raise ValueError("Tilt limits must be 0..30 degrees and permit required spread on two axes")
    if (args.joint_speed > 0.25 or args.joint_acceleration > 0.5
            or args.max_joint_step_deg > 45 or args.max_translation_step > 0.25
            or args.max_orientation_step_deg > 15 or args.coverage_fraction > 1
            or args.min_samples < 15 or not 1 <= args.image_bins <= 9
            or args.rotation_span_deg < 10 or args.move_timeout < 5):
        raise ValueError("Unsafe motion limits or invalid coverage thresholds")
    if (args.squares_x < 3 or args.squares_y < 3
            or args.marker_length >= args.square_length
            or not 6 <= args.min_corners <= (args.squares_x - 1) * (args.squares_y - 1)):
        raise ValueError("Invalid ChArUco board dimensions or minimum corners")
    if not 1024 <= args.callback_port <= 65535:
        raise ValueError("Callback port must be 1024..65535")
    if args.execute:
        if not args.robot_ip or not args.callback_host or not args.confirm_clearance:
            raise ValueError("Live mode requires --robot-ip, --callback-host and --confirm-clearance")
        for address in (args.robot_ip, args.callback_host, args.callback_bind):
            socket.inet_pton(socket.AF_INET, address)
        if args.callback_host == "0.0.0.0" or args.callback_host.startswith("127."):
            raise ValueError("Callback host must be the PC's robot-reachable LAN IP")
        if args.reference_pose is not None:
            raise ValueError("Live mode uses the actual manually positioned TCP, not --reference-pose")
    elif args.preflight_only:
        raise ValueError("--preflight-only requires --execute (it connects but never moves)")
    elif args.reference_pose is None:
        raise ValueError("Offline dry-run requires --reference-pose; no hardware is queried")


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        if not args.execute:
            candidates = generate_candidates(args.reference_pose, args.bounds, args.tilt_deg)
            print(json.dumps({"mode": "offline_dry_run", "candidates": len(candidates),
                              "reference_pose": args.reference_pose, "bounds": args.bounds,
                              "tilt_deg": args.tilt_deg, "first_targets": [pose.tolist() for pose in candidates[:8]],
                              "note": "No hardware accessed. IK and safety checks require live preflight."}, indent=2))
            return 0
        print("WARNING: endpoint checks are NOT collision checking. Keep the pendant available.", flush=True)
        return collect_automatically(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())