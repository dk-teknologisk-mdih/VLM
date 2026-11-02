"""Eye-to-hand calibration for a UR robot with a static RealSense camera.

A ChArUco board (DICT_6X6, e.g. calib.io 8x11) is rigidly mounted on the robot
flange/gripper. For each sample the robot is jogged (pendant or freedrive) to a
new pose where the camera sees the board, then SPACE stores the image and the
actual TCP pose.

    python UR_camera_robot_calibration.py board        # writes a printable PNG
    python UR_camera_robot_calibration.py collect --robot-ip 192.168.1.10
    python UR_camera_robot_calibration.py calibrate

Result: T_base_cam (camera color optical frame -> robot base, meters).
"""

import argparse
import json
import os
import socket
import struct
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs

HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


# =========================================================
# Robot
# =========================================================

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("UR real-time interface closed the connection")
        buf += chunk
    return buf


def read_tcp_pose(robot_ip: str, port: int = 30003) -> np.ndarray:
    """Actual TCP pose [x, y, z, rx, ry, rz] (m, axis-angle rad) from the real-time interface."""
    with socket.create_connection((robot_ip, port), timeout=5) as sock:
        size = struct.unpack(">i", _recv_exact(sock, 4))[0]
        body = _recv_exact(sock, size - 4)
    # "Tool vector actual" starts at byte 444 of the packet (incl. the 4-byte length)
    return np.array(struct.unpack_from(">6d", body, 444 - 4))


def ur_pose_to_matrix(pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], _ = cv2.Rodrigues(np.asarray(pose[3:6], dtype=float))
    T[:3, 3] = pose[:3]
    return T


# =========================================================
# Camera
# =========================================================

def start_camera(resolution=(1280, 720)):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, resolution[0], resolution[1], rs.format.bgr8, 30)
    profile = pipeline.start(config)
    try:
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = {
            "width": intr.width, "height": intr.height,
            "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
            "model": str(intr.model), "coeffs": list(intr.coeffs),
        }
        for _ in range(30):  # let auto-exposure settle
            pipeline.wait_for_frames()
    except Exception:
        try:
            pipeline.stop()
        except RuntimeError:
            pass
        raise
    return pipeline, intrinsics


def intrinsics_to_cv(intrinsics: dict):
    K = np.array([[intrinsics["fx"], 0, intrinsics["ppx"]],
                  [0, intrinsics["fy"], intrinsics["ppy"]],
                  [0, 0, 1]], dtype=float)
    return K, np.array(intrinsics["coeffs"], dtype=float)


# =========================================================
# Board detection
# =========================================================

def make_board(args):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y), args.square_length,
                                   args.marker_length, dictionary)
    # calib.io and pre-4.6 OpenCV boards use the legacy layout (marker in the top-left square)
    board.setLegacyPattern(args.legacy)
    return board, cv2.aruco.CharucoDetector(board)


def find_board(gray: np.ndarray, board, detector, min_corners: int = 6):
    """Returns (object_points, image_points, charuco_corners, charuco_ids) or None."""
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
    if charuco_ids is None or len(charuco_ids) < min_corners:
        return None
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    return obj_pts, img_pts, charuco_corners, charuco_ids


def save_board_image(args):
    board, _ = make_board(args)
    px_per_m = args.dpi / 0.0254
    margin = int(0.01 * px_per_m)
    size = (int(args.squares_x * args.square_length * px_per_m) + 2 * margin,
            int(args.squares_y * args.square_length * px_per_m) + 2 * margin)
    img = board.generateImage(size, marginSize=margin, borderBits=1)
    path = os.path.join(args.output_dir, "charuco_board.png")
    os.makedirs(args.output_dir, exist_ok=True)
    cv2.imwrite(path, img)
    print(f"Saved {path} ({size[0]}x{size[1]} px at {args.dpi} DPI). "
          "Print at 100% scale and measure a square to confirm --square-length.")


# =========================================================
# Collection
# =========================================================

def collect(args):
    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)
    board, detector = make_board(args)
    pipeline, intrinsics = start_camera()
    with open(os.path.join(args.output_dir, "camera_intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(intrinsics, f, indent=2)

    poses_path = os.path.join(args.output_dir, "poses.json")
    samples = []
    if os.path.exists(poses_path):
        with open(poses_path, encoding="utf-8") as f:
            samples = json.load(f)

    print("Jog the robot so the markers are visible, then release it.")
    print("SPACE = capture sample, Q/ESC = finish")
    try:
        while True:
            frame = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detection = find_board(gray, board, detector)
            preview = frame.copy()
            n_corners = 0
            if detection is not None:
                cv2.aruco.drawDetectedCornersCharuco(preview, detection[2], detection[3])
                n_corners = len(detection[3])
            cv2.putText(preview, f"samples: {len(samples)}  corners: {n_corners}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("UR eye-to-hand calibration", preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key != ord(" "):
                continue
            if detection is None:
                print("  Board not detected, sample skipped")
                continue

            pose = read_tcp_pose(args.robot_ip).tolist()
            name = f"image_{len(samples):03d}.png"
            cv2.imwrite(os.path.join(args.output_dir, "images", name), frame)
            samples.append({"image": name, "tcp_pose": pose})
            with open(poses_path, "w", encoding="utf-8") as f:
                json.dump(samples, f, indent=2)
            print(f"  Sample {len(samples)}: tcp={np.round(pose, 4).tolist()}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    print(f"Collected {len(samples)} samples in '{args.output_dir}'")


# =========================================================
# Calibration
# =========================================================

def _consistency_error(T_base_cam, T_base_tcp_list, T_cam_target_list):
    """For eye-to-hand the board pose in the TCP frame must be constant across samples."""
    T_tcp_target = [np.linalg.inv(Tb) @ T_base_cam @ Tc
                    for Tb, Tc in zip(T_base_tcp_list, T_cam_target_list)]
    t = np.array([T[:3, 3] for T in T_tcp_target])
    t_err = np.linalg.norm(t - t.mean(axis=0), axis=1)
    R_ref = T_tcp_target[0][:3, :3]
    r_err = [np.degrees(np.linalg.norm(cv2.Rodrigues(R_ref.T @ T[:3, :3])[0])) for T in T_tcp_target]
    return float(np.sqrt(np.mean(t_err ** 2))), float(np.sqrt(np.mean(np.square(r_err))))


def estimate_board_pose(gray, board, detector, camera_matrix, distortion, min_corners=6):
    """Return camera-to-board transform and detection quality, or None."""
    if gray is None:
        return None
    detection = find_board(gray, board, detector, min_corners)
    if detection is None:
        return None
    object_points, image_points, corners, _ = detection
    try:
        ok, rotation, translation = cv2.solvePnP(
            object_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rotation, translation = cv2.solvePnPRefineLM(
            object_points, image_points, camera_matrix, distortion, rotation, translation)
        transform = np.eye(4)
        transform[:3, :3], _ = cv2.Rodrigues(rotation)
        transform[:3, 3] = translation.ravel()
        points_camera = object_points.reshape(-1, 3) @ transform[:3, :3].T + translation.ravel()
        if not np.isfinite(transform).all() or np.any(points_camera[:, 2] <= 0):
            return None
        projected, _ = cv2.projectPoints(
            object_points, rotation, translation, camera_matrix, distortion)
        error = projected.reshape(-1, 2) - image_points.reshape(-1, 2)
    except cv2.error:
        return None
    return transform, {
        "corners": len(corners),
        "reprojection_rms_px": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
        "image_points": image_points.reshape(-1, 2),
    }


def solve_calibration(robot_transforms, board_transforms, translation_limit_mm=5.0,
                      rotation_limit_deg=2.0):
    """Solve eye-to-hand without file writes; rotation RMS references the first sample."""
    if len(robot_transforms) != len(board_transforms) or len(robot_transforms) < 3:
        raise ValueError("Need at least 3 paired robot/board transforms")
    for transform in (*robot_transforms, *board_transforms):
        transform = np.asarray(transform)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Transforms must be finite 4x4 matrices")
    inverse_robot = [np.linalg.inv(transform) for transform in robot_transforms]
    candidates = []
    for name, method in HAND_EYE_METHODS.items():
        try:
            rotation, translation = cv2.calibrateHandEye(
                [transform[:3, :3] for transform in inverse_robot],
                [transform[:3, 3] for transform in inverse_robot],
                [transform[:3, :3] for transform in board_transforms],
                [transform[:3, 3] for transform in board_transforms], method=method)
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation.ravel()
            if (not np.isfinite(transform).all()
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
                continue
            translation_rms, rotation_rms = _consistency_error(
                transform, robot_transforms, board_transforms)
            if not np.isfinite([translation_rms, rotation_rms]).all():
                continue
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            continue
        candidates.append({"method": name, "T_base_cam": transform.tolist(),
                           "translation_rms_mm": translation_rms * 1000,
                           "rotation_rms_deg": rotation_rms,
                           "num_samples": len(robot_transforms)})
    if not candidates:
        raise ValueError("No hand-eye method produced a finite rigid transform")
    passing = [candidate for candidate in candidates
               if candidate["translation_rms_mm"] <= translation_limit_mm
               and candidate["rotation_rms_deg"] <= rotation_limit_deg]
    best = min(passing or candidates, key=lambda candidate: candidate["translation_rms_mm"])
    return best, candidates


def calibrate(args):
    with open(os.path.join(args.output_dir, "camera_intrinsics.json"), encoding="utf-8") as f:
        intrinsics = json.load(f)
    with open(os.path.join(args.output_dir, "poses.json"), encoding="utf-8") as f:
        samples = json.load(f)

    K, dist = intrinsics_to_cv(intrinsics)
    board, detector = make_board(args)

    T_base_tcp_list, T_cam_target_list = [], []
    for s in samples:
        gray = cv2.imread(os.path.join(args.output_dir, "images", s["image"]), cv2.IMREAD_GRAYSCALE)
        estimate = estimate_board_pose(gray, board, detector, K, dist)
        if estimate is None:
            print(f"  {s['image']}: board not found, skipped")
            continue
        T_cam_target, _ = estimate
        T_base_tcp = ur_pose_to_matrix(s["tcp_pose"])
        T_base_tcp_list.append(T_base_tcp)
        T_cam_target_list.append(T_cam_target)

    n = len(T_base_tcp_list)
    if n < 3:
        raise SystemExit(f"Need at least 3 valid samples, got {n} (15-25 recommended)")

    print(f"\nUsing {n} samples")
    best, candidates = solve_calibration(
        T_base_tcp_list, T_cam_target_list, translation_limit_mm=float("inf"),
        rotation_limit_deg=float("inf"))
    for candidate in candidates:
        name = candidate["method"]
        t_rms, r_rms = candidate["translation_rms_mm"] / 1000, candidate["rotation_rms_deg"]
        print(f"  {name:<10} translation RMS {t_rms * 1000:6.2f} mm   rotation RMS {r_rms:5.2f} deg")

    name = best["method"]
    T_base_cam = np.array(best["T_base_cam"])
    t_rms, r_rms = best["translation_rms_mm"] / 1000, best["rotation_rms_deg"]
    result = {
        "description": "T_base_cam: RealSense color optical frame -> UR base frame (meters)",
        "T_base_cam": T_base_cam.tolist(),
        "method": name,
        "translation_rms_mm": t_rms * 1000,
        "rotation_rms_deg": r_rms,
        "num_samples": n,
        "board": {"type": "charuco", "dict": args.dict, "squares_x": args.squares_x,
                  "squares_y": args.squares_y, "square_length_m": args.square_length,
                  "marker_length_m": args.marker_length, "legacy": args.legacy},
        "camera_intrinsics": intrinsics,
        "calibrated_on": datetime.now().isoformat(),
    }
    out_path = os.path.join(args.output_dir, "T_base_cam.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nBest method: {name}")
    print(np.array2string(T_base_cam, precision=5, suppress_small=True))
    print(f"Saved to {out_path}")


# =========================================================
# Using the result
# =========================================================

def load_T_base_cam(path: str) -> np.ndarray:
    with open(path, encoding="utf-8") as f:
        return np.array(json.load(f)["T_base_cam"])


def camera_point_to_base(T_base_cam: np.ndarray, p_cam) -> np.ndarray:
    """p_cam in meters in the color optical frame, e.g. from rs.rs2_deproject_pixel_to_point."""
    return (T_base_cam @ np.append(np.asarray(p_cam, dtype=float), 1.0))[:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["board", "collect", "calibrate"])
    parser.add_argument("--robot-ip", help="UR controller IP (collect mode)")
    parser.add_argument("--output-dir", default="UR_eye_to_hand_calib")
    parser.add_argument("--dict", default="DICT_6X6_250",
                        choices=["DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000"])
    parser.add_argument("--squares-x", type=int, default=5, help="chessboard squares along board width")
    parser.add_argument("--squares-y", type=int, default=7, help="chessboard squares along board height")
    parser.add_argument("--square-length", type=float, default=0.032, help="printed square side in meters")
    parser.add_argument("--marker-length", type=float, default=0.025, help="printed marker side in meters")
    parser.add_argument("--no-legacy", dest="legacy", action="store_false",
                        help="use the OpenCV >=4.6 ChArUco layout instead of the calib.io/legacy one")
    parser.add_argument("--dpi", type=int, default=300, help="print resolution (board mode)")
    args = parser.parse_args()

    if args.mode == "board":
        save_board_image(args)
    elif args.mode == "collect":
        if not args.robot_ip:
            parser.error("--robot-ip is required for collect")
        collect(args)
    else:
        calibrate(args)


if __name__ == "__main__":
    main()
