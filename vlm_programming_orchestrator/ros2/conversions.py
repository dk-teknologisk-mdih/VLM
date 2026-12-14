"""Convert between ROS2 action fields and the Python values skills use.

Images are packed by hand instead of with cv_bridge, which is built against
the ROS distro's numpy 1.x and breaks with the venv's numpy 2.x.
"""

import array
import json
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from sensor_msgs.msg import CameraInfo, Image

from ..skills.base import SkillSpec
from .interfaces import EMPTY, Field, goal_fields, result_fields

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
_DEPTH_DTYPES = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def _is_empty_image(msg) -> bool:
    return not msg.width or not msg.height


def image_to_array(msg) -> np.ndarray:
    if msg.encoding in _CHANNELS:
        channels = _CHANNELS[msg.encoding]
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        pixels = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        if msg.encoding.startswith("bgr"):
            pixels = pixels[..., [2, 1, 0, 3][:channels]]
        return pixels[..., 0] if channels == 1 else pixels
    if msg.encoding in _DEPTH_DTYPES:
        dtype = np.dtype(_DEPTH_DTYPES[msg.encoding]).newbyteorder(">" if msg.is_bigendian else "<")
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        row_bytes = msg.width * dtype.itemsize
        return rows[:, :row_bytes].copy().view(dtype).reshape(msg.height, msg.width).astype(dtype.newbyteorder("="))
    raise ValueError(f"Unsupported image encoding {msg.encoding!r}")


def array_to_image(pixels) -> Image:
    pixels = np.asarray(pixels)
    if pixels.ndim == 3 and pixels.shape[2] in (3, 4):
        encoding = "rgb8" if pixels.shape[2] == 3 else "rgba8"
        pixels = pixels.astype(np.uint8, copy=False)
    elif pixels.ndim == 2 and pixels.dtype == np.uint8:
        encoding = "mono8"
    elif pixels.ndim == 2 and np.issubdtype(pixels.dtype, np.floating):
        encoding, pixels = "32FC1", pixels.astype(np.float32, copy=False)
    elif pixels.ndim == 2 and np.issubdtype(pixels.dtype, np.integer):
        encoding, pixels = "16UC1", np.clip(pixels, 0, 65535).astype(np.uint16, copy=False)
    else:
        raise ValueError(f"Cannot encode array of shape {pixels.shape} and dtype {pixels.dtype}")
    pixels = np.ascontiguousarray(pixels, dtype=pixels.dtype.newbyteorder("<"))
    msg = Image()
    msg.height, msg.width = pixels.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = pixels.strides[0]
    msg.data = array.array("B", pixels.tobytes())
    return msg


def _to_image_msg(value) -> Image:
    if value is None:
        return Image()
    if isinstance(value, PILImage.Image):
        value = np.asarray(value.convert("RGBA" if "A" in value.getbands() else "RGB"))
    return array_to_image(value)


def _pil_from_msg(msg):
    if _is_empty_image(msg):
        return None
    return PILImage.fromarray(image_to_array(msg))


def _camera_info(width, height, fx, fy, ppx, ppy, model="", coeffs=()) -> CameraInfo:
    msg = CameraInfo()
    msg.width, msg.height = int(width), int(height)
    msg.k = [float(fx), 0.0, float(ppx), 0.0, float(fy), float(ppy), 0.0, 0.0, 1.0]
    msg.distortion_model = model
    msg.d = array.array("d", [float(c) for c in coeffs])
    return msg


def _intrinsics_dict_to_msg(value) -> CameraInfo:
    if value is None:
        return CameraInfo()
    return _camera_info(value["width"], value["height"], value["fx"], value["fy"],
                        value["ppx"], value["ppy"])


def _msg_to_intrinsics_dict(msg):
    if not msg.width:
        return None
    k = list(msg.k)
    return {"width": msg.width, "height": msg.height,
            "fx": k[0], "fy": k[4], "ppx": k[2], "ppy": k[5]}


def _rs_intrinsics_to_msg(value) -> CameraInfo:
    if value is None:
        return CameraInfo()
    # Keep the RealSense model name so the server can rebuild the exact intrinsics.
    return _camera_info(value.width, value.height, value.fx, value.fy, value.ppx, value.ppy,
                        str(value.model).rsplit(".", 1)[-1], value.coeffs)


def _msg_to_rs_intrinsics(msg):
    if not msg.width:
        return None
    import pyrealsense2 as rs

    intrinsics = rs.intrinsics()
    intrinsics.width, intrinsics.height = msg.width, msg.height
    k = list(msg.k)
    intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy = k[0], k[4], k[2], k[5]
    intrinsics.model = getattr(rs.distortion, msg.distortion_model, rs.distortion.none)
    intrinsics.coeffs = (list(msg.d) + [0.0] * 5)[:5]
    return intrinsics


# Converter key -> (ROS value -> Python, Python -> ROS value)
_CODECS = {
    "string": (lambda v: v, lambda v: "" if v is None else str(v)),
    "bool": (bool, bool),
    "float64": (float, lambda v: float(v or 0.0)),
    "int64": (int, lambda v: int(v or 0)),
    "json": (lambda v: json.loads(v) if v else None,
             lambda v: json.dumps(v, default=_json_default)),
    "image": (_pil_from_msg, _to_image_msg),
    "depth_image": (lambda m: None if _is_empty_image(m) else image_to_array(m), _to_image_msg),
    "image_list": (lambda msgs: [_pil_from_msg(m) for m in msgs] or None,
                   lambda v: [_to_image_msg(item) for item in v or []]),
    "intrinsics_dict": (_msg_to_intrinsics_dict, _intrinsics_dict_to_msg),
    "rs_intrinsics": (_msg_to_rs_intrinsics, _rs_intrinsics_to_msg),
}


def _goal_value(field: Field, value):
    python_value = _CODECS[field.converter][0](value)
    if field.converter == "string" and python_value == "" and field.default is None:
        return None
    return python_value


def goal_to_kwargs(spec: SkillSpec, goal) -> dict:
    """Turn an action goal into keyword arguments for `spec.call` (resources excluded)."""
    kwargs = {}
    for field in goal_fields(spec):
        if field.ros_type is not None:
            kwargs[field.name] = _goal_value(field, getattr(goal, field.name))
        elif field.default is EMPTY:
            kwargs[field.name] = None
    return kwargs


def outputs_to_result(spec: SkillSpec, outputs: dict, result) -> None:
    """Copy `spec.call` outputs onto an action result message."""
    for field in result_fields(spec):
        if field.ros_type is not None:
            setattr(result, field.name, _CODECS[field.converter][1](outputs.get(field.name)))
