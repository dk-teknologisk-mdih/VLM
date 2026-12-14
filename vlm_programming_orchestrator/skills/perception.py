"""Camera and VLM skills shared by every task."""

import numpy as np
from PIL import Image

from .base import PERCEPTION, skill

_IMAGE = ("object", "RGB image (PIL.Image)")


@skill(
    category=PERCEPTION,
    resources=("detector",),
    params={
        "image_path": ("string", "Image file to load instead of capturing from the camera"),
        "save_path": ("string", "File name for the captured color image"),
    },
    outputs={
        "image": _IMAGE,
        "depth_frame": ("object", "Camera depth frame, or null when loaded from file"),
        "depth_intrinsic": ("object", "Depth camera intrinsics, or null when loaded from file"),
        "depth_image": ("object", "Depth image in mm (numpy array), or null when loaded from file"),
    },
    ros_types={
        "image": "image",
        "depth_frame": "local",
        "depth_intrinsic": "rs_intrinsics",
        "depth_image": "depth_image",
    },
)
def capture_image(detector, image_path=None, save_path="0_raw_realsense_capture.png"):
    """Captures an aligned RGB-D frame from the camera, or loads an RGB image from file."""
    if image_path:
        return Image.open(image_path).convert("RGB"), None, None, None
    image, depth_frame, depth_intrinsic = detector.capture_realsense_image(save_path)
    depth_image = (
        np.asanyarray(depth_frame.get_data()) if depth_frame is not None else None
    )
    return image, depth_frame, depth_intrinsic, depth_image


@skill(
    category=PERCEPTION,
    resources=("detector",),
    params={
        "image": _IMAGE,
        "prompt": ("string", "Instruction sent to the VLM together with the image"),
        "save_path": ("string", "File name for the parsed VLM response"),
        "additional_images": ("array", "Extra images sent after `image`, e.g. annotated overlays"),
    },
    outputs={
        "response": ("object", "Parsed YAML response, typically a list of {point: [y, x], label}"),
    },
    ros_types={"image": "image", "additional_images": "image_list"},
)
def detect_objects(detector, image, prompt, save_path=None, additional_images=None):
    """Queries the VLM with an image and prompt and returns its parsed response."""
    return detector.detect_objects(
        image, prompt, save_path=save_path, additional_images=additional_images)


@skill(
    category=PERCEPTION,
    resources=("detector",),
    params={
        "image": _IMAGE,
        "points": ("array", "Points as {point: [y, x], label} on the 0-1000 grid"),
        "output_path": ("string", "File name for the annotated image"),
        "show_order": ("boolean", "Draw numbered arrows between consecutive points"),
    },
    outputs={"overlay": ("object", "Annotated copy of the image")},
    ros_types={"image": "image", "overlay": "image"},
)
def draw_points(detector, image, points, output_path=None, show_order=False):
    """Draws labelled points (optionally as an ordered path) on a copy of the image."""
    return detector.draw_points_on_image(
        image, points, output_path=output_path, show_order=show_order)
