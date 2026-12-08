"""Skills for loading saved task plans."""

import json

import numpy as np
import yaml

from ..tasks.common import add_depth_to_detections, convert_plan_to_3d
from .base import PLANNING, skill


def _normalize_loaded_plan(loaded, depth_file, calib_file, depth_mm_offset_from_object):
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
            depth_image = np.loadtxt(depth_file, dtype=np.int32)
            image_size = (depth_image.shape[1], depth_image.shape[0])
            add_depth_to_detections(
                loaded, depth_image, image_size, hardcoded=False,
                depth_mm_offset_from_object=depth_mm_offset_from_object)
        with open(calib_file, encoding="utf-8") as f:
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


@skill(
    category=PLANNING,
    params={
        "plan_file": ("string", "YAML plan: a 3D step plan, or a pixel waypoint list"),
        "depth_file": ("string", "Saved depth image (mm, text) used for pixel waypoints without depth"),
        "calib_file": ("string", "Calibration JSON holding `camera_intrinsics`"),
        "depth_mm_offset_from_object": ("number", "Stand-off subtracted from sampled depths [mm]"),
    },
    outputs={"plan_data": ("array", "Plan steps with 3D camera-frame waypoints")},
)
def load_plan_file(plan_file, depth_file, calib_file, depth_mm_offset_from_object=0):
    """Loads a saved VLM plan and converts pixel waypoints to 3D like the live pipeline."""
    with open(plan_file, encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return _normalize_loaded_plan(
        loaded, depth_file, calib_file, depth_mm_offset_from_object)
