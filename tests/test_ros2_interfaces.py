"""Tests for the ROS2 action bridge that run without a ROS install."""

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image as PILImage

from vlm_programming_orchestrator.ros2.generate import DEFAULT_OUT_DIR, package_files
from vlm_programming_orchestrator.ros2.interfaces import (
    CONVERTERS, PACKAGE, RESERVED_GOAL_FIELDS, RESERVED_RESULT_FIELDS, action_name, action_text,
    goal_fields, result_fields)
from vlm_programming_orchestrator.skills import get_skill, list_skills

_RENEE_MSGS = Path(__file__).resolve().parents[1] / "renee_skill_hub_msgs" / "action"

# Field names whose values are never plain JSON and must carry a ros_types entry.
_NON_JSON_FIELDS = {
    "image", "overlay", "rejected_overlay", "additional_images",
    "depth_image", "depth_frame", "depth_intrinsic", "intrinsics",
}


def _install_fake_sensor_msgs():
    try:
        import sensor_msgs.msg  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
        return
    except ImportError:
        pass

    class Image:
        def __init__(self):
            self.height = self.width = self.step = self.is_bigendian = 0
            self.encoding = ""
            self.data = b""

    class CameraInfo:
        def __init__(self):
            self.height = self.width = 0
            self.distortion_model = ""
            self.d = []
            self.k = [0.0] * 9

    package = types.ModuleType("sensor_msgs")
    package.msg = types.ModuleType("sensor_msgs.msg")
    package.msg.Image = Image
    package.msg.CameraInfo = CameraInfo
    sys.modules["sensor_msgs"] = package
    sys.modules["sensor_msgs.msg"] = package.msg


_install_fake_sensor_msgs()
from vlm_programming_orchestrator.ros2 import conversions  # noqa: E402  pylint: disable=wrong-import-position


class InterfaceGenerationTests(unittest.TestCase):
    def test_generated_package_is_up_to_date(self):
        for relative, content in package_files().items():
            with self.subTest(file=relative):
                path = DEFAULT_OUT_DIR / relative
                self.assertTrue(path.exists(), f"{path} missing; run ros2.generate")
                self.assertEqual(path.read_text(encoding="utf-8"), content,
                                 f"{path} is stale; run python -m vlm_programming_orchestrator.ros2.generate")
        on_disk = {p.name for p in (DEFAULT_OUT_DIR / "action").glob("*.action")}
        self.assertEqual(on_disk, {f"{spec.name}.action" for spec in list_skills()})

    def test_every_skill_produces_a_valid_action(self):
        for spec in list_skills():
            with self.subTest(skill=spec.name):
                self.assertTrue(set(spec.ros_types.values()) <= set(CONVERTERS))
                text = action_text(spec)
                self.assertEqual(text.count("\n---\n"), 2)

    def test_actions_share_the_renee_skill_hub_fields(self):
        def fields(text):
            sections = [[], [], []]
            index = 0
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if line == "---":
                    index += 1
                elif line and "=" not in line:
                    sections[index].append(tuple(line.split()[:2]))
            return sections

        reference = fields((_RENEE_MSGS / "GraspMotor.action").read_text(encoding="utf-8"))
        for spec in list_skills():
            with self.subTest(skill=spec.name):
                goal, result, feedback = fields(action_text(spec))
                self.assertEqual(goal[:2], reference[0][:2])
                self.assertEqual(result[:6], reference[1])
                self.assertEqual(feedback, reference[2])
        self.assertEqual({name for _, name in reference[0][:2]}, RESERVED_GOAL_FIELDS)
        self.assertEqual({name for _, name in reference[1]}, RESERVED_RESULT_FIELDS)

    def test_action_names_follow_node_namespace(self):
        self.assertEqual(action_name(get_skill("CaptureImage"), "vlm_skill_hub"),
                         "vlm_skill_hub/capture_image")
        self.assertEqual(DEFAULT_OUT_DIR.name, PACKAGE)

    def test_skill_fields_cannot_shadow_standard_fields(self):
        from vlm_programming_orchestrator.skills.base import SkillSpec  # pylint: disable=import-outside-toplevel

        def clash():
            """Clash."""

        spec = SkillSpec(
            func=clash, name="Clash", display_name="Clash", description="Clash.",
            category="Test", use_cases=(), params={}, outputs={"message": ("string", "x")},
            resources=(), example_use_case="", author="")
        with self.assertRaises(ValueError):
            action_text(spec)

    def test_non_json_fields_are_annotated(self):
        for spec in list_skills():
            for name in (set(spec.params) | set(spec.outputs)) & _NON_JSON_FIELDS:
                with self.subTest(skill=spec.name, field=name):
                    self.assertIn(name, spec.ros_types)

    def test_primitive_defaults_and_local_fields(self):
        capture = action_text(get_skill("CaptureImage"))
        self.assertIn('string save_path "0_raw_realsense_capture.png"', capture)
        self.assertNotIn("depth_frame", capture)
        depth = action_text(get_skill("AddDepthToDetections"))
        self.assertIn("float64 hardcoded_depth_mm 990.0", depth)
        self.assertIn("bool hardcoded false", depth)

    def test_ros_types_must_name_known_fields(self):
        from vlm_programming_orchestrator.skills.base import skill  # pylint: disable=import-outside-toplevel

        with self.assertRaises(TypeError):
            @skill(category="Test", params={}, outputs={"x": ("string", "x")},
                   ros_types={"y": "image"})
            def _bad_ros_types():
                """Bad."""


class ConversionTests(unittest.TestCase):
    def test_pil_image_round_trip(self):
        pixels = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
        msg = conversions._to_image_msg(PILImage.fromarray(pixels))  # pylint: disable=protected-access
        self.assertEqual((msg.height, msg.width, msg.encoding, msg.step), (4, 5, "rgb8", 15))
        restored = conversions._pil_from_msg(msg)  # pylint: disable=protected-access
        np.testing.assert_array_equal(np.asarray(restored), pixels)

    def test_depth_image_round_trip(self):
        depth = np.arange(12, dtype=np.uint16).reshape(3, 4) * 1000
        msg = conversions.array_to_image(depth)
        self.assertEqual(msg.encoding, "16UC1")
        restored = conversions.image_to_array(msg)
        self.assertEqual(restored.dtype, np.uint16)
        np.testing.assert_array_equal(restored, depth)

    def test_bgr_and_padded_rows_decode(self):
        msg = conversions.array_to_image(np.zeros((2, 2, 3), dtype=np.uint8))
        msg.encoding = "bgr8"
        msg.step = 8
        msg.data = bytes([1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0])
        decoded = conversions.image_to_array(msg)
        np.testing.assert_array_equal(decoded[0, 0], [3, 2, 1])
        np.testing.assert_array_equal(decoded[1, 1], [12, 11, 10])

    def test_goal_to_kwargs_handles_nulls_and_local_fields(self):
        spec = get_skill("ConvertPlanTo3d")
        info = conversions._intrinsics_dict_to_msg(  # pylint: disable=protected-access
            {"width": 640, "height": 480, "fx": 600.0, "fy": 601.0, "ppx": 320.0, "ppy": 240.0})
        goal = SimpleNamespace(
            plan_pixel='[{"step": 1}]', image_size="[640, 480]",
            depth_intrinsic=conversions.CameraInfo(), intrinsics=info)
        kwargs = conversions.goal_to_kwargs(spec, goal)
        self.assertEqual(kwargs, {
            "plan_pixel": [{"step": 1}],
            "image_size": [640, 480],
            "depth_frame": None,
            "depth_intrinsic": None,
            "intrinsics": {"width": 640, "height": 480, "fx": 600.0, "fy": 601.0,
                           "ppx": 320.0, "ppy": 240.0},
        })

        capture = conversions.goal_to_kwargs(
            get_skill("CaptureImage"), SimpleNamespace(image_path="", save_path="x.png"))
        self.assertEqual(capture, {"image_path": None, "save_path": "x.png"})

    def test_outputs_to_result_skips_local_and_encodes_json(self):
        result = SimpleNamespace()
        conversions.outputs_to_result(get_skill("CaptureImage"), {
            "image": PILImage.new("RGB", (2, 2)),
            "depth_frame": object(),
            "depth_intrinsic": None,
            "depth_image": None,
        }, result)
        self.assertEqual(set(vars(result)), {"image", "depth_intrinsic", "depth_image"})
        self.assertEqual(result.image.encoding, "rgb8")
        self.assertEqual(result.depth_image.width, 0)

        result = SimpleNamespace()
        conversions.outputs_to_result(
            get_skill("AddDepthToDetections"),
            {"detections": [{"point": [np.int64(1), 2, np.uint16(990)], "label": "a"}]}, result)
        self.assertEqual(result.detections, '[{"point": [1, 2, 990], "label": "a"}]')

    def test_field_lists_match_spec(self):
        for spec in list_skills():
            with self.subTest(skill=spec.name):
                self.assertEqual([f.name for f in goal_fields(spec)], list(spec.params))
                self.assertEqual([f.name for f in result_fields(spec)], list(spec.outputs))


if __name__ == "__main__":
    unittest.main()
