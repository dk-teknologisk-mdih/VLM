import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
from PIL import Image

from CameraCalibration.visualize_calibration_coverage import (
    build_report, coverage_hull, load_samples, pose_matrix, thumbnail_mesh, write_report,
)


class CalibrationCoverageTests(unittest.TestCase):
    def test_ur_axis_angle_and_translation(self):
        transform = pose_matrix([0.1, 0.2, 0.3, 0, 0, np.pi / 2])
        np.testing.assert_allclose(transform[:3, 3], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(transform[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-14)

    def test_thumbnail_is_centered_at_tcp(self):
        transform = pose_matrix([1, 2, 3, 0.4, -0.5, 0.6])
        vertices, triangles, colors = thumbnail_mesh(Image.new("RGB", (40, 30), "red"), transform, 0.1)
        np.testing.assert_allclose(vertices.mean(axis=0), [1, 2, 3])
        self.assertEqual(len(triangles), len(colors))
        self.assertLess(triangles.max(), len(vertices))

    def test_hull_volume_and_degenerate_inputs(self):
        hull = coverage_hull(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.assertAlmostEqual(hull.volume, 1 / 6)
        self.assertIsNone(coverage_hull(np.zeros((4, 3))))
        self.assertIsNone(coverage_hull(np.zeros((1, 3))))

    def test_report_and_missing_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "images").mkdir()
            Image.new("RGB", (40, 30), "red").save(directory / "images" / "test.png")
            samples = [{"image": "missing.png", "tcp_pose": [1, 2, 3, 0, 0, 0]},
                       {"image": "test.png", "tcp_pose": [2, 3, 4, 0, 0, 0]}]
            (directory / "poses.json").write_text(json.dumps(samples), encoding="utf-8")
            with warnings.catch_warnings(record=True) as caught:
                figure, previews, summary = build_report(directory, load_samples(directory))
            self.assertEqual(len(caught), 1)
            self.assertEqual(summary["missing_images"], 1)
            self.assertIsNone(summary["hull_volume_m3"])
            self.assertTrue(previews[1]["src"].startswith("data:image/jpeg;base64,"))
            self.assertTrue(next(trace for trace in figure.data if trace.name == "Images (TCP XY)").showlegend)
            trace = next(trace for trace in figure.data if trace.name == "TCP samples")
            np.testing.assert_allclose(trace.x, [1, 2])
            output = directory / "report.html"
            write_report(output, figure, previews, summary)
            page = output.read_text(encoding="utf-8")
            self.assertIn("plot.on('plotly_hover'", page)
            self.assertNotIn("__SCRIPT__", page)
            self.assertLess(page.index('id="sample-select"'), page.index("const samples ="))

    def test_malformed_pose_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for pose in ([1, 2], [0, 0, 0, 0, 0, float("nan")]):
                (directory / "poses.json").write_text(json.dumps([{"image": "test.png", "tcp_pose": pose}]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "six finite numbers"):
                    load_samples(directory)


if __name__ == "__main__":
    unittest.main()