"""Offline 3D coverage of UR calibration captures in the robot base frame.

Run: python CameraCalibration/visualize_calibration_coverage.py
TCP translations are meters; rotations are UR axis-angle radians. The camera
is static in eye-to-hand calibration. Thumbnail planes use TCP XY orientation,
not an estimated board mounting transform or camera viewing plane.
"""

import argparse
import base64
import html
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from PIL import Image, ImageOps
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "UR_eye_to_hand_calib"


def load_samples(directory):
    with (directory / "poses.json").open(encoding="utf-8") as stream:
        samples = json.load(stream)
    if not isinstance(samples, list) or not samples:
        raise ValueError("poses.json must contain a nonempty list of samples")
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or not isinstance(sample.get("image"), str):
            raise ValueError(f"Sample {index}: expected an image filename and tcp_pose")
        pose = np.asarray(sample.get("tcp_pose"), dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError(f"Sample {index}: tcp_pose must contain six finite numbers")
        image_path = (directory / "images" / sample["image"]).resolve()
        if not image_path.is_relative_to((directory / "images").resolve()):
            raise ValueError(f"Sample {index}: image must be inside the images directory")
    return samples


def pose_matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(pose[3:]).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


def thumbnail_mesh(image, transform, width):
    """Return a pixel-colored mesh in the TCP XY plane, centered at its origin."""
    image = image.copy()
    image.thumbnail((32, 24), Image.Resampling.LANCZOS)
    pixels = np.asarray(image.convert("RGB"))
    rows, columns = pixels.shape[:2]
    height = width * rows / columns
    grid_x, grid_y = np.meshgrid(np.linspace(-width / 2, width / 2, columns + 1),
                               np.linspace(height / 2, -height / 2, rows + 1))
    local = np.column_stack((grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)))
    vertices = local @ transform[:3, :3].T + transform[:3, 3]
    top_left = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)).ravel()
    triangles = np.concatenate((np.column_stack((top_left, top_left + columns + 1, top_left + 1)),
                                np.column_stack((top_left + 1, top_left + columns + 1,
                                                 top_left + columns + 2))))
    colors = [f"rgb({red},{green},{blue})" for red, green, blue in pixels.reshape(-1, 3)]
    return vertices, triangles, colors + colors


def coverage_hull(positions):
    if len(positions) < 4 or np.linalg.matrix_rank(positions - positions.mean(axis=0)) < 3:
        return None
    try:
        return ConvexHull(positions)
    except QhullError:
        return None


def add_axes(figure, transforms, length, prefix):
    for axis, color, label in zip(range(3), ("#c93939", "#24864c", "#2878b5"), ("X", "Y", "Z")):
        coordinates = []
        tips, directions = [], []
        for transform in transforms:
            origin = transform[:3, 3]
            direction = transform[:3, axis] * length
            tip = origin + direction
            coordinates.extend([origin.tolist(), tip.tolist(), [None, None, None]])
            tips.append(tip)
            directions.append(direction)
        line = np.asarray(coordinates, dtype=object)
        figure.add_trace(go.Scatter3d(x=line[:, 0], y=line[:, 1], z=line[:, 2], mode="lines",
                                     line=dict(color=color, width=4), name=f"{prefix} {label}",
                                     legendgroup=f"{prefix}-{label}", hoverinfo="skip"))
        tips, directions = np.asarray(tips), np.asarray(directions)
        figure.add_trace(go.Cone(x=tips[:, 0], y=tips[:, 1], z=tips[:, 2],
                                u=directions[:, 0], v=directions[:, 1], w=directions[:, 2],
                                anchor="tip", sizemode="absolute", sizeref=length * 0.22,
                                colorscale=[[0, color], [1, color]], showscale=False,
                                showlegend=False, legendgroup=f"{prefix}-{label}", hoverinfo="skip"))


def build_report(directory, samples, arrow_length=0.07, thumbnail_width=0.07, show_hull=True):
    transforms = [pose_matrix(sample["tcp_pose"]) for sample in samples]
    positions = np.array([transform[:3, 3] for transform in transforms])
    figure = go.Figure()
    previews = []
    missing = 0
    image_legend_shown = False
    for index, (sample, transform) in enumerate(zip(samples, transforms)):
        preview = {"image": sample["image"], "pose": sample["tcp_pose"], "src": None}
        try:
            with Image.open(directory / "images" / sample["image"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                vertices, triangles, colors = thumbnail_mesh(image, transform, thumbnail_width)
                figure.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                          i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
                                          facecolor=colors, flatshading=True,
                                          lighting=dict(ambient=1, diffuse=0, specular=0),
                                          name="Images (TCP XY)", legendgroup="images",
                                          showlegend=not image_legend_shown, hoverinfo="skip"))
                image_legend_shown = True
                image.thumbnail((800, 600), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=80)
                preview["src"] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        except (OSError, ValueError) as error:
            missing += 1
            warnings.warn(f"{sample['image']}: {error}", stacklevel=2)
        previews.append(preview)

    hull = coverage_hull(positions) if show_hull else None
    if hull is not None:
        triangles = hull.simplices
        figure.add_trace(go.Mesh3d(x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
                                  i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
                                  color="#d7a626", opacity=0.12, name="TCP coverage hull",
                                  showlegend=True, hoverinfo="skip"))
    add_axes(figure, transforms, arrow_length, "TCP")
    add_axes(figure, [np.eye(4)], arrow_length * 1.5, "Base")
    calibration_path = directory / "T_base_cam.json"
    if calibration_path.exists():
        with calibration_path.open(encoding="utf-8") as stream:
            camera = np.asarray(json.load(stream)["T_base_cam"], dtype=float)
        if camera.shape != (4, 4) or not np.isfinite(camera).all():
            raise ValueError("T_base_cam must be a finite 4x4 matrix")
        add_axes(figure, [camera], arrow_length * 1.5, "Fixed camera")
        figure.add_trace(go.Scatter3d(x=[camera[0, 3]], y=[camera[1, 3]], z=[camera[2, 3]],
                                     mode="markers", marker=dict(size=7, color="#242424", symbol="diamond"),
                                     name="Fixed camera", hoverinfo="name"))
    figure.add_trace(go.Scatter3d(x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
                                 mode="markers+text", text=[str(index + 1) for index in range(len(samples))],
                                 textposition="top center", name="TCP samples",
                                 customdata=list(range(len(samples))),
                                 marker=dict(size=6, color=list(range(1, len(samples) + 1)),
                                             colorscale="Viridis", showscale=False),
                                 hovertext=[html.escape(sample["image"]) for sample in samples],
                                 hovertemplate="%{hovertext}<br>X %{x:.4f} m<br>Y %{y:.4f} m<br>Z %{z:.4f} m<extra></extra>"))
    figure.update_layout(template="plotly_white", margin=dict(l=0, r=0, t=10, b=0),
                         scene=dict(aspectmode="data", xaxis_title="Base X (m)",
                                    yaxis_title="Base Y (m)", zaxis_title="Base Z (m)"),
                         legend=dict(groupclick="togglegroup", orientation="h", y=-0.05),
                         font=dict(family="Segoe UI, sans-serif", size=12))
    summary = {"samples": len(samples), "missing_images": missing,
               "minimum_m": positions.min(axis=0).tolist(), "maximum_m": positions.max(axis=0).tolist(),
               "centroid_m": positions.mean(axis=0).tolist(),
               "hull_volume_m3": float(hull.volume) if hull is not None else None}
    return figure, previews, summary


def write_report(output, figure, previews, summary):
    payload = json.dumps(previews).replace("<", "\\u003c")
    script = """
const samples = __SAMPLES__;
const plot = document.getElementById('{plot_id}');
function selectSample(index) {
    const sample = samples[index];
    document.getElementById('sample-name').textContent = `${index + 1}. ${sample.image}`;
    const image = document.getElementById('preview');
    image.hidden = !sample.src;
    image.src = sample.src || '';
    document.getElementById('missing').hidden = !!sample.src;
    document.getElementById('pose').textContent = sample.pose.map(value => value.toFixed(5)).join(', ');
    document.getElementById('sample-select').value = index;
}
function handlePoint(event) {
    const index = event.points[0].customdata;
    if (Number.isInteger(index)) selectSample(index);
}
plot.on('plotly_hover', handlePoint);
plot.on('plotly_click', handlePoint);
document.getElementById('sample-select').addEventListener('change', event => selectSample(Number(event.target.value)));
selectSample(0);
""".replace("__SAMPLES__", payload)
    chart = figure.to_html(full_html=False, include_plotlyjs=True, post_script=script,
                           config={"responsive": True, "displaylogo": False})
    options = "".join(f'<option value="{index}">{index + 1}. {html.escape(sample["image"])}</option>'
                      for index, sample in enumerate(previews))
    volume = summary["hull_volume_m3"]
    hull_text = f"Hull {volume:.6f} m&sup3;" if volume is not None else "Hull unavailable or disabled"
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibration Coverage</title><style>
* { box-sizing: border-box; } body { margin: 0; color: #24292c; background: #f5f7f6; font-family: 'Segoe UI', sans-serif; }
header { padding: 18px 24px; border-bottom: 1px solid #cdd5d2; background: #fff; }
h1 { margin: 0 0 8px; font-size: 24px; } p { margin: 8px 0; line-height: 1.5; }
main { display: grid; grid-template-columns: minmax(0, 1fr) 340px; }
#chart { min-width: 0; height: calc(100vh - 135px); min-height: 500px; }
.plotly-graph-div { height: 100% !important; } aside { padding: 20px; border-left: 1px solid #cdd5d2; }
select { width: 100%; padding: 8px; } h2 { font-size: 16px; overflow-wrap: anywhere; }
img { width: 100%; height: auto; } #pose { font-family: monospace; overflow-wrap: anywhere; }
.muted { color: #59645f; font-size: 13px; }
@media(max-width: 850px) { main { grid-template-columns: 1fr; } #chart { height: 65vh; min-height: 380px; }
aside { border-left: 0; border-top: 1px solid #cdd5d2; } }
</style></head><body><header><h1>Calibration Coverage</h1>
<p>__SUMMARY__</p><p class="muted">UR base frame &middot; meters &middot; TCP sample positions</p></header>
<main><section id="chart">__CHART__</section><aside>
<label for="sample-select">Capture</label><select id="sample-select">__OPTIONS__</select>
<h2 id="sample-name"></h2><img id="preview" alt="Selected calibration capture">
<p id="missing" hidden>Image unavailable</p><p class="muted">TCP [x, y, z, rx, ry, rz] (m, rad)</p><p id="pose"></p>
<p class="muted">Thumbnail planes: TCP XY orientation. Board mounting offset is not applied.</p>
<p class="muted">Hull volume describes TCP sampling extent, not calibration accuracy or reachable workspace.</p>
</aside></main>__SCRIPT__</body></html>"""
    chart_start, script_start = chart.rsplit("<script", 1)
    page = page.replace("__SUMMARY__", f"{summary['samples']} captures &middot; {hull_text} &middot; {summary['missing_images']} missing images")
    page = page.replace("__OPTIONS__", options).replace("__CHART__", chart_start)
    page = page.replace("__SCRIPT__", "<script" + script_start)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, help="HTML output (default: INPUT_DIR/coverage_map.html)")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth capture")
    parser.add_argument("--arrow-length", type=float, default=0.07, help="Axis arrow length in meters")
    parser.add_argument("--thumbnail-width", type=float, default=0.07, help="Image plane width in meters")
    parser.add_argument("--no-hull", action="store_true")
    parser.add_argument("--summary-json", type=Path, help="Optional coverage statistics output")
    args = parser.parse_args()
    if args.stride < 1 or not np.isfinite([args.arrow_length, args.thumbnail_width]).all() or min(args.arrow_length, args.thumbnail_width) <= 0:
        parser.error("stride, arrow-length, and thumbnail-width must be positive finite values")
    try:
        samples = load_samples(args.input_dir)[::args.stride]
        figure, previews, summary = build_report(args.input_dir, samples, args.arrow_length,
                                                 args.thumbnail_width, not args.no_hull)
        output = args.output or args.input_dir / "coverage_map.html"
        write_report(output, figure, previews, summary)
        if args.summary_json:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved {len(samples)} TCP samples to {output.resolve()}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())