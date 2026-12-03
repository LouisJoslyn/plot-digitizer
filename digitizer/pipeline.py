"""End-to-end raster digitizer: image -> figure JSON (digitizer/schema.py)."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np

from . import schema
from .axes import find_plot_area
from .image import load_rgb
from .labels import calibrate
from .series import extract_series


def digitize(path: str | Path, timings: bool = False) -> dict:
    path = Path(path)
    t = {"start": time.time()}
    img = load_rgb(path)
    H, W = img.shape[:2]
    fig = schema.new_figure(path.name, W, H)
    fig["diagnostics"] = {}

    area = find_plot_area(img)
    t["area"] = time.time()
    if area is None:
        fig["diagnostics"]["error"] = "plot area not found"
        return fig
    fig["plot_area"] = [float(v) for v in area.box]

    fx, fy = calibrate(img, area)
    t["calibrate"] = time.time()
    fig["diagnostics"]["calibration"] = {
        ax: {"labels": [(lb.text + (f"^{lb.sup}" if lb.sup else ""), lb.value, lb.pos, lb.pos_source) for lb in f.labels],
             "inliers": f.n_inliers, "rms_px": f.rms_px}
        for ax, f in (("x", fx), ("y", fy))}
    if fx.cal is None or fy.cal is None:
        fig["diagnostics"]["error"] = "axis calibration failed"
        return fig
    fig["axes"] = {"x": fx.cal.to_dict(), "y": fy.cal.to_dict()}

    hs = [lb.main_box[3] - lb.main_box[1] for lb in fx.labels + fy.labels]
    text_h = float(np.median(hs)) if hs else 10.0
    raw, legends = extract_series(img, area, text_h)
    t["series"] = time.time()
    fig["diagnostics"]["legend_boxes"] = [list(map(int, b)) for b in legends]

    for i, s in enumerate(raw):
        px = np.asarray(s.pixels, float)
        pts = np.column_stack([fx.cal.to_data(px[:, 0]), fy.cal.to_data(px[:, 1])])
        fig["series"].append({
            "name": f"Series {i + 1}",
            "kind": s.kind,
            "markers": bool(s.markers),
            "color": mcolors.to_hex(np.clip(s.color, 0, 1)),
            "points": pts.tolist(),
            "pixels": px.tolist(),  # image coordinates; the editor edits these
        })
        if s.yerr_px is not None:  # error-bar ends as absolute y values (top of image = high y)
            lo = fy.cal.to_data(s.yerr_px[:, 1])
            hi = fy.cal.to_data(s.yerr_px[:, 0])
            fig["series"][-1]["yerr_pixels"] = [[None if not np.isfinite(a) else float(a),
                                                 None if not np.isfinite(b) else float(b)] for a, b in s.yerr_px]
            fig["series"][-1]["yerr"] = [[None if not np.isfinite(a) else float(a),
                                          None if not np.isfinite(b) else float(b)] for a, b in zip(lo, hi)]
    if timings:
        keys = list(t)
        fig["diagnostics"]["timings_ms"] = {k: round(1000 * (t[k] - t[p]), 1) for p, k in zip(keys[:-1], keys[1:])}
    return fig
