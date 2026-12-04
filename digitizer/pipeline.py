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


UPSCALE_BELOW = 700  # longest side in pixels


def _upscale_factor(W: int, H: int) -> int:
    m = max(W, H)
    if m >= UPSCALE_BELOW:
        return 1
    return int(min(3, max(2, round(900 / m))))


MARKER_SIDE = 1000  # markers are read with the figure's longest side scaled up to this


def _upscale(img: np.ndarray, s: float) -> np.ndarray:
    import cv2
    return np.clip(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), 0, 1)


def _scale_area(area, s: float):
    """The plot area of the figure upscaled by s (continuous coordinates)."""
    from dataclasses import replace
    from .axes import Edge, Tick

    def edge(e):
        return None if e is None else Edge(e.pos * s, int(e.r0 * s), int(np.ceil((e.r1 + 1) * s)) - 1,
                                           int(e.lo * s), int(np.ceil(e.hi * s)), e.kind)
    return replace(area, x0=area.x0 * s, y0=area.y0 * s, x1=area.x1 * s, y1=area.y1 * s,
                   left=edge(area.left), bottom=edge(area.bottom),
                   xticks=[Tick(t.pos * s, int(round(t.length * s)), t.source) for t in area.xticks],
                   yticks=[Tick(t.pos * s, int(round(t.length * s)), t.source) for t in area.yticks])


def _calibrate(img: np.ndarray, area, fig: dict):
    """Axis calibration. When the reading at the original resolution is weak
    (failed, or < 75% of labels agree), small figures (screenshots, 72-100
    dpi) are read again upscaled: label glyphs and superscripts need a few pixels each; the
    fitted anchors are mapped back (pixel centre i + 0.5 -> s (i + 0.5)).
    Series are extracted at the original resolution (upscaled, lines break
    into junk). The upscaled read is kept only if more labels agree."""
    H, W = img.shape[:2]
    s_up = _upscale_factor(W, H)
    fx0, fy0 = calibrate(img, area)

    def weak(f):
        return f.cal is None or f.n_inliers < max(2, 0.75 * f.n_labels)
    if s_up > 1 and (weak(fx0) or weak(fy0)):
        up = _upscale(img, s_up)
        area_up = find_plot_area(up)
        if area_up is not None:
            fx, fy = calibrate(up, area_up)
            better = sum(f.n_inliers for f in (fx, fy)) > sum(f.n_inliers for f in (fx0, fy0)) or weak(fx0) and fx0.cal is None or weak(fy0) and fy0.cal is None
            if fx.cal is not None and fy.cal is not None and better:
                from .calibration import AxisCal
                for f in (fx, fy):
                    f.cal = AxisCal(f.cal.scale, f.cal.p0 / s_up, f.cal.v0, f.cal.p1 / s_up, f.cal.v1)
                    for lb in f.labels:
                        lb.pos = None if lb.pos is None else lb.pos / s_up
                        lb.main_box = tuple(int(v / s_up) for v in lb.main_box)
                fig["diagnostics"]["labels_upscaled"] = s_up
                return fx, fy
    return fx0, fy0


def digitize(path: str | Path, timings: bool = False, partial: bool = False,
             markers_only: bool = True, hints: list[dict] | None = None,
             area_box: list[float] | None = None, axes: dict | None = None) -> dict:
    """Digitize a figure image. With partial=True (the editor), a figure whose
    axes did not both calibrate still gets its series as pixels, and the axis
    that did calibrate is kept: the user sets only the missing anchors.

    markers_only (the default) keeps the observed data only: one scatter
    series of marker centres per marker series, no plain lines (model fits)
    and no error bars. markers_only=False is the full extraction the synth
    and PK benchmarks score (lines, error bars).

    hints (markers mode): the figure's series as its legend gives them,
    [{"name": legend title, "color": rgb 0-1, "patch": rgb image of the
    legend symbol}], in this order. Then the output has exactly these series,
    named by their titles; colours and symbol shapes come from the patches.

    area_box ([x0, y0, x1, y1], image pixels) gives the plot area when it is
    not found; axes ({"x": AxisCal dict, "y": ...}) gives an axis calibration
    (tick labels too small to read) and replaces the one read."""
    path = Path(path)
    t = {"start": time.time()}
    img = load_rgb(path)
    H, W = img.shape[:2]
    fig = schema.new_figure(path.name, W, H)
    fig["diagnostics"] = {"mode": "markers" if markers_only else "full"}
    area = find_plot_area(img)
    if area is None and area_box is not None:
        from .axes import PlotArea
        from .image import border_background
        bgc = border_background(img)
        area = PlotArea(*map(float, area_box), None, None, bgc, bgc, "spines")
    t["area"] = time.time()
    if area is None:
        fig["diagnostics"]["error"] = "plot area not found"
        return fig
    fig["plot_area"] = [float(v) for v in area.box]

    if axes is not None and all(a in axes for a in ("x", "y")):
        from .labels import AxisFit
        from .calibration import AxisCal
        fx, fy = (AxisFit(AxisCal.from_dict(axes[a]), 2, 2, 0.0, []) for a in ("x", "y"))
    else:
        fx, fy = _calibrate(img, area, fig)
        if axes is not None:
            from .calibration import AxisCal
            for a, f in (("x", fx), ("y", fy)):
                if a in axes:
                    f.cal = AxisCal.from_dict(axes[a])
    t["calibrate"] = time.time()
    fig["diagnostics"]["calibration"] = {
        ax: {"labels": [(lb.text + (f"^{lb.sup}" if lb.sup else ""), lb.value, lb.pos, lb.pos_source) for lb in f.labels],
             "inliers": f.n_inliers, "rms_px": f.rms_px if np.isfinite(f.rms_px) else None}
        for ax, f in (("x", fx), ("y", fy))}
    if fx.cal is None or fy.cal is None:
        fig["diagnostics"]["error"] = "axis calibration failed"
        if not partial:
            return fig
        fig["axes"] = {ax: f.cal.to_dict() for ax, f in (("x", fx), ("y", fy)) if f.cal is not None}
    else:
        fig["axes"] = {"x": fx.cal.to_dict(), "y": fy.cal.to_dict()}

    # text height from the y tick labels (horizontal; x labels may be
    # rotated, and a rotated label's box is much taller than its glyphs)
    hy = [lb.main_box[3] - lb.main_box[1] for lb in fy.labels]
    hs = hy if len(hy) >= 2 else [lb.main_box[3] - lb.main_box[1] for lb in fx.labels + fy.labels]
    text_h = float(np.median(hs)) if hs else 10.0
    s_up = (MARKER_SIDE / max(W, H)) if markers_only and max(W, H) < 0.9 * MARKER_SIDE else 1
    area_up = _scale_area(area, s_up) if s_up > 1 else None
    if area_up is not None:
        # small figures (screenshots, figures saved small): markers of a few
        # pixels lose their shape; read them upscaled and map back
        # (continuous coordinates: pixel i spans [i, i + 1])
        hs = None if hints is None else [dict(h, patch=_upscale(h["patch"], s_up)) for h in hints]
        raw, legends = extract_series(_upscale(img, s_up), area_up, text_h * s_up, markers_only=True, hints=hs)
        for r in raw:
            r.pixels = np.asarray(r.pixels, float) / s_up
        legends = [tuple(int(v / s_up) for v in b) for b in legends]
        fig["diagnostics"]["series_upscaled"] = s_up
    else:
        raw, legends = extract_series(img, area, text_h, markers_only=markers_only,
                                      hints=None if hints is None else [dict(h) for h in hints])
    t["series"] = time.time()
    fig["diagnostics"]["legend_boxes"] = [list(map(int, b)) for b in legends]

    if markers_only:
        raw = [s for s in raw if s.markers and len(s.pixels)]
    for i, s in enumerate(raw):
        px = np.asarray(s.pixels, float)
        if fx.cal is not None and fy.cal is not None:
            pts = np.column_stack([fx.cal.to_data(px[:, 0]), fy.cal.to_data(px[:, 1])])
        else:  # partial: values come once the user sets the missing anchors
            pts = np.full((len(px), 2), np.nan)
        fig["series"].append({
            "name": s.name or f"Series {i + 1}",
            "kind": "scatter" if markers_only else s.kind,
            "markers": bool(s.markers),
            "color": mcolors.to_hex(np.clip(s.color, 0, 1)),
            "points": pts.tolist(),
            "pixels": px.tolist(),  # image coordinates; the editor edits these
        })
        if s.yerr_px is not None and fy.cal is not None and not markers_only:
  # error-bar ends as absolute y values (top of image = high y)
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
