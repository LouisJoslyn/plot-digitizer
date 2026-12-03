"""The figure JSON format shared by ground truth, digitizer output and (later)
the editor's project file.

    {
      "format": "plot-digitizer/figure",
      "version": 1,
      "image":     {"file": "fig_00001.png", "width": 800, "height": 600},
      "plot_area": [x0, y0, x1, y1],              # pixels, see calibration.py
      "axes": {
        "x": {"scale": "linear", "p0": .., "v0": .., "p1": .., "v1": ..},
        "y": {"scale": "log",    "p0": .., "v0": .., "p1": .., "v1": ..}
      },
      "series": [
        {
          "name": "Series 1",
          "kind": "scatter" | "line",
          "markers": true,                       # line kind: markers drawn on vertices
          "color": "#1f77b4",
          "points": [[x, y], ...],               # DATA coordinates
          "yerr": [[low, high], ...],            # optional: error-bar ends per point,
                                                 #   absolute y values (null = no bar seen)
          "pixels": [[px, py], ...],             # digitizer output / editor: image coords
          "yerr_pixels": [[y_top, y_bottom], ...]  # same bars in image rows
        }
      ]
    }

Points are always stored in data coordinates. For "scatter" they are the
marker centres; for "line" they are the polyline vertices, in drawing order.

Ground-truth files add a top-level "truth" block (axis limits, tick marks,
generator tags) and a per-series "pixels" list. Digitizer outputs may add a
per-series "confidence" list. Readers ignore keys they do not know.
"""

from __future__ import annotations

import json
from pathlib import Path

from .calibration import AxisCal

FORMAT = "plot-digitizer/figure"
VERSION = 1
KINDS = ("scatter", "line")


def new_figure(image_file: str, width: int, height: int) -> dict:
    return {
        "format": FORMAT,
        "version": VERSION,
        "image": {"file": image_file, "width": int(width), "height": int(height)},
        "plot_area": None,
        "axes": None,
        "series": [],
    }


def validate(fig: dict) -> None:
    if fig.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file")
    if fig.get("version") != VERSION:
        raise ValueError(f"unsupported version {fig.get('version')}")
    for s in fig.get("series", []):
        if s.get("kind") not in KINDS:
            raise ValueError(f"bad series kind {s.get('kind')!r}")
        for pt in s.get("points", []):
            if len(pt) != 2:
                raise ValueError("points must be [x, y] pairs")


def validate_editor(fig: dict) -> None:
    """Checks for a project saved by the editor (pixels are what it edits)."""
    validate(fig)
    for s in fig["series"]:
        px = s.get("pixels")
        if px is None:
            raise ValueError("series without pixels")
        if any(len(p) != 2 or not all(isinstance(v, (int, float)) for v in p) for p in px):
            raise ValueError("pixels must be [x, y] number pairs")
        ye = s.get("yerr_pixels")
        if ye is not None and len(ye) != len(px):
            raise ValueError("yerr_pixels must have one entry per point")


def axes_of(fig: dict) -> tuple[AxisCal, AxisCal] | None:
    if not fig.get("axes"):
        return None
    return AxisCal.from_dict(fig["axes"]["x"]), AxisCal.from_dict(fig["axes"]["y"])


def load(path: str | Path) -> dict:
    fig = json.loads(Path(path).read_text())
    validate(fig)
    return fig


def save(fig: dict, path: str | Path) -> None:
    validate(fig)
    Path(path).write_text(json.dumps(fig, indent=1))
