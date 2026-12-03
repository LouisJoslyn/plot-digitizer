"""Editor projects: a figure JSON (digitizer/schema.py) plus where it came from.

A project lives in one folder:

    projects/<id>/
      source.pdf | source.png | source.jpg   the uploaded file, untouched
      figure.png                              the region that was digitized
      project.json                            figure JSON + "project" block

The editor edits pixel positions ("pixels", "yerr_pixels"); data values
("points", "yerr") are always recomputed from them and the axes on save, so
re-anchoring an axis moves the numbers, not the markers.
"""

from __future__ import annotations

import csv
import io
import json
import re
import secrets
import time
from pathlib import Path

import numpy as np

from digitizer import schema
from digitizer.calibration import AxisCal

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_ID = re.compile(r"^[a-z0-9]{10}$")


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def new_id(self) -> str:
        return secrets.token_hex(5)

    def dir(self, pid: str) -> Path:
        if not _ID.match(pid):
            raise KeyError(pid)
        d = self.root / pid
        if not d.is_dir():
            raise KeyError(pid)
        return d

    def create(self, filename: str, data: bytes) -> tuple[str, Path]:
        ext = Path(filename).suffix.lower()
        if ext != ".pdf" and ext not in IMAGE_EXT:
            raise ValueError(f"unsupported file type {ext or '(none)'}: use PDF, PNG or JPG")
        pid = self.new_id()
        d = self.root / pid
        d.mkdir()
        src = d / f"source{'.jpg' if ext == '.jpeg' else ext}"
        src.write_bytes(data)
        meta = {"id": pid, "source": src.name, "source_name": Path(filename).name, "created": time.time()}
        (d / "meta.json").write_text(json.dumps(meta))
        return pid, src

    def source(self, pid: str) -> Path:
        return next(p for p in self.dir(pid).glob("source.*"))

    def meta(self, pid: str) -> dict:
        return json.loads((self.dir(pid) / "meta.json").read_text())

    def load(self, pid: str) -> dict | None:
        p = self.dir(pid) / "project.json"
        return json.loads(p.read_text()) if p.exists() else None

    def save(self, pid: str, fig: dict) -> dict:
        fig = refresh(fig)
        p = self.dir(pid) / "project.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(fig))
        tmp.replace(p)
        return fig

    def list(self, limit: int = 30) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and _ID.match(d.name) and (d / "meta.json").exists():
                m = json.loads((d / "meta.json").read_text())
                m["digitized"] = (d / "project.json").exists()
                m["modified"] = max(f.stat().st_mtime for f in d.iterdir())
                out.append(m)
        return sorted(out, key=lambda m: -m["modified"])[:limit]


# -- figure <-> data ----------------------------------------------------------
def _cal(fig: dict, ax: str) -> AxisCal | None:
    try:
        return AxisCal.from_dict(fig["axes"][ax])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def refresh(fig: dict) -> dict:
    """Recompute data values of every series from its pixels and the axes."""
    schema.validate_editor(fig)
    cx, cy = _cal(fig, "x"), _cal(fig, "y")
    for s in fig["series"]:
        px = np.asarray(s.get("pixels") or np.zeros((0, 2)), float).reshape(-1, 2)
        if cx is None or cy is None:
            s["points"] = []
            s.pop("yerr", None)
            continue
        with np.errstate(all="ignore"):
            s["points"] = [[_num(x), _num(y)] for x, y in zip(cx.to_data(px[:, 0]), cy.to_data(px[:, 1]))]
            ye = s.get("yerr_pixels")
            if ye and any(a is not None or b is not None for a, b in ye):
                f = lambda v: None if v is None else _num(float(cy.to_data(float(v))))
                # yerr_pixels = [y_top, y_bottom] in image rows; yerr = [low, high] values
                s["yerr"] = [[f(b), f(a)] for a, b in ye]
            else:
                s.pop("yerr_pixels", None)
                s.pop("yerr", None)
    return fig


def to_csv(fig: dict) -> str:
    """One row per point: series, x, y, and error-bar ends (absolute values)."""
    fig = refresh(json.loads(json.dumps(fig)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    has_err = any(s.get("yerr") for s in fig["series"])
    w.writerow(["series", "x", "y"] + (["y_err_low", "y_err_high"] if has_err else []))
    for s in fig["series"]:
        pts = s.get("points", [])
        order = range(len(pts))
        if s["kind"] == "scatter":
            order = sorted(order, key=lambda i: (pts[i][0] is None, pts[i][0] or 0))
        for i in order:
            row = [s.get("name", ""), _fmt(pts[i][0]), _fmt(pts[i][1])]
            if has_err:
                e = (s.get("yerr") or [[None, None]] * len(pts))[i]
                row += [_fmt(e[0]), _fmt(e[1])]
            w.writerow(row)
    return buf.getvalue()


def _fmt(v):
    return "" if v is None else f"{v:.6g}"
