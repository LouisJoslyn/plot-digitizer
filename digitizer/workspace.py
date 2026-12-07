"""A digitization project an agent (or a person) builds up step by step.

The agent supplies structure it can read off the figure: panels, axis
anchors, legend titles and where each legend symbol is. The code supplies
pixel work: marker detection constrained to those series, snapping to
sampling-time columns, and snapping approximate clicks to marker centres.
Every step is saved and can be undone; `view` renders what is there so the
agent can check its work.

project.json (next to its views):
  {"figure": path, "size": [W, H],
   "panels": {"A": {"crop": [x0, y0, x1, y1],         # figure pixels
                    "area": [x0, y0, x1, y1] | null,  # plot area, panel pixels
                    "axes": {"x": {scale, p0, v0, p1, v1}, "y": {...}},  # panel pixels
                    "linked": ["B"],                  # same observations, other axes
                    "series": [{"name", "color": "#rrggbb", "symbol": {"xy": [x, y], "r": 7} | null,
                                "replicates": false, "points": [[x, y], ...]}],   # panel pixels
                    "notes": []}}}
"""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .calibration import AxisCal
from .image import load_rgb

PAL = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 200, 200),
       (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40), (128, 0, 0), (0, 128, 128)]
HISTORY = 30


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(round(255 * float(v))) for v in np.clip(c, 0, 1))


def _rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


class Workspace:
    def __init__(self, project_dir: str | Path):
        self.dir = Path(project_dir).expanduser().resolve()
        self.path = self.dir / "project.json"
        self.state = json.loads(self.path.read_text())
        self._fig = None

    # ------------------------------------------------------------------ io
    @classmethod
    def create(cls, figure: str | Path, project_dir: str | Path | None = None) -> "Workspace":
        figure = Path(figure).expanduser().resolve()
        if not figure.exists():
            raise FileNotFoundError(figure)
        d = Path(project_dir).expanduser().resolve() if project_dir else figure.with_suffix("").with_name(figure.stem + "_digitized")
        d.mkdir(parents=True, exist_ok=True)
        p = d / "project.json"
        if not p.exists():
            W, H = Image.open(figure).size
            p.write_text(json.dumps({"figure": str(figure), "size": [W, H], "panels": {}, "created": time.time()}, indent=1))
        return cls(d)

    def save(self, label: str = "") -> None:
        hist = self.dir / "history.jsonl"
        if self.path.exists():
            with hist.open("a") as f:
                f.write(json.dumps({"label": label, "time": time.time(), "state": json.loads(self.path.read_text())}) + "\n")
            lines = hist.read_text().splitlines()
            if len(lines) > HISTORY:
                hist.write_text("\n".join(lines[-HISTORY:]) + "\n")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)

    def undo(self) -> str:
        hist = self.dir / "history.jsonl"
        lines = hist.read_text().splitlines() if hist.exists() else []
        if not lines:
            return "nothing to undo"
        last = json.loads(lines[-1])
        hist.write_text("\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else ""))
        self.state = last["state"]
        self.path.write_text(json.dumps(self.state, indent=1))
        return f"undid: {last['label']}"

    @property
    def figure(self) -> np.ndarray:
        if self._fig is None:
            self._fig = load_rgb(self.state["figure"])
        return self._fig

    def panel(self, pid: str) -> dict:
        if pid not in self.state["panels"]:
            raise KeyError(f"no panel '{pid}'; panels: {list(self.state['panels'])}")
        return self.state["panels"][pid]

    def panel_png(self, pid: str) -> Path:
        p = self.panel(pid)
        out = self.dir / f"panel_{pid}.png"
        Image.open(self.state["figure"]).convert("RGB").crop(tuple(p["crop"])).save(out)
        return out

    def series(self, pid: str, name: str) -> dict:
        for s in self.panel(pid)["series"]:
            if s["name"] == name:
                return s
        raise KeyError(f"no series '{name}' in panel {pid}; series: {[s['name'] for s in self.panel(pid)['series']]}")

    # ------------------------------------------------------------ structure
    def add_panel(self, pid: str, crop=None, linked_to: str | None = None) -> dict:
        W, H = self.state["size"]
        crop = [int(v) for v in (crop or [0, 0, W, H])]
        crop = [max(0, crop[0]), max(0, crop[1]), min(W, crop[2]), min(H, crop[3])]
        old = self.state["panels"].get(pid, {})
        self.state["panels"][pid] = {"crop": crop, "area": old.get("area"), "axes": old.get("axes", {}),
                                     "linked": old.get("linked", []), "series": old.get("series", []),
                                     "notes": old.get("notes", [])}
        if linked_to:
            self.link(pid, linked_to, save=False)
        self.save(f"add_panel {pid}")
        return {"panel": pid, "crop": crop, "size": [crop[2] - crop[0], crop[3] - crop[1]]}

    def delete_panel(self, pid: str) -> dict:
        self.panel(pid)
        del self.state["panels"][pid]
        for p in self.state["panels"].values():
            p["linked"] = [q for q in p.get("linked", []) if q != pid]
        self.save(f"delete_panel {pid}")
        return {"deleted": pid, "panels": list(self.state["panels"])}

    def link(self, a: str, b: str, save: bool = True) -> None:
        for x, y in ((a, b), (b, a)):
            L = self.panel(x).setdefault("linked", [])
            if y not in L:
                L.append(y)
        if save:
            self.save(f"link {a} {b}")

    def set_area(self, pid: str, box) -> dict:
        self.panel(pid)["area"] = [float(v) for v in box]
        self.save(f"set_area {pid}")
        return {"panel": pid, "area": self.panel(pid)["area"]}

    def set_axes(self, pid: str, x=None, y=None) -> dict:
        """x / y: [pixel_a, value_a, pixel_b, value_b, "linear"|"log"(, "exact")] in panel
        pixels. Each pixel anchor within 4 px of a detected tick mark snaps to it (reported);
        a sixth item "exact" keeps the pixels as given."""
        p = self.panel(pid)
        warn = []
        ticks = {}
        try:  # tick marks the reader found: anchors read off a view snap to them
            from .axes import find_plot_area
            area = find_plot_area(load_rgb(self.panel_png(pid)))
            if area is not None:
                ticks = {"x": [t.pos for t in area.xticks], "y": [t.pos for t in area.yticks]}
        except Exception:
            pass
        snapped = {}
        for name, a in (("x", x), ("y", y)):
            if a is None:
                continue
            p0, v0, p1, v1 = map(float, a[:4])
            T = np.asarray(ticks.get(name, []), float)
            if len(T) and not (len(a) > 5 and a[5] == "exact"):
                q = []
                for pp in (p0, p1):
                    d = np.abs(T - pp)
                    q.append(float(T[d.argmin()]) if d.min() <= 4 else pp)
                if (q[0], q[1]) != (p0, p1):
                    snapped[name] = {"given": [p0, p1], "snapped_to_tick": [round(q[0], 2), round(q[1], 2)]}
                p0, p1 = q
            sc = a[4] if len(a) > 4 else "linear"
            if sc == "log" and (v0 <= 0 or v1 <= 0):
                raise ValueError(f"{name}: log axis values must be > 0")
            if p0 == p1 or v0 == v1:
                raise ValueError(f"{name}: the two anchors must differ in pixel and value")
            p["axes"][name] = {"scale": sc, "p0": p0, "v0": v0, "p1": p1, "v1": v1}
            if name == "y" and p0 < p1 and v0 < v1:
                warn.append("y: higher value at a lower pixel row is usual (image rows grow downwards); check the anchors")
        self.save(f"set_axes {pid}")
        return {"panel": pid, "axes": p["axes"], "snapped": snapped, "warnings": warn}

    def _hint(self, s: dict, pid: str) -> dict:
        """Colour and symbol patch of a series, from its legend symbol (or its colour)."""
        fig = self.figure
        H, W = fig.shape[:2]
        sym = s.get("symbol")
        if sym is None and s.get("like"):
            ref = self._find_series(s["like"])
            sym = ref.get("symbol") if ref else None
        patch = None
        if sym:
            x, y = sym["xy"]
            r = int(sym.get("r", 7))
            patch = fig[max(0, int(y - r)):min(H, int(y + r + 1)), max(0, int(x - r)):min(W, int(x + r + 1))].astype(np.float32)
        col = _rgb(s["color"]) if s.get("color") else None
        if col is None:
            ink = 1 - patch.min(axis=2)
            sat = patch.max(axis=2) - patch.min(axis=2)
            w = (ink + 2 * sat).ravel()
            col = np.median(patch.reshape(-1, 3)[w >= np.percentile(w, 85)], axis=0)
        if patch is None:  # no symbol: a disk of the colour
            r = 6
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            patch = np.ones((2 * r + 1, 2 * r + 1, 3), np.float32)
            patch[(xx * xx + yy * yy) <= 25] = col
        return {"name": s["name"], "color": col, "patch": patch}

    def _find_series(self, name: str):
        for p in self.state["panels"].values():
            for s in p["series"]:
                if s["name"] == name:
                    return s
        return None

    def define_series(self, pid: str, name: str, symbol_xy=None, r: int = 7, color: str | None = None,
                      like: str | None = None, replicates: bool = False) -> dict:
        p = self.panel(pid)
        sym = None
        if symbol_xy is not None:
            sym = {"xy": list(self._refine_symbol(symbol_xy, r)), "r": int(r)}
        elif like:
            ref = self._find_series(like)
            if ref is None:
                raise KeyError(f"like: no series '{like}' in any panel")
            sym = ref.get("symbol")
            color = color or ref.get("color")
        s = {"name": name, "color": color, "symbol": sym, "replicates": bool(replicates), "points": []}
        old = [q for q in p["series"] if q["name"] == name]
        if old:
            s["points"] = old[0]["points"]
            p["series"] = [s if q["name"] == name else q for q in p["series"]]
        else:
            p["series"].append(s)
        h = self._hint(s, pid)
        s["color"] = _hex(h["color"])
        warn = []
        if np.abs(h["color"] - 1).max() < 0.08:
            warn.append("the symbol's colour is white/background: the symbol position is probably off")
        from .snap import marker_diameter
        d = marker_diameter(h["patch"], np.ones(3), h["color"])
        self.save(f"define_series {pid}/{name}")
        return {"panel": pid, "series": name, "color": s["color"], "symbol": sym,
                "symbol_diameter_px": round(d, 1), "warnings": warn}

    def _refine_symbol(self, xy, r):
        fig = self.figure
        x, y = xy
        R = int(2.5 * r)
        ya, xa = max(0, int(y) - R), max(0, int(x) - R)
        sub = fig[ya:int(y) + R + 1, xa:int(x) + R + 1]
        ink = (1 - sub.min(axis=2)) + (sub.max(axis=2) - sub.min(axis=2)) > 0.3
        ink = ndi.binary_opening(ink, structure=np.ones((2, 2)))
        lab, n = ndi.label(ink)
        if not n:
            return float(x), float(y)
        cents = ndi.center_of_mass(ink, lab, range(1, n + 1))
        sizes = ndi.sum(ink, lab, range(1, n + 1))
        best = min(range(n), key=lambda i: np.hypot(cents[i][1] + xa - x, cents[i][0] + ya - y) - 0.05 * sizes[i])
        return round(cents[best][1] + xa + 0.5, 1), round(cents[best][0] + ya + 0.5, 1)

    def rename_series(self, pid: str, old: str, new: str) -> dict:
        self.series(pid, old)["name"] = new
        self.save(f"rename {pid}/{old}")
        return {"panel": pid, "renamed": [old, new]}

    def delete_series(self, pid: str, name: str) -> dict:
        p = self.panel(pid)
        self.series(pid, name)
        p["series"] = [s for s in p["series"] if s["name"] != name]
        self.save(f"delete_series {pid}/{name}")
        return {"panel": pid, "deleted": name}

    # ---------------------------------------------------------- extraction
    def axis_suggestions(self, pid: str) -> dict:
        """What the automatic reader finds: plot area, tick positions, and a
        calibration when the tick labels could be read."""
        from .axes import find_plot_area
        from .pipeline import _calibrate
        img = load_rgb(self.panel_png(pid))
        area = find_plot_area(img)
        out = {"panel": pid, "panel_size": [img.shape[1], img.shape[0]]}
        if area is None:
            out["area"] = None
            out["note"] = "plot area not found: give it with set_area, and both axes with set_axes"
            return out
        out["area"] = [round(v, 1) for v in area.box]
        out["x_ticks_px"] = [round(t.pos, 1) for t in area.xticks]
        out["y_ticks_px"] = [round(t.pos, 1) for t in area.yticks]
        fig = {"diagnostics": {}}
        fx, fy = _calibrate(img, area, fig)
        for a, f in (("x", fx), ("y", fy)):
            out[f"{a}_labels_read"] = [(lb.text, lb.value, None if lb.pos is None else round(lb.pos, 1)) for lb in f.labels]
            out[f"{a}_calibration"] = f.cal.to_dict() if f.cal is not None else None
        out["next_step"] = ("Check the calibration against the tick labels you can read (view the axes). "
                            "Accept it with set_axes, or give two anchors per axis yourself.")
        return out

    def auto_extract(self, pid: str, times=None, series: list[str] | None = None) -> dict:
        """Find the markers of the defined series. times: sampling times (x
        values) to read each series at, "auto" to infer them from marker
        columns, or None. Series of one colour (told apart by shape) are
        found by the shape-constrained pipeline, not by time columns."""
        from .pipeline import digitize
        from .snap import marker_diameter, snap_columns
        p = self.panel(pid)
        if not p["series"]:
            raise ValueError("define the series first (define_series)")
        if "x" not in p.get("axes", {}) or "y" not in p.get("axes", {}):
            sug = self.axis_suggestions(pid)
            if sug.get("x_calibration") and sug.get("y_calibration"):
                p["axes"] = {"x": sug["x_calibration"], "y": sug["y_calibration"]}
                p["notes"].append("axes taken from the automatic reading; check them")
            else:
                raise ValueError("axes not set and not readable: call set_axes first")
        names = series or [s["name"] for s in p["series"]]
        todo = [s for s in p["series"] if s["name"] in names]
        hints = [self._hint(s, pid) for s in todo]
        png = self.panel_png(pid)
        fig = digitize(png, partial=True, hints=hints, area_box=p.get("area"), axes=p["axes"])
        found = {s["name"]: np.asarray(s["pixels"], float).reshape(-1, 2) for s in fig["series"]}
        distinct = len({tuple(np.round(h["color"], 1)) for h in hints}) == len(hints)
        rep = any(s.get("replicates") for s in todo)
        cx = AxisCal.from_dict(p["axes"]["x"])
        warn, used = [], "shape/colour pipeline"
        if times is not None and not distinct:
            warn.append("series share a colour: time-column snapping needs distinct colours; used the shape pipeline")
        elif times is not None:
            if times == "auto":
                X = np.sort(np.concatenate([v[:, 0] for v in found.values()])) if found else np.zeros(0)
                if len(X) == 0:
                    raise ValueError("no markers found to infer times from: pass times explicitly")
                d0 = float(np.median([marker_diameter(h["patch"], np.ones(3), h["color"]) for h in hints])) or 6.0
                cols, cur = [], [X[0]]
                for x in X[1:]:
                    if x - cur[-1] <= 0.5 * d0:
                        cur.append(x)
                    else:
                        cols.append(cur); cur = [x]
                cols.append(cur)
                tv = list(cx.to_data(np.array([np.median(c) for c in cols])))
            else:
                tv = [float(t) for t in times]
            pim = load_rgb(png)
            bgc = np.median(np.concatenate([pim[0], pim[-1], pim[:, 0], pim[:, -1]]), axis=0)
            xs = list(cx.to_pixel(np.asarray(tv, float)))
            diam = float(np.median([marker_diameter(h["patch"], bgc, h["color"]) for h in hints]))
            ys = snap_columns(pim, bgc, [h["color"] for h in hints], diam, xs, replicates=rep,
                              patches=[h["patch"] for h in hints])
            found = {h["name"]: (np.asarray(yk).reshape(-1, 2) if rep else
                                 np.array([[x, y] for x, y in zip(xs, yk) if np.isfinite(y)]).reshape(-1, 2))
                     for h, yk in zip(hints, ys)}
            used = f"time-column snapping at {len(tv)} times" + (" (replicates)" if rep else "")
        counts = {}
        for s in todo:
            P = found.get(s["name"], np.zeros((0, 2)))
            s["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in P[np.argsort(P[:, 0], kind="stable")]]
            counts[s["name"]] = len(s["points"])
        self.save(f"auto_extract {pid}")
        empty = [n for n, c in counts.items() if c == 0]
        if empty:
            warn.append(f"no points for {empty}: check the legend symbol (define_series) or add points")
        return {"panel": pid, "method": used, "points": counts, "warnings": warn,
                "next_step": "view the panel zoomed (later time points first) and fix what is wrong"}

    # --------------------------------------------------------------- edits
    def _diam(self, pid: str, s: dict) -> float:
        from .snap import marker_diameter
        h = self._hint(s, pid)
        return float(marker_diameter(h["patch"], np.ones(3), h["color"])) or 8.0

    def _snap(self, pid: str, s: dict, pts):
        from .snap import refine_clicks
        h = self._hint(s, pid)
        pim = load_rgb(self.panel_png(pid))
        bgc = np.median(np.concatenate([pim[0], pim[-1], pim[:, 0], pim[:, -1]]), axis=0)
        return refine_clicks(pim, bgc, h["color"], self._diam(pid, s), pts, patch=h["patch"])

    def add_points(self, pid: str, name: str, points, snap: bool = True) -> dict:
        s = self.series(pid, name)
        pts = [tuple(map(float, q)) for q in points]
        new = self._snap(pid, s, pts) if snap else pts
        s["points"] += [[round(x, 2), round(y, 2)] for x, y in new]
        s["points"].sort(key=lambda q: q[0])
        self.save(f"add_points {pid}/{name}")
        return {"panel": pid, "series": name, "added": [[round(x, 1), round(y, 1)] for x, y in new],
                "moved_by_snap_px": [round(float(np.hypot(a[0] - b[0], a[1] - b[1])), 1) for a, b in zip(pts, new)]}

    def _nearest(self, pid: str, xy, tol: float, name: str | None = None):
        best = None
        for s in self.panel(pid)["series"]:
            if name and s["name"] != name:
                continue
            for i, q in enumerate(s["points"]):
                d = float(np.hypot(q[0] - xy[0], q[1] - xy[1]))
                if d <= tol and (best is None or d < best[0]):
                    best = (d, s, i)
        return best

    def delete_points(self, pid: str, points, tol: float = 4.0, series: str | None = None) -> dict:
        gone, missed = [], []
        for xy in points:
            b = self._nearest(pid, xy, tol, series)
            if b is None:
                missed.append(list(xy)); continue
            _, s, i = b
            gone.append([s["name"]] + s["points"].pop(i))
        self.save(f"delete_points {pid}")
        return {"panel": pid, "deleted": gone, "not_found": missed}

    def move_point(self, pid: str, from_xy, to_xy, snap: bool = True, tol: float = 4.0) -> dict:
        b = self._nearest(pid, from_xy, tol)
        if b is None:
            return {"panel": pid, "error": f"no point within {tol}px of {from_xy}"}
        _, s, i = b
        new = self._snap(pid, s, [tuple(map(float, to_xy))])[0] if snap else tuple(map(float, to_xy))
        s["points"][i] = [round(new[0], 2), round(new[1], 2)]
        s["points"].sort(key=lambda q: q[0])
        self.save(f"move_point {pid}")
        return {"panel": pid, "series": s["name"], "now": s["points"][i]}

    def reassign_points(self, pid: str, points, to_series: str, tol: float = 4.0) -> dict:
        dst = self.series(pid, to_series)
        moved, missed = [], []
        for xy in points:
            b = self._nearest(pid, xy, tol)
            if b is None:
                missed.append(list(xy)); continue
            _, s, i = b
            q = s["points"].pop(i)
            dst["points"].append(q)
            moved.append([s["name"], q])
        dst["points"].sort(key=lambda q: q[0])
        self.save(f"reassign {pid} -> {to_series}")
        return {"panel": pid, "to": to_series, "moved": moved, "not_found": missed}

    def clear_points(self, pid: str, name: str) -> dict:
        s = self.series(pid, name)
        n = len(s["points"])
        s["points"] = []
        self.save(f"clear {pid}/{name}")
        return {"panel": pid, "series": name, "removed": n}

    def note(self, pid: str, text: str) -> dict:
        self.panel(pid)["notes"].append(text)
        self.save(f"note {pid}")
        return {"panel": pid, "notes": self.panel(pid)["notes"]}

    # -------------------------------------------------------------- values
    def values(self, pid: str) -> list[dict]:
        p = self.panel(pid)
        ax = p.get("axes", {})
        if "x" not in ax or "y" not in ax:
            return []
        cx, cy = AxisCal.from_dict(ax["x"]), AxisCal.from_dict(ax["y"])
        out = []
        for s in p["series"]:
            P = np.asarray(s["points"], float).reshape(-1, 2)
            out.append({"name": s["name"], "pixels": P.tolist(),
                        "points": np.column_stack([cx.to_data(P[:, 0]), cy.to_data(P[:, 1])]).tolist()})
        return out

    def table(self, pid: str) -> str:
        vals = self.values(pid)
        if not vals:
            return "axes not set"
        lines = []
        for s in vals:
            lines.append(f"{s['name']}  ({len(s['points'])} points)")
            for (x, y), (px, py) in zip(s["points"], s["pixels"]):
                lines.append(f"  x={x:.5g}  y={y:.5g}   [px {px:.1f}, {py:.1f}]")
        return "\n".join(lines)

    def validate(self) -> dict:
        issues = []
        for pid, p in self.state["panels"].items():
            if "x" not in p.get("axes", {}) or "y" not in p.get("axes", {}):
                issues.append(f"{pid}: axes not set")
            if not p["series"] or not any(s["points"] for s in p["series"]):
                issues.append(f"{pid}: no data (delete the panel with digitizer_delete_panel if it is unused)")
            for s in p["series"]:
                if not s["points"]:
                    issues.append(f"{pid}/{s['name']}: no points")
                if s["name"].lower().startswith("series "):
                    issues.append(f"{pid}/{s['name']}: generic name; use the legend title")
            for s in self.values(pid):
                P = np.asarray(s["points"], float).reshape(-1, 2)
                if len(P) >= 3 and not s.get("replicates"):
                    o = np.argsort(P[:, 0])
                    y = P[o, 1]
                    if y[-1] > y[-2] * 1.5 and y[-2] < y[-3]:
                        issues.append(f"{pid}/{s['name']}: last point rises after a decline (x={P[o[-1], 0]:.4g}); check it")
                    dx = np.diff(P[o, 0])
                    dup = np.flatnonzero((dx < 1e-9 * max(1, abs(P[:, 0]).max())) & (np.abs(np.diff(y)) < 1e-9 * max(1, abs(y).max())))
                    if len(dup):
                        issues.append(f"{pid}/{s['name']}: duplicate points")
                ax = p["axes"]
                if ax["y"]["scale"] == "log" and (P[:, 1] <= 0).any():
                    issues.append(f"{pid}/{s['name']}: non-positive value on a log axis")
            names = [s["name"] for s in p["series"]]
            if len(set(names)) != len(names):
                issues.append(f"{pid}: duplicate series names")
        return {"ok": not issues, "issues": issues}

    def combine_linked(self, a: str, b: str) -> dict:
        """Same observations on two panels (linear and log views): per series
        and time, keep the reading with the smaller value error per pixel,
        and write the combined data into both panels."""
        A, B = self.panel(a), self.panel(b)

        def err(p, v):
            c = p["axes"]["y"]
            if c["scale"] == "log":
                return abs(v) * np.log(10) * abs(np.log10(c["v1"] / c["v0"]) / (c["p1"] - c["p0"]))
            return abs((c["v1"] - c["v0"]) / (c["p1"] - c["p0"]))
        # pair readings of one observation across the panels: same series,
        # times within a marker's width (the panels' x axes differ slightly)
        xs = []
        for pid, p in ((a, A), (b, B)):
            c = p["axes"]["x"]
            xs.append(abs((c["v1"] - c["v0"]) / (c["p1"] - c["p0"])) * 6)  # ~6 px in x units
        ttol = max(xs)
        comb = {}  # (name, i) -> ((t, v), err)
        for pid, p in ((a, A), (b, B)):
            for s in self.values(pid):
                for (t, v) in s["points"]:
                    if not np.isfinite(v) or v <= 0 or v < 3 * err(p, v):
                        continue
                    e = err(p, v)
                    near = [k for k, (q, _) in comb.items() if k[0] == s["name"] and abs(q[0] - t) <= ttol
                            and abs(np.log10(max(q[1], 1e-30) / v)) < 0.15]
                    if near:
                        k = min(near, key=lambda k: abs(comb[k][0][0] - t))
                        if e < comb[k][1]:
                            comb[k] = ((t, v), e)
                    else:
                        comb[(s["name"], len(comb))] = ((t, v), e)
        for pid, p in ((a, A), (b, B)):
            cx, cy = AxisCal.from_dict(p["axes"]["x"]), AxisCal.from_dict(p["axes"]["y"])
            for s in p["series"]:
                pts = sorted(v[0] for k, v in comb.items() if k[0] == s["name"])
                if pts:
                    P = np.array(pts, float)
                    s["points"] = np.round(np.column_stack([cx.to_pixel(P[:, 0]), cy.to_pixel(P[:, 1])]), 2).tolist()
        self.link(a, b, save=False)
        self.save(f"combine {a}+{b}")
        return {"panels": [a, b], "points": len(comb)}

    # ----------------------------------------------------------------- views
    def view(self, pid: str | None = None, region=None, zoom: float | None = None, grid: float | None = None,
             points: bool = True, max_side: int = 1400) -> Path:
        """Render the figure (pid None, figure pixels) or a panel (panel
        pixels) with a labelled pixel grid and the digitized points (ring per
        point, number = series index, key below). Coordinates read off the
        grid are the ones every other call takes."""
        if pid is None:
            im = Image.open(self.state["figure"]).convert("RGB")
            series = []
        else:
            im = Image.open(self.panel_png(pid)).convert("RGB")
            series = self.panel(pid)["series"]
        W, H = im.size
        x0, y0, x1, y1 = [int(round(v)) for v in (region or [0, 0, W, H])]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if zoom is None:
            zoom = max(1.0, min(8.0, max_side / max(x1 - x0, y1 - y0)))
        crop = im.crop((x0, y0, x1, y1)).resize((int((x1 - x0) * zoom), int((y1 - y0) * zoom)), Image.NEAREST if zoom >= 3 else Image.LANCZOS)
        key_h = 16 * (len(series) + 1) if pid else 0
        canvas = Image.new("RGB", (crop.width, crop.height + key_h + 2), "white")
        canvas.paste(crop, (0, 0))
        d = ImageDraw.Draw(canvas)
        if grid is None:
            span = max(x1 - x0, y1 - y0)
            grid = next(g for g in (1, 2, 5, 10, 20, 25, 50, 100, 200) if span / g <= 30)
        g = float(grid)
        for x in np.arange(np.ceil(x0 / g) * g, x1, g):
            X = (x - x0) * zoom
            major = int(round(x)) % int(5 * g) == 0
            d.line([(X, 0), (X, crop.height)], fill=(255, 0, 200) if major else (120, 190, 255), width=1)
            d.text((X + 2, 2), f"{x:g}", fill=(0, 90, 220))
        for y in np.arange(np.ceil(y0 / g) * g, y1, g):
            Y = (y - y0) * zoom
            major = int(round(y)) % int(5 * g) == 0
            d.line([(0, Y), (crop.width, Y)], fill=(255, 0, 200) if major else (120, 190, 255), width=1)
            d.text((2, Y + 2), f"{y:g}", fill=(0, 90, 220))
        if pid and points:
            for k, s in enumerate(series):
                c = PAL[k % len(PAL)]
                for px, py in s["points"]:
                    X, Y = (px - x0) * zoom, (py - y0) * zoom
                    if -10 <= X <= crop.width + 10 and -10 <= Y <= crop.height + 10:
                        d.ellipse([X - 6, Y - 6, X + 6, Y + 6], outline=(255, 255, 255), width=4)
                        d.ellipse([X - 5, Y - 5, X + 5, Y + 5], outline=c, width=2)
                        d.line([(X - 1, Y), (X + 1, Y)], fill=c)
                        d.rectangle([X + 6, Y - 13, X + 14, Y - 2], fill=(255, 255, 255))
                        d.text((X + 7, Y - 13), str(k), fill=c)
                d.text((6, crop.height + 2 + 16 * k), f"{k}: {s['name']} ({len(s['points'])})", fill=c)
            ax = self.panel(pid).get("axes", {})
            d.text((6, crop.height + 2 + 16 * len(series)),
                   "axes " + "  ".join(f"{a}:{ax[a]['scale']} {ax[a]['v0']:g}@{ax[a]['p0']:g} {ax[a]['v1']:g}@{ax[a]['p1']:g}"
                                       for a in ("x", "y") if a in ax), fill=(0, 0, 0))
        out = self.dir / f"view_{pid or 'figure'}.png"
        canvas.save(out)
        return out

    def replot(self, pid: str) -> Path:
        """The digitized values drawn as a fresh plot on the panel's own axis
        scales, beside the panel crop: does the replot look like the figure?"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = self.panel(pid)
        vals = self.values(pid)
        img = Image.open(self.panel_png(pid)).convert("RGB")
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110)
        axs[0].imshow(img)
        axs[0].set_title(f"panel {pid}")
        axs[0].axis("off")
        a = axs[1]
        for k, s in enumerate(vals):
            P = np.asarray(s["points"], float).reshape(-1, 2)
            if len(P):
                o = np.argsort(P[:, 0])
                a.plot(P[o, 0], P[o, 1], "o-", ms=4, lw=0.8, color=np.array(PAL[k % len(PAL)]) / 255, label=s["name"])
        if p.get("axes", {}).get("y", {}).get("scale") == "log":
            a.set_yscale("log")
        if p.get("axes", {}).get("x", {}).get("scale") == "log":
            a.set_xscale("log")
        ax = p.get("axes", {})
        if "x" in ax:
            cx = AxisCal.from_dict(ax["x"])
            a.set_xlim(*sorted(cx.to_data(np.array([0, img.width]))))
        if "y" in ax:
            cy = AxisCal.from_dict(ax["y"])
            lim = cy.to_data(np.array([img.height, 0]))
            a.set_ylim(*sorted(lim))
        a.legend(fontsize=7)
        a.set_title("replot of the digitized values")
        fig.tight_layout()
        out = self.dir / f"replot_{pid}.png"
        fig.savefig(out)
        plt.close(fig)
        return out

    # -------------------------------------------------------------- export
    def export(self, fmt: str = "csv", path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.dir / f"data.{fmt}"
        if fmt == "csv":
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["panel", "series", "x", "y"])
                for pid in self.state["panels"]:
                    for s in self.values(pid):
                        for x, y in s["points"]:
                            w.writerow([pid, s["name"], f"{x:.6g}", f"{y:.6g}"])
        else:
            out = copy.deepcopy(self.state)
            for pid in out["panels"]:
                vals = {s["name"]: s["points"] for s in self.values(pid)}
                for s in out["panels"][pid]["series"]:
                    s["values"] = vals.get(s["name"], [])
            path.write_text(json.dumps(out, indent=1))
        return path

    def to_editor(self, pid: str, root: str | Path) -> str:
        """Put a panel into the editor (dashboard) as a project; returns its id."""
        from editor.project import Store
        p = self.panel(pid)
        store = Store(root)
        src = Path(self.state["figure"])
        eid, _ = store.create(f"{src.stem}_{pid}{src.suffix}", src.read_bytes())
        d = store.dir(eid)
        Image.open(src).convert("RGB").crop(tuple(p["crop"])).save(d / "figure.png")
        W, H = p["crop"][2] - p["crop"][0], p["crop"][3] - p["crop"][1]
        from . import schema
        fig = schema.new_figure("figure.png", W, H)
        fig["axes"] = p.get("axes", {})
        if p.get("area"):
            fig["plot_area"] = p["area"]
        for s, v in zip(p["series"], self.values(pid) or [{} for _ in p["series"]]):
            fig["series"].append({"name": s["name"], "kind": "scatter", "markers": True, "color": s["color"],
                                  "pixels": s["points"], "points": v.get("points", [])})
        fig["project"] = {"page": 0, "crop": p["crop"], "source": src.name, "digitized_s": 0}
        store.save(eid, fig)
        return eid
