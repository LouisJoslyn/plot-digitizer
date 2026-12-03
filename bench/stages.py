"""Per-stage diagnostics: score intermediate pipeline outputs against truth.

  python -m bench.stages axes --truth data/synth_v1 [--limit 100]

Plot area: max edge error (px) vs truth. Ticks: for each labelled truth tick,
distance to the nearest detected tick (px); a tick counts as found within 1.5 px.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from digitizer.axes import find_plot_area
from digitizer.calibration import AxisCal, axis_fraction
from digitizer.image import load_rgb
from digitizer.labels import calibrate


def eval_axes(truth_dir: Path, limit: int | None = None, verbose: bool = False) -> dict:
    files = sorted(truth_dir.glob("fig_*.json"))[:limit]
    area_err, tick_d, failures, times = [], [], [], []
    per_fig = []
    for f in files:
        t = json.loads(f.read_text())
        img = load_rgb(truth_dir / t["image"]["file"])
        t0 = time.time()
        area = find_plot_area(img)
        times.append(time.time() - t0)
        if area is None:
            failures.append(f.stem)
            per_fig.append((f.stem, None, None))
            continue
        e = float(np.max(np.abs(np.array(area.box) - np.array(t["plot_area"]))))
        area_err.append(e)
        found = 0
        tot = 0
        for ax, det in (("x", area.xticks), ("y", area.yticks)):
            dp = np.array([k.pos for k in det])
            for tk in t["truth"]["ticks"][ax]:
                tot += 1
                d = float(np.min(np.abs(dp - tk["pixel"]))) if len(dp) else 99.0
                tick_d.append(d)
                found += d <= 1.5
        per_fig.append((f.stem, e, found / max(tot, 1)))
    a = np.array(area_err)
    d = np.array(tick_d)
    res = {
        "figures": len(files), "area_failures": len(failures),
        "area_err_median_px": float(np.median(a)) if a.size else None,
        "area_ok_2px": float(np.mean(a <= 2)) if a.size else None,
        "ticks_found_1.5px": float(np.mean(d <= 1.5)) if d.size else None,
        "tick_err_median_px": float(np.median(d[d <= 1.5])) if d.size else None,
        "ms_per_fig": 1000 * float(np.mean(times)),
    }
    if verbose:
        bad = [p for p in per_fig if p[1] is None or p[1] > 2 or p[2] < 0.9]
        res["worst"] = bad[:25]
    return res


def cal_error(cal: AxisCal, truth: dict, ax: str) -> float:
    """Max error at the axis ends, as a fraction of the axis range."""
    tc = AxisCal.from_dict(truth["axes"][ax])
    lim = truth["truth"]["limits"][ax]
    if cal.scale != tc.scale:
        return 1.0
    f = axis_fraction(cal.to_data(np.array([tc.p0, tc.p1])), *lim, tc.scale)
    e = np.abs(f - np.array([0.0, 1.0]))
    return float(e.max()) if np.all(np.isfinite(e)) else 1.0


def eval_calibration(truth_dir: Path, limit: int | None = None, verbose: bool = False) -> dict:
    files = sorted(truth_dir.glob("fig_*.json"))[:limit]
    rows = []
    for f in files:
        t = json.loads(f.read_text())
        img = load_rgb(truth_dir / t["image"]["file"])
        t0 = time.time()
        area = find_plot_area(img)
        fits = calibrate(img, area) if area else (None, None)
        dt = time.time() - t0
        for ax, fit in zip("xy", fits):
            err = cal_error(fit.cal, t, ax) if (fit and fit.cal) else None
            rows.append({"fig": f.stem, "axis": ax, "err": err, "scale": t["axes"][ax]["scale"],
                         "n": fit.n_labels if fit else 0, "inl": fit.n_inliers if fit else 0,
                         "texts": [(lb.text, lb.sup) for lb in fit.labels][:8] if fit else [],
                         "truth": [k["text"] for k in t["truth"]["ticks"][ax]][:8], "t": dt})
    errs = np.array([r["err"] if r["err"] is not None else 1.0 for r in rows])
    res = {
        "axes": len(rows),
        "no_fit": int(sum(r["err"] is None for r in rows)),
        "ok_0.5pct": float(np.mean(errs <= 0.005)),
        "ok_1pct": float(np.mean(errs <= 0.01)),
        "median_err_pct": 100 * float(np.median(errs)),
        "log_ok_1pct": float(np.mean([e <= 0.01 for e, r in zip(errs, rows) if r["scale"] == "log"] or [np.nan])),
        "lin_ok_1pct": float(np.mean([e <= 0.01 for e, r in zip(errs, rows) if r["scale"] == "linear"] or [np.nan])),
        "ms_per_fig": 1000 * float(np.mean([r["t"] for r in rows[::2]])),
    }
    if verbose:
        res["worst"] = [(r["fig"], r["axis"], r["scale"], None if r["err"] is None else round(100 * r["err"], 2),
                         r["texts"], r["truth"]) for r in rows if r["err"] is None or r["err"] > 0.01][:30]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["axes", "cal"])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    fn = eval_axes if a.stage == "axes" else eval_calibration
    res = fn(Path(a.truth), a.limit, a.v)
    for k, v in res.items():
        if k == "worst":
            print("worst:")
            for w in v:
                print("   ", w)
        else:
            print(f"{k:>22}: {v}")


if __name__ == "__main__":
    main()
