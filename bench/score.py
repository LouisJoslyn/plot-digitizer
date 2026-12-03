"""Score a digitizer's output against ground truth.

All distances are measured in *axis-fraction units*: a value's position as a
fraction of the true axis range (log space on log axes; see
calibration.axis_fraction). Error is then reported as "% of axis range", the
unit of the project's accuracy target (~1%). Distances are 2-D (x and y
fractions combined), so a point 1% off in x and 1% off in y is ~1.41% off.

Per figure:
  1. Calibration: map the true plot-area corners through the predicted axis
     calibration and compare to the true axis limits.
  2. Series matching: predicted series are paired with true series by the
     Hungarian algorithm on a symmetric mean-distance cost.
  3. Per matched pair:
     scatter -> points paired one-to-one (Hungarian); a pair within `tol`
                is a hit. recall, precision, mean/p95/max error of hits.
     line    -> the prediction is judged as the polyline it describes:
                both polylines are densified in axis-fraction space, then
                precision = share of the predicted polyline within `tol` of
                the true curve (so a straight jump across a missed bend
                fails), coverage = share of the true curve within `tol` of
                the prediction, error = distance from the predicted polyline
                to the true curve. If the line has markers, the vertices are
                also scored like scatter points ("vertex" metrics).
  Points hidden under the legend are optional (neither required nor
  penalised); anything predicted inside the legend that is not a hidden data
  point still counts as a false positive.
  4. Pass/fail against the target: every true series matched, and each one
     meeting recall/coverage >= 0.95, precision >= 0.95, mean error <= 1%.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from digitizer.calibration import AxisCal, axis_fraction
from digitizer.schema import axes_of

TOL = 0.02  # a point within 2% of axis range counts as found
TARGET_ERR = 0.01  # the accuracy target: mean error <= 1% of axis range
TARGET_RATE = 0.95  # recall / precision / coverage needed to pass
DENSIFY_STEP = 0.002  # densify polylines to 0.2% of axis range


# --------------------------------------------------------------------------
def to_frac(points, truth: dict) -> np.ndarray:
    """Data-coordinate points -> (n, 2) axis-fraction coordinates."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    lim = truth["truth"]["limits"]
    ax = truth["axes"]
    fx = axis_fraction(pts[:, 0], *lim["x"], ax["x"]["scale"])
    fy = axis_fraction(pts[:, 1], *lim["y"], ax["y"]["scale"])
    out = np.column_stack([fx, fy])
    return out[np.all(np.isfinite(out), axis=1)]


def densify(poly: np.ndarray, step: float = DENSIFY_STEP) -> np.ndarray:
    """Insert points along each segment so consecutive points are <= step apart."""
    if len(poly) < 2:
        return poly
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(L / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def _stats(err: np.ndarray) -> dict:
    if err.size == 0:
        return {"mean_err": None, "p95_err": None, "max_err": None}
    return {"mean_err": float(err.mean()), "p95_err": float(np.percentile(err, 95)), "max_err": float(err.max())}


def occluded(frac: np.ndarray, truth: dict, pad: float = 0.01) -> np.ndarray:
    """Mask of axis-fraction points hidden under the legend (not recoverable)."""
    box = truth["truth"].get("legend_box")
    if box is None or len(frac) == 0:
        return np.zeros(len(frac), bool)
    x0, y0, x1, y1 = box
    return ((frac[:, 0] >= x0 - pad) & (frac[:, 0] <= x1 + pad)
            & (frac[:, 1] >= y0 - pad) & (frac[:, 1] <= y1 + pad))


def _assign(D: np.ndarray, tol: float):
    """One-to-one pairing that first maximises the pairs within tol, then
    minimises their distance. (A plain min-sum assignment lets one far extra
    point shift a whole run of correct pairs onto their neighbours.)"""
    big = 1.0 + float(D.shape[0] + D.shape[1]) * tol
    return linear_sum_assignment(np.where(D <= tol, D, big + D))


def score_points(pred: np.ndarray, true: np.ndarray, tol: float = TOL, hidden: np.ndarray | None = None) -> dict:
    """One-to-one matching of discrete points.

    `hidden` marks true points that cannot be seen (under the legend): they
    are optional. Missing one costs nothing; a prediction that matches one is
    neither a hit nor a false positive.
    """
    if hidden is not None and hidden.any():
        n_t = len(true)
        if len(pred) and n_t:
            D = np.linalg.norm(true[:, None, :] - pred[None, :, :], axis=2)
            r, c = _assign(D, tol)
            used = c[hidden[r] & (D[r, c] <= tol)]  # predictions that found a hidden point
            pred = np.delete(pred, used, axis=0)
        true = true[~hidden]
    n_t, n_p = len(true), len(pred)
    if n_t == 0 or n_p == 0:
        return {"n_true": n_t, "n_pred": n_p, "hits": 0, "recall": 0.0 if n_t else 1.0,
                "precision": 0.0 if n_p else 1.0, "edits": max(n_t, n_p), **_stats(np.array([]))}
    D = np.linalg.norm(true[:, None, :] - pred[None, :, :], axis=2)
    r, c = _assign(D, tol)
    d = D[r, c]
    hit = d <= tol
    # Editor actions needed to fix this series: drag each paired point that is
    # off by more than tol, add each missing point, delete each extra one.
    edits = int((~hit).sum()) + abs(n_t - n_p)
    return {"n_true": n_t, "n_pred": n_p, "hits": int(hit.sum()), "edits": edits,
            "recall": float(hit.sum() / n_t), "precision": float(hit.sum() / n_p), **_stats(d[hit])}


def score_line(pred: np.ndarray, true: np.ndarray, tol: float = TOL, hidden_fn=None) -> dict:
    """Curve-to-curve comparison, robust to different sampling densities.

    hidden_fn(points) -> mask of points under the legend; those parts of the
    true curve are not required for coverage.
    """
    if len(pred) == 0 or len(true) == 0:
        return {"coverage": 0.0, "precision": 0.0, "n_pred": len(pred), **_stats(np.array([]))}
    true_d = densify(true)
    pred_d = densify(pred)
    d_pred_to_true, _ = cKDTree(true_d).query(pred_d)  # is the predicted polyline on the curve?
    d_true_to_pred, _ = cKDTree(pred_d).query(true_d)  # is every part of the curve found?
    visible = ~hidden_fn(true_d) if hidden_fn is not None else np.ones(len(true_d), bool)
    cov = float(np.mean(d_true_to_pred[visible] <= tol)) if visible.any() else 1.0
    ok = d_pred_to_true <= tol
    return {"coverage": cov, "precision": float(ok.mean()),
            "n_pred": len(pred), **_stats(d_pred_to_true[ok])}


def _series_cost(pf: np.ndarray, tf: np.ndarray, t_kind: str) -> float:
    if len(pf) == 0 or len(tf) == 0:
        return 1.0
    tt = densify(tf) if t_kind == "line" else tf
    a, _ = cKDTree(tt).query(pf)
    b, _ = cKDTree(pf).query(tt)
    return float(min(1.0, 0.5 * (np.mean(a) + np.mean(b))))


def score_calibration(pred_fig: dict, truth: dict) -> dict | None:
    cal = axes_of(pred_fig)
    if cal is None:
        return None
    t = truth["axes"]
    lim = truth["truth"]["limits"]
    errs = {}
    for name, pc, tkey in (("x", cal[0], "x"), ("y", cal[1], "y")):
        tc = AxisCal.from_dict(t[tkey])
        if pc.scale != tc.scale:
            errs[name] = 1.0
            continue
        ends = np.array([tc.p0, tc.p1])
        f = axis_fraction(pc.to_data(ends), *lim[name], tc.scale)
        e = np.abs(f - np.array([0.0, 1.0]))
        errs[name] = float(np.nanmax(e)) if np.all(np.isfinite(e)) else 1.0
    return {"x_err": errs["x"], "y_err": errs["y"], "scale_ok": all(
        cal[i].scale == t[k]["scale"] for i, k in enumerate("xy"))}


def score_errbars(pred_s: dict, true_s: dict, truth: dict, tol: float = TOL) -> dict | None:
    """Error-bar ends of matched vertices. A true bar end counts when it is
    visibly away from its point (>= 0.5% of the axis); it is found when the
    predicted end of the same vertex is within tol. Spurious predicted ends
    (where the truth has no bar) are counted separately."""
    if "yerr" not in true_s:
        return None
    lim, sc = truth["truth"]["limits"]["y"], truth["axes"]["y"]["scale"]
    yf = lambda v: axis_fraction(np.asarray(v, float), *lim, sc)  # noqa: E731
    tp = to_frac(true_s["points"], truth)
    pp = to_frac(pred_s["points"], truth) if pred_s.get("points") else np.zeros((0, 2))
    if len(tp) != len(true_s["points"]) or not len(pp):
        return {"n": 0, "found": 0, "spurious": 0, "errs": []}
    D = np.linalg.norm(tp[:, None] - pp[None], axis=2)
    r, c = _assign(D, tol)
    pe = pred_s.get("yerr") or [[None, None]] * len(pred_s["points"])
    # a bar end hidden behind its marker cannot be seen: count only ends
    # reaching past the marker's edge
    ycal = AxisCal.from_dict(truth["axes"]["y"])
    st = true_s.get("style", {})
    ms_px = (st.get("marker_size") or 0) * truth["truth"]["tags"].get("dpi", 72) / 72
    n = found = spur = 0
    errs = []
    for i, j in zip(r, c):
        if D[i, j] > tol:
            continue
        y = yf(true_s["points"][i][1])
        for k in (0, 1):  # low, high
            tv = true_s["yerr"][i][k]
            pv = pe[j][k] if j < len(pe) else None
            has = tv is not None and np.isfinite(yf(tv)) and abs(yf(tv) - y) >= 0.005
            if has and st.get("marker"):
                bar_px = abs(float(ycal.to_pixel(tv)) - float(ycal.to_pixel(true_s["points"][i][1])))
                has = bar_px > 0.5 * ms_px + 1.5
            if has:
                n += 1
                if pv is not None and np.isfinite(yf(pv)) and abs(yf(pv) - yf(tv)) <= tol:
                    found += 1
                    errs.append(float(abs(yf(pv) - yf(tv))))
            elif pv is not None and np.isfinite(yf(pv)) and abs(yf(pv) - y) >= 0.01:
                spur += 1
    return {"n": n, "found": found, "spurious": spur, "errs": errs}


# --------------------------------------------------------------------------
def score_figure(pred_fig: dict | None, truth: dict, tol: float = TOL) -> dict:
    t_series = truth["series"]
    res = {"figure": Path(truth["image"]["file"]).stem, "tags": truth["truth"]["tags"],
           "calibration": None, "series": [], "n_pred_series": 0, "unmatched_pred_series": 0}
    if pred_fig is None:
        res["series"] = [{"truth": s["name"], "matched": None, "kind": s["kind"]} for s in t_series]
        res["passed"] = False
        res["missing"] = True
        return res

    res["calibration"] = score_calibration(pred_fig, truth)
    p_series = pred_fig.get("series", [])
    res["n_pred_series"] = len(p_series)
    tf = [to_frac(s["points"], truth) for s in t_series]
    pf = [to_frac(s["points"], truth) for s in p_series]

    pairs = {}
    if p_series:
        C = np.array([[_series_cost(p, t, ts["kind"]) for p in pf] for t, ts in zip(tf, t_series)])
        rows, cols = linear_sum_assignment(C)
        pairs = {r: c for r, c in zip(rows, cols) if C[r, c] < 0.25}
    res["unmatched_pred_series"] = len(p_series) - len(pairs)

    passed = True
    for i, ts in enumerate(t_series):
        entry = {"truth": ts["name"], "kind": ts["kind"], "markers": ts.get("markers", False)}
        if i not in pairs:
            entry["matched"] = None
            entry["n_true"] = len(ts["points"])
            passed = False
            res["series"].append(entry)
            continue
        j = pairs[i]
        entry["matched"] = p_series[j].get("name", f"#{j}")
        hidden = occluded(tf[i], truth)
        if ts["kind"] == "scatter":
            m = score_points(pf[j], tf[i], tol, hidden)
            ok = m["recall"] >= TARGET_RATE and m["precision"] >= TARGET_RATE
        else:
            m = score_line(pf[j], tf[i], tol, hidden_fn=lambda q: occluded(q, truth))
            ok = m["coverage"] >= TARGET_RATE and m["precision"] >= TARGET_RATE
            if ts.get("markers"):
                m["vertex"] = score_points(pf[j], tf[i], tol, hidden)
            eb = score_errbars(p_series[j], ts, truth, tol)
            if eb is not None:
                m["errbars"] = eb
        entry["n_hidden"] = int(hidden.sum())
        ok = ok and m["mean_err"] is not None and m["mean_err"] <= TARGET_ERR
        entry.update(m)
        entry["passed"] = bool(ok)
        passed &= ok
        res["series"].append(entry)
    res["passed"] = bool(passed and res["unmatched_pred_series"] == 0)
    return res


def markers_view(fig: dict | None) -> dict | None:
    """The observed data only: every series drawn with markers, as a scatter
    of its marker positions. Plain lines (model fits) and error bars dropped.
    Applies to truth and predictions alike (a prediction's line-with-markers
    vertices are its marker centres)."""
    if fig is None:
        return None
    keep = [dict(s, kind="scatter", markers=True) for s in fig.get("series", [])
            if s.get("markers") or s.get("kind") == "scatter"]
    for s in keep:
        s.pop("yerr", None)
        s.pop("yerr_pixels", None)
    return dict(fig, series=keep)


def score_dir(truth_dir: str | Path, pred_dir: str | Path, tol: float = TOL,
              markers: bool = False) -> list[dict]:
    """markers=True: the markers-only score (observed data). Figures without
    any marker series are left out."""
    truth_dir, pred_dir = Path(truth_dir), Path(pred_dir)
    results = []
    for tp in sorted(truth_dir.glob("fig_*.json")):
        truth = json.loads(tp.read_text())
        pp = pred_dir / tp.name
        pred = json.loads(pp.read_text()) if pp.exists() else None
        if markers:
            truth, pred = markers_view(truth), markers_view(pred)
            if not truth["series"]:
                continue
        results.append(score_figure(pred, truth, tol))
    return results


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def _series_rows(results):
    for r in results:
        for s in r["series"]:
            yield r, s


def summarize(results: list[dict], group_by: tuple[str, ...] = ("difficulty",)) -> dict:
    def block(rs):
        srs = [s for _, s in _series_rows(rs)]
        matched = [s for s in srs if s.get("matched")]
        sc = [s for s in matched if s["kind"] == "scatter"]
        ln = [s for s in matched if s["kind"] == "line"]
        errs = [s["mean_err"] for s in matched if s.get("mean_err") is not None]
        cal = [max(r["calibration"]["x_err"], r["calibration"]["y_err"]) for r in rs if r.get("calibration")]
        med = lambda v: float(np.median(v)) if v else None  # noqa: E731
        edits = []
        for r in rs:  # per-figure point edits (scatter series + line vertices)
            e = 0
            for s in r["series"]:
                if s.get("kind") == "scatter":
                    e += s["edits"] if s.get("matched") else s.get("n_true", 0)
                elif s.get("vertex"):
                    e += s["vertex"]["edits"]
            edits.append(e)
        eb = [s["errbars"] for s in matched if s.get("errbars")]
        eb_n = sum(e["n"] for e in eb)
        eb_err = [x for e in eb for x in e["errs"]]
        return {
            "errbar_recall": (sum(e["found"] for e in eb) / eb_n) if eb_n else None,
            "errbar_err_pct": (100 * float(np.median(eb_err))) if eb_err else None,
            "figures": len(rs),
            "mean_edits": float(np.mean(edits)) if edits else None,
            "zero_edit_rate": float(np.mean([e == 0 for e in edits])) if edits else None,
            "pass_rate": float(np.mean([r["passed"] for r in rs])) if rs else None,
            "series_found": len(matched) / len(srs) if srs else None,
            "scatter_recall": med([s["recall"] for s in sc]),
            "scatter_precision": med([s["precision"] for s in sc]),
            "line_coverage": med([s["coverage"] for s in ln]),
            "line_precision": med([s["precision"] for s in ln]),
            "median_err_pct": None if not errs else 100 * med(errs),
            "median_cal_err_pct": None if not cal else 100 * med(cal),
        }

    out = {"overall": block(results)}
    for key in group_by:
        groups: dict = {}
        for r in results:
            v = r["tags"].get(key)
            v = ",".join(v) if isinstance(v, list) else str(v)
            groups.setdefault(v, []).append(r)
        out[key] = {k: block(v) for k, v in sorted(groups.items())}
    return out


def format_summary(summary: dict) -> str:
    cols = [("figures", "n", "{:d}"), ("pass_rate", "pass", "{:.0%}"), ("series_found", "found", "{:.0%}"),
            ("mean_edits", "edits", "{:.2f}"),
            ("scatter_recall", "sc.rec", "{:.2f}"), ("scatter_precision", "sc.prec", "{:.2f}"),
            ("line_coverage", "ln.cov", "{:.2f}"), ("line_precision", "ln.prec", "{:.2f}"),
            ("median_err_pct", "err%", "{:.2f}"), ("median_cal_err_pct", "cal%", "{:.2f}"),
            ("errbar_recall", "eb.rec", "{:.2f}"), ("errbar_err_pct", "eb.err%", "{:.2f}")]
    head = f"{'group':<26}" + "".join(f"{c[1]:>9}" for c in cols)
    lines = [head, "-" * len(head)]

    def row(name, b):
        cells = []
        for k, _, fmt in cols:
            v = b.get(k)
            cells.append(f"{'-' if v is None else fmt.format(v):>9}")
        return f"{name:<26}" + "".join(cells)

    lines.append(row("overall", summary["overall"]))
    for key, groups in summary.items():
        if key == "overall":
            continue
        lines.append(f"[{key}]")
        for g, b in groups.items():
            lines.append(row("  " + g, b))
    return "\n".join(lines)
