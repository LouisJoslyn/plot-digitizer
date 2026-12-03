"""Reference "digitizers" that read the ground truth, used to check the scorer.

oracle -> returns the truth exactly; must score perfectly.
noisy  -> corrupts the truth the way a real digitizer fails, in *pixel* space:
          positional jitter, dropped points, spurious points, and a slightly
          wrong axis calibration. Scores must degrade in step with the noise.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from digitizer.calibration import AxisCal
from digitizer.schema import axes_of


def oracle(truth: dict) -> dict:
    pred = copy.deepcopy(truth)
    pred.pop("truth", None)
    for s in pred["series"]:
        s.pop("pixels", None)
        s.pop("style", None)
    return pred


def noisy(truth: dict, rng: np.random.Generator, jitter_px: float = 1.0, drop: float = 0.0,
          spurious: float = 0.0, cal_shift_px: float = 0.0) -> dict:
    pred = oracle(truth)
    tx, ty = axes_of(truth)
    # the digitizer's (imperfect) calibration: anchors shifted by a few pixels
    sh = lambda: rng.normal(0, cal_shift_px) if cal_shift_px else 0.0  # noqa: E731
    px = AxisCal(tx.scale, tx.p0 + sh(), tx.v0, tx.p1 + sh(), tx.v1)
    py = AxisCal(ty.scale, ty.p0 + sh(), ty.v0, ty.p1 + sh(), ty.v1)
    pred["axes"] = {"x": px.to_dict(), "y": py.to_dict()}
    x0, y0, x1, y1 = truth["plot_area"]

    for s, ts in zip(pred["series"], truth["series"]):
        pix = np.asarray(ts["pixels"], float)
        if s["kind"] == "scatter":
            keep = rng.random(len(pix)) >= drop
            pix = pix[keep]
            n_sp = rng.binomial(len(ts["pixels"]), spurious) if spurious else 0
            if n_sp:
                extra = np.column_stack([rng.uniform(x0, x1, n_sp), rng.uniform(y0, y1, n_sp)])
                pix = np.vstack([pix, extra])
        else:
            # a line digitizer returns its own sampling, not the true vertices
            if len(pix) > 50:
                pix = pix[:: max(1, len(pix) // 50)]
            if drop:  # drop a contiguous chunk
                n = len(pix)
                k = int(round(drop * n))
                if k:
                    st = rng.integers(0, max(1, n - k))
                    pix = np.delete(pix, np.arange(st, st + k), axis=0)
        pix = pix + rng.normal(0, jitter_px, pix.shape) if jitter_px else pix
        s["points"] = np.column_stack([px.to_data(pix[:, 0]), py.to_data(pix[:, 1])]).tolist()
    return pred


def run(kind: str, truth_dir: str | Path, out_dir: str | Path, seed: int = 0, **kw) -> int:
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = 0
    for tp in sorted(truth_dir.glob("fig_*.json")):
        truth = json.loads(tp.read_text())
        pred = oracle(truth) if kind == "oracle" else noisy(truth, rng, **kw)
        (out_dir / tp.name).write_text(json.dumps(pred))
        n += 1
    return n
