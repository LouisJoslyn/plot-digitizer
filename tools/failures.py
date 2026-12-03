"""Why do figures fail? One reason per failing figure, first match wins.

    .venv/bin/python tools/failures.py data/pk_v1 preds/pk_v21 [-v]

Reasons, in order: no output / calibration > 1% / a true series not matched /
an extra predicted series / recall or coverage < 0.95 / precision < 0.95 /
mean error > 1%.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.score import TARGET_ERR, TARGET_RATE, score_dir  # noqa: E402


def reason(r):
    if r.get("missing"):
        return "no output"
    c = r.get("calibration")
    if not c or max(c["x_err"], c["y_err"]) > 0.01:
        return "calibration"
    if any(s.get("matched") is None for s in r["series"]):
        return "series missing"
    if r["unmatched_pred_series"]:
        return "extra series"
    for s in r["series"]:
        rate = s.get("recall") if s["kind"] == "scatter" else s.get("coverage")
        if rate is not None and rate < TARGET_RATE:
            return "low recall/coverage"
    for s in r["series"]:
        if s.get("precision") is not None and s["precision"] < TARGET_RATE:
            return "low precision"
    for s in r["series"]:
        if s.get("mean_err") is not None and s["mean_err"] > TARGET_ERR:
            return "error > 1%"
    return "other"


def main(truth, pred, verbose=False):
    res = score_dir(truth, pred)
    fails = [r for r in res if not r["passed"]]
    cnt = Counter(reason(r) for r in fails)
    by = defaultdict(list)
    for r in fails:
        by[reason(r)].append(r["figure"])
    print(f"{len(res)} figures, {len(res) - len(fails)} pass ({100 * (1 - len(fails) / len(res)):.0f}%)")
    for k, n in cnt.most_common():
        print(f"  {k:22s} {n:4d}   {' '.join(by[k][:12]) if verbose else ''}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "-v" in sys.argv)
