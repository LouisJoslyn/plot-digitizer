"""Benchmark command line.

  python -m bench generate --n 300 --out data/synth_v1 [--seed 0] [--difficulty mixed]
  python -m bench baseline oracle --truth data/synth_v1 --out preds/oracle
  python -m bench baseline noisy  --truth data/synth_v1 --out preds/noisy --jitter 1.5 --drop 0.05
  python -m bench score --truth data/synth_v1 --pred preds/oracle [--by difficulty kinds xscale] [--markers]
  python -m bench sheet --truth data/synth_v1 --out reports/sheet.png [--first 9]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import baselines
from .generate import generate
from .overlay import contact_sheet
from .score import format_summary, score_dir, summarize


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--difficulty", default="mixed", choices=["mixed", "easy", "medium", "hard", "pk"])

    b = sub.add_parser("baseline")
    b.add_argument("kind", choices=["oracle", "noisy"])
    b.add_argument("--truth", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--jitter", type=float, default=1.0, help="pixel jitter (std dev)")
    b.add_argument("--drop", type=float, default=0.0)
    b.add_argument("--spurious", type=float, default=0.0)
    b.add_argument("--cal-shift", type=float, default=0.0, help="calibration anchor error, px")

    s = sub.add_parser("score")
    s.add_argument("--truth", required=True)
    s.add_argument("--pred", required=True)
    s.add_argument("--by", nargs="*", default=["difficulty", "kinds", "xscale", "yscale", "jpeg_quality"])
    s.add_argument("--save", help="write per-figure results JSON here")
    s.add_argument("--markers", action="store_true",
                   help="markers-only score: observed data points only (no lines, no error bars)")

    r = sub.add_parser("run", help="run the digitizer on every figure of a truth set")
    r.add_argument("--truth", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int)
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--only", help="comma-separated figure stems")

    c = sub.add_parser("sheet")
    c.add_argument("--truth", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--first", type=int, default=9)

    a = ap.parse_args(argv)
    if a.cmd == "generate":
        t = time.time()
        generate(a.n, a.out, a.seed, a.difficulty)
        print(f"generated {a.n} figures in {a.out} ({time.time() - t:.1f}s)")
    elif a.cmd == "baseline":
        kw = {} if a.kind == "oracle" else dict(jitter_px=a.jitter, drop=a.drop, spurious=a.spurious,
                                                cal_shift_px=a.cal_shift)
        n = baselines.run(a.kind, a.truth, a.out, a.seed, **kw)
        print(f"wrote {n} {a.kind} predictions to {a.out}")
    elif a.cmd == "score":
        res = score_dir(a.truth, a.pred, markers=a.markers)
        for r in res:  # bucket jpeg quality so the table stays readable
            q = r["tags"].get("jpeg_quality")
            r["tags"]["jpeg_quality"] = "png" if q is None else "jpeg<80" if q < 80 else "jpeg>=80"
        print(format_summary(summarize(res, tuple(a.by))))
        if a.save:
            Path(a.save).parent.mkdir(parents=True, exist_ok=True)
            Path(a.save).write_text(json.dumps(res, indent=1))
    elif a.cmd == "run":
        from .runner import run_digitizer
        n, dt = run_digitizer(a.truth, a.out, a.limit, a.workers, a.only.split(",") if a.only else None)
        print(f"digitized {n} figures into {a.out} ({dt:.2f}s per figure per worker)")
    elif a.cmd == "sheet":
        stems = sorted(p.stem for p in Path(a.truth).glob("fig_*.json"))[: a.first]
        print(contact_sheet(a.truth, a.out, stems))


if __name__ == "__main__":
    main()
