"""Run the digitizer over a truth set in parallel, writing one JSON per figure."""

from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _one(args):
    img_path, out_path = args
    os.environ.setdefault("PLOTDIG_OCR_THREADS", "1")  # one process per core: no thread fights
    from digitizer.pipeline import digitize
    t0 = time.time()
    try:
        fig = digitize(img_path, timings=True, markers_only=False)  # the full benchmark; --markers scoring filters
    except Exception:  # record the crash, keep going
        fig = None
        Path(out_path).with_suffix(".err").write_text(traceback.format_exc())
    if fig is not None:
        Path(out_path).write_text(json.dumps(fig))
    return time.time() - t0


def run_digitizer(truth_dir, out_dir, limit=None, workers=None, only=None):
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tp in sorted(truth_dir.glob("fig_*.json"))[:limit]:
        if only and tp.stem not in only:
            continue
        t = json.loads(tp.read_text())
        jobs.append((str(truth_dir / t["image"]["file"]), str(out_dir / tp.name)))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    if workers > 1 and len(jobs) > 2:
        with ProcessPoolExecutor(workers) as ex:
            times = list(ex.map(_one, jobs, chunksize=2))
    else:
        times = [_one(j) for j in jobs]
    return len(jobs), (sum(times) / max(1, len(times)))
