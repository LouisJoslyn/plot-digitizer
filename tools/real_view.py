"""Digitize a real panel and draw the prediction (numbered by series) over a zoomed crop.
usage: real_view.py panel out.png [x0 y0 x1 y1 scale]"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from digitizer.pipeline import digitize
name, out = sys.argv[1], sys.argv[2]
f = digitize(ROOT / f"data/real_v1/panels/{name}.png", partial=True)
for i, s in enumerate(f["series"]):
    print(i, s["color"], len(s["pixels"]), [tuple(round(v) for v in p) for p in s["pixels"]][:40])
tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
json.dump(f, open(tmp, "w"))
from PIL import Image
W, H = Image.open(ROOT / f"data/real_v1/panels/{name}.png").size
box = sys.argv[3:7] if len(sys.argv) > 6 else ["0", "0", str(W), str(H)]
sc = sys.argv[7] if len(sys.argv) > 7 else "2"
subprocess.run([sys.executable, str(ROOT / "tools/zoom_grid.py"), str(ROOT / f"data/real_v1/panels/{name}.png"), *box, out, sc, "10", tmp], check=True)
