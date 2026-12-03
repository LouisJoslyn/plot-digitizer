"""Contact sheet of predicted series: each series drawn in its own colour
(polyline + vertices) over the faded original. Usage:
  python tools/series_sheet.py TRUTH_DIR PRED_DIR OUT.png stem1,stem2,...
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digitizer.calibration import AxisCal  # noqa: E402

COLS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
        (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40)]


def tile(truth_dir, pred_dir, stem, tw=600):
    t = json.loads((Path(truth_dir) / f"{stem}.json").read_text())
    im = Image.open(Path(truth_dir) / t["image"]["file"]).convert("RGB")
    im = Image.blend(im, Image.new("RGB", im.size, "white"), 0.55)
    d = ImageDraw.Draw(im)
    pp = Path(pred_dir) / f"{stem}.json"
    p = json.loads(pp.read_text()) if pp.exists() else {}
    if p.get("axes"):
        cx, cy = AxisCal.from_dict(p["axes"]["x"]), AxisCal.from_dict(p["axes"]["y"])
        for k, s in enumerate(p["series"]):
            P = np.asarray(s["points"], float).reshape(-1, 2)
            px = np.column_stack([cx.to_pixel(P[:, 0]), cy.to_pixel(P[:, 1])])
            col = COLS[k % len(COLS)]
            if s["kind"] == "line" and len(px) > 1:
                d.line([tuple(q) for q in px], fill=col, width=2)
            if s["kind"] == "scatter" or s.get("markers"):
                for x, y in px:
                    d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=col, width=2)
    else:
        d.text((10, 10), "NO CALIBRATION", fill=(255, 0, 0))
    d.text((4, 4), stem, fill=(0, 0, 0))
    sc = tw / im.width
    return im.resize((tw, int(im.height * sc)))


def main(truth_dir, pred_dir, out, stems, cols=3):
    tiles = [tile(truth_dir, pred_dir, s) for s in stems.split(",")]
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * tiles[0].width, rows * th), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * t.width, (i // cols) * th))
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
