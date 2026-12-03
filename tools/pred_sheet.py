"""Contact sheet: truth (magenta +) vs prediction (orange +), legend boxes (cyan)."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
from bench.overlay import draw_overlay

def sheet(truth_dir, pred_dir, stems, out, tile_w=600, cols=3):
    tiles = []
    for s in stems:
        t = json.loads((Path(truth_dir) / f"{s}.json").read_text())
        pp = Path(pred_dir) / f"{s}.json"
        p = json.loads(pp.read_text()) if pp.exists() else None
        if p and not p.get("axes"):
            p = None
        im = draw_overlay(t, Path(truth_dir), p)
        d = ImageDraw.Draw(im)
        if p:
            for b in p.get("diagnostics", {}).get("legend_boxes", []):
                d.rectangle(b, outline=(0, 200, 255))
        sc = tile_w / im.width
        im = im.resize((tile_w, int(im.height * sc)))
        n_p = len(p["series"]) if p else 0
        ImageDraw.Draw(im).text((3, 3), f"{s} truth={len(t['series'])} pred={n_p}", fill=(255, 0, 0))
        tiles.append(im)
    h = max(t.height for t in tiles); rows = (len(tiles) + cols - 1) // cols
    S = Image.new("RGB", (cols * tile_w, rows * h), "white")
    for i, t in enumerate(tiles):
        S.paste(t, ((i % cols) * tile_w, (i // cols) * h))
    S.save(out)

if __name__ == "__main__":
    sheet(sys.argv[1], sys.argv[2], sys.argv[4].split(","), sys.argv[3])
