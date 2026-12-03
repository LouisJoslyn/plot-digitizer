"""Draw a figure JSON (truth or prediction) on top of its image, for eyeballing.

Plot area = green box, tick marks = blue ticks with their value, series points
= small crosses in a contrasting colour. A contact sheet tiles many overlays.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from digitizer.schema import axes_of


def draw_overlay(fig_json: dict, image_dir: Path, pred: dict | None = None) -> Image.Image:
    img = Image.open(image_dir / fig_json["image"]["file"]).convert("RGB")
    d = ImageDraw.Draw(img)
    if fig_json.get("plot_area"):
        d.rectangle(fig_json["plot_area"], outline=(0, 200, 0), width=1)
    t = fig_json.get("truth", {}).get("ticks", {})
    pa = fig_json.get("plot_area") or [0, 0, img.width, img.height]
    for tk in t.get("x", []):
        x = tk["pixel"]
        d.line([x, pa[3], x, pa[3] + 12], fill=(0, 0, 255), width=1)
        d.text((x + 2, pa[3] + 12), tk.get("text", tk["label"])[:10], fill=(0, 0, 255))
    for tk in t.get("y", []):
        y = tk["pixel"]
        d.line([pa[0] - 12, y, pa[0], y], fill=(0, 0, 255), width=1)

    def crosses(fj, color, r):
        cal = axes_of(fj)
        for s in fj["series"]:
            if not s["points"]:
                continue
            xs = cal[0].to_pixel([p[0] for p in s["points"]])
            ys = cal[1].to_pixel([p[1] for p in s["points"]])
            step = max(1, len(xs) // 60) if s["kind"] == "line" and len(xs) > 100 else 1
            for x, y in list(zip(xs, ys))[::step]:
                d.line([x - r, y, x + r, y], fill=color)
                d.line([x, y - r, x, y + r], fill=color)

    crosses(fig_json, (255, 0, 255), 3)
    if pred is not None:
        crosses(pred, (255, 140, 0), 5)
    return img


def contact_sheet(truth_dir: str | Path, out: str | Path, stems=None, cols=3, tile_w=600) -> Path:
    truth_dir = Path(truth_dir)
    files = sorted(truth_dir.glob("fig_*.json"))
    if stems:
        files = [f for f in files if f.stem in stems]
    tiles = []
    for f in files:
        fj = json.loads(f.read_text())
        im = draw_overlay(fj, truth_dir)
        im = im.resize((tile_w, int(im.height * tile_w / im.width)))
        ImageDraw.Draw(im).text((4, 4), f.stem + " " + fj["truth"]["tags"]["difficulty"], fill=(255, 0, 0))
        tiles.append(im)
    rows = (len(tiles) + cols - 1) // cols
    h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * tile_w, rows * h), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tile_w, (i // cols) * h))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
