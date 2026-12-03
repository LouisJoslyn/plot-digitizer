"""Draw detected plot area (red) and ticks (orange) vs truth (green / blue) for figures."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
from digitizer.axes import find_plot_area
from digitizer.image import load_rgb

def sheet(truth_dir, stems, out, tile_w=600, cols=3):
    tiles = []
    for s in stems:
        t = json.loads((Path(truth_dir) / f"{s}.json").read_text())
        img = Image.open(Path(truth_dir) / t["image"]["file"]).convert("RGB")
        a = find_plot_area(load_rgb(Path(truth_dir) / t["image"]["file"]))
        d = ImageDraw.Draw(img)
        d.rectangle(t["plot_area"], outline=(0, 200, 0))
        for tk in t["truth"]["ticks"]["x"]:
            d.line([tk["pixel"], t["plot_area"][3] + 8, tk["pixel"], t["plot_area"][3] + 20], fill=(0, 0, 255))
        for tk in t["truth"]["ticks"]["y"]:
            d.line([t["plot_area"][0] - 20, tk["pixel"], t["plot_area"][0] - 8, tk["pixel"]], fill=(0, 0, 255))
        if a:
            d.rectangle(a.box, outline=(255, 0, 0))
            for tk in a.xticks:
                d.line([tk.pos, a.y1, tk.pos, a.y1 + 6], fill=(255, 140, 0), width=1)
            for tk in a.yticks:
                d.line([a.x0 - 6, tk.pos, a.x0, tk.pos], fill=(255, 140, 0), width=1)
        sc = tile_w / img.width
        img = img.resize((tile_w, int(img.height * sc)))
        ImageDraw.Draw(img).text((3, 3), f"{s} {'FAIL' if a is None else ''}", fill=(255, 0, 0))
        tiles.append(img)
    h = max(t.height for t in tiles); rows = (len(tiles) + cols - 1) // cols
    S = Image.new("RGB", (cols * tile_w, rows * h), "white")
    for i, t in enumerate(tiles):
        S.paste(t, ((i % cols) * tile_w, (i // cols) * h))
    S.save(out)

if __name__ == "__main__":
    sheet(sys.argv[1], sys.argv[3].split(","), sys.argv[2])
