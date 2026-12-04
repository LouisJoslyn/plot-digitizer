"""Crop an image region, enlarge it and draw a labelled pixel grid (for hand truth).
usage: zoom_grid.py img x0 y0 x1 y1 out.png [scale] [step] [truth.json]"""
import json, sys
from PIL import Image, ImageDraw
img = Image.open(sys.argv[1]).convert("RGB")
x0, y0, x1, y1 = map(int, sys.argv[2:6]); out = sys.argv[6]
s = int(sys.argv[7]) if len(sys.argv) > 7 else 4
step = int(sys.argv[8]) if len(sys.argv) > 8 else 10
im = img.crop((x0, y0, x1, y1)).resize(((x1 - x0) * s, (y1 - y0) * s), Image.NEAREST)
d = ImageDraw.Draw(im)
for x in range((x0 // step + 1) * step, x1, step):
    X = (x - x0) * s; d.line([(X, 0), (X, im.height)], fill=(0, 170, 255) if x % 50 else (255, 0, 200), width=1)
    d.text((X + 2, 2), str(x), fill=(0, 120, 255))
for y in range((y0 // step + 1) * step, y1, step):
    Y = (y - y0) * s; d.line([(0, Y), (im.width, Y)], fill=(0, 170, 255) if y % 50 else (255, 0, 200), width=1)
    d.text((2, Y + 2), str(y), fill=(0, 120, 255))
if len(sys.argv) > 9:
    pal = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (128, 128, 0), (0, 0, 128)]
    T = json.load(open(sys.argv[9]))
    for k, S in enumerate(T["series"]):
        for px, py in S["pixels"]:
            X, Y = (px - x0) * s, (py - y0) * s
            d.ellipse([X - 5, Y - 5, X + 5, Y + 5], outline=(255, 255, 255), width=3)
            d.ellipse([X - 4, Y - 4, X + 4, Y + 4], outline=pal[k % 9], width=2)
            d.rectangle([X + 5, Y - 13, X + 13, Y - 2], fill=(255, 255, 255))
            d.text((X + 6, Y - 13), str(k), fill=pal[k % 9])
im.save(out)
