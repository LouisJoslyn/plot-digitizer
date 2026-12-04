"""Find tick marks next to an axis line (for reading axis anchors by hand).
usage: ticks_probe.py img y|x line_pos lo hi [side]
  y: vertical axis at column line_pos; looks at columns line_pos-3..line_pos-1 (side -1) or +1..+3
  x: horizontal axis at row line_pos; looks at rows +1..+3 below (side 1) or above (-1)"""
import sys
import numpy as np
from PIL import Image
im = np.asarray(Image.open(sys.argv[1]).convert("L")).astype(float) / 255
ax, pos, lo, hi = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
side = int(sys.argv[6]) if len(sys.argv) > 6 else (-1 if ax == "y" else 1)
off = range(side * 1, side * 4, side)
prof = (np.min([im[lo:hi, pos + o] for o in off], axis=0) if ax == "y"
        else np.min([im[pos + o, lo:hi] for o in off], axis=0))
dark = prof < 0.75
runs, i = [], 0
while i < len(dark):
    if dark[i]:
        j = i
        while j + 1 < len(dark) and dark[j + 1]:
            j += 1
        w = 1 - prof[i:j + 1]
        runs.append(round(lo + i + float((w * np.arange(j - i + 1)).sum() / w.sum()) + 0.5, 1))
        i = j + 1
    else:
        i += 1
print(runs)
