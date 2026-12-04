"""Locate axis lines in a figure region: the darkest long column (y axis) and row (x axis).
usage: axis_lines.py img x0 y0 x1 y1"""
import sys
import numpy as np
from PIL import Image
im = np.asarray(Image.open(sys.argv[1]).convert("L")).astype(float) / 255
x0, y0, x1, y1 = map(int, sys.argv[2:6])
sub = im[y0:y1, x0:x1]
cols = (sub < 0.8).mean(axis=0)
rows = (sub < 0.8).mean(axis=1)
print("y-axis columns:", [(x0 + i, round(float(cols[i]), 2)) for i in np.argsort(cols)[::-1][:4]])
print("x-axis rows:", [(y0 + i, round(float(rows[i]), 2)) for i in np.argsort(rows)[::-1][:4]])
