"""Calibration diagnostics for an image with no truth: plot area, ticks, labels, fit."""
import sys
from digitizer.axes import find_plot_area
from digitizer.image import load_rgb
from digitizer.labels import find_labels, read_labels, locate, fit_axis
for p in sys.argv[1:]:
    img = load_rgb(p); a = find_plot_area(img)
    print(f"== {p} {img.shape[1]}x{img.shape[0]} area=({a.x0},{a.y0},{a.x1},{a.y1})")
    if a is None:
        continue
    for ax in ("x", "y"):
        ticks = a.xticks if ax == "x" else a.yticks
        labels = find_labels(img, a, ax); read_labels(img, labels); locate(labels, ticks, ax)
        fit = fit_axis(labels, (a.x1 - a.x0) if ax == "x" else (a.y1 - a.y0))
        print(f"  {ax} ticks:", [(round(k.pos, 1), k.source) for k in ticks][:14])
        print(f"  {ax} labels:", [(lb.text, lb.value, round(lb.pos, 1) if lb.pos is not None else None) for lb in labels])
        print(f"  {ax} fit:", fit.cal, fit.n_inliers)
