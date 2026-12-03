import json, sys
from pathlib import Path
from digitizer.axes import find_plot_area
from digitizer.image import load_rgb
from digitizer.labels import find_labels, read_labels, locate, fit_axis
d = Path(sys.argv[1])
for spec in sys.argv[2].split(","):
    s, ax = spec.split(":")
    t = json.loads((d / f"{s}.json").read_text()); tg = t["truth"]["tags"]
    img = load_rgb(d / t["image"]["file"]); a = find_plot_area(img)
    ticks = a.xticks if ax == "x" else a.yticks
    labels = find_labels(img, a, ax); read_labels(img, labels); locate(labels, ticks, ax)
    fit = fit_axis(labels, (a.x1 - a.x0) if ax == "x" else (a.y1 - a.y0))
    print(f"{s}:{ax} style={tg['style']} tick={tg['tick_dir']} dpi={tg['dpi']} scale={t['axes'][ax]['scale']}")
    print("   ticks:", [(round(k.pos, 1), k.source, k.length) for k in ticks][:14])
    print("   truth:", [(round(k['pixel'], 1), k['text']) for k in t['truth']['ticks'][ax]])
    print("   labels:", [(lb.text, lb.sup, lb.value, round(lb.pos, 1), lb.pos_source, lb.box) for lb in labels])
    print("   fit:", fit.cal, fit.n_inliers, round(fit.rms_px, 2))
