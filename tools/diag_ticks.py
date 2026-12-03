import json, sys
from pathlib import Path
import numpy as np
from digitizer.axes import find_plot_area
from digitizer.image import load_rgb
d = Path(sys.argv[1])
for s in sys.argv[2].split(","):
    t = json.loads((d / f"{s}.json").read_text()); tg = t["truth"]["tags"]
    a = find_plot_area(load_rgb(d / t["image"]["file"]))
    pa = np.round(t["plot_area"], 1).tolist()
    print(f"{s} {tg['style']:<24} tick={tg['tick_dir']:<5} dpi={tg['dpi']} jpg={tg['jpeg_quality']} minor={tg['minor_ticks']} despine={tg['despine']} grid={tg['grid']}")
    if a is None:
        print("   AREA FAIL; truth", pa); continue
    print(f"   area {a.style}: {np.round(a.box,1).tolist()}  truth {pa}")
    for ax, det in (("x", a.xticks), ("y", a.yticks)):
        tp = [round(k['pixel'], 1) for k in t['truth']['ticks'][ax]]
        dp = [k.pos for k in det]
        miss = [p for p in tp if not dp or min(abs(np.array(dp) - p)) > 1.5]
        src = det[0].source if det else "-"
        print(f"   {ax}: {len(det)} det via {src}; missed {len(miss)}/{len(tp)} {miss[:5]}  det={[round(p,1) for p in dp][:8]}")
