"""Save each colour layer of a panel stacked under the crop (debug).
usage: layers_dbg.py panel.png out.png"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digitizer.image import load_rgb
from digitizer.axes import find_plot_area
from digitizer import series as S
p, out = sys.argv[1], sys.argv[2]
img = load_rgb(p); area = find_plot_area(img)
I, valid, xa, xb, ya, yb, legends, _, handles = S.prepare_crop(img, area, 10.0)
print("crop", xa, ya, "legends", legends, "handles", handles[0])
Ls = S.color_layers(I, area.panel_bg, valid)
tiles = [I]
for L in Ls:
    t = np.ones(I.shape, np.float32); t[L.mask] = L.color
    print(np.round(L.color, 2), int(L.mask.sum()))
    tiles.append(t)
Image.fromarray((np.vstack(tiles) * 255).astype(np.uint8)).save(out)
