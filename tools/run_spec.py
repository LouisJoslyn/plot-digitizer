"""Digitize figures panel by panel from a structure spec, with review overlays.

usage: run_spec.py spec.json [panel-id ...]

spec.json:
{"figures": [{"id": "f1", "file": "data/real_v2/1.jpg", "panels": [
   {"id": "A", "crop": [x0, y0, x1, y1],                      # figure pixels
    "series": [{"name": "0.8 mg/kg (n=4)", "symbol": [x, y], "r": 7}, ...],
                                       # legend title + its legend symbol's centre (figure
                                       # pixels; may be in another panel); or "color": "#rrggbb"
                                       # and "like": "<name>" to borrow a symbol
    "axes": {"x": [p0, v0, p1, v1, "linear"], "y": [...]},     # optional, panel pixels
    "fix": {"add": {"<name>": [[x, y], ...]}, "del": [[x, y], ...],
            "move": [[[x, y], [x2, y2]], ...], "set": {"<name>": [[x, y], ...]}}  # panel pixels
   }]}]}

Writes reports/spec_runs/<fig>_<panel>.{png,json,_ov.png}: the panel crop, the
digitization (after fixes) and an overlay. Prints per panel the automatic
result and how many points the fixes touched."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from digitizer.calibration import AxisCal  # noqa: E402
from digitizer.image import load_rgb  # noqa: E402
from digitizer.pipeline import digitize  # noqa: E402
from digitizer.snap import marker_diameter, refine_clicks, snap_columns  # noqa: E402

OUT = ROOT / "reports/spec_runs"
PAL = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
       (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40), (128, 0, 0), (0, 128, 128)]


def symbol_hint(fig: np.ndarray, s: dict, by_name: dict) -> dict:
    """Legend symbol patch and colour (its inked core) for one series."""
    if "like" in s:
        h = dict(by_name[s["like"]])
        h["name"] = s["name"]
        if "color" in s:
            h["color"] = np.array([int(s["color"][i:i + 2], 16) / 255 for i in (1, 3, 5)])
        return h
    x, y = s["symbol"]
    r = s.get("r", 8)
    H, W = fig.shape[:2]
    # refine the given (rough) position to the centre of the symbol: the
    # inked blob nearest to it within 2.5 r
    from scipy import ndimage as ndi
    R = int(2.5 * r)
    ya, xa = max(0, int(y) - R), max(0, int(x) - R)
    sub = fig[ya:int(y) + R + 1, xa:int(x) + R + 1]
    ink = (1 - sub.min(axis=2)) + (sub.max(axis=2) - sub.min(axis=2)) > 0.3
    ink = ndi.binary_opening(ink, structure=np.ones((2, 2)))
    lab, n = ndi.label(ink)
    if n:
        cents = ndi.center_of_mass(ink, lab, range(1, n + 1))
        sizes = ndi.sum(ink, lab, range(1, n + 1))
        best = min(range(n), key=lambda i: np.hypot(cents[i][1] + xa - x, cents[i][0] + ya - y) - 0.05 * sizes[i])
        y, x = cents[best][0] + ya + 0.5, cents[best][1] + xa + 0.5
    patch = fig[max(0, int(y - r)):min(H, int(y + r + 1)), max(0, int(x - r)):min(W, int(x + r + 1))].astype(np.float32)
    if "color" in s:
        col = np.array([int(s["color"][i:i + 2], 16) / 255 for i in (1, 3, 5)])
    else:
        ink = 1 - patch.min(axis=2)
        sat = patch.max(axis=2) - patch.min(axis=2)
        px = patch.reshape(-1, 3)
        w = (ink + 2 * sat).ravel()
        sel = w >= np.percentile(w, 85)
        col = np.median(px[sel], axis=0)
    return {"name": s["name"], "color": col, "patch": patch}


def apply_fix(fig: dict, fix: dict, tol: float = 4.0) -> int:
    """Apply review corrections (panel pixels); returns points touched."""
    n = 0
    byname = {s["name"]: s for s in fig["series"]}
    for name, pts in fix.get("set", {}).items():
        s = byname.get(name)
        if s is None:
            s = {"name": name, "kind": "scatter", "markers": True, "color": "#000000", "pixels": []}
            fig["series"].append(s); byname[name] = s
        n += len(pts) + len(s["pixels"])
        s["pixels"] = [list(map(float, p)) for p in pts]
    for p in fix.get("del", []):
        for s in fig["series"]:
            P = np.asarray(s["pixels"], float).reshape(-1, 2)
            if len(P):
                d = np.hypot(*(P - p).T)
                k = int(np.argmin(d))
                if d[k] <= tol:
                    s["pixels"].pop(k); n += 1
                    break
    for a, b in fix.get("move", []):
        for s in fig["series"]:
            P = np.asarray(s["pixels"], float).reshape(-1, 2)
            if len(P):
                d = np.hypot(*(P - a).T)
                k = int(np.argmin(d))
                if d[k] <= tol:
                    s["pixels"][k] = list(map(float, b)); n += 1
                    break
    for name, pts in fix.get("add", {}).items():
        s = byname.get(name)
        if s is None:
            s = {"name": name, "kind": "scatter", "markers": True, "color": "#000000", "pixels": []}
            fig["series"].append(s); byname[name] = s
        s["pixels"] += [list(map(float, p)) for p in pts]; n += len(pts)
    for name, other in fix.get("reassign", {}).items():  # "<from name>@x,y": "<to name>"
        pass
    return n


def finish(fig: dict) -> None:
    """Sort points, recompute data values."""
    ax = fig.get("axes") or {}
    cx = AxisCal.from_dict(ax["x"]) if "x" in ax else None
    cy = AxisCal.from_dict(ax["y"]) if "y" in ax else None
    for s in fig["series"]:
        P = np.asarray(s["pixels"], float).reshape(-1, 2)
        P = P[np.argsort(P[:, 0], kind="stable")]
        s["pixels"] = P.tolist()
        if cx is not None and cy is not None:
            s["points"] = np.column_stack([cx.to_data(P[:, 0]), cy.to_data(P[:, 1])]).tolist()
        else:
            s["points"] = [[None, None]] * len(P)
    fig["series"] = [s for s in fig["series"] if s["pixels"]]


def overlay(img_path: Path, fig: dict, out: Path, scale: int = 3) -> None:
    im = Image.open(img_path).convert("RGB")
    im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    pad = 18 * (len(fig["series"]) + 1)
    canvas = Image.new("RGB", (im.width, im.height + pad), "white")
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    for k, s in enumerate(fig["series"]):
        c = PAL[k % len(PAL)]
        for x, y in s["pixels"]:
            X, Y = x * scale, y * scale
            d.ellipse([X - 6, Y - 6, X + 6, Y + 6], outline=(255, 255, 255), width=4)
            d.ellipse([X - 5, Y - 5, X + 5, Y + 5], outline=c, width=2)
            d.rectangle([X + 6, Y - 13, X + 14, Y - 2], fill=(255, 255, 255))
            d.text((X + 7, Y - 13), str(k), fill=c)
        d.text((6, im.height + 4 + 18 * k), f"{k}: {s['name']}  ({len(s['pixels'])})", fill=c)
    ax = fig.get("axes") or {}
    d.text((6, im.height + 4 + 18 * len(fig["series"])),
           "axes " + " ".join(f"{a}:{ax[a]['scale']} {ax[a]['v0']:.4g}@{ax[a]['p0']:.1f} {ax[a]['v1']:.4g}@{ax[a]['p1']:.1f}"
                              for a in ("x", "y") if a in ax), fill=(0, 0, 0))
    canvas.save(out)


def run(spec_path: str, only: set[str]) -> None:
    spec = json.loads(Path(spec_path).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for f in spec["figures"]:
        fig_img = load_rgb(ROOT / f["file"])
        raw = Image.open(ROOT / f["file"]).convert("RGB")
        for p in f["panels"]:
            pid = f"{f['id']}_{p['id']}"
            if only and pid not in only and f["id"] not in only:
                continue
            x0, y0, x1, y1 = p.get("crop", [0, 0, raw.width, raw.height])
            panel_png = OUT / f"{pid}.png"
            raw.crop((x0, y0, x1, y1)).save(panel_png)
            hints, by_name = [], {}
            for s in p["series"]:
                h = symbol_hint(fig_img, s, by_name)
                by_name[s["name"]] = h
                hints.append(h)
            axes = None
            if "axes" in p:
                axes = {a: {"scale": sc, "p0": p0, "v0": v0, "p1": p1, "v1": v1}
                        for a, (p0, v0, p1, v1, sc) in p["axes"].items()}
            fig = digitize(panel_png, partial=True, hints=hints, area_box=p.get("area"), axes=axes)
            if p.get("times", "auto") == "auto" and len({tuple(np.round(h["color"], 1)) for h in hints}) == len(hints) and fig.get("axes") and "x" in fig["axes"] and fig["series"]:
                # sampling times from the columns the markers of all series stand in
                X = np.sort(np.concatenate([np.asarray(s["pixels"], float).reshape(-1, 2)[:, 0] for s in fig["series"]]))
                d0 = float(np.median([marker_diameter(h["patch"], np.ones(3), h["color"]) for h in hints])) or 6.0
                cols, cur = [], [X[0]]
                for x in X[1:]:
                    if x - cur[-1] <= 0.5 * d0:
                        cur.append(x)
                    else:
                        cols.append(cur); cur = [x]
                cols.append(cur)
                p = dict(p, times=list(AxisCal.from_dict(fig["axes"]["x"]).to_data(np.array([np.median(c) for c in cols]))))
            same_colour = len({tuple(np.round(h["color"], 1)) for h in hints}) < len(hints)
            if same_colour:
                p = dict(p); p.pop("times", None)  # one colour, told apart by shape: no colour snapping
            if "times" in p and fig.get("axes") and "x" in fig["axes"]:
                # sampling times known: read every series at each time column
                pim = load_rgb(panel_png)
                bgc = np.median(np.concatenate([pim[0], pim[-1], pim[:, 0], pim[:, -1]]), axis=0)
                cx = AxisCal.from_dict(fig["axes"]["x"])
                xs = list(cx.to_pixel(np.asarray(p["times"], float)))
                diam = p.get("diam") or float(np.median([marker_diameter(h["patch"], bgc, h["color"]) for h in hints]))
                rep = bool(p.get("replicates"))
                ys = snap_columns(pim, bgc, [h["color"] for h in hints], diam, xs, replicates=rep,
                                  patches=[h["patch"] for h in hints])
                fig["series"] = [{"name": h["name"], "kind": "scatter", "markers": True,
                                  "color": "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in np.clip(h["color"], 0, 1)),
                                  "pixels": (yk.tolist() if rep else [[x, y] for x, y in zip(xs, yk) if np.isfinite(y)])}
                                 for h, yk in zip(hints, ys)]
                fig["spec_diam"] = diam
            auto = {s["name"]: len(s["pixels"]) for s in fig["series"]}
            fix = dict(p.get("fix", {}))
            if "clicks" in fix or "set_clicks" in fix:
                # approximate positions read off the figure, snapped to the marker centre
                pim = load_rgb(panel_png)
                bgc = np.median(np.concatenate([pim[0], pim[-1], pim[:, 0], pim[:, -1]]), axis=0)
                diam = p.get("diam") or fig.get("spec_diam") or float(np.median([marker_diameter(h["patch"], bgc, h["color"]) for h in hints]))
                hc = {h["name"]: h["color"] for h in hints}
                hp = {h["name"]: h["patch"] for h in hints}
                for key, dst in (("clicks", "add"), ("set_clicks", "set")):
                    for nm, pts in fix.pop(key, {}).items():
                        fix.setdefault(dst, {})[nm] = [list(q) for q in refine_clicks(pim, bgc, np.asarray(hc[nm]), diam, pts, patch=hp[nm])]
            touched = apply_fix(fig, fix)
            finish(fig)
            fig["spec"] = {"figure": f["file"], "panel": p["id"], "crop": [x0, y0, x1, y1],
                           "auto_points": auto, "points_fixed": touched}
            (OUT / f"{pid}.json").write_text(json.dumps(fig))
            overlay(panel_png, fig, OUT / f"{pid}_ov.png")
            total = sum(len(s["pixels"]) for s in fig["series"])
            cal = "axes ok" if fig.get("axes") and len(fig["axes"]) == 2 else "AXES MISSING"
            print(f"{pid:8s} series {len(fig['series'])}/{len(p['series'])} points {total} (auto {sum(auto.values())}, "
                  f"fixed {touched}) {cal}  " + ", ".join(f"{k}:{v}" for k, v in auto.items()))


def combine_linked(spec_path: str) -> None:
    """Panels showing the same observations on linear and log axes: per
    (series, time), keep the reading with the smaller value error per pixel
    (linear: the axis step; log: value x ln(10) x decades per pixel), and
    write the combined data into both panels."""
    spec = json.loads(Path(spec_path).read_text())
    for f in spec["figures"]:
        for p in f["panels"]:
            if "linked" not in p:
                continue
            a_path, b_path = OUT / f"{f['id']}_{p['id']}.json", OUT / f"{f['id']}_{p['linked']}.json"
            if not (a_path.exists() and b_path.exists()):
                continue
            A, B = json.loads(a_path.read_text()), json.loads(b_path.read_text())
            if not (A.get("axes") and B.get("axes")):
                continue

            def err(fig, v):
                c = fig["axes"]["y"]
                if c["scale"] == "log":
                    return abs(v) * np.log(10) * abs(np.log10(c["v1"] / c["v0"]) / (c["p1"] - c["p0"]))
                return abs((c["v1"] - c["v0"]) / (c["p1"] - c["p0"]))
            comb = {}
            for fig in (A, B):
                for s in fig["series"]:
                    for (t, v) in s["points"]:
                        if t is None or v is None or not np.isfinite(v):
                            continue
                        k = (s["name"], round(t, 3))
                        e = err(fig, v)
                        if v <= 0 or v < 3 * e:
                            continue  # squashed onto the zero line of a linear view
                        if k not in comb or e < comb[k][1]:
                            comb[k] = ((t, v), e)
            names = [s["name"] for s in B["series"]] + [s["name"] for s in A["series"] if s["name"] not in [q["name"] for q in B["series"]]]
            for fig, path, png in ((A, a_path, OUT / f"{f['id']}_{p['id']}.png"), (B, b_path, OUT / f"{f['id']}_{p['linked']}.png")):
                cx, cy = AxisCal.from_dict(fig["axes"]["x"]), AxisCal.from_dict(fig["axes"]["y"])
                old = {s["name"]: s for s in fig["series"]}
                ser = []
                for nm in names:
                    pts = sorted(v[0] for k, v in comb.items() if k[0] == nm)
                    if not pts:
                        continue
                    P = np.array(pts, float)
                    base = old.get(nm, next(iter(old.values())))
                    ser.append(dict(base, name=nm, points=P.tolist(),
                                    pixels=np.column_stack([cx.to_pixel(P[:, 0]), cy.to_pixel(P[:, 1])]).tolist()))
                fig["series"] = ser
                fig["linked_with"] = p["linked"] if fig is A else p["id"]
                path.write_text(json.dumps(fig))
                overlay(png, fig, path.with_name(path.stem + "_ov.png"))
            print(f"{f['id']}: combined {p['id']} + {p['linked']} ({len(comb)} points)")


if __name__ == "__main__":
    run(sys.argv[1], set(sys.argv[2:]))
    combine_linked(sys.argv[1])
