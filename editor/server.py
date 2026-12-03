"""Editor backend.

    .venv/bin/python -m editor            # http://127.0.0.1:8770

Flow: upload a PDF or image -> (PDF) pick a page -> drag a box round the
figure -> digitize -> correct in the browser -> export CSV / project JSON.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from digitizer.pipeline import digitize

from .project import Store, refresh, to_csv

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 60 * 1024 * 1024
PDF_DPI = 150  # page render for cropping and digitizing (best of 100-300 on PK PDFs, 2026-12-03)
MAX_PX = 40_000_000  # refuse absurd images (decompression bombs)
Image.MAX_IMAGE_PIXELS = MAX_PX


class DigitizeReq(BaseModel):
    page: int = 0
    crop: list[float] | None = None  # x0, y0, x1, y1 in page-image pixels


def create_app(root: str | Path | None = None) -> FastAPI:
    store = Store(root or os.environ.get("PLOTDIG_PROJECTS", Path(__file__).resolve().parent.parent / "projects"))
    app = FastAPI(title="plot-digitizer editor")

    def _dir(pid):
        try:
            return store.dir(pid)
        except KeyError:
            raise HTTPException(404, "no such project")

    def _page_image(pid: str, page: int) -> Image.Image:
        d = _dir(pid)
        cache = d / f"page_{page}.png"
        if cache.exists():
            return Image.open(cache)
        src = store.source(pid)
        if src.suffix == ".pdf":
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(src))
            if not 0 <= page < len(pdf):
                raise HTTPException(404, "no such page")
            img = pdf[page].render(scale=PDF_DPI / 72).to_pil().convert("RGB")
        else:
            if page != 0:
                raise HTTPException(404, "no such page")
            img = Image.open(src)
            img.load()
            img = _flatten(img)
        img.save(cache)
        return img

    @app.get("/", response_class=HTMLResponse)
    def index():
        html = (STATIC / "index.html").read_text()
        for f in ("editor.css", "editor.js"):  # cache-bust assets on every change
            html = html.replace(f"/static/{f}", f"/static/{f}?v={int((STATIC / f).stat().st_mtime)}")
        return html

    @app.get("/api/projects")
    def list_projects():
        return store.list()

    @app.post("/api/projects")
    async def upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "file too large (60 MB max)")
        try:
            pid, src = store.create(file.filename or "upload.png", data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        try:
            pages = _count_pages(src)
        except Exception as e:  # unreadable file: remove it again
            for f in src.parent.iterdir():
                f.unlink()
            src.parent.rmdir()
            raise HTTPException(400, f"could not read file: {e}")
        return {"id": pid, "pages": pages, "name": file.filename}

    @app.post("/api/examples/{name}")
    def example(name: str):
        """Start a project from a bundled example figure, digitized right away."""
        src = STATIC / "examples" / f"{name}.png"
        if not name.replace("_", "").isalnum() or not src.exists():
            raise HTTPException(404, "no such example")
        pid, _ = store.create(f"example_{name}.png", src.read_bytes())
        return {"id": pid, "figure": run_digitize(pid, DigitizeReq(page=0))}

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        _dir(pid)
        meta = store.meta(pid)
        meta["pages"] = _count_pages(store.source(pid))
        return {"meta": meta, "figure": store.load(pid)}

    @app.get("/api/projects/{pid}/page/{page}.png")
    def page_png(pid: str, page: int):
        _page_image(pid, page)
        return FileResponse(_dir(pid) / f"page_{page}.png", media_type="image/png")

    @app.post("/api/projects/{pid}/digitize")
    def run_digitize(pid: str, req: DigitizeReq):
        d = _dir(pid)
        img = _page_image(pid, req.page)
        W, H = img.size
        box = (0, 0, W, H)
        if req.crop:
            x0, y0, x1, y1 = req.crop
            box = (int(max(0, min(x0, x1))), int(max(0, min(y0, y1))),
                   int(min(W, max(x0, x1) + 0.999)), int(min(H, max(y0, y1) + 0.999)))
            if box[2] - box[0] < 40 or box[3] - box[1] < 40:
                raise HTTPException(400, "crop is too small")
        img.crop(box).save(d / "figure.png")
        t0 = time.time()
        fig = digitize(d / "figure.png", partial=True)
        fig["project"] = {"page": req.page, "crop": list(box), "digitized_s": round(time.time() - t0, 2),
                          "source": store.meta(pid)["source_name"]}
        _defaults(fig)
        return store.save(pid, fig)

    @app.get("/api/projects/{pid}/figure.png")
    def figure_png(pid: str):
        p = _dir(pid) / "figure.png"
        if not p.exists():
            raise HTTPException(404, "not digitized yet")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.put("/api/projects/{pid}")
    def save(pid: str, fig: dict):
        _dir(pid)
        try:
            return store.save(pid, fig)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, f"invalid project: {e}")

    @app.get("/api/projects/{pid}/export.csv")
    def export_csv(pid: str):
        fig = store.load(pid)
        if fig is None:
            raise HTTPException(404, "not digitized yet")
        name = Path(store.meta(pid)["source_name"]).stem
        return PlainTextResponse(to_csv(fig), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{_safe(name)}.csv"'})

    @app.get("/api/projects/{pid}/export.json")
    def export_json(pid: str):
        fig = store.load(pid)
        if fig is None:
            raise HTTPException(404, "not digitized yet")
        name = Path(store.meta(pid)["source_name"]).stem
        fig.pop("diagnostics", None)
        return Response(json.dumps(fig, indent=1), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{_safe(name)}.digitizer.json"'})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _defaults(fig: dict) -> None:
    """Make a failed or partial auto result editable: guess axes from the plot area."""
    W, H = fig["image"]["width"], fig["image"]["height"]
    if not fig.get("plot_area"):
        fig["plot_area"] = [0.1 * W, 0.1 * H, 0.9 * W, 0.9 * H]
    x0, y0, x1, y1 = fig["plot_area"]
    axes = fig.get("axes") or {}
    if "x" not in axes:
        axes["x"] = {"scale": "linear", "p0": x0, "v0": 0.0, "p1": x1, "v1": 1.0, "unset": True}
    if "y" not in axes:
        axes["y"] = {"scale": "linear", "p0": y1, "v0": 0.0, "p1": y0, "v1": 1.0, "unset": True}
    fig["axes"] = axes
    for s in fig["series"]:
        s.setdefault("pixels", [])
    refresh(fig)  # values from the (partly placeholder) anchors


def _flatten(img: Image.Image) -> Image.Image:
    if img.width * img.height > MAX_PX:
        raise HTTPException(400, "image too large")
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")


def _count_pages(src: Path) -> int:
    if src.suffix == ".pdf":
        import pypdfium2 as pdfium
        return len(pdfium.PdfDocument(str(src)))
    with Image.open(src) as im:
        im.verify()
    return 1


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:80] or "figure"


app = create_app()
