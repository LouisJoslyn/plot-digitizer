import csv
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bench.generate import generate
from editor.project import refresh, to_csv
from editor.server import create_app


@pytest.fixture(scope="module")
def fig_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("pk")
    truths = generate(2, d, seed=3, difficulty="pk", workers=1)
    return d, truths


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(tmp_path / "projects"))


def test_upload_digitize_save_export(client, fig_set):
    d, truths = fig_set
    t = truths[0]
    png = (d / t["image"]["file"]).read_bytes()
    r = client.post("/api/projects", files={"file": ("pk.png", png, "image/png")})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert r.json()["pages"] == 1

    fig = client.post(f"/api/projects/{pid}/digitize", json={"page": 0}).json()
    assert fig["series"] and all(len(s["pixels"]) == len(s["points"]) for s in fig["series"])
    assert client.get(f"/api/projects/{pid}/figure.png").status_code == 200

    # move one point 10 px down, delete another series' last point, save
    s0 = fig["series"][0]
    x0, y0 = s0["points"][0]
    s0["pixels"][0][1] += 10
    fig["series"][-1]["pixels"].pop()
    if fig["series"][-1].get("yerr_pixels"):
        fig["series"][-1]["yerr_pixels"].pop()
    saved = client.put(f"/api/projects/{pid}", json=fig).json()
    assert saved["series"][0]["points"][0][1] != pytest.approx(y0)
    assert saved["series"][0]["points"][0][0] == pytest.approx(x0)

    rows = list(csv.reader(io.StringIO(client.get(f"/api/projects/{pid}/export.csv").text)))
    assert rows[0][:3] == ["series", "x", "y"]
    assert len(rows) - 1 == sum(len(s["pixels"]) for s in saved["series"])
    proj = json.loads(client.get(f"/api/projects/{pid}/export.json").content)
    assert proj["format"] == "plot-digitizer/figure"

    listed = client.get("/api/projects").json()
    assert listed[0]["id"] == pid and listed[0]["digitized"]


def test_rejects_bad_input(client):
    assert client.post("/api/projects", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400
    assert client.post("/api/projects", files={"file": ("x.png", b"not a png", "image/png")}).status_code == 400
    assert client.get("/api/projects/../etc").status_code == 404
    assert client.get("/api/projects/abcdefabcd").status_code == 404


def test_pdf_page_crop(client, fig_set):
    d, truths = fig_set
    pdf = (d / truths[1]["image"]["file"]).with_suffix(".pdf").read_bytes()
    pid = client.post("/api/projects", files={"file": ("paper.pdf", pdf, "application/pdf")}).json()["id"]
    page = client.get(f"/api/projects/{pid}/page/0.png")
    assert page.status_code == 200 and page.content[:4] == b"\x89PNG"
    fig = client.post(f"/api/projects/{pid}/digitize", json={"page": 0, "crop": [5, 5, 10_000, 10_000]}).json()
    assert fig["project"]["crop"][:2] == [5, 5]
    assert fig["axes"]["x"] and fig["axes"]["y"]


def test_reanchoring_moves_values_not_pixels():
    fig = {"format": "plot-digitizer/figure", "version": 1, "image": {"file": "f.png", "width": 100, "height": 100},
           "axes": {"x": {"scale": "linear", "p0": 10, "v0": 0, "p1": 90, "v1": 8},
                    "y": {"scale": "log", "p0": 90, "v0": 1, "p1": 10, "v1": 100}},
           "series": [{"name": "A", "kind": "line", "pixels": [[50, 50]], "points": [],
                       "yerr_pixels": [[30, None]]}]}
    refresh(fig)
    assert np.allclose(fig["series"][0]["points"][0], [4, 10])
    assert fig["series"][0]["yerr"][0][0] is None and np.isclose(fig["series"][0]["yerr"][0][1], 10 ** 1.5)
    fig["axes"]["x"]["v1"] = 16
    refresh(fig)
    assert np.allclose(fig["series"][0]["points"][0], [8, 10])
    assert fig["series"][0]["pixels"] == [[50, 50]]
    assert "y_err_high" in to_csv(fig)


def test_example_project(client):
    r = client.post("/api/examples/pk_semilog")
    assert r.status_code == 200
    body = r.json()
    assert len(body["figure"]["series"]) == 3
    assert client.get(f"/api/projects/{body['id']}/figure.png").status_code == 200
    assert client.post("/api/examples/..%2Fsecret").status_code == 404


def test_partial_calibration_keeps_series(client, fig_set):
    """x labels cropped away: the y axis and the series survive; only the x
    anchors are left for the user (and the response is valid JSON)."""
    d, truths = fig_set
    t = truths[0]
    png = (d / t["image"]["file"]).read_bytes()
    pid = client.post("/api/projects", files={"file": ("pk.png", png, "image/png")}).json()["id"]
    y_bottom = t["plot_area"][3]
    fig = client.post(f"/api/projects/{pid}/digitize",
                      json={"page": 0, "crop": [0, 0, t["image"]["width"], y_bottom + 3]}).json()
    assert fig["axes"]["x"].get("unset") and not fig["axes"]["y"].get("unset")
    assert fig["series"] and all(len(s["pixels"]) == len(s["points"]) for s in fig["series"])
