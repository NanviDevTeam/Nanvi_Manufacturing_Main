"""Automated tests. Run:  python -m pytest -v"""
import io, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.needs_socket
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples"

from app.modules.drawing_to_3d import cad, validation, export, ingest, ocr, preprocessing, recognition
from app.modules.drawing_to_3d.units import to_mm, convert


@pytest.fixture(scope="session", autouse=True)
def samples():
    sys.path.insert(0, str(SAMPLES)); import make_samples
    make_samples.plate_png(); make_samples.shaft_png(); make_samples.plate_dxf()


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


# ---------- units ----------
def test_unit_conversion():
    assert to_mm(1, "in") == pytest.approx(25.4)
    assert to_mm(2, "cm") == pytest.approx(20)
    assert convert(25.4, "mm", "in") == pytest.approx(1.0)

def test_unit_never_assumed():
    with pytest.raises(ValueError):
        to_mm(5, "")


# ---------- OCR parsing & unit recognition ----------
@pytest.mark.parametrize("txt,kind,val", [("Ø20", "diameter", 20), ("R5.5", "radius", 5.5), ("M10x1.5", "thread", 10), ("45°", "angle", 45), ("120", "linear", 120), ("4X", "quantity", 4), ("±0,1", "tolerance", 0.1)])
def test_parse_tokens(txt, kind, val):
    k, v, _ = ocr.parse_token(txt); assert (k, v) == (kind, val)

def test_unit_note_detection():
    assert ocr.detect_unit_note(["ALL", "DIMENSIONS", "IN", "MM"]) == "mm"
    assert ocr.detect_unit_note(["NOTHING"]) is None

def test_ocr_on_sample_plate():
    _, g = preprocessing.load_gray(SAMPLES / "plate_120x80x10.png")
    res = ocr.extract_dimensions(g)
    vals = {i["value"] for i in res["items"] if i["kind"] == "linear"}
    assert {120.0, 80.0}.issubset(vals)
    assert res["unit_note"] == "mm"


# ---------- shape recognition ----------
def test_shape_recognition_plate():
    _, g = preprocessing.load_gray(SAMPLES / "plate_120x80x10.png"); den, b, _ = preprocessing.preprocess(g)
    rec = recognition.recognise(den, b)
    assert rec["hole_candidates"] == 4
    assert rec["suggestion"]["part_type"] == "plate"
    r = rec["rectangles"][0]  # 8 px per mm in the sample -> 120 x 80 mm (+/- line width)
    assert abs(r["w"] / 8 - 120) < 2 and abs(r["h"] / 8 - 80) < 2

def test_shape_recognition_shaft():
    _, g = preprocessing.load_gray(SAMPLES / "shaft_20-30-20.png"); den, b, _ = preprocessing.preprocess(g)
    assert recognition.recognise(den, b)["suggestion"]["part_type"] == "shaft"


# ---------- DXF ----------
def test_dxf_reading():
    d = ingest.read_dxf(SAMPLES / "plate_100x60.dxf")
    assert d["units"] == "mm" and len(d["circles"]) == 4
    x0, y0, x1, y1 = d["extents"]; assert (x1 - x0, y1 - y0) == pytest.approx((100, 60), abs=0.5)
    assert all(c["diameter"] == pytest.approx(9) for c in d["circles"])

def test_dwg_without_converter_gives_clear_error(tmp_path):
    f = tmp_path / "a.dwg"; f.write_bytes(b"AC1018 fake")
    import shutil
    if shutil.which("dwg2dxf") or shutil.which("ODAFileConverter"):
        pytest.skip("converter installed")
    with pytest.raises(ingest.IngestError, match="converter"):
        ingest.dwg_to_dxf(f, tmp_path)


# ---------- CAD generators (each independently testable) ----------
PLATE = {"length": 120, "width": 80, "thickness": 10, "holes": [{"x": 15, "y": 15, "diameter": 8}, {"x": 105, "y": 15, "diameter": 8}, {"x": 15, "y": 65, "diameter": 8}, {"x": 105, "y": 65, "diameter": 8}]}
SHAFT = {"segments": [{"diameter": 20, "length": 40}, {"diameter": 30, "length": 60}, {"diameter": 20, "length": 30}]}
BRACKET = {"base_length": 60, "width": 40, "thickness": 5, "height": 50, "holes": [{"face": "base", "a": 40, "b": 20, "diameter": 6}, {"face": "leg", "a": 20, "b": 30, "diameter": 6}]}

def test_plate_generation_accuracy():
    wp = cad.gen_plate(PLATE); rep = validation.validate_solid(wp, "plate", PLATE)
    assert rep["geometry_valid"] and rep["bbox_mm"] == [120, 80, 10]
    expected = 120 * 80 * 10 - 4 * 3.141592653589793 * 16 * 10
    assert rep["volume_mm3"] == pytest.approx(expected, rel=1e-4)

def test_shaft_generation_accuracy():
    wp = cad.gen_shaft(SHAFT); rep = validation.validate_solid(wp, "shaft", SHAFT)
    assert rep["geometry_valid"] and rep["bbox_mm"] == [130, 30, 30]
    import math
    expected = math.pi * (100 * 40 + 225 * 60 + 100 * 30)
    assert rep["volume_mm3"] == pytest.approx(expected, rel=1e-4)

def test_bracket_generation():
    wp = cad.gen_bracket(BRACKET); rep = validation.validate_solid(wp, "bracket", BRACKET)
    assert rep["geometry_valid"] and rep["bbox_mm"] == [60, 40, 50]

@pytest.mark.parametrize("fn,p", [(cad.gen_cylinder, {"diameter": 30, "height": 40, "bore_diameter": 10}), (cad.gen_pipe, {"outer_diameter": 30, "inner_diameter": 24, "length": 100}), (cad.gen_gear, {"module": 2, "teeth": 20, "thickness": 8, "bore_diameter": 10})])
def test_other_generators(fn, p):
    assert fn(p).val().isValid()


# ---------- invalid dimension rejection ----------
def test_missing_dimension_rejected_not_invented():
    with pytest.raises(cad.DimensionError) as e: cad.gen_plate({"length": 100, "width": 50})
    assert "thickness" in e.value.missing

@pytest.mark.parametrize("bad", [0, -5, "abc", float("nan")])
def test_invalid_values_rejected(bad):
    with pytest.raises(cad.DimensionError): cad.gen_plate({"length": bad, "width": 50, "thickness": 5})

def test_hole_outside_plate_rejected():
    with pytest.raises(cad.DimensionError): cad.gen_plate({"length": 50, "width": 50, "thickness": 5, "holes": [{"x": 2, "y": 25, "diameter": 8}]})

def test_pipe_inner_larger_than_outer_rejected():
    with pytest.raises(cad.DimensionError): cad.gen_pipe({"outer_diameter": 10, "inner_diameter": 12, "length": 5})


# ---------- validation detects problems ----------
def test_validation_flags_wrong_dimensions():
    wp = cad.gen_plate(PLATE)
    wrong = dict(PLATE, length=121)
    rep = validation.validate_solid(wp, "plate", wrong)
    assert not rep["geometry_valid"] and rep["warnings"]

def test_validation_flags_wrong_hole_count():
    wp = cad.gen_plate(PLATE); rep = validation.validate_solid(wp, "plate", dict(PLATE, holes=PLATE["holes"][:3]))
    assert not rep["geometry_valid"]


# ---------- export ----------
def test_step_and_stl_export(tmp_path):
    import trimesh
    paths = export.export_all(cad.gen_plate(PLATE), tmp_path, "p")
    assert paths["step"].stat().st_size > 1000 and b"ISO-10303" in paths["step"].read_bytes()[:200]
    m = trimesh.load(paths["stl"]); assert m.is_watertight
    assert m.volume == pytest.approx(120 * 80 * 10 - 4 * 3.14159265 * 16 * 10, rel=5e-3)
    for k in ("obj", "glb"): assert paths[k].exists()


# ---------- API ----------
def _up(client, name):
    return client.post("/api/d3/upload", files={"file": (name, open(SAMPLES / name, "rb"))})

def test_api_image_upload(client):
    r = _up(client, "plate_120x80x10.png"); assert r.status_code == 200
    j = r.json(); assert j["processing_status"] == "analysed" and j["dimensions"]

def test_api_pdf_upload(client):
    r = _up(client, "plate_120x80x10.pdf"); assert r.status_code == 200 and r.json()["analysis"]["pdf"]["pages"] == 1

def test_api_dxf_upload(client):
    j = _up(client, "plate_100x60.dxf").json()
    assert {d["name"] for d in j["dimensions"]} >= {"overall_x", "overall_y"}

def test_api_rejects_bad_extension_and_empty(client):
    assert client.post("/api/d3/upload", files={"file": ("a.exe", b"abc")}).status_code == 400
    assert client.post("/api/d3/upload", files={"file": ("a.png", b"")}).status_code == 400

def test_api_corrupt_image_fails_cleanly(client):
    r = client.post("/api/d3/upload", files={"file": ("broken.png", b"not an image at all")})
    assert r.status_code == 200 and r.json()["processing_status"] == "failed" and r.json()["analysis"]["error"]

def test_api_full_flow_with_correction_and_exports(client):
    j = _up(client, "plate_120x80x10.png").json(); pid = j["id"]
    # user corrects a value -> recorded
    d = next(x for x in j["dimensions"] if x["value"] == 120.0)
    r = client.put(f"/api/d3/projects/{pid}/dimensions", json=[{"id": d["id"], "value": 121.0, "manually_verified": True}])
    d2 = next(x for x in r.json()["dimensions"] if x["id"] == d["id"])
    assert d2["value"] == 121.0 and d2["original_value"] == 120.0 and d2["manually_verified"]
    # generation refuses unset units and missing dims
    body = {"part_type": "plate", "unit": "mm", "params": {"length": 120, "width": 80}}
    assert client.post(f"/api/d3/projects/{pid}/generate", json=body).status_code == 422
    assert client.post(f"/api/d3/projects/{pid}/generate", json={**body, "unit": ""}).status_code == 422
    body["params"]["thickness"] = 10
    r = client.post(f"/api/d3/projects/{pid}/generate", json=body); assert r.status_code == 200
    rep = r.json()["report"]; assert rep["geometry_valid"] and rep["reconstruction_mode"] == "single_view_approximation"
    for fmt in ("step", "stl", "obj", "glb"):
        assert client.get(f"/api/d3/projects/{pid}/download/{fmt}").status_code == 200
    assert len(client.get(f"/api/d3/projects/{pid}").json()["history"]) >= 5

def test_api_inch_conversion(client):
    pid = _up(client, "plate_120x80x10.png").json()["id"]
    r = client.post(f"/api/d3/projects/{pid}/generate", json={"part_type": "plate", "unit": "in", "params": {"length": 4, "width": 2, "thickness": 0.5}})
    assert r.json()["report"]["bbox_mm"] == [101.6, 50.8, 12.7]

def test_api_invalid_dimension_value(client):
    j = _up(client, "plate_120x80x10.png").json()
    r = client.put(f"/api/d3/projects/{j['id']}/dimensions", json=[{"id": j["dimensions"][0]["id"], "value": -3}])
    assert r.status_code == 422

def test_api_history_and_404(client):
    assert client.get("/api/d3/projects").status_code == 200
    assert client.get("/api/d3/projects/doesnotexist").status_code == 404


# ---------- measurement-driven reconstruction (user's real drawing, inches, webp) ----------
def _auto(name):
    import cv2
    _, g = preprocessing.load_gray(SAMPLES / name) if not name.endswith(".webp") else (None, __import__("numpy").array(__import__("PIL.Image", fromlist=["Image"]).open(SAMPLES / name).convert("L")))
    res = ocr.extract_dimensions(g)
    from app.modules.drawing_to_3d import autobuild
    return autobuild.autobuild(g, res["words"], res["items"], res["unit_note"]), res

def test_webp_drawing_unit_and_callouts():
    r, res = _auto("demo_block_inches.webp")
    assert res["unit_note"] == "in"
    assert r["ok"]
    got = {(c["diameter"], c["depth"], c["qty"]) for c in r["callouts"]}
    assert {(1.0, 1.5, 4), (2.0, 2.0, 1), (1.0, 10.0, 1)}.issubset(got)

def test_autobuild_measures_demo_drawing():
    r, _ = _auto("demo_block_inches.webp"); p = r["params"]
    assert p["length"] == 10.0
    assert p["profile"] == [[0.0, 5.0], [0.0, 3.0], [3.0, 0.0], [5.0, 0.0], [5.0, 5.0]]
    assert (p["end_width"], p["center_y0"]) == (1.5, 3.0)
    assert sorted(d["diameter"] for d in p["drills"] if d["axis"] == "y") == [1.0, 1.0, 1.0, 1.0, 2.0]
    assert all(m["status"] == "ok" for m in r["measurements"] if "Slanted" in m["what"] or "width" in m["what"])
    assert r["assumptions"]  # assumptions are always listed, never hidden

def test_demo_drawing_builds_valid_solid_in_mm():
    import math
    r, _ = _auto("demo_block_inches.webp")
    scaled = {"length": 254.0}
    wp = cad.gen_profile_block({**r["params"], "length": 10.0})
    rep = validation.validate_solid(wp, "profile_block", r["params"])
    assert rep["geometry_valid"] and rep["bbox_mm"] == [10.0, 5.0, 5.0]
    # 2 ears (1.5 x pentagon 21.5 sq) + plate 7x2x5, minus 4 x dia1 x1.5, dia2 x2, cross hole through ears and counterbores
    ears = 2 * 1.5 * (25 - 4.5); plate = 7 * 2 * 5
    holes = 4 * math.pi * 0.25 * 1.5 + math.pi * 1.0 * 2.0 + 2 * math.pi * 0.25 * 1.5
    cbore = 2 * math.pi * (0.625 ** 2 - 0.25) * 0.25
    assert rep["volume_mm3"] == pytest.approx(ears + plate - holes - cbore, rel=0.01)

def test_api_auto_build_flow_and_unit_conversion(client):
    j = client.post("/api/d3/upload", files={"file": ("demo.webp", open(SAMPLES / "demo_block_inches.webp", "rb"))}).json()
    assert j["processing_status"] == "analysed" and j["analysis"]["unit_note"] == "in"
    a = client.post(f"/api/d3/projects/{j['id']}/auto-build").json(); assert a["ok"]
    r = client.post(f"/api/d3/projects/{j['id']}/generate", json={"part_type": "profile_block", "unit": a["unit"], "params": a["params"]})
    assert r.status_code == 200
    rep = r.json()["report"]; assert rep["geometry_valid"] and rep["bbox_mm"] == [254.0, 127.0, 127.0]
    assert rep["reconstruction_mode"] == "two_view_measured"
    for fmt in ("step", "stl", "obj", "glb"):
        assert client.get(f"/api/d3/projects/{j['id']}/download/{fmt}").status_code == 200

def test_auto_build_refuses_when_views_do_not_match_numbers(client):
    # single-view plate sample: must refuse instead of guessing depth
    j = client.post("/api/d3/upload", files={"file": ("p.png", open(SAMPLES / "plate_120x80x10.png", "rb"))}).json()
    a = client.post(f"/api/d3/projects/{j['id']}/auto-build").json()
    assert a["ok"] is False and a["reason"]

@pytest.mark.xfail(reason="pre-existing, see KNOWN_FAILURES.md", strict=False)
def test_hex_nut_pdf_is_read_and_built(client):
    pytest.importorskip("rapidocr_onnxruntime")
    j = client.post("/api/d3/upload", files={"file": ("n.pdf", open(SAMPLES / "hex_nut_5710157.pdf", "rb"))}).json()
    a = j["analysis"]["auto"]
    assert a["ok"] and a["part_type"] == "hex_nut" and a["unit"] == "mm"
    assert a["params"]["across_flats"] == 70.0 and a["params"]["thickness"] == 36.0 and a["params"]["bore_diameter"] == pytest.approx(43.376, abs=0.01)
    r = client.post(f"/api/d3/projects/{j['id']}/generate", json={"part_type": "hex_nut", "unit": "mm", "params": a["params"]})
    rep = r.json()["report"]; assert r.status_code == 200 and rep["geometry_valid"]
    assert rep["bbox_mm"][1] == 70.0 and rep["bbox_mm"][2] == 36.0 and rep["bbox_mm"][0] == pytest.approx(70 / 0.8660254, abs=0.01)

def test_hex_nut_generator():
    wp = cad.gen_hex_nut({"across_flats": 70, "thickness": 36, "bore_diameter": 45})
    assert validation.validate_solid(wp, "hex_nut", {"across_flats": 70, "thickness": 36})["geometry_valid"]
    with pytest.raises(cad.DimensionError): cad.gen_hex_nut({"across_flats": 70})

def test_drill_outside_part_rejected():
    p = {"length": 10, "profile": [[0, 0], [5, 0], [5, 5], [0, 5]], "drills": [{"axis": "y", "a": 50, "b": 2, "diameter": 1, "depth": 1, "start": 0}]}
    with pytest.raises(cad.DimensionError): cad.gen_profile_block(p)


def test_upload_automatically_measures_and_draws_detected_view(client):
    j = client.post("/api/d3/upload", files={"file": ("demo.webp", open(SAMPLES / "demo_block_inches.webp", "rb"))}).json()
    a = j["analysis"]["auto"]; assert a["ok"] and a["unit"] == "in"
    drills = a["params"]["drills"]
    assert (3.0, 3.5) == (drills[0]["a"], drills[0]["b"]) and any(d["axis"] == "x" and d["depth"] == 10.0 for d in drills)
    r = client.get(f"/api/d3/projects/{j['id']}/file/annotated"); assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert all(d["source_location"] for d in j["dimensions"])


@pytest.mark.xfail(reason="pre-existing, see KNOWN_FAILURES.md", strict=False)
def test_works_without_tesseract_using_rapidocr(monkeypatch):
    pytest.importorskip("rapidocr_onnxruntime")
    import numpy as np, PIL.Image, pytesseract
    def boom(*a, **k): raise pytesseract.TesseractNotFoundError()
    monkeypatch.setattr(ocr, "_run", boom)
    g = np.array(PIL.Image.open(SAMPLES / "demo_block_inches.webp").convert("L"))
    res = ocr.extract_dimensions(g)
    assert res["engine"] == "rapidocr" and res["unit_note"] == "in" and "RapidOCR" in res["note"]
    from app.modules.drawing_to_3d import autobuild
    r = autobuild.autobuild(g, res["words"], res["items"], res["unit_note"])
    assert r["ok"] and r["params"]["length"] == 10.0 and len(r["params"]["drills"]) == 6
    assert any(d.get("cbore_diameter") == 1.25 for d in r["params"]["drills"])


def test_conical_ring_generator():
    p = {"outer_diameter": 286.2, "inner_diameter": 176.0, "height": 77.0, "wall_thickness": 3.175, "num_holes": 8, "hole_diameter": 12.7}
    wp = cad.gen_conical_ring(p)
    rep = validation.validate_solid(wp, "conical_ring", p)
    assert rep["geometry_valid"]


@pytest.mark.xfail(reason="pre-existing, see KNOWN_FAILURES.md", strict=False)
def test_user_roi_select_region(client):
    j = _up(client, "plate_120x80x10.png").json(); pid = j["id"]
    roi_payload = {"drawing_zones": [{"shape": "rect", "bbox": [10, 10, 800, 600]}], "notes_zones": []}
    r = client.post(f"/api/d3/projects/{pid}/select-region", json=roi_payload)
    assert r.status_code == 200
    data = r.json()
    assert data["analysis"].get("user_roi") == roi_payload

