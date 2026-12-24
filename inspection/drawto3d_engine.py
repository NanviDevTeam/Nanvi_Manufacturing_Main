"""Direct integration adapter connecting Nanvi's 3D pipeline to DrawTo3D core source code.

Imports DrawTo3D's exact headless conversion stack (`core.importers`, `core.analysis`,
`core.choices`, `core.chain`, `core.manual`, `core.builders.revolved`, `core.materials`,
`core.export.step`, `core.export.preview`, `core.validate.drawing_check`,
`core.validate.face_info`, `core.validate.remeasure`, `core.validate.compare_step`,
`core.annotations`, and `core.pipeline`) directly from the DrawTo3D source directory so
every single rule and calculation is identical top to bottom.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_IMPORT_LOCK = threading.Lock()
_LOADED_SOURCE_DIR: Optional[Path] = None

# Thread-safe LRU caches so DrawTo3D's expensive scan OCR + stroke trace (~23s) runs at most ONCE per file.
_CACHE_LOCK = threading.Lock()
_DOC_CACHE: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
_OPEN_SIZES_CACHE: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
_SUGGESTION_CACHE: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
_SOLID_CACHE: OrderedDict[str, tuple[Any, Any, str, Optional[str]]] = OrderedDict()  # step_path -> (solid, recipe, product_name, material)
_MAX_CACHE = 8


def _file_cache_key(drawing_path: str | Path) -> tuple[str, int, int]:
    p = Path(drawing_path).resolve()
    st = p.stat()
    return (str(p), int(st.st_size), int(st.st_mtime_ns))


def _lru_get(cache: OrderedDict, key: Any) -> Any:
    with _CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        return None


def _lru_set(cache: OrderedDict, key: Any, value: Any, max_size: int = _MAX_CACHE) -> None:
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def get_source_dir() -> Path:
    """Resolve the DrawTo3D source root directory containing the `core` package."""
    env_dir = os.getenv("DRAWTO3D_SOURCE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if (p / "core" / "pipeline.py").is_file():
            return p
        nested = p / "DrawTo3D-Windows-CAD-application-main"
        if (nested / "core" / "pipeline.py").is_file():
            return nested
        raise FileNotFoundError(f"DRAWTO3D_SOURCE_DIR does not contain core/pipeline.py: {p}")

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "DrawTo3D-Windows-CAD-application-main (3)" / "DrawTo3D-Windows-CAD-application-main",
        repo_root / "DrawTo3D-Windows-CAD-application-main (3)",
        repo_root / "DrawTo3D-Windows-CAD-application-main",
        repo_root / "drawto3d",
    ]
    for cand in candidates:
        if (cand / "core" / "pipeline.py").is_file():
            return cand
    raise FileNotFoundError(
        "DrawTo3D source directory not found. Expected 'DrawTo3D-Windows-CAD-application-main (3)/"
        "DrawTo3D-Windows-CAD-application-main/core/pipeline.py' or DRAWTO3D_SOURCE_DIR."
    )


def ensure_drawto3d_loaded() -> Path:
    """Ensure DrawTo3D's source root is on `sys.path` (at the end) without shadowing Nanvi's `app/`."""
    global _LOADED_SOURCE_DIR
    with _IMPORT_LOCK:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        # Pre-import Nanvi's `app` package before exposing DrawTo3D (which also has an `app/` GUI folder).
        if "app" not in sys.modules:
            import importlib

            importlib.import_module("app")

        src = get_source_dir()
        src_str = str(src)
        if src_str in sys.path:
            sys.path.remove(src_str)
        # Always append so Nanvi's top-level packages (`app`, `inspection`, `tools`, `tests`) win.
        sys.path.append(src_str)
        _LOADED_SOURCE_DIR = src
        return src


def is_available() -> bool:
    try:
        get_source_dir()
        return True
    except FileNotFoundError:
        return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _json_safe(value.model_dump())
    return value


def _rgb_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, int(round(c * 255)))) for c in rgb))


def list_materials() -> list[dict[str, Any]]:
    """Return all DrawTo3D materials with exact PBR appearance, reflect, wood, grooves, and density."""
    ensure_drawto3d_loaded()
    from core.materials import MATERIALS, flat_color

    out: list[dict[str, Any]] = []
    for name, mat in MATERIALS.items():
        rgb = flat_color(mat)
        out.append(
            {
                "name": name,
                "group": mat.group or "Default",
                "color": [round(float(c), 4) for c in mat.color],
                "flat_color": [round(float(c), 4) for c in rgb],
                "reflect": [round(float(c), 4) for c in mat.reflect] if mat.reflect is not None else None,
                "grooves": float(mat.grooves or 0.0),
                "wood": [[round(float(c), 4) for c in pair] for pair in mat.wood] if mat.wood is not None else None,
                "hex": _rgb_hex(rgb),
                "metallic": float(mat.metallic),
                "roughness": float(mat.roughness),
                "opacity": float(mat.opacity),
                "density": mat.density,
                "plain": bool(mat.plain),
                "is_wood": mat.wood is not None,
            }
        )
    return out


DEFAULT_MATERIAL = "Polished steel"


def resolve_material(material_name: Optional[str]):
    ensure_drawto3d_loaded()
    from core.materials import get

    return get(material_name or DEFAULT_MATERIAL)


def load_document(drawing_path: str | Path, *, use_cache: bool = True):
    """Run DrawTo3D's exact importer (PDF vector, DXF, scan PNG/JPG/TIF/BMP + OCR + trace), cached per file."""
    key = _file_cache_key(drawing_path) if use_cache else None
    if key is not None:
        cached = _lru_get(_DOC_CACHE, key)
        if cached is not None:
            return cached
    ensure_drawto3d_loaded()
    from core.importers import load_drawing

    doc = load_drawing(drawing_path)
    if key is not None:
        _lru_set(_DOC_CACHE, key, doc)
    return doc


def _cached_propose(drawing_path: str | Path, doc: Any = None):
    key = _file_cache_key(drawing_path)
    cached = _lru_get(_OPEN_SIZES_CACHE, key)
    if cached is not None:
        return cached
    ensure_drawto3d_loaded()
    from core.choices import propose

    if doc is None:
        doc = load_document(drawing_path)
    asked = propose(doc)
    _lru_set(_OPEN_SIZES_CACHE, key, asked)
    return asked


def _cached_propose_part(drawing_path: str | Path, doc: Any = None):
    key = _file_cache_key(drawing_path)
    cached = _lru_get(_SUGGESTION_CACHE, key)
    if cached is not None:
        return cached
    ensure_drawto3d_loaded()
    from core.pipeline import propose_part

    if doc is None:
        doc = load_document(drawing_path)
    suggestion = propose_part(doc)
    if suggestion is not None:
        _lru_set(_SUGGESTION_CACHE, key, suggestion)
    return suggestion


def reexport_step_with_material(step_path: str | Path, material_name: Optional[str]) -> bool:
    """Fast path: re-write colored STEP AP214 from cached solid (~50ms, zero OCR/rebuild)."""
    sp = str(Path(step_path).resolve())
    cached = _lru_get(_SOLID_CACHE, sp)
    if cached is None:
        return False
    ensure_drawto3d_loaded()
    from core.export.step import export_step

    solid, product_name, stated_material = cached
    look = resolve_material(material_name)
    export_step(solid, sp, product_name, look, stated_material)
    return True


def _serialize_title_block(tb: Any) -> Optional[dict[str, Any]]:
    if tb is None:
        return None
    if hasattr(tb, "model_dump"):
        return _json_safe(tb.model_dump())
    return None


def _serialize_open_sizes(open_sizes: Any, remembered_values: Optional[dict[str, float]] = None) -> dict[str, Any]:
    questions_out = []
    for q in open_sizes:
        questions_out.append(
            {
                "key": q.key,
                "text": q.text,
                "kind": q.kind,
                "lower": _json_safe(q.lower),
                "upper": _json_safe(q.upper),
                "allowed": q.allowed,
                "suggested": _json_safe(q.suggested),
                "why": q.why,
                "must_confirm": bool(q.must_confirm),
                "measured": _json_safe(q.measured),
                "options": [{"label": lbl, "value": _json_safe(val)} for lbl, val in (q.options or [])],
                "remembered": (remembered_values or {}).get(q.key),
            }
        )
    chain = getattr(open_sizes, "chain", None)
    return {
        "questions": questions_out,
        "count": len(questions_out),
        "must_confirm_count": sum(1 for q in questions_out if q["must_confirm"]),
        "has_chain": bool(chain and getattr(chain, "closed", False)),
    }


def _serialize_suggestion(suggestion: Any, doc: Any = None) -> Optional[dict[str, Any]]:
    if suggestion is None:
        return None
    part = suggestion.part
    numbers: list[float] = []
    if doc is not None and getattr(doc, "pages", None):
        try:
            ensure_drawto3d_loaded()
            from core.analysis.measured import printed_numbers

            nums = [float(n.value) for n in printed_numbers(doc.pages[0]) if getattr(n, "weight", 0) >= 1]
            numbers = sorted({round(v, 4) for v in nums}, reverse=True)[:24]
        except Exception as exc:
            logger.debug("DrawTo3D printed_numbers failed: %s", exc)
    # DrawTo3D Suggestion dataclass uses `.outside`, `.inside`, `.holes` for provenance hint lists.
    return {
        "outside": [{"diameter": float(d), "length": float(n)} for d, n in part.outside],
        "inside": [{"diameter": float(d), "length": float(n)} for d, n in part.inside],
        "bore_offset": float(part.bore_offset),
        "cuts": [_json_safe(c.model_dump()) for c in part.cuts],
        "edges": {k: {"kind": v[0], "size": float(v[1])} for k, v in (part.edges or {}).items()},
        "outside_why": list(getattr(suggestion, "outside", None) or getattr(suggestion, "outside_why", None) or []),
        "inside_why": list(getattr(suggestion, "inside", None) or getattr(suggestion, "inside_why", None) or []),
        "holes_why": list(getattr(suggestion, "holes", None) or getattr(suggestion, "holes_why", None) or []),
        "printed_numbers": numbers,
    }


def render_sheet_png(drawing_path: str | Path, out_path: str | Path, max_dim: int = 1600) -> Path:
    """Render the uploaded drawing sheet as a PNG directly via DrawTo3D stack (no ballooning dependency)."""
    dp = Path(drawing_path)
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    ext = dp.suffix.lower()
    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(dp))
        try:
            page = doc[0]
            rect = page.rect
            scale = min(2.5, max(1.0, max_dim / max(rect.width, rect.height, 1.0)))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            pix.save(str(op))
            return op
        finally:
            doc.close()
    if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        from PIL import Image

        with Image.open(dp) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((max_dim, max_dim))
            im_rgb.save(op, format="PNG")
            return op
    if ext == ".dxf":
        import cv2
        import numpy as np

        doc = load_document(dp)
        page = doc.pages[0] if doc.pages else None
        canvas = np.full((1000, 1400, 3), 255, dtype=np.uint8)
        if page and getattr(page, "paths", None):
            pts = [p for path in page.paths for p in (getattr(path, "points", None) or [])]
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                s = min(1300 / max(x1 - x0, 1e-3), 900 / max(y1 - y0, 1e-3))
                for path in page.paths:
                    pp = getattr(path, "points", None) or []
                    if len(pp) >= 2:
                        arr = np.array([[50 + (p[0] - x0) * s, 50 + (p[1] - y0) * s] for p in pp], dtype=np.int32)
                        cv2.polylines(canvas, [arr], bool(getattr(path, "closed", False)), (30, 41, 59), 1, cv2.LINE_AA)
        cv2.imwrite(str(op), canvas)
        return op
    raise FileNotFoundError(f"Cannot render sheet preview for {dp.name}")


def get_open_sizes(drawing_path: str | Path) -> dict[str, Any]:
    """Return DrawTo3D open tolerance questions, chain flag, and remembered values."""
    ensure_drawto3d_loaded()
    from core.choices import remembered
    from core.pipeline import NotReadable

    doc = load_document(drawing_path)
    try:
        asked = _cached_propose(drawing_path, doc)
        rem = remembered(drawing_path)
        return {
            "ok": True,
            "readable": True,
            "title_block": _serialize_title_block(doc.title_block),
            "import_warnings": list(getattr(doc, "import_warnings", []) or []),
            **_serialize_open_sizes(asked, rem),
        }
    except NotReadable as exc:
        suggestion = None
        try:
            suggestion = _cached_propose_part(drawing_path, doc)
        except Exception as sub_exc:
            logger.debug("DrawTo3D propose_part failed: %s", sub_exc)
        return {
            "ok": False,
            "readable": False,
            "message": str(exc),
            "title_block": _serialize_title_block(doc.title_block),
            "import_warnings": list(getattr(doc, "import_warnings", []) or []),
            "questions": [],
            "count": 0,
            "must_confirm_count": 0,
            "has_chain": False,
            "suggested_part": _serialize_suggestion(suggestion, doc),
        }


def validate_open_sizes(
    drawing_path: str | Path,
    fixed_values: dict[str, Any],
    last_key: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and propagate tolerance-chain values using DrawTo3D `OpenSizes.fit` (cached)."""
    ensure_drawto3d_loaded()
    from core.choices import ValueNotAllowed, parse_value

    asked = _cached_propose(drawing_path)
    base = {q.key: float(q.suggested) for q in asked}
    by_key = {q.key: q for q in asked}
    parsed_fixed: dict[str, float] = {}
    for k, raw in (fixed_values or {}).items():
        if raw is None or raw == "":
            continue
        if k not in by_key:
            continue
        val = float(raw) if isinstance(raw, (int, float)) else parse_value(str(raw))
        err = by_key[k].problem(val)
        if err:
            return {"ok": False, "error": f"{by_key[k].text}: {err}.", "key": k}
        parsed_fixed[k] = val
    try:
        fitted = asked.fit(base, parsed_fixed, last=last_key)
    except ValueNotAllowed as exc:
        return {"ok": False, "error": str(exc), "key": last_key}
    adjusted = {
        k: round(v, 6)
        for k, v in fitted.items()
        if k not in parsed_fixed and abs(v - base.get(k, v)) > 1e-6
    }
    return {
        "ok": True,
        "values": {k: round(v, 6) for k, v in fitted.items()},
        "adjusted": adjusted,
    }


def suggest_manual_part(drawing_path: str | Path) -> dict[str, Any]:
    """Run DrawTo3D `propose_part` (cached) to pre-fill the manual part entry form."""
    doc = load_document(drawing_path)
    suggestion = _cached_propose_part(drawing_path, doc)
    return {
        "ok": True,
        "title_block": _serialize_title_block(doc.title_block),
        "import_warnings": list(getattr(doc, "import_warnings", []) or []),
        "suggested_part": _serialize_suggestion(suggestion, doc),
    }


def _tessellate_faces_with_exact_normals(
    solid: Any,
    *,
    tol: float = 0.005,
    angular: float = 0.08,
    split_cut_faces: bool = False,
):
    """Tessellate a B-rep solid per face with exact analytical plane normals and no cross-face blending.

    Matches DrawTo3D's `_Model` (`tol=0.005, angular=0.08`, split vertices per face) so flat end faces
    have mathematically exact `(0, 0, ±1)` normals and curved faces stay silky-smooth with zero
    starburst reflection streaks across sharp edges.
    """
    import numpy as np

    axis_dir = np.array([0.0, 0.0, 1.0])
    body_v, body_t, body_n = [], [], []
    cut_v, cut_t, cut_n = [], [], []
    body_off = 0
    cut_off = 0

    for face in solid.Faces():
        v, t = face.tessellate(tol, angular)
        if not t:
            continue
        pts = np.array([(p.x, p.y, p.z) for p in v], dtype=np.float64)
        tt = np.array(t, dtype=np.int64)
        gtype = face.geomType()
        is_cut = False
        if gtype == "PLANE":
            fn = np.array(face.normalAt().toTuple(), dtype=np.float64)
            nlen = float(np.linalg.norm(fn))
            if nlen > 1e-12:
                fn /= nlen
            is_cut = split_cut_faces and abs(float(fn @ axis_dir)) < 1e-6
            # Verify plane normal agrees with triangle winding so front/back faces never invert.
            e1 = pts[tt[:, 1]] - pts[tt[:, 0]]
            e2 = pts[tt[:, 2]] - pts[tt[:, 0]]
            tri_n = np.cross(e1, e2).sum(axis=0)
            if float(tri_n @ fn) < 0:
                fn = -fn
            vn = np.tile(fn, (len(pts), 1))
        else:
            # Smooth area-weighted vertex normals strictly within this single B-rep face (no edge bleeding).
            e1 = pts[tt[:, 1]] - pts[tt[:, 0]]
            e2 = pts[tt[:, 2]] - pts[tt[:, 0]]
            tn = np.cross(e1, e2)
            vn = np.zeros_like(pts)
            np.add.at(vn, tt[:, 0], tn)
            np.add.at(vn, tt[:, 1], tn)
            np.add.at(vn, tt[:, 2], tn)
            ln = np.linalg.norm(vn, axis=1, keepdims=True)
            vn = np.divide(vn, np.maximum(ln, 1e-12))

        if is_cut:
            cut_v.append(pts)
            cut_t.append(tt + cut_off)
            cut_n.append(vn)
            cut_off += len(pts)
        else:
            body_v.append(pts)
            body_t.append(tt + body_off)
            body_n.append(vn)
            body_off += len(pts)

    body = (np.vstack(body_v), np.vstack(body_t), np.vstack(body_n)) if body_t else None
    cut = (np.vstack(cut_v), np.vstack(cut_t), np.vstack(cut_n)) if cut_t else None
    return body, cut


def _export_glb_aligned(solid: Any, glb_path: Path) -> Path:
    """Export the exact DrawTo3D B-rep solid aligned to Z as GLB with exact per-face normals."""
    ensure_drawto3d_loaded()
    from core.export.preview import align_to_z
    import trimesh

    aligned = align_to_z(solid)
    body, _ = _tessellate_faces_with_exact_normals(aligned, tol=0.005, angular=0.08, split_cut_faces=False)
    if body is None:
        from core.export.step import export_mesh

        export_mesh(aligned, glb_path)
        return glb_path
    verts, tris, norms = body
    # process=False is CRITICAL so trimesh never re-merges vertices across sharp B-rep edges.
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, vertex_normals=norms, process=False)
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(glb_path))
    return glb_path


def _export_cutaway_glb_aligned(solid: Any, glb_path: Path, tol: float = 0.005, angular: float = 0.08) -> Optional[Path]:
    """Export DrawTo3D's exact quarter cut-away as a two-mesh GLB (`body` + `cut_faces`) with exact normals."""
    ensure_drawto3d_loaded()
    from core.export.preview import align_to_z, cutaway_box
    import trimesh

    try:
        aligned = align_to_z(solid)
        cut_solid = aligned.cut(cutaway_box(aligned, side=1))
        body, cut = _tessellate_faces_with_exact_normals(cut_solid, tol=tol, angular=angular, split_cut_faces=True)
        scene = trimesh.Scene()
        if body is not None:
            scene.add_geometry(
                trimesh.Trimesh(vertices=body[0], faces=body[1], vertex_normals=body[2], process=False),
                node_name="body",
                geom_name="body",
            )
        if cut is not None:
            scene.add_geometry(
                trimesh.Trimesh(vertices=cut[0], faces=cut[1], vertex_normals=cut[2], process=False),
                node_name="cut_faces",
                geom_name="cut_faces",
            )
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        scene.export(str(glb_path))
        return glb_path if glb_path.is_file() else None
    except Exception as exc:
        logger.debug("DrawTo3D cutaway GLB export skipped: %s", exc)
        return None


def _serialize_face_info(solid: Any, dimension_use: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run DrawTo3D `describe_faces` so clicking/inspecting any surface links back to drawing dims."""
    ensure_drawto3d_loaded()
    from core.validate.face_info import describe_faces

    try:
        infos = describe_faces(solid, dimension_use)
    except Exception as exc:
        logger.debug("DrawTo3D describe_faces failed: %s", exc)
        return []
    return [
        {
            "index": fi.index,
            "kind": fi.kind,
            "title": fi.title,
            "group": fi.group,
            "rows": [{"label": k, "value": v} for k, v in fi.rows],
            "dims": list(fi.dims),
        }
        for fi in infos
    ]


def _placed_from_manual_input(part: Any, given: Any) -> list[Any]:
    """Build exact DrawTo3D `core.annotations.Placed` items for a manual / PartDialog part."""
    ensure_drawto3d_loaded()
    from core.annotations import Placed, fmt

    placed: list[Any] = []
    if given is None:
        return placed

    z = 0.0
    total_len = sum(float(n) for _, n in given.outside)
    for d, n in given.outside:
        d, n = float(d), float(n)
        if d > 0:
            placed.append(Placed(kind="diameter", raw=f"Ø{fmt(d)}", a=d / 2.0, value=d, text=f"Ø{fmt(d)}"))
        if n > 0:
            placed.append(Placed(kind="linear", raw=fmt(n), a=z, b=z + n, value=n, text=fmt(n)))
        z += n
    if len(given.outside) > 1 and total_len > 0:
        placed.append(Placed(kind="linear", raw=fmt(total_len), a=0.0, b=total_len, value=total_len, text=fmt(total_len)))

    zb = 0.0
    for d, n in given.inside:
        d, n = float(d), float(n)
        if d > 0:
            placed.append(Placed(kind="diameter", raw=f"Ø{fmt(d)}", a=d / 2.0, value=d, text=f"Ø{fmt(d)}"))
            if n > 0:
                placed.append(Placed(kind="linear", raw=fmt(n), a=zb, b=zb + n, value=n, text=fmt(n)))
        zb += n

    # Rim fillets / chamfers from the built segments
    for end_name, edge_spec in (given.edges or {}).items():
        if not edge_spec:
            continue
        kind, size = edge_spec
        size = float(size)
        if size <= 0:
            continue
        target_z = 0.0 if end_name == "left" else total_len
        segs = getattr(part, "segments", None) or []
        best_pt = None
        best_dist = float("inf")
        for seg in segs:
            mid = seg.mid if seg.mid else ((seg.start[0] + seg.end[0]) / 2.0, (seg.start[1] + seg.end[1]) / 2.0)
            if (kind == "round" and seg.kind == "arc") or (kind == "chamfer" and seg.face == "cone"):
                dist = abs(mid[0] - target_z)
                if dist < best_dist:
                    best_dist = dist
                    best_pt = mid
        if best_pt is not None:
            if kind == "round":
                placed.append(Placed(kind="radius", raw=f"R{fmt(size)}", value=size, points=[best_pt], text=f"R{fmt(size)}"))
            else:
                placed.append(
                    Placed(kind="chamfer", raw=f"{fmt(size)} × 45°", value=size, points=[best_pt], angle_deg=45.0, text=f"{fmt(size)} × 45°")
                )

    # Also add hole/pocket diameters & depths (reference-free CAD sketch annotations on the profile plane)
    for c in given.cuts or []:
        c_size = float(c.size)
        c_depth = float(c.depth or 0.0)
        label = f"HEX {fmt(c_size)} A/F" if c.shape == "hexagon" else f"Ø{fmt(c_size)}"
        if c_depth > 0:
            label += f" × {fmt(c_depth)}"
        else:
            label += " THRU"
        c_z = 0.0 if c.end == "left" else total_len
        placed.append(Placed(kind="radius", raw=label, value=c_size, points=[(c_z, float(c.x))], text=label))

    return placed


def _serialize_annotations(
    part: Any,
    section: Any,
    solid: Any = None,
    placed_override: Optional[list[Any]] = None,
) -> Optional[dict[str, Any]]:
    """Run DrawTo3D `core.annotations.layout` for CAD-sketch dimension overlays with exact `z_shift`."""
    placed = placed_override if placed_override is not None else getattr(section, "annotations", None)
    if part is None or not placed:
        return None
    ensure_drawto3d_loaded()
    from core.annotations import layout as anno_layout
    from core.export.preview import align_to_z
    from core.validate.remeasure import extents

    try:
        lay = anno_layout(part.segments, placed)
        z_shift = 0.0
        if solid is not None and lay.profile:
            aligned = align_to_z(solid)
            lowest = min(p[0] for line in lay.profile for p in line)
            z_shift = float(extents(aligned)[2]) - float(lowest)
            if abs(z_shift) < 1e-3:
                z_shift = 0.0
    except Exception as exc:
        logger.debug("DrawTo3D annotations layout failed: %s", exc)
        return None
    return {
        "text_height": round(float(lay.text_height), 4),
        "z_shift": round(z_shift, 4),
        "centre_lines": [[list(a), list(b)] for a, b in lay.centre_lines],
        "profile": [[list(p) for p in poly] for poly in lay.profile],
        "shapes": [
            {
                "raw": sh.raw,
                "reference": bool(sh.reference),
                "lines": [[list(a), list(b)] for a, b in sh.lines],
                "arrows": [{"tip": list(tip), "dir": list(d)} for tip, d in sh.arrows],
                "label": {
                    "text": sh.label.text,
                    "at": list(sh.label.at),
                    "vertical": bool(sh.label.vertical),
                },
            }
            for sh in lay.shapes
        ],
    }


def _render_profile_overlay_png(verification: Optional[dict[str, Any]], out_path: Path) -> Optional[Path]:
    """Render DrawTo3D's sliced-model vs drawn-section comparison overlay as a PNG."""
    if not verification or verification.get("verdict") == "NOT CHECKED":
        return None
    prof = verification.get("profile") or {}
    drawn = prof.get("_drawn")
    model = prof.get("_model")
    if drawn is None and model is None:
        return None
    try:
        import cv2
        import numpy as np

        def _collect_pts(group: Any) -> list[np.ndarray]:
            out = []
            if group is None:
                return out
            if isinstance(group, np.ndarray) and group.ndim == 2 and group.shape[1] >= 2:
                out.append(group[:, :2].astype(float))
            elif isinstance(group, (list, tuple)):
                for item in group:
                    arr = np.asarray(item, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] >= 2:
                        out.append(arr[:, :2])
            return out

        d_lines = _collect_pts(drawn)
        m_lines = _collect_pts(model)
        all_pts = [p for arr in (d_lines + m_lines) for p in arr]
        if not all_pts:
            return None
        pts = np.vstack(all_pts)
        z_min, r_min = pts.min(axis=0)
        z_max, r_max = pts.max(axis=0)
        span_z = max(1e-3, float(z_max - z_min))
        span_r = max(1e-3, float(r_max - r_min))
        w, h, pad = 1000, 620, 64
        scale = min((w - 2 * pad) / span_z, (h - 2 * pad) / span_r)
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)

        def to_px(arr: np.ndarray) -> np.ndarray:
            xs = pad + (arr[:, 0] - z_min) * scale + ((w - 2 * pad) - span_z * scale) * 0.5
            ys = h - (pad + (arr[:, 1] - r_min) * scale + ((h - 2 * pad) - span_r * scale) * 0.5)
            return np.round(np.c_[xs, ys]).astype(np.int32)

        for arr in d_lines:
            cv2.polylines(canvas, [to_px(arr)], False, (180, 180, 180), 4, cv2.LINE_AA)
        for arr in m_lines:
            cv2.polylines(canvas, [to_px(arr)], False, (220, 90, 20), 2, cv2.LINE_AA)

        max_mm = prof.get("max_mm")
        hdr = f"DrawTo3D Section vs Solid Cut (max diff: {max_mm:.3f} mm)" if isinstance(max_mm, (int, float)) else "DrawTo3D Section vs Solid Cut"
        cv2.putText(canvas, hdr, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 41, 59), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Grey: Drawn section   Blue: Built 3D solid cut", (24, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (71, 85, 105), 1, cv2.LINE_AA)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), canvas)
        return out_path
    except Exception as exc:
        logger.debug("Could not render DrawTo3D profile overlay PNG: %s", exc)
        return None


def _features_from_dimension_use(dimension_use: list[dict[str, Any]], part: Any) -> list[dict[str, Any]]:
    """Project DrawTo3D `dimension_use` into the feature table rows expected by Nanvi UI."""
    rows: list[dict[str, Any]] = []
    for i, d in enumerate(dimension_use):
        kind = str(d.get("kind") or "dimension")
        bv = d.get("build_value")
        entry: dict[str, Any] = {
            "id": f"d23_dim_{i + 1:03d}",
            "type": kind,
            "raw": d.get("text"),
            "used_for": d.get("used_for"),
            "limits": d.get("limits"),
            "limit_kind": d.get("limit"),
            "reference": bool(d.get("reference")),
            "basic": bool(d.get("basic")),
            "confirmed_by_user": bool(d.get("confirmed_by_user")),
            "adjusted_to_add_up": bool(d.get("adjusted_to_add_up")),
            "qty": 1,
        }
        if kind == "diameter" and bv is not None:
            entry["diameter"] = round(float(bv), 4)
        elif kind == "linear" and bv is not None:
            entry["length"] = round(float(bv), 4)
        elif kind == "radius" and bv is not None:
            entry["radius"] = round(float(bv), 4)
        elif kind == "chamfer" and bv is not None:
            entry["size"] = round(float(bv), 4)
        elif kind == "angle" and bv is not None:
            entry["angle"] = round(float(bv), 4)
        rows.append(entry)

    if not rows and part is not None:
        for i, seg in enumerate(getattr(part, "segments", []) or []):
            rows.append(
                {
                    "id": f"d23_seg_{i + 1:03d}",
                    "type": seg.face or seg.kind,
                    "raw": seg.note or f"{seg.kind} ({seg.face})",
                    "used_for": seg.face or "profile segment",
                    "radius": round(float(seg.radius), 4) if seg.radius is not None else None,
                    "qty": 1,
                }
            )
    return rows


def _validation_checks_from_drawto3d(
    verification: dict[str, Any],
    checks: dict[str, Any],
    reason_lines: list[str],
) -> list[dict[str, Any]]:
    """Map DrawTo3D strict verification output into Nanvi's `validation3d.checks` list."""
    out: list[dict[str, Any]] = []
    verdict = str(verification.get("verdict") or "NOT CHECKED")
    solid_v = verification.get("solid") or {}
    if solid_v:
        out.append(
            {
                "check": "DrawTo3D B-rep Solid",
                "passed": solid_v.get("status") == "PASS",
                "status": solid_v.get("status"),
                "message": f"Valid={solid_v.get('valid')}, solids={solid_v.get('solids')}, volume={solid_v.get('volume_mm3')} mm³",
            }
        )
    prof_v = verification.get("profile") or {}
    if prof_v and prof_v.get("status") != "UNVERIFIED":
        max_mm = prof_v.get("max_mm")
        out.append(
            {
                "check": "Section Outline Deviation",
                "passed": prof_v.get("status") in ("PASS", "CHECK"),
                "status": prof_v.get("status"),
                "message": f"Max difference from drawn section: {max_mm:.3f} mm" if isinstance(max_mm, (int, float)) else str(prof_v.get("status")),
            }
        )
    ds = verification.get("dimension_summary") or {}
    if ds:
        out.append(
            {
                "check": "Re-measured Dimensions",
                "passed": ds.get("FAIL", 0) == 0,
                "status": "PASS" if ds.get("FAIL", 0) == 0 and ds.get("CHECK", 0) == 0 else ("FAIL" if ds.get("FAIL", 0) > 0 else "CHECK"),
                "message": (
                    f"{ds.get('PASS', 0)} exact, {ds.get('CHECK', 0)} check, "
                    f"{ds.get('FAIL', 0)} failed, {ds.get('UNVERIFIED', 0)} unverified"
                ),
            }
        )
    mass_v = verification.get("mass") or {}
    if mass_v and mass_v.get("drawing_kg") is not None:
        diff = mass_v.get("diff_pct")
        msg = (
            f"Model {mass_v.get('model_kg')} kg vs drawing {mass_v.get('drawing_kg')} kg"
            + (f" ({diff:+.2f}%)" if isinstance(diff, (int, float)) else "")
        )
        out.append(
            {
                "check": "Mass vs Title Block",
                "passed": mass_v.get("status") == "PASS",
                "status": mass_v.get("status"),
                "message": msg,
            }
        )
    if verdict == "NOT CHECKED" and verification.get("reason"):
        out.append(
            {
                "check": "DrawTo3D Verification",
                "passed": None,
                "status": "NOT CHECKED",
                "message": str(verification["reason"]),
            }
        )
    if not out and checks.get("valid"):
        out.append(
            {
                "check": "DrawTo3D B-rep Solid",
                "passed": True,
                "status": "PASS",
                "message": f"Volume {checks.get('volume_mm3')} mm³",
            }
        )
    return out


def _adapt_conversion_result(
    res: Any,
    *,
    drawing_path: Path,
    out_dir: Path,
    stem: str,
    open_sizes_payload: dict[str, Any],
    material_name: Optional[str],
    extra_notes: Optional[list[str]] = None,
    is_manual: bool = False,
    manual_given: Any = None,
) -> dict[str, Any]:
    """Export all artifacts and adapt DrawTo3D `ConversionResult` to Nanvi's `stage3d` schema."""
    ensure_drawto3d_loaded()
    from core.export.step import export_mesh
    from core.validate.drawing_check import VERDICT_TEXT, public, reasons

    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / f"{stem}.step"
    stl_path = out_dir / f"{stem}.stl"
    glb_path = out_dir / f"{stem}.glb"
    cutaway_glb_path = out_dir / f"{stem}_cutaway.glb"
    preview_png = out_dir / f"{stem}_cutaway.png"
    report_path = out_dir / f"{stem}_drawto3d_report.json"
    reproj_path = out_dir / f"{stem}_reprojection_overlay.png"

    look = resolve_material(material_name)
    if not res.step_path or Path(res.step_path) != step_path:
        res.save_step(step_path, look=look)

    # Cache the built solid so material switching re-exports STEP AP214 in ~50 ms (zero OCR/rebuild).
    _lru_set(
        _SOLID_CACHE,
        str(step_path.resolve()),
        (res.solid, res.product_name, res.recipe.material),
        max_size=12,
    )

    export_mesh(res.solid, stl_path)
    _export_glb_aligned(res.solid, glb_path)
    cutaway_glb_written = _export_cutaway_glb_aligned(res.solid, cutaway_glb_path)

    cutaway_ok = False
    try:
        from core.export.preview import render_png

        render_png(res.solid, preview_png, cutaway=True, title=res.product_name or drawing_path.stem)
        cutaway_ok = preview_png.is_file()
    except Exception as exc:
        logger.debug("DrawTo3D cut-away preview skipped: %s", exc)

    overlay_written = _render_profile_overlay_png(res.verification, reproj_path)

    bb = res.solid.BoundingBox()
    bbox_dict = {
        "xlen": round(float(bb.xlen), 4),
        "ylen": round(float(bb.ylen), 4),
        "zlen": round(float(bb.zlen), 4),
    }
    bbox_list = [bbox_dict["xlen"], bbox_dict["ylen"], bbox_dict["zlen"]]

    ver_public = public(res.verification) or {"verdict": "NOT CHECKED", "reason": "Not checked"}
    ver_verdict = str(ver_public.get("verdict") or "NOT CHECKED")
    ver_label = VERDICT_TEXT.get(ver_verdict, ver_verdict)
    ver_reasons = reasons(ver_public)

    report_dict = _json_safe(res.report())
    report_dict["step"] = str(step_path)
    report_dict["stl"] = str(stl_path)
    report_dict["glb"] = str(glb_path)
    if cutaway_ok:
        report_dict["cutaway_png"] = str(preview_png)
    if extra_notes:
        report_dict.setdefault("notes_for_review", [])
        report_dict["notes_for_review"] = list(report_dict["notes_for_review"]) + list(extra_notes)
    report_path.write_text(json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    face_info = _serialize_face_info(res.solid, res.dimension_use)
    manual_placed = _placed_from_manual_input(res.recipe.revolved, manual_given) if (is_manual and manual_given is not None) else None
    annotations = _serialize_annotations(res.recipe.revolved, res.section, res.solid, placed_override=manual_placed)
    part = res.recipe.revolved
    tb = res.recipe.title_block
    units_val = str(getattr(tb, "units", None) or "mm")
    mat_val = res.recipe.material or (material_name if material_name and material_name != "Standard" else None)

    notes = list(part.notes if part else [])
    if extra_notes:
        notes.extend(extra_notes)
    derivation = list(part.info if part else [])

    prof_v = ver_public.get("profile") or {}
    match_score = None
    if isinstance(prof_v.get("max_mm"), (int, float)):
        match_score = round(max(0.0, min(1.0, 1.0 - float(prof_v["max_mm"]) / 2.0)), 4)

    checks_list = _validation_checks_from_drawto3d(ver_public, res.checks, ver_reasons)
    feat_rows = _features_from_dimension_use(res.dimension_use, part)

    drawto3d_payload = {
        "engine": "DrawTo3D",
        "version": "0.12.0",
        "source_dir": str(get_source_dir()),
        "mode": "manual" if is_manual else "automatic",
        "readable": True,
        "product_name": res.product_name,
        "family": res.recipe.family.value,
        "material": mat_val,
        "appearance": getattr(res.look, "name", None) or (look.name if look else DEFAULT_MATERIAL),
        "materials": list_materials(),
        "title_block": _serialize_title_block(tb),
        "checks": _json_safe(res.checks),
        "verdict": ver_verdict,
        "verdict_text": ver_label,
        "reasons": ver_reasons,
        "verification": ver_public,
        "dimension_use": _json_safe(res.dimension_use),
        "open_sizes": open_sizes_payload,
        "notes_for_review": notes,
        "derivation": derivation,
        "profile": [_json_safe(s.model_dump()) for s in part.segments] if part else [],
        "cuts": [_json_safe(c.model_dump()) for c in (part.cuts if part else [])],
        "bore_offset": float(part.bore_offset) if part else 0.0,
        "face_info": face_info,
        "annotations": annotations,
        "timings_s": {k: round(float(v), 3) for k, v in (res.timings or {}).items()},
        "report_path": str(report_path),
        "cutaway_png": str(preview_png) if cutaway_ok else None,
        "cutaway_glb": str(cutaway_glb_written) if cutaway_glb_written else None,
        "comparison": _json_safe(res.comparison),
    }

    feature_spec = {
        "schema_version": "drawto3d-0.12.0",
        "engine": "drawto3d",
        "part_class": "TURNED" if res.recipe.family.value == "revolved" else res.recipe.family.value.upper(),
        "unit": units_val,
        "part_classification": {
            "part_class": "TURNED" if res.recipe.family.value == "revolved" else res.recipe.family.value.upper(),
            "confidence": 1.0 if ver_verdict == "PASS" else (0.8 if ver_verdict == "PASS WITH CHECKS" else 0.5),
            "needs_review": ver_verdict != "PASS",
            "engine": "DrawTo3D v0.12.0",
            "verdict": ver_verdict,
        },
        "features": feat_rows,
        "build_warnings": notes,
    }

    build3d = {
        "ok": bool(res.checks.get("valid", True)),
        "backend": "drawto3d+cadquery",
        "engine": "drawto3d",
        "volume_mm3": res.checks.get("volume_mm3"),
        "bounding_box_mm": bbox_dict,
        "step_path": str(step_path),
        "stl_path": str(stl_path),
        "glb_path": str(glb_path),
        "report_path": str(report_path),
        "cutaway_png": str(preview_png) if cutaway_ok else None,
        "validation": {
            "verdict": ver_verdict,
            "verdict_text": ver_label,
            "reasons": ver_reasons,
            "needs_review": ver_verdict != "PASS",
        },
        "build_warnings": notes,
    }

    validation3d = {
        "ok": ver_verdict != "FAIL",
        "needs_review": ver_verdict != "PASS",
        "verdict": ver_verdict,
        "verdict_text": ver_label,
        "reasons": ver_reasons,
        "glb_path": str(glb_path),
        "bbox_mm": bbox_list,
        "checks": checks_list,
        "reprojection": {
            "overlay_path": str(overlay_written) if overlay_written else None,
            "match_score": match_score,
            "max_deviation_mm": prof_v.get("max_mm"),
        },
    }

    return {
        "engine": "drawto3d",
        "views": {
            "engine": "drawto3d",
            "unit": units_val,
            "title_block": _serialize_title_block(tb),
            "derivation": derivation,
            "notes_for_review": notes,
        },
        "feature_spec": feature_spec,
        "build3d": build3d,
        "cad_program": {
            "engine": "drawto3d",
            "report_path": str(report_path),
            "program_path": None,
            "parameters_path": str(report_path),
            "feature_spec_path": str(report_path),
        },
        "validation3d": validation3d,
        "drawto3d": drawto3d_payload,
    }


def _not_readable_stage3d(
    drawing_path: Path,
    message: str,
    doc: Any,
    material_name: Optional[str],
    suggestion: Any,
) -> dict[str, Any]:
    """Return a clean, honest DrawTo3D NotReadable stage3d payload (never silently guesses)."""
    tb = getattr(doc, "title_block", None) if doc is not None else None
    warnings = list(getattr(doc, "import_warnings", []) or []) if doc is not None else []
    sugg_dict = _serialize_suggestion(suggestion, doc)
    mat_val = getattr(tb, "material", None) if tb is not None else None
    return {
        "engine": "drawto3d",
        "views": {
            "engine": "drawto3d",
            "unit": getattr(tb, "units", None) or "mm",
            "title_block": _serialize_title_block(tb),
            "notes_for_review": [message, *warnings],
        },
        "feature_spec": {
            "schema_version": "drawto3d-0.12.0",
            "engine": "drawto3d",
            "part_class": "NOT_READABLE",
            "unit": getattr(tb, "units", None) or "mm",
            "part_classification": {
                "part_class": "NOT_READABLE",
                "confidence": 0.0,
                "needs_review": True,
                "engine": "DrawTo3D v0.12.0",
                "verdict": "NOT READABLE",
            },
            "features": [],
            "build_warnings": [message, *warnings],
        },
        "build3d": {
            "ok": False,
            "backend": "drawto3d",
            "engine": "drawto3d",
            "error": message,
            "build_warnings": [message, *warnings],
            "validation": {
                "verdict": "NOT READABLE",
                "verdict_text": "Could not read automatically — enter the part by hand or check the drawing",
                "reasons": [message],
                "needs_review": True,
            },
        },
        "cad_program": {"engine": "drawto3d"},
        "validation3d": {
            "ok": False,
            "needs_review": True,
            "verdict": "NOT READABLE",
            "verdict_text": message,
            "reasons": [message, *warnings],
            "glb_path": None,
            "bbox_mm": None,
            "checks": [
                {
                    "check": "DrawTo3D Automatic Reader",
                    "passed": False,
                    "status": "NOT READABLE",
                    "message": message,
                }
            ],
            "reprojection": {"overlay_path": None, "match_score": None},
        },
        "drawto3d": {
            "engine": "DrawTo3D",
            "version": "0.12.0",
            "source_dir": str(get_source_dir()),
            "mode": "not_readable",
            "readable": False,
            "message": message,
            "material": mat_val,
            "appearance": material_name or DEFAULT_MATERIAL,
            "materials": list_materials(),
            "title_block": _serialize_title_block(tb),
            "import_warnings": warnings,
            "suggested_part": sugg_dict,
            "open_sizes": {"questions": [], "count": 0, "must_confirm_count": 0, "has_chain": False},
            "notes_for_review": [message, *warnings],
            "derivation": [],
            "dimension_use": [],
            "face_info": [],
            "annotations": None,
            "checks": {},
            "verdict": "NOT READABLE",
            "verdict_text": "Could not read automatically",
            "reasons": [message, *warnings],
            "verification": {"verdict": "NOT READABLE", "reason": message},
            "profile": [],
            "cuts": [],
            "bore_offset": 0.0,
            "timings_s": {},
        },
    }


def convert_with_drawto3d(
    drawing_path: str | Path,
    out_dir: str | Path,
    stem: str = "inspection_model",
    *,
    values: Optional[dict[str, float]] = None,
    material_name: Optional[str] = None,
    reference_step: Optional[str | Path] = None,
    remember_choices: bool = False,
) -> dict[str, Any]:
    """Run DrawTo3D's complete top-to-bottom pipeline solely from `drawing_path` (no external system inputs)."""
    ensure_drawto3d_loaded()
    from core.choices import ValueNotAllowed, questions, remember, remembered
    from core.pipeline import NotReadable, convert, propose_part

    dp = Path(drawing_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    step_path = od / f"{stem}.step"

    chosen_values = {str(k): float(v) for k, v in values.items()} if values else None
    if remember_choices and chosen_values:
        try:
            remember(dp, chosen_values)
        except Exception as exc:
            logger.debug("Could not persist DrawTo3D remembered values: %s", exc)

    # Reuse cached doc so DrawTo3D never runs scan OCR + stroke trace twice (~23s saved per NotReadable sheet).
    doc = load_document(dp)
    look = resolve_material(material_name)
    try:
        import time as _time
        from core.builders.revolved import build_revolved
        from core.models.recipe import PartFamily, PartRecipe
        from core.pipeline import ConversionResult, read_section
        from core.validate.drawing_check import verify
        from core.validate.remeasure import mass_kg, measure_faces

        t0 = _time.perf_counter()
        tb = doc.title_block
        page = doc.pages[0]
        sec = read_section(doc, chosen_values)
        part = sec.part
        dim_use = [
            {
                "text": d.raw,
                "kind": d.parsed.kind.value,
                "build_value": d.parsed.build,
                "suggested_value": d.parsed.value,
                "confirmed_by_user": d.parsed.chosen is not None,
                "adjusted_to_add_up": d.parsed.chosen is None and d.parsed.adjusted is not None,
                "limits": [d.parsed.lower, d.parsed.upper] if d.parsed.upper is not None else None,
                "reference": d.parsed.is_reference,
                "basic": d.parsed.is_basic,
                "limit": d.parsed.limit_kind,
                "used_for": sec.used.get(k, "not used"),
            }
            for k, d in enumerate(sec.dims)
        ]
        recipe = PartRecipe(
            family=PartFamily.REVOLVED,
            source_drawing=str(dp),
            title_block=tb,
            revolved=part,
            material=tb.material if tb else None,
        )
        t1 = _time.perf_counter()
        try:
            solid = build_revolved(part)
        except Exception as exc:
            raise NotReadable(
                "The app could not read this drawing by itself: the outline found in the section view does not make a valid solid."
            ) from exc
        t2 = _time.perf_counter()
        checks: dict[str, Any] = {"valid": bool(solid.isValid()), "volume_mm3": round(solid.Volume(), 4)}
        m = mass_kg(solid, recipe.material or "")
        if m is not None:
            checks["mass_kg"] = round(m, 4)
            if tb and tb.mass_kg:
                checks["title_block_mass_kg"] = tb.mass_kg
                checks["mass_diff_pct"] = round(100 * (m - tb.mass_kg) / tb.mass_kg, 2)
                checks["mass_ok_5pct"] = abs(m - tb.mass_kg) <= 0.05 * tb.mass_kg
        faces = measure_faces(solid)
        checks["faces"] = {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})}
        checks["diameters"] = sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"})
        checks["fillet_radii"] = sorted({round(f.radius, 4) for f in faces if f.kind == "torus"})
        res = ConversionResult(
            recipe=recipe,
            solid=solid,
            timings={"import": 0.0, "recipe": t1 - t0, "build": t2 - t1},
            checks=checks,
            dimension_use=dim_use,
            section=sec,
        )
        res.product_name = (
            " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x) or dp.stem
        )
        t3 = _time.perf_counter()
        res.save_step(step_path, look)
        res.timings["export"] = _time.perf_counter() - t3
        if reference_step:
            from core.validate.compare_step import compare, load_step

            t4 = _time.perf_counter()
            c = compare(solid, load_step(reference_step))
            res.timings["compare"] = _time.perf_counter() - t4
            res.comparison = {
                "reference": str(reference_step),
                "volume_generated": round(c.volume_generated, 4),
                "volume_reference": round(c.volume_reference, 4),
                "volume_diff_pct": c.volume_diff_pct,
                "max_deviation_mm": c.max_deviation,
                "mean_deviation_mm": c.mean_deviation,
                "p95_deviation_mm": c.p95_deviation,
                "bbox_generated": c.bbox_generated,
                "bbox_reference": c.bbox_reference,
                "pass": abs(c.volume_diff_pct) < 1.0 and c.max_deviation < 0.1,
            }
        t5 = _time.perf_counter()
        try:
            res.verification = verify(res, page)
        except Exception as exc:
            res.verification = {"verdict": "NOT CHECKED", "reason": f"The check stopped with an error: {exc}"}
        res.timings["verify"] = _time.perf_counter() - t5
        res.timings["total"] = _time.perf_counter() - t0
    except ValueNotAllowed:
        raise
    except NotReadable as exc:
        suggestion = None
        try:
            suggestion = _cached_propose_part(dp, doc)
        except Exception as sub_exc:
            logger.debug("DrawTo3D post-NotReadable inspect failed: %s", sub_exc)
        return _not_readable_stage3d(dp, str(exc), doc, material_name, suggestion)

    rem = remembered(dp)
    if chosen_values:
        rem = {**rem, **chosen_values}
    try:
        asked = questions(res.section) if res.section is not None else []
        open_payload = _serialize_open_sizes(asked, rem)
    except Exception as exc:
        logger.debug("DrawTo3D questions() failed: %s", exc)
        open_payload = {"questions": [], "count": 0, "must_confirm_count": 0, "has_chain": False}

    return _adapt_conversion_result(
        res,
        drawing_path=dp,
        out_dir=od,
        stem=stem,
        open_sizes_payload=open_payload,
        material_name=material_name,
        is_manual=False,
    )


def build_manual_part(
    drawing_path: str | Path,
    part_payload: dict[str, Any],
    out_dir: str | Path,
    stem: str = "inspection_model",
    *,
    material_name: Optional[str] = None,
) -> dict[str, Any]:
    """Build a part entered by hand using DrawTo3D `core.manual.build_by_hand`."""
    ensure_drawto3d_loaded()
    from core.manual import InputError, PartInput, build_by_hand
    from core.models.recipe import Cut

    dp = Path(drawing_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    step_path = od / f"{stem}.step"

    def _pairs(items: Any) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for it in items or []:
            if isinstance(it, dict):
                out.append((float(it["diameter"]), float(it["length"])))
            elif isinstance(it, (list, tuple)) and len(it) >= 2:
                out.append((float(it[0]), float(it[1])))
        return out

    cuts: list[Cut] = []
    for c in part_payload.get("cuts") or []:
        cuts.append(
            Cut(
                shape=str(c.get("shape") or "round"),
                size=float(c["size"]),
                x=float(c.get("x") or 0.0),
                y=float(c.get("y") or 0.0),
                end=str(c.get("end") or "left"),
                start=float(c.get("start") or 0.0),
                depth=float(c.get("depth") or 0.0),
            )
        )

    edges: dict[str, tuple[str, float]] = {}
    for end_name, spec in (part_payload.get("edges") or {}).items():
        if not spec:
            continue
        if isinstance(spec, dict):
            kind = str(spec.get("kind") or "chamfer")
            size = float(spec.get("size") or 0.0)
        elif isinstance(spec, (list, tuple)) and len(spec) >= 2:
            kind, size = str(spec[0]), float(spec[1])
        else:
            continue
        if size > 0:
            edges[str(end_name)] = (kind, size)

    given = PartInput(
        outside=_pairs(part_payload.get("outside")),
        inside=_pairs(part_payload.get("inside")),
        bore_offset=float(part_payload.get("bore_offset") or 0.0),
        cuts=cuts,
        edges=edges,
    )

    # Reuse cached DrawingDocument if already loaded; NEVER run 23s scan OCR just to build an explicit manual part.
    ensure_drawto3d_loaded()
    from core.models.drawing import DrawingDocument, SourceKind

    doc = _lru_get(_DOC_CACHE, _file_cache_key(dp)) if dp.is_file() else None
    if doc is None:
        ext = dp.suffix.lower()
        kind = SourceKind.DXF if ext == ".dxf" else (SourceKind.PDF_VECTOR if ext == ".pdf" else SourceKind.RASTER)
        doc = DrawingDocument(source_path=str(dp), source_kind=kind, pages=[])
    look = resolve_material(material_name)
    try:
        res = build_by_hand(doc, given, step_path=step_path, look=look)
    except InputError:
        raise

    open_payload = {"questions": [], "count": 0, "must_confirm_count": 0, "has_chain": False}
    adapted = _adapt_conversion_result(
        res,
        drawing_path=dp,
        out_dir=od,
        stem=stem,
        open_sizes_payload=open_payload,
        material_name=material_name,
        is_manual=True,
        manual_given=given,
    )
    adapted["drawto3d"]["manual_input"] = {
        "outside": [{"diameter": d, "length": n} for d, n in given.outside],
        "inside": [{"diameter": d, "length": n} for d, n in given.inside],
        "bore_offset": given.bore_offset,
        "cuts": [_json_safe(c.model_dump()) for c in given.cuts],
        "edges": {k: {"kind": v[0], "size": v[1]} for k, v in given.edges.items()},
    }
    return adapted
