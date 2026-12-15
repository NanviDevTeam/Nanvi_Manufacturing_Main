"""Isolated subprocess worker for CadQuery solid generation and Trimesh export so C++ OpenCASCADE memory is 100% reclaimed on exit."""
import json
import sys
from pathlib import Path


def _ensure_root():
    root = str(Path(__file__).resolve().parent.parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def run_cad(in_json: str, out_json: str):
    _ensure_root()
    payload = json.loads(Path(in_json).read_text(encoding="utf-8"))
    part_type = payload["part_type"]
    params_mm = payload["params_mm"]
    out_dir = Path(payload["out_dir"])
    base = payload["base"]

    from app.modules.drawing_to_3d import cad, validation
    try:
        if part_type not in cad.GENERATORS:
            raise cad.DimensionError(f"Unknown part type '{part_type}'")
        wp = cad.GENERATORS[part_type][0](params_mm)
        report = validation.validate_solid(wp, part_type, params_mm)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        step = out_dir / f"{base}.step"
        cad.cq.exporters.export(wp, str(step))
        paths["step"] = str(step)
        stl = out_dir / f"{base}.stl"
        cad.cq.exporters.export(wp, str(stl), tolerance=0.01, angularTolerance=0.1)
        paths["stl"] = str(stl)
        try:
            dxf = out_dir / f"{base}.dxf"
            face = wp.faces("<Z").val()
            cad.cq.exporters.exportDXF(
                cad.cq.Workplane("XY").add(face.Wires() if hasattr(face, "Wires") else face),
                str(dxf),
            )
            paths["dxf"] = str(dxf)
        except Exception:
            pass
        Path(out_json).write_text(json.dumps({"ok": True, "report": report, "paths": paths}), encoding="utf-8")
    except cad.DimensionError as e:
        Path(out_json).write_text(
            json.dumps({"ok": False, "error_type": "DimensionError", "message": str(e), "missing": e.missing}),
            encoding="utf-8",
        )
    except Exception as e:
        Path(out_json).write_text(
            json.dumps({"ok": False, "error_type": type(e).__name__, "message": str(e)}),
            encoding="utf-8",
        )


def run_mesh(in_json: str, out_json: str):
    _ensure_root()
    payload = json.loads(Path(in_json).read_text(encoding="utf-8"))
    stl = Path(payload["stl"])
    out_dir = Path(payload["out_dir"])
    base = payload["base"]

    import trimesh
    from app.modules.drawing_to_3d import validation

    mesh = trimesh.load(str(stl), force="mesh")
    try:
        mesh.fix_normals()
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="CADNeutralGray",
                baseColorFactor=[186, 192, 200, 255],
                metallicFactor=0.12,
                roughnessFactor=0.52,
                doubleSided=True,
            )
        )
    except Exception:
        pass
    paths = {}
    obj = out_dir / f"{base}.obj"
    mesh.export(str(obj), include_normals=True)
    paths["obj"] = str(obj)
    glb = out_dir / f"{base}.glb"
    mesh.export(str(glb), include_normals=True)
    paths["glb"] = str(glb)
    del mesh
    mesh_rep = validation.validate_mesh(stl)
    Path(out_json).write_text(json.dumps({"ok": True, "paths": paths, "mesh": mesh_rep}), encoding="utf-8")


def main():
    if len(sys.argv) < 4:
        raise SystemExit("Usage: cad_worker.py <mode:cad|mesh> <in_json> <out_json>")
    mode, in_json, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "cad":
        run_cad(in_json, out_json)
    elif mode == "mesh":
        run_mesh(in_json, out_json)
    else:
        raise SystemExit(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
