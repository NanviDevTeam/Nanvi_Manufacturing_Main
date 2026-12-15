"""STEP / STL / OBJ / GLB / DXF export (all free libraries)."""
from pathlib import Path


class _LazyCQ:
    _mod = None

    def __getattr__(self, name):
        if self._mod is None:
            from inspection.build3d import load_cadquery
            self._mod = load_cadquery()
        return getattr(self._mod, name)


cq = _LazyCQ()


def export_all(wp, out_dir: Path, base: str) -> dict:
    import trimesh
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    step = out_dir / f"{base}.step"; cq.exporters.export(wp, str(step)); paths["step"] = step
    stl = out_dir / f"{base}.stl"; cq.exporters.export(wp, str(stl), tolerance=0.01, angularTolerance=0.1); paths["stl"] = stl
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
    obj = out_dir / f"{base}.obj"; mesh.export(str(obj), include_normals=True); paths["obj"] = obj
    glb = out_dir / f"{base}.glb"; mesh.export(str(glb), include_normals=True); paths["glb"] = glb
    try:  # DXF: footprint (bottom face outline) - only where a flat face exists
        dxf = out_dir / f"{base}.dxf"
        face = wp.faces("<Z").val()
        cq.exporters.exportDXF(cq.Workplane("XY").add(face.Wires() if hasattr(face, "Wires") else face), str(dxf))
        paths["dxf"] = dxf
    except Exception:
        pass
    return paths
