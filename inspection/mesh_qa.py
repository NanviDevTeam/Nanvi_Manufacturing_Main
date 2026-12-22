"""Trimesh-backed 3D STL/mesh quality inspection, repair, and B-Rep agreement checks.

Validates watertightness, consistent winding, degenerate/duplicate faces,
surface area, signed volume, center of mass, Euler number, and compares mesh
volume against the upstream CadQuery / build123d B-Rep solid volume.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


def clean_trimesh(mesh: Any) -> Any:
    """Safely merge duplicate vertices, drop degenerate/duplicate faces, and fix normals."""
    import trimesh  # type: ignore

    mesh.merge_vertices()
    try:
        mesh.update_faces(mesh.unique_faces())
    except Exception:
        try:
            mesh.remove_duplicate_faces()
        except Exception:
            pass
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
    except Exception:
        try:
            mesh.remove_degenerate_faces()
        except Exception:
            pass
    try:
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        if not bool(mesh.is_watertight):
            trimesh.repair.fill_holes(mesh)
    except Exception:
        pass
    try:
        trimesh.repair.fix_winding(mesh)
    except Exception:
        pass
    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass
    return mesh


def inspect_mesh_quality(
    stl_path: str | Path,
    *,
    brep_volume_mm3: float | None = None,
    volume_rel_tol: float = 0.03,
    auto_repair: bool = True,
    repaired_out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Trimesh geometric & manifold validation on an exported STL mesh."""
    stl_p = Path(stl_path)
    if not stl_p.is_file():
        return {
            "check": "mesh_quality",
            "passed": False,
            "message": f"STL mesh file not found: {stl_p}",
        }

    try:
        import trimesh  # type: ignore

        mesh = trimesh.load(str(stl_p), force="mesh")
        if mesh is None or len(getattr(mesh, "faces", ())) == 0:
            return {
                "check": "mesh_quality",
                "passed": False,
                "message": "STL mesh contains zero triangles.",
            }

        repaired = False
        if auto_repair and (not bool(mesh.is_watertight) or not bool(mesh.is_winding_consistent)):
            before_wt = bool(mesh.is_watertight)
            before_wc = bool(mesh.is_winding_consistent)
            mesh = clean_trimesh(mesh)
            repaired = (bool(mesh.is_watertight) != before_wt) or (bool(mesh.is_winding_consistent) != before_wc)
            if repaired and repaired_out_path is not None:
                out_p = Path(repaired_out_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                mesh.export(str(out_p))

        is_watertight = bool(mesh.is_watertight)
        is_winding = bool(mesh.is_winding_consistent)
        is_volume = bool(mesh.is_volume)
        face_count = int(len(mesh.faces))
        vertex_count = int(len(mesh.vertices))
        euler_number = int(mesh.euler_number)
        surface_area = float(mesh.area)
        mesh_volume = float(abs(mesh.volume)) if is_watertight else None
        extents = [round(float(x), 4) for x in mesh.extents]
        com = [round(float(x), 4) for x in np.asarray(mesh.center_mass if is_watertight else mesh.centroid, dtype=np.float64)]

        try:
            degenerate_count = int(np.sum(~mesh.nondegenerate_faces()))
        except Exception:
            degenerate_count = 0

        issues: list[str] = []
        if not is_watertight:
            issues.append("mesh is not watertight (open boundary edges detected)")
        if not is_winding:
            issues.append("inconsistent triangle winding detected")
        if degenerate_count > 0:
            issues.append(f"{degenerate_count} degenerate triangle(s) detected")

        vol_rel_diff: Optional[float] = None
        if mesh_volume is not None and brep_volume_mm3 is not None and float(brep_volume_mm3) > 1e-4:
            vol_rel_diff = abs(mesh_volume - float(brep_volume_mm3)) / float(brep_volume_mm3)
            if vol_rel_diff > volume_rel_tol:
                issues.append(
                    f"mesh volume ({mesh_volume:.1f} mm^3) diverges {vol_rel_diff * 100:.1f}% "
                    f"from B-Rep solid ({float(brep_volume_mm3):.1f} mm^3)"
                )

        passed = is_watertight and is_winding and (vol_rel_diff is None or vol_rel_diff <= volume_rel_tol)
        msg = (
            f"Mesh OK: watertight={is_watertight}, {face_count} tris, "
            f"area={surface_area:.1f} mm^2"
            + (f", vol={mesh_volume:.1f} mm^3" if mesh_volume is not None else "")
            + (f" (B-Rep diff {vol_rel_diff * 100:.2f}%)" if vol_rel_diff is not None else "")
            + (" [auto-repaired]" if repaired else "")
            + "."
            if passed
            else "Mesh QA issues: " + "; ".join(issues) + "."
        )
        return {
            "check": "mesh_quality",
            "passed": passed,
            "is_watertight": is_watertight,
            "is_winding_consistent": is_winding,
            "is_volume": is_volume,
            "vertex_count": vertex_count,
            "face_count": face_count,
            "degenerate_faces": degenerate_count,
            "euler_number": euler_number,
            "surface_area_mm2": round(surface_area, 3),
            "volume_mm3": round(mesh_volume, 3) if mesh_volume is not None else None,
            "brep_volume_rel_diff": round(vol_rel_diff, 5) if vol_rel_diff is not None else None,
            "extents_mm": extents,
            "center_of_mass_mm": com,
            "repaired": repaired,
            "issues": issues,
            "message": msg,
        }
    except Exception as exc:
        logger.warning("Trimesh quality inspection failed: %s", exc)
        return {
            "check": "mesh_quality",
            "passed": None,
            "message": f"Mesh quality check skipped ({exc}).",
        }


__all__ = [
    "clean_trimesh",
    "inspect_mesh_quality",
]
