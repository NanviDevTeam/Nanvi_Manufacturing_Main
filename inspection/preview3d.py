"""Optional headless PyVista 3D engineering multi-view preview renderer.

Renders crisp 2x2 offscreen PNG snapshots (Isometric, Front, Top, Right Side)
with machined feature edges and lighting for QA reports, thumbnails, and UI
cards. Gracefully returns ``None`` if PyVista or an OpenGL/OSMesa context is
unavailable (e.g. minimal headless cloud containers).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def pyvista_available() -> bool:
    """Return True if PyVista and its plotting backend can be imported."""
    try:
        import pyvista  # type: ignore  # noqa: F401
        import pyvista.plotting  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def render_mesh_multiview_preview(
    mesh_path: str | Path,
    out_png_path: str | Path,
    *,
    window_size: tuple[int, int] = (1024, 768),
    color: str = "#b8c4d0",
    edge_color: str = "#22303c",
    background: str = "#f5f7fa",
    feature_angle_deg: float = 32.0,
) -> Optional[Path]:
    """Render an offscreen 2x2 engineering snapshot PNG via PyVista.

    Returns the saved ``Path`` on success or ``None`` if PyVista/OpenGL fails.
    """
    src = Path(mesh_path)
    if not src.is_file():
        return None
    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    plotter = None
    try:
        import pyvista as pv  # type: ignore

        mesh = pv.read(str(src))
        if mesh is None or mesh.n_points == 0:
            return None

        # Extract sharp machined crease edges cleanly for CAD-style readability
        try:
            edges = mesh.extract_feature_edges(
                boundary_edges=True,
                feature_edges=True,
                manifold_edges=False,
                non_manifold_edges=False,
                feature_angle=float(feature_angle_deg),
            )
        except Exception:
            edges = None

        plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=window_size, border=True, border_color="#d0d7de")
        plotter.set_background(background)

        views = [
            (0, 0, "Isometric", lambda pl: pl.view_isometric()),
            (0, 1, "Front (XZ)", lambda pl: pl.view_xz()),
            (1, 0, "Top (XY)", lambda pl: pl.view_xy()),
            (1, 1, "Right (YZ)", lambda pl: pl.view_yz()),
        ]
        for row, col, title, set_cam in views:
            plotter.subplot(row, col)
            plotter.add_mesh(
                mesh,
                color=color,
                smooth_shading=True,
                specular=0.25,
                specular_power=20.0,
                show_edges=False,
            )
            if edges is not None and edges.n_points > 0:
                plotter.add_mesh(edges, color=edge_color, line_width=1.1)
            plotter.add_text(title, position="upper_left", font_size=10, color="#1f2937")
            plotter.add_axes(line_width=1.5)
            set_cam(plotter)
            plotter.reset_camera()

        plotter.screenshot(str(out_p))
        return out_p if out_p.is_file() else None
    except Exception as exc:
        logger.debug("PyVista offscreen preview skipped (%s)", exc)
        return None
    finally:
        if plotter is not None:
            try:
                plotter.close()
            except Exception:
                pass


__all__ = [
    "pyvista_available",
    "render_mesh_multiview_preview",
]
