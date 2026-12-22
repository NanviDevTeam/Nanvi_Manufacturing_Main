"""Family A builder: revolve the recipe's closed half-profile 360° about Z.

Deterministic: the same recipe always gives the same solid.
"""

from __future__ import annotations

import logging
import math

import cadquery as cq

from core.models.recipe import RevolvedPart

log = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


def build_revolved(part: RevolvedPart) -> cq.Solid:
    if part.cuts:
        return _cut(build_revolved(part.model_copy(update={"cuts": []})), part)
    if part.bore is None:
        return _revolve(part)
    solids = _revolve(part).cut(build_bore(part)).Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise BuildError("The off-centre bore does not leave one valid body.")
    return solids[0]


def _cut(solid: cq.Solid, part: RevolvedPart) -> cq.Solid:
    z0, z1 = (f(s.start[0] for s in part.segments) for f in (min, max))
    length, over = z1 - z0, 1.0
    for c in part.cuts:
        a, b = c.start, c.start + c.depth if c.depth else length
        a, b = (a - over if a < 1e-6 else a), (b + over if b > length - 1e-6 else b)  # cut clean through an end face
        a, b = (z0 + a, z0 + b) if c.end == "left" else (z1 - b, z1 - a)
        wp = cq.Workplane("XY", origin=(c.x, c.y, a))
        wp = wp.circle(c.size / 2) if c.shape == "round" else wp.polygon(6, c.size / math.cos(math.pi / 6))
        solid = solid.cut(wp.extrude(b - a).val())
    solids = solid.clean().Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise BuildError("The holes cut the part into pieces." if len(solids) > 1 else "The holes leave no valid body.")
    return solids[0]


def build_bore(part: RevolvedPart) -> cq.Solid:
    return _revolve(part.bore).translate(cq.Vector(part.bore_offset, 0, 0))


def _revolve(part: RevolvedPart) -> cq.Solid:
    segs = part.segments
    if len(segs) < 3:
        raise BuildError("A revolved profile needs at least three sides.")
    for k, s in enumerate(segs):
        nxt = segs[(k + 1) % len(segs)]
        if abs(s.end[0] - nxt.start[0]) > 1e-6 or abs(s.end[1] - nxt.start[1]) > 1e-6:
            raise BuildError(f"Profile is not closed between side {k + 1} and {k + 2}.")
        if min(s.start[1], s.end[1]) < -1e-9:
            raise BuildError("Profile crosses the axis (negative radius).")

    # Sketch on XZ: local x = radius (global X), local y = axial (global Z).
    wp = cq.Workplane("XZ").moveTo(segs[0].start[1], segs[0].start[0])
    for k, s in enumerate(segs):
        end = (s.end[1], s.end[0]) if k < len(segs) - 1 else (segs[0].start[1], segs[0].start[0])
        if s.kind == "line":
            wp = wp.lineTo(*end)
        else:
            if s.mid is None:
                raise BuildError(f"Arc side {k + 1} has no mid point.")
            wp = wp.threePointArc((s.mid[1], s.mid[0]), end)
    wp = wp.close()
    solid = wp.revolve(360, (0, 0, 0), (0, 1, 0)).val()
    if not isinstance(solid, cq.Solid):
        solids = solid.Solids()
        if len(solids) != 1:
            raise BuildError(f"Revolve produced {len(solids)} bodies, expected 1.")
        solid = solids[0]
    if not solid.isValid():
        raise BuildError("The revolved solid failed the B-rep validity check.")
    log.info("Built revolved solid: volume %.3f mm³, %d faces", solid.Volume(), len(solid.Faces()))
    return solid
