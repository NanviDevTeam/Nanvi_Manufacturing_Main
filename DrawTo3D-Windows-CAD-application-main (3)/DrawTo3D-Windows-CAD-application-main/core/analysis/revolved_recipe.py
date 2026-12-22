"""Turn a recovered half-profile (drawing units) into a RevolvedPart recipe (mm).

Steps, each recorded in the recipe notes:
1. Scale: one known dimension (largest diameter or overall length) sets mm per unit.
2. Centre the part on z = 0.
3. Symmetry: if the profile mirrors onto itself within the measurement noise,
   mirrored vertices are averaged (halves the noise).
4. Regularise: sides that are axial or radial within the noise become exact
   cylinders/planes (otherwise a 0.0003 mm slope turns a cylinder into a cone).
5. Tangent fillets are re-centred on the regularised neighbours.
"""

from __future__ import annotations

import math

import numpy as np

from core.analysis.iso_wireframe import WireframeProfile, _normals_intersection
from core.models.recipe import ProfileSegment, RevolvedPart, ScaleReference


def profile_to_part(
    profile: WireframeProfile,
    ref_kind: str = "max_diameter",
    ref_value_mm: float = 1.0,
    noise_mm: float = 0.01,
    symmetry: bool = True,
    user_confirmed: bool = False,
) -> RevolvedPart:
    V = np.array([[v.t, v.r] for v in profile.vertices], dtype=float)
    if ref_kind == "max_diameter":
        units_per_mm = 2 * profile.max_radius / ref_value_mm
    elif ref_kind == "overall_length":
        units_per_mm = profile.length / ref_value_mm
    else:
        raise ValueError(f"Unknown reference kind {ref_kind}")
    V = V / units_per_mm
    V[:, 0] -= (V[:, 0].max() + V[:, 0].min()) / 2
    n = len(V)
    edges = profile.edges
    notes = [
        f"Scale from {ref_kind.replace('_', ' ')} = {ref_value_mm:g} mm "
        f"({'confirmed by user' if user_confirmed else 'NOT YET CONFIRMED'}).",
        f"View: {profile.view_angle_deg:.2f}° between line of sight and part axis.",
    ]

    # --- symmetry about z = 0 -------------------------------------------------
    symmetric = False
    if symmetry:
        mirror = {}
        for i, (z, r) in enumerate(V):
            d = np.hypot(V[:, 0] + z, V[:, 1] - r)
            j = int(np.argmin(d))
            if d[j] <= 3 * noise_mm:
                mirror[i] = j
        if len(mirror) == n and all(mirror[mirror[i]] == i for i in mirror):
            symmetric = True
            W = V.copy()
            for i, j in mirror.items():
                W[i, 0] = (V[i, 0] - V[j, 0]) / 2
                W[i, 1] = (V[i, 1] + V[j, 1]) / 2
            dev = float(np.abs(W - V).max())
            V = W
            notes.append(
                f"Profile is symmetric about its mid-plane (max mirror mismatch {2 * dev:.4f} mm); mirrored points averaged."
            )

    # --- regularise axial / radial sides ---------------------------------------
    parent = list(range(2 * n))  # 0..n-1: z of vertex, n..2n-1: r of vertex

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    snapped = 0
    for e in edges:
        if e.kind == "arc":
            continue
        dz, dr = V[e.j] - V[e.i]
        if abs(dr) <= noise_mm and abs(dz) > noise_mm:  # cylinder
            parent[find(n + e.i)] = find(n + e.j)
            snapped += 1
        elif abs(dz) <= noise_mm and abs(dr) > noise_mm:  # plane
            parent[find(e.i)] = find(e.j)
            snapped += 1
    for base in (0, n):
        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(base + i), []).append(i)
        col = 0 if base == 0 else 1
        for members in groups.values():
            V[members, col] = V[members, col].mean()
    if snapped:
        notes.append(f"{snapped} sides within {noise_mm} mm of axial/radial were made exact cylinders/planes.")

    # --- segments ----------------------------------------------------------------
    segs: list[ProfileSegment] = []
    for k, e in enumerate(edges):
        a, b = V[e.i], V[e.j]
        if e.kind != "arc":
            dz, dr = b - a
            face = "cylinder" if dr == 0 else "plane" if dz == 0 else "cone"
            if face == "cone":
                ang = math.degrees(math.atan2(abs(dr), abs(dz)))
                note = f"{min(abs(dz), abs(dr)):.3f} × {max(abs(dz), abs(dr)):.3f}, {ang:.2f}°"
            else:
                note = ""
            segs.append(ProfileSegment(kind="line", start=_t(a), end=_t(b), face=face, note=note))
            continue
        prev_e, next_e = edges[k - 1], edges[(k + 1) % len(edges)]
        center = np.array(e.arc_center) / units_per_mm
        center[0] -= 0  # recentred below
        # Re-centre in the shifted frame: use the stored centre relative to the original vertices.
        orig_a = np.array([profile.vertices[e.i].t, profile.vertices[e.i].r]) / units_per_mm
        center = a + (center - orig_a)
        note = "fitted"
        if prev_e.kind != "arc" and next_e.kind != "arc":
            ct = _normals_intersection(a, a - V[prev_e.i], b, V[next_e.j] - b)
            if ct is not None and abs(np.linalg.norm(a - ct) - np.linalg.norm(b - ct)) <= noise_mm:
                center = ct
                note = "tangent to neighbours"
        radius = float((np.linalg.norm(a - center) + np.linalg.norm(b - center)) / 2)
        mid_dir = np.array(e.arc_mid) / units_per_mm - orig_a + a - center
        mid = center + radius * mid_dir / np.linalg.norm(mid_dir)
        segs.append(
            ProfileSegment(
                kind="arc", start=_t(a), end=_t(b), mid=_t(mid), center=_t(center), radius=radius, face="torus", note=note
            )
        )
    notes.extend(profile.warnings)
    return RevolvedPart(
        segments=segs,
        scale=ScaleReference(
            kind=ref_kind, value_mm=ref_value_mm, drawing_units_per_mm=units_per_mm, user_confirmed=user_confirmed
        ),
        symmetric=symmetric,
        source="isometric wireframe",
        notes=notes,
    )


def _t(p) -> tuple[float, float]:
    return (round(float(p[0]), 6) + 0.0, round(float(p[1]), 6) + 0.0)
