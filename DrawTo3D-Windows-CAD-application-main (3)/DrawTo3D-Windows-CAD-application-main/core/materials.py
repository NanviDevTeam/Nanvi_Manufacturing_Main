"""Materials the user can give the model: metal, wood, glass, plastic.

A choice sets the look in the 3D view and the colour and transparency in the STEP file.  It never changes
the shape, and it does not replace a material that the drawing names.
"""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class Material:
    name: str
    group: str
    color: RGB
    metallic: float = 0.0
    roughness: float = 0.4
    opacity: float = 1.0
    wood: tuple[RGB, RGB] | None = None  # early wood, late wood (the dark rings)
    density: float | None = None  # g/cm³, typical; None where it depends on the grade
    reflect: RGB | None = None  # metals: measured share of red, green, blue light they reflect
    grooves: float = 0.0  # how strongly the marks of turning tilt the surface
    plain: bool = False  # the neutral CAD look, without reflections


DEFAULT = "Standard"
MATERIALS = {
    m.name: m
    for m in (
        Material(DEFAULT, "", (0.74, 0.77, 0.81), plain=True),
        Material(
            "Polished steel", "Metal", (0.80, 0.81, 0.83), 1.0, 0.20, density=7.85, reflect=(0.62, 0.625, 0.64), grooves=0.05
        ),
        Material(
            "Brushed aluminium", "Metal", (0.88, 0.89, 0.91), 1.0, 0.34, density=2.7, reflect=(0.912, 0.914, 0.92), grooves=0.12
        ),
        Material("Brass", "Metal", (0.90, 0.70, 0.34), 1.0, 0.20, density=8.5, reflect=(0.88, 0.61, 0.22), grooves=0.05),
        Material("Copper", "Metal", (0.93, 0.55, 0.40), 1.0, 0.22, density=8.96, reflect=(0.93, 0.48, 0.33), grooves=0.05),
        Material("Black steel", "Metal", (0.36, 0.37, 0.40), 0.9, 0.32, density=7.85, reflect=(0.13, 0.135, 0.15), grooves=0.05),
        Material("Oak", "Wood", (1.0, 1.0, 1.0), 0.0, 0.55, wood=((0.80, 0.60, 0.38), (0.58, 0.38, 0.20)), density=0.75),
        Material("Walnut", "Wood", (1.0, 1.0, 1.0), 0.0, 0.48, wood=((0.46, 0.29, 0.18), (0.24, 0.14, 0.085)), density=0.65),
        Material("Clear glass", "Glass", (0.80, 0.90, 0.92), 0.0, 0.05, opacity=0.28, density=2.5),
        Material("Blue glass", "Glass", (0.16, 0.42, 0.80), 0.0, 0.05, opacity=0.42, density=2.5),
        Material("White plastic", "Plastic", (0.90, 0.90, 0.89), 0.0, 0.32),
        Material("Black plastic", "Plastic", (0.17, 0.17, 0.18), 0.0, 0.34),
        Material("Red plastic", "Plastic", (0.78, 0.07, 0.06), 0.0, 0.30),
        Material("Blue plastic", "Plastic", (0.05, 0.22, 0.70), 0.0, 0.30),
    )
}


def get(name: str | None) -> Material:
    return MATERIALS.get(name or "", MATERIALS[DEFAULT])


def flat_color(m: Material) -> RGB:
    """One colour that stands for the material where no grain can be shown (a STEP file)."""
    if m.wood is None:
        return m.color
    early, late = m.wood
    return tuple(round(0.65 * a + 0.35 * b, 3) for a, b in zip(early, late, strict=True))
