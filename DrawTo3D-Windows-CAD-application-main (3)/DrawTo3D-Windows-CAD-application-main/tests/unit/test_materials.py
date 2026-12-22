"""Looks of the 3D view: the list, the fallback, the studio and the chooser."""

import numpy as np

from app.widgets import materials


def test_every_kind_is_offered():
    assert {m.group for m in materials.MATERIALS.values()} == {"", "Metal", "Wood", "Glass", "Plastic"}
    for m in materials.MATERIALS.values():
        assert 0 < m.opacity <= 1 and 0 <= m.metallic <= 1 and 0 < m.roughness <= 1
        assert (m.group == "Glass") == (m.opacity < 1)
        assert (m.group == "Wood") == (m.wood is not None)


def test_unknown_material_falls_back():
    assert materials.get(None).plain and materials.get("Unobtainium").name == materials.DEFAULT


def test_studio_picture_is_finite_and_lit():
    a = materials.studio_picture(32)
    assert a.shape == (32, 64, 3) and np.isfinite(a).all() and a.min() > 0 and a.max() > 2 * np.median(a)


def test_grain_leaves_the_cut_faces_alone():
    oak = materials.get("Oak")
    assert materials.shown_color(oak, oak.color).min() == 255  # white marks what gets grain
    assert materials.shown_color(oak, (0.93, 0.55, 0.25)).min() < 200
