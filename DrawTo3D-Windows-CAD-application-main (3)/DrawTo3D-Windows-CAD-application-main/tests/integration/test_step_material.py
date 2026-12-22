"""The STEP file carries colour, transparency and material, checked by reading the file back."""

import re

import pytest

from core.export.step import export_step, material_record
from core.materials import MATERIALS, flat_color
from core.pipeline import convert
from core.validate.compare_step import load_step


@pytest.fixture(scope="module")
def bush(tmp_path_factory):
    from tests.sample_drawings import make_section_pdf

    return convert(make_section_pdf(tmp_path_factory.mktemp("d") / "bush.pdf"))


def read_back(path):
    """(colour with opacity, [(material, density)]) as another CAD program finds them."""
    from OCP.Quantity import Quantity_ColorRGBA, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    r = STEPCAFControl_Reader()
    r.SetColorMode(True)
    r.SetMatMode(True)
    r.ReadFile(str(path))
    assert r.Transfer(doc)
    tool, seq = XCAFDoc_DocumentTool.ColorTool_s(doc.Main()), TDF_LabelSequence()
    tool.GetColors(seq)
    colors = []
    for i in range(1, seq.Length() + 1):
        c = Quantity_ColorRGBA()
        tool.GetColor_s(seq.Value(i), c)
        rgb = c.GetRGB().Values(Quantity_TOC_sRGB)
        colors.append((*rgb, c.Alpha()))
    return colors


@pytest.mark.parametrize("name", [n for n, m in MATERIALS.items() if not m.plain])
def test_colour_and_transparency_arrive(bush, tmp_path, name):
    m = MATERIALS[name]
    path = export_step(bush.solid, tmp_path / "a.step", "Bush", m)
    got = read_back(path)
    assert any(c == pytest.approx((*flat_color(m), m.opacity), abs=0.005) for c in got), got
    assert f"'{name}'" in path.read_text()
    assert load_step(path).Volume() == pytest.approx(bush.solid.Volume(), rel=1e-9)


def test_standard_look_writes_no_colour(bush, tmp_path):
    assert read_back(export_step(bush.solid, tmp_path / "a.step", "Bush", MATERIALS["Standard"])) == []


def test_the_drawings_material_is_kept(bush, tmp_path):
    brass = MATERIALS["Brass"]
    assert material_record(brass, "STEEL C45")[0] == "STEEL C45"
    assert material_record(brass, None) == ("Brass", brass.density)
    assert material_record(MATERIALS["Standard"], " ") is None
    text = export_step(bush.solid, tmp_path / "a.step", "Bush", brass, "ALUMINIUM 6061").read_text()
    assert "ALUMINIUM 6061" in text and "'Brass'" not in text and "COLOUR_RGB" in text


def test_unknown_density_is_not_written_as_zero(bush, tmp_path):
    text = export_step(bush.solid, tmp_path / "a.step", "Bush", MATERIALS["Red plastic"]).read_text()
    assert "Red plastic" in text and not re.search(r"POSITIVE_RATIO_MEASURE\(0\.", text)


def test_conversion_and_save_again_in_the_app(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox

    from app.main_window import MainWindow
    from tests.sample_drawings import make_section_pdf

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    win = MainWindow()
    win.settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    win.model_view.set_material("Copper")
    out = tmp_path / "bush.step"
    win.convert_file(str(make_section_pdf(tmp_path / "bush.pdf")), str(out), blocking=True)
    assert read_back(out)[0] == pytest.approx((*MATERIALS["Copper"].color, 1), abs=0.005)
    win.model_view.set_material("Blue glass")
    assert read_back(out)[0][3] == pytest.approx(1)  # a file is never rewritten without being asked
    assert win.save_step(str(out))
    assert read_back(out)[0][3] == pytest.approx(MATERIALS["Blue glass"].opacity, abs=0.005)
