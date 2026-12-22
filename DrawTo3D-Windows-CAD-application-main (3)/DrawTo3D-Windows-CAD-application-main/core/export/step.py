"""STEP AP214 export (mm) with product name, colour, transparency and material."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Quantity import Quantity_Color, Quantity_ColorRGBA, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString, TCollection_HAsciiString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool
from OCP.XSControl import XSControl_WorkSession  # noqa: F401  (keeps OCP init order stable)

from core.materials import Material, flat_color
from core.validate.remeasure import density_for


def material_record(look: Material | None, stated: str | None) -> tuple[str, float | None] | None:
    """(name, density in g/cm³) for the file.  What the drawing states comes first: the look is only a look."""
    if stated and stated.strip():
        return stated.strip(), density_for(stated)
    if look is not None and not look.plain:
        return look.name, look.density
    return None


def _ascii(text: str) -> TCollection_HAsciiString:
    return TCollection_HAsciiString(text.encode("ascii", "replace").decode())


def export_step(
    shape: cq.Shape,
    path: str | Path,
    product_name: str = "DrawTo3D part",
    look: Material | None = None,
    stated_material: str | None = None,
) -> Path:
    """Write ``shape``.  ``look`` gives colour and transparency (None or the standard one: no colour)."""
    path = Path(path)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.product.name", product_name)
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    main = doc.Main()
    label = XCAFDoc_DocumentTool.ShapeTool_s(main).AddShape(shape.wrapped, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(product_name))
    if look is not None and not look.plain:
        color = Quantity_ColorRGBA(Quantity_Color(*flat_color(look), Quantity_TOC_sRGB), look.opacity)
        XCAFDoc_DocumentTool.ColorTool_s(main).SetColor(label, color, XCAFDoc_ColorSurf)
    record = material_record(look, stated_material)
    if record:
        name, density = record
        XCAFDoc_DocumentTool.MaterialTool_s(main).SetMaterial(
            label,
            _ascii(name),
            _ascii("as stated on the drawing" if stated_material and stated_material.strip() else "chosen in DrawTo3D"),
            density or 0.0,
            _ascii("density measure"),
            _ascii("POSITIVE_RATIO_MEASURE"),
        )
    writer = STEPCAFControl_Writer()
    writer.SetColorMode(True)
    writer.SetNameMode(True)
    writer.SetMaterialMode(True)
    if not writer.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError("STEP transfer failed")
    # Name the product (shown as the part name in CAD systems).
    model = writer.ChangeWriter().WS().Model() if hasattr(writer, "ChangeWriter") else writer.Writer().WS().Model()
    try:
        from OCP.StepBasic import StepBasic_Product

        for i in range(1, model.NbEntities() + 1):
            ent = model.Value(i)
            if isinstance(ent, StepBasic_Product):
                ent.SetName(_ascii(product_name))
                ent.SetId(_ascii(product_name))
    except Exception:  # naming is cosmetic; never fail the export over it
        pass
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Could not write {path}")
    return path


def export_mesh(shape: cq.Shape, path: str | Path, tolerance: float = 0.01, angular: float = 0.1) -> Path:
    """STL / OBJ / GLB by extension (STL binary)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".stl":
        cq.exporters.export(cq.Workplane().add(shape), str(path), tolerance=tolerance, angularTolerance=angular)
        return path
    import trimesh

    verts, tris = shape.tessellate(tolerance, angular)
    mesh = trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris, process=True)
    mesh.export(str(path))
    return path
