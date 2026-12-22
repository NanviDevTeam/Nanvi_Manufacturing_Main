"""Drawing -> recipe -> solid -> STEP (+ report), usable from the GUI and the command line.

    python -m core.pipeline drawing.pdf -o part.step [--compare reference.step] [--stl part.stl]

Family A (revolved) parts: a dimensioned section view is used when the drawing has one;
an isometric wireframe without dimensions is the fallback (needs a scale reference).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from core.models.recipe import PartFamily, PartRecipe

log = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    recipe: PartRecipe
    solid: object  # cq.Solid
    step_path: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    dimension_use: list[dict] = field(default_factory=list)
    comparison: dict | None = None
    preview_png: Path | None = None
    section: object = None  # SectionResult the model was built from (for verification)
    verification: dict | None = None  # strict check of the model against its drawing
    product_name: str = ""
    look: object = None  # core.materials.Material the STEP file was written with

    def save_step(self, path: str | Path, look=None) -> Path:
        """Write the STEP file, coloured as ``look``; the material the drawing states goes in as well."""
        from core.export.step import export_step

        self.step_path = export_step(self.solid, path, self.product_name, look, self.recipe.material)
        self.look = look
        return self.step_path

    def report(self) -> dict:
        from core.validate.drawing_check import public

        part = self.recipe.revolved
        return {
            "source": self.recipe.source_drawing,
            "family": self.recipe.family.value,
            "material": self.recipe.material,
            "appearance": getattr(self.look, "name", None),
            "step": str(self.step_path) if self.step_path else None,
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
            "checks": self.checks,
            "dimensions": self.dimension_use,
            "notes_for_review": part.notes if part else [],
            "derivation": part.info if part else [],
            "profile": [s.model_dump() for s in part.segments] if part else [],
            "comparison": self.comparison,
            "verification": public(self.verification),
        }


class NotReadable(RuntimeError):
    """The sheet gives no part by itself; the user can enter it by hand."""


def _passes(sec, tb, page) -> bool:
    """Can this reading of the sheet be built, and does the result agree with the drawing?"""
    from core.builders.revolved import build_revolved
    from core.validate.drawing_check import verify
    from core.validate.remeasure import mass_kg

    recipe = PartRecipe(family=PartFamily.REVOLVED, title_block=tb, revolved=sec.part, material=tb.material if tb else None)
    try:
        solid = build_revolved(sec.part)
        checks = {"mass_kg": mass_kg(solid, recipe.material or "")}
        res = ConversionResult(recipe=recipe, solid=solid, timings={}, checks=checks, dimension_use=[], section=sec)
        return verify(res, page)["verdict"] != "FAIL"
    except Exception as exc:  # noqa: BLE001 - the CAD kernel raises many types; this reading is no good
        log.debug("A reading of the sheet could not be built: %s", exc)
        return False


def suggested_part(doc):
    """What the round views and their section show (core.analysis.end_views.Suggestion), or None."""
    from core.analysis.end_views import suggest
    from core.models.drawing import Projection

    tb = doc.title_block
    scale = tb.sheet_scale[0] / tb.sheet_scale[1] if tb and tb.sheet_scale else 1.0
    first = bool(tb) and tb.projection == Projection.FIRST_ANGLE
    return suggest(doc.pages[0], scale, first) if doc.pages else None


def propose_part(doc, progress=lambda p: None, cancelled=lambda: False):
    """A start for the form in which the part is entered by hand: a Suggestion, or None."""
    from core.analysis.end_views import Suggestion
    from core.manual import InputError, check, steps_of

    got = suggested_part(doc)
    if got is not None and got.part.cuts:
        return got
    try:  # without holes beside the axis the section says more: it is also read on sheets printed at an odd scale
        sec = read_section(doc)
        part = steps_of(sec.part)
        check(part) if part else None
    except (RuntimeError, InputError) as exc:
        log.debug("No steps from the section: %s", exc)
        return got
    if part is None:
        return got
    why = "measured on the section" if sec.measured or sec.doubt else "read from the section"
    return Suggestion(part, [why] * len(part.outside), [why] * len(part.inside))


def read_section(doc, values: dict[str, float] | None = None):
    """SectionResult of a loaded drawing, built at ``values`` where given (see core.choices)."""
    from core.analysis.section_profile import SectionError, section_to_part

    tb = doc.title_block
    sheet_scale = tb.sheet_scale[0] / tb.sheet_scale[1] if tb and tb.sheet_scale else 1.0
    try:
        sec = section_to_part(doc.pages[0], sheet_scale, values=values, accept=lambda sec: _passes(sec, tb, doc.pages[0]))
        if sec.measured and (seen := suggested_part(doc)) and seen.part.cuts:
            raise NotReadable(
                "The sizes on this sheet could not be read reliably, and the part has holes beside its axis. "
                "The app measured the part on its views instead."
            )
        return sec
    except SectionError as exc:
        from core.importers.scan_file import PASTED

        pasted = next((w for w in doc.import_warnings if w.startswith(PASTED)), None)
        if pasted:
            raise NotReadable(f"The app could not read this drawing by itself. {pasted}") from exc
        raise NotReadable(f"The app could not read this drawing by itself. {exc}") from exc


def convert(
    drawing_path: str | Path,
    step_path: str | Path | None = None,
    reference_step: str | Path | None = None,
    progress=lambda p: None,
    cancelled=lambda: False,
    values: dict[str, float] | None = None,
    look=None,
) -> ConversionResult:
    from core.builders.revolved import build_revolved
    from core.importers import load_drawing
    from core.validate.remeasure import mass_kg, measure_faces

    t = {}
    t0 = time.perf_counter()
    doc = load_drawing(drawing_path)
    t["import"] = time.perf_counter() - t0
    progress(25)
    if cancelled():
        raise RuntimeError("Cancelled")
    tb = doc.title_block
    page = doc.pages[0]

    t1 = time.perf_counter()
    dim_use: list[dict] = []
    sec = read_section(doc, values)
    part = sec.part
    for k, d in enumerate(sec.dims):
        pd = d.parsed
        dim_use.append(
            {
                "text": d.raw,
                "kind": pd.kind.value,
                "build_value": pd.build,
                "suggested_value": pd.value,
                "confirmed_by_user": pd.chosen is not None,
                "adjusted_to_add_up": pd.chosen is None and pd.adjusted is not None,
                "limits": [pd.lower, pd.upper] if pd.upper is not None else None,
                "reference": pd.is_reference,
                "basic": pd.is_basic,
                "limit": pd.limit_kind,
                "used_for": sec.used.get(k, "not used"),
            }
        )
    t["recipe"] = time.perf_counter() - t1
    progress(50)

    recipe = PartRecipe(
        family=PartFamily.REVOLVED,
        source_drawing=str(drawing_path),
        title_block=tb,
        revolved=part,
        material=tb.material if tb else None,
    )
    t2 = time.perf_counter()
    try:
        solid = build_revolved(part)
    except Exception as exc:
        log.exception("The model could not be built")
        raise NotReadable(
            "The app could not read this drawing by itself: the outline found in the section view does not make a valid solid."
        ) from exc
    t["build"] = time.perf_counter() - t2
    progress(65)

    checks: dict = {"valid": bool(solid.isValid()), "volume_mm3": round(solid.Volume(), 4)}
    m = mass_kg(solid, recipe.material or "")
    if m is not None:
        checks["mass_kg"] = round(m, 4)
        if tb and tb.mass_kg:
            checks["title_block_mass_kg"] = tb.mass_kg
            checks["mass_diff_pct"] = round(100 * (m - tb.mass_kg) / tb.mass_kg, 2)
            checks["mass_ok_5pct"] = abs(m - tb.mass_kg) <= 0.05 * tb.mass_kg
    faces = measure_faces(solid)
    checks["faces"] = {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})}
    checks["diameters"] = sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"})
    checks["fillet_radii"] = sorted({round(f.radius, 4) for f in faces if f.kind == "torus"})

    res = ConversionResult(recipe=recipe, solid=solid, timings=t, checks=checks, dimension_use=dim_use, section=sec)
    res.product_name = (
        " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x) or Path(drawing_path).stem
    )
    if step_path:
        t3 = time.perf_counter()
        res.save_step(step_path, look)
        t["export"] = time.perf_counter() - t3
    progress(75)
    if cancelled():
        raise RuntimeError("Cancelled")

    from core.validate.drawing_check import verify

    t5 = time.perf_counter()
    try:
        res.verification = verify(res, page)
    except Exception as exc:  # noqa: BLE001 - the model stands, but say clearly that it was not checked
        log.exception("Check against the drawing failed")
        res.verification = {"verdict": "NOT CHECKED", "reason": f"The check stopped with an error: {exc}"}
    t["verify"] = time.perf_counter() - t5
    progress(90)

    if reference_step:
        from core.validate.compare_step import compare, load_step

        t4 = time.perf_counter()
        c = compare(solid, load_step(reference_step))
        t["compare"] = time.perf_counter() - t4
        res.comparison = {
            "reference": str(reference_step),
            "volume_generated": round(c.volume_generated, 4),
            "volume_reference": round(c.volume_reference, 4),
            "volume_diff_pct": c.volume_diff_pct,
            "max_deviation_mm": c.max_deviation,
            "mean_deviation_mm": c.mean_deviation,
            "p95_deviation_mm": c.p95_deviation,
            "bbox_generated": c.bbox_generated,
            "bbox_reference": c.bbox_reference,
            "pass": abs(c.volume_diff_pct) < 1.0 and c.max_deviation < 0.1,
        }
    t["total"] = time.perf_counter() - t0
    progress(100)
    return res


def main(argv: list[str] | None = None) -> int:
    from core.materials import MATERIALS

    ap = argparse.ArgumentParser(prog="drawto3d", description="Convert a 2D drawing into a STEP model.")
    ap.add_argument("drawing")
    ap.add_argument("-o", "--output", help="STEP file to write (default: next to the drawing)")
    ap.add_argument("--material", choices=list(MATERIALS), help="look of the part: colour and transparency in the STEP file")
    ap.add_argument("--compare", help="reference STEP to compare against")
    ap.add_argument("--stl", help="also write an STL mesh")
    ap.add_argument("--png", help="also write a cut-away picture of the model")
    ap.add_argument("--report", help="JSON report path (default: <output>.report.json)")
    ap.add_argument("--list-values", action="store_true", help="list the sizes the drawing leaves open, then stop")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="TEXT=VALUE",
        help='build at your size: --set "54.98/54.96=54.98"',
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out = Path(a.output) if a.output else Path(a.drawing).with_suffix(".step")
    values = {}
    if a.list_values or a.set:
        from core.choices import ValueNotAllowed, parse_value, propose
        from core.importers import load_drawing

        asked = propose(load_drawing(a.drawing))
        if a.list_values:
            for q in asked:
                print(f"{q.text}:  allowed {q.allowed};  suggested {q.suggested:.10g} ({q.why})")
            return 0
        for item in a.set:
            text, _, value = item.rpartition("=")
            hits = [q for q in asked if text.lstrip("Ø") in (q.text.lstrip("Ø"), q.key.split("|")[1])]
            if not hits:
                ap.error(f"--set: the drawing has no open dimension {text!r} (see --list-values)")
            try:
                values.update({q.key: parse_value(value) for q in hits})
            except ValueError:
                ap.error(f"--set: {value!r} is not a number")
    try:
        res = convert(a.drawing, out, a.compare, values=values, look=MATERIALS.get(a.material))
    except Exception as exc:
        if a.set and isinstance(exc, ValueNotAllowed):
            ap.error(str(exc))
        raise
    if a.stl:
        from core.export.step import export_mesh

        export_mesh(res.solid, a.stl)
    if a.png:
        from core.export.preview import render_png

        render_png(res.solid, a.png, title=Path(a.drawing).stem)
    rep = Path(a.report) if a.report else out.with_suffix(".report.json")
    rep.write_text(json.dumps(res.report(), indent=2, default=str), encoding="utf-8")
    print(f"STEP:   {res.step_path}")
    print(f"Report: {rep}")
    print(f"Checks: {json.dumps(res.checks, default=str)}")
    from core.validate.drawing_check import VERDICT_TEXT, reasons

    print(f"Check:  {VERDICT_TEXT[res.verification['verdict']]}")
    for r in reasons(res.verification):
        print(f"  {r}")
    if res.comparison:
        c = res.comparison
        print(
            f"Compare: volume diff {c['volume_diff_pct']:.2e}%  max dev {c['max_deviation_mm']:.2e} mm  "
            f"-> {'PASS' if c['pass'] else 'FAIL'}"
        )
    for n in res.recipe.revolved.info:
        print(f"  info:   {n}")
    for n in res.recipe.revolved.notes:
        print(f"  review: {n}")
    print(f"Time:   {res.timings['total']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
