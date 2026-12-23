"""Comprehensive tests for universal 2D engineering drawing patterns & structural fallback."""

from __future__ import annotations

import pytest

from inspection.detect import (
    _BALLOON_INT_RE,
    _SURFACE_FINISH_RE,
    _format_balloon_match,
    _is_non_dimension_noise,
    _map_dimension_type_to_class,
)
from inspection.drawing_patterns import (
    ENCLOSED_BALLOON_MAP,
    format_balloon_id,
    normalize_multilang_qualifiers,
    parse_unknown_structure,
)
from inspection.parser import parse_dimension, parse_gdt_frame, parse_general_tolerance
from inspection.report import suggest_inspection_method
from inspection.validate import format_callout_overlay_label


@pytest.mark.parametrize(
    "raw,exp_type,exp_sub,exp_nom,exp_unit",
    [
        # Spherical, controlled radius, square, hex, A/F
        ("SØ25.0 ±0.1", "diameter", "spherical_diameter", 25.0, "mm"),
        ("SR12.5 ±0.2", "radius", "spherical_radius", 12.5, "mm"),
        ("CR0.8 MAX", "radius", "controlled_radius", 0.8, "mm"),
        ("□20 ±0.1", "linear", "square", 20.0, "mm"),
        ("SQ 15 ±0.2", "linear", "square", 15.0, "mm"),
        ("HEX 17", "linear", "hex_af", 17.0, "mm"),
        ("17 A/F ±0.1", "linear", "across_flats", 17.0, "mm"),
        ("24 SW", "linear", "across_flats", 24.0, "mm"),
        # DMS angles
        ("45°30'15\" ±0°05'", "angle", "dms_angle", 45.504167, "deg"),
        ("12° 30'", "angle", "dms_angle", 12.5, "deg"),
        # Arc & chord length
        ("ARC 45.2 ±0.3", "linear", "arc_length", 45.2, "mm"),
        ("⌒25.4 ±0.3", "linear", "arc_length", 25.4, "mm"),
        ("CHORD 18.0 ±0.2", "linear", "chord_length", 18.0, "mm"),
        # Extended global threads
        ("#10-32 UNF-2B THRU", "thread", "unified_numbered_thread", 0.19, "in"),
        ("Tr20x4-7H", "thread", "tr_thread", 20.0, "mm"),
        ("ACME 1/2-10-2G", "thread", "acme_thread", 0.5, "in"),
        ("MJ10x1.25-4h6h", "thread", "mj_thread", 10.0, "mm"),
        ("G1/2-A", "thread", "g_thread", 0.5, "mm"),
        ("Rp3/8", "thread", "rp_thread", 0.375, "mm"),
        ("Pg16", "thread", "pg_thread", 16.0, "mm"),
        ("Rd40x1/6", "thread", "rd_thread", 40.0, "mm"),
        ("BSF 3/8", "thread", "bsf_thread", 0.375, "in"),
        ("1/4-28 UNJ-3A", "thread", "unj_thread", 0.25, "in"),
        # Existing Unified fractional thread must remain a thread (not fraction!)
        ('3/8"-16 UNC', "thread", None, 0.375, "in"),
        # ISO 286 fits
        ("Ø25 H7", "diameter", "iso_fit", 25.0, "mm"),
        ("Ø25 H7/g6", "diameter", "iso_fit", 25.0, "mm"),
        ("40 h6", "linear", "iso_fit", 40.0, "mm"),
        # Fractional & feet-inches
        ("2'-6 1/2\"", "linear", "feet_inches", 30.5, "in"),
        ("1-3/8\" ±1/64", "linear", "fractional_inch", 1.375, "in"),
        ("3/4\" ±.010", "linear", "fractional_inch", 0.75, "in"),
        # Taper, slope, Morse, draft
        ("TAPER 1:10", "angle", "taper", 2.862405, "deg"),
        ("SLOPE 1:100", "angle", "slope", 0.572939, "deg"),
        ("∠ 1:20", "angle", "taper", 1.432096, "deg"),
        ("MT3", "angle", "morse_taper", 3.0, "MT"),
        ("3° DRAFT ±0.5°", "angle", "draft_angle", 3.0, "deg"),
        # Hole features, slots, keyways, grooves, DIN standards
        ("CBORE Ø16 ↧ 8", "diameter", "counterbore", 16.0, "mm"),
        ("CSK Ø12 x 90°", "diameter", "countersink", 12.0, "mm"),
        ("SF Ø20", "diameter", "spotface", 20.0, "mm"),
        ("SLOT 8 x 25", "linear", "slot", 8.0, "mm"),
        ("KEYWAY 6 x 2.8", "linear", "keyway", 6.0, "mm"),
        ("UNDERCUT DIN 509-E0.8x0.3", "linear", "standard_feature", 0.8, "mm"),
        ("DIN 6885-A 6x6", "linear", "standard_feature", 6.0, "mm"),
        # Edge break / ISO 13715
        ("BREAK EDGE 0.2-0.5", "chamfer", "edge_break", 0.35, "mm"),
        ("ISO 13715 -0.2/-0.5", "chamfer", "edge_break", 0.35, "mm"),
        # Sheet metal bends
        ("UP 90° R2.0", "angle", "sheet_metal_bend", 90.0, "deg"),
        ("DOWN 45° R1.5", "angle", "sheet_metal_bend", 45.0, "deg"),
        # Weld callouts
        ("a5 6x50(100)", "linear", "weld", 5.0, "mm"),
        ("FILLET 6", "linear", "weld", 6.0, "mm"),
        # Hardness & case depth
        ("58-62 HRC", "linear", "hardness", 60.0, "HRC"),
        ("450 HV10", "linear", "hardness", 450.0, "HV10"),
        ("220 HBW", "linear", "hardness", 220.0, "HBW"),
        ("CASE DEPTH 0.5-0.8 mm", "depth", "case_depth", 0.65, "mm"),
    ],
)
def test_extended_global_2d_patterns(raw, exp_type, exp_sub, exp_nom, exp_unit):
    res = parse_dimension(raw)
    assert res is not None, f"Failed to parse: {raw!r}"
    assert res["type"] == exp_type, f"{raw!r}: got type={res['type']}"
    if exp_sub is not None:
        assert res.get("sub_type") == exp_sub, f"{raw!r}: got sub_type={res.get('sub_type')}"
    assert res["nominal"] == pytest.approx(exp_nom, abs=1e-4), f"{raw!r}: got nom={res['nominal']}"
    assert res["unit"] == exp_unit, f"{raw!r}: got unit={res['unit']}"


def test_multilang_qualifiers_normalized():
    s, notes = normalize_multilang_qualifiers("Ø10 TIEFE 15 DURCHGANG SCHLÜSSELWEITE 17 均布")
    assert "DEEP" in s
    assert "THRU" in s
    assert "A/F" in s
    assert "EQ SP" in s
    assert len(notes) >= 3


@pytest.mark.parametrize(
    "novel_callout,exp_nom,exp_unit",
    [
        ("ΔX 42.5 ±0.15 mm", 42.5, "mm"),
        ("FOOBAR_SPEC 12.0..14.0 mm", 13.0, "mm"),
        ("⟨K⟩ 3.25 +0.1/-0.05 in", 3.25, "in"),
        ("Z-AXIS_GAP 8.5 MAX", 8.5, "mm"),
        ("NEW_TAG Ø19.2 ±0.3", 19.2, "mm"),
        ("CUSTOM 5x 10.5-11.5 mm", 11.0, "mm"),
    ],
)
def test_future_novel_structure_universal_fallback(novel_callout, exp_nom, exp_unit):
    res = parse_dimension(novel_callout)
    assert res is not None, f"Universal fallback dropped novel syntax: {novel_callout!r}"
    assert res["nominal"] == pytest.approx(exp_nom, abs=1e-4)
    assert res["unit"] == exp_unit
    assert res["needs_review"] is True
    assert res.get("pattern_family") == "universal_fallback"
    assert "fallback" in str(res.get("note") or "").lower()


def test_universal_fallback_rejects_noise():
    assert parse_unknown_structure("HELLO WORLD", "HELLO WORLD") is None
    assert parse_unknown_structure("2026-12-22", "2026-12-22") is None
    assert parse_unknown_structure("user@example.com", "user@example.com") is None
    assert parse_unknown_structure("AB123", "AB123") is None
    assert parse_unknown_structure("1234567", "1234567") is None


def test_extended_general_tolerance_standards():
    assert "DIN 7168" in parse_general_tolerance("DIN 7168-m").standard
    assert parse_general_tolerance("DIN 7168-m").iso_class == "m"
    assert "JIS B 0405" in parse_general_tolerance("JIS B 0405-f").standard
    assert "GB/T 1804" in parse_general_tolerance("GB/T 1804-c").standard
    assert "GOST 30893" in parse_general_tolerance("GOST 30893-m").standard
    assert "ISO 22081" in parse_general_tolerance("ISO 22081").standard


def test_extended_gdt_modifiers():
    g = parse_gdt_frame("⌓ 0.2 CZ A B")
    assert g is not None
    assert g["characteristic"] == "profile_of_surface"
    assert "CZ" in g["modifiers"]
    assert g["datums"] == ["A", "B"]

    g2 = parse_gdt_frame("⊕ Ø0.1 Ⓜ UZ A")
    assert g2 is not None
    assert "UZ" in g2["modifiers"]
    assert "MMC" in g2["modifiers"]


def test_extended_surface_finish_regex():
    for sf in ("Ra 1.6", "Rz 6.3 µm", "Rmax 12.5", "Rsm 0.08", "Sz 4.0", "RMS 32", "AA 63", "N7", "▽▽▽ 1.6"):
        assert _SURFACE_FINISH_RE.search(sf), f"Surface finish missed: {sf!r}"


def test_extended_balloon_formats_and_enclosed_unicode():
    assert format_balloon_id("42") == 42
    assert format_balloon_id("#7") == 7
    assert format_balloon_id("(12)") == 12
    assert format_balloon_id("[5]") == 5
    assert format_balloon_id("21-1") == "21-1"
    assert format_balloon_id("21.2") == "21.2"
    assert format_balloon_id("3a") == "3A"
    assert format_balloon_id("①") == 1
    assert format_balloon_id("㊿") == 50
    assert format_balloon_id("❶") == 1
    assert format_balloon_id("⓴") == 20
    assert ENCLOSED_BALLOON_MAP["㊱"] == 36
    m = _BALLOON_INT_RE.fullmatch("21.3")
    assert m is not None and _format_balloon_match(m) == "21.3"


def test_noise_guard_preserves_new_engineering_types():
    for valid in ("Ø25 H7/g6", "58-62 HRC", "450 HV10", "Tr20x4-7H", "CBORE Ø16 ↧ 8", "UP 90° R2.0", "ARC 45.2 ±0.3", "Rmax 12.5", "ISO 13715 -0.2/-0.5"):
        assert not _is_non_dimension_noise(valid), f"Valid callout dropped as noise: {valid!r}"


def test_class_mapping_overlay_printing_and_metrology():
    for raw, exp_cls, exp_substr in [
        ("SØ25.0 ±0.1", "diameter_dim", "SØ25"),
        ("SR12.5 ±0.2", "radius_dim", "SR12.5"),
        ("□20 ±0.1", "linear_dim", "□20"),
        ("Ø25 H7/g6", "diameter_dim", "H7/g6"),
        ("58-62 HRC", "linear_dim", "58-62 HRC"),
        ("Tr20x4-7H", "diameter_dim", "Tr20x4-7H"),
        ("UP 90° R2.0", "angle_dim", "UP 90° R2"),
        ("ARC 45.2 ±0.3", "linear_dim", "⌒45.2"),
        ("TAPER 1:10", "angle_dim", "TAPER 1:10"),
        ("a5 6x50(100)", "linear_dim", "weld a5"),
    ]:
        p = parse_dimension(raw)
        assert p is not None
        cls = _map_dimension_type_to_class(p)
        assert cls == exp_cls, f"{raw}: expected {exp_cls}, got {cls}"
        item = {"cls": cls, "balloon_number": "12.1", "parsed": p, "text": raw}
        lbl = format_callout_overlay_label(item)
        assert "#12.1" in lbl and exp_substr in lbl, f"{raw}: got label {lbl!r}"
        method = suggest_inspection_method(item)
        assert method


def test_detect_unified_patterns_and_paragraph_extraction():
    from inspection.detect import (
        _EXPLICIT_DEPTH_TOKEN_RE,
        _GDT_LEAD_CHARS,
        _HOLE_CALLOUT_PREFIX_RE,
        _PROP_NOTICE_RE,
        _ROUGHNESS_PROCESS_WORDS,
        _extract_paragraph_callout_specs,
    )
    from inspection.drawing_patterns import (
        BARE_NOM_RE,
        BOM_MATERIAL_TOKEN_RE,
        QTY_PREFIX_RE,
        RC_PREFIX_RE,
        extract_surface_finish_info,
    )

    # Surface finish extractor keeps exact parameter & unit (uin vs um)
    sf_uin = extract_surface_finish_info("RMS 32 µin")
    assert sf_uin["parameter"].upper() == "RMS"
    assert sf_uin["value"] == 32.0
    assert sf_uin["unit"] == "uin"
    sf_rmax = extract_surface_finish_info("Rmax 12.5 µm")
    assert sf_rmax["parameter"].lower() == "rmax"
    assert sf_rmax["value"] == 12.5
    assert sf_rmax["unit"] == "um"

    # Extended depth, hole, qty, bare nominal, split RC prefix, GD&T lead chars
    assert _EXPLICIT_DEPTH_TOKEN_RE.search("TIEFE 15")
    assert _EXPLICIT_DEPTH_TOKEN_RE.search("深さ 12")
    assert _HOLE_CALLOUT_PREFIX_RE.match("CBORE Ø16")
    assert _HOLE_CALLOUT_PREFIX_RE.match("Tr20x4-7H")
    assert _HOLE_CALLOUT_PREFIX_RE.match("#10-32 UNF")
    assert QTY_PREFIX_RE.match("QTY 4")
    assert QTY_PREFIX_RE.match("4×")
    assert QTY_PREFIX_RE.match("4 NOS")
    assert BARE_NOM_RE.match("SØ25.0")
    assert BARE_NOM_RE.match("□20")
    assert BARE_NOM_RE.match("3/8\"")
    assert RC_PREFIX_RE.match("SR0.")
    assert RC_PREFIX_RE.match("CR0")
    assert {"□", "◻", "▫", "‖"}.issubset(_GDT_LEAD_CHARS)
    assert {"ANODIZED", "EDM", "MACHINED", "GESCHLIFFEN"}.issubset(_ROUGHNESS_PROCESS_WORDS)
    assert _PROP_NOTICE_RE.search("CONFIDENTIAL INFORMATION — ALL RIGHTS RESERVED")
    assert _PROP_NOTICE_RE.search("PERMISSION OF HUTCHINSON")
    assert BOM_MATERIAL_TOKEN_RE.search("AL 6061-T6")
    assert BOM_MATERIAL_TOKEN_RE.search("AISI 316L")

    # Extended paragraph callout extraction
    specs = _extract_paragraph_callout_specs("CBORE Ø16 ↧ 8, Tr20x4-7H, KEYWAY 6 x 2.8, 58-62 HRC, CASE DEPTH 0.5-0.8 mm")
    joined = " | ".join(lbl for _, lbl, _ in specs).upper()
    for needle in ("CBORE", "TR20X4", "KEYWAY", "HRC", "CASE DEPTH"):
        assert needle in joined, f"Missing {needle!r} in extracted specs: {joined}"


def test_balloon_overlay_feature_labels():
    cases = [
        ("CBORE Ø16 ↧ 8", "CBORE Ø16 ↓8"),
        ("CSK Ø12 x 90°", "CSK Ø12 x 90°"),
        ("SF Ø20", "SF Ø20"),
        ("KEYWAY 6 x 2.8", "KEYWAY 6 x 2.8"),
        ("CASE DEPTH 0.5-0.8 mm", "CASE DEPTH 0.5-0.8 mm"),
    ]
    for raw, exp_sub in cases:
        p = parse_dimension(raw)
        assert p is not None
        lbl = format_callout_overlay_label({"cls": "linear_dim", "balloon_number": "9A", "parsed": p, "text": raw})
        assert "#9A" in lbl and exp_sub in lbl, f"{raw}: got {lbl!r}"


def test_pipeline_8_additive_fixes():
    from inspection.associate import _balloon_sort_key
    from inspection.drawto3d_balloon_assist import _contains_gdt_symbol
    from inspection.general_tol_ocr import parse_tolerance_block_tokens
    from inspection.sheet_zones import detect_zone_grid
    from inspection.validate import _balloon_base_int, validate_items

    # 1. Sub-balloon sorting (dot/slash/lowercase/enclosed)
    sorted_ids = sorted(["22", "21.2", "21/1", "21", "3a", "①", "#7"], key=_balloon_sort_key)
    assert sorted_ids == ["①", "3a", "#7", "21", "21/1", "21.2", "22"]

    # 8. Base int extraction across wrappers and Unicode enclosed digits
    assert _balloon_base_int("#7") == 7
    assert _balloon_base_int("(12)") == 12
    assert _balloon_base_int("[5]") == 5
    assert _balloon_base_int("①") == 1
    assert _balloon_base_int("㊿") == 50
    assert _balloon_base_int("21.3") == 21

    # 3. Fractional inch on metric sheet must NOT falsely trigger angle_quote_confusion
    frac_p = parse_dimension('3/4" ±.010')
    assert frac_p is not None and frac_p.get("sub_type") == "fractional_inch"
    assoc = {
        "characteristics": [
            {
                "id": "f1",
                "cls": "linear_dim",
                "balloon_number": 1,
                "text": '3/4" ±.010',
                "original_value": '3/4" ±.010',
                "bbox": [100, 100, 80, 24],
                "confidence": 0.92,
                "parsed": frac_p,
            }
        ],
        "reference_items": [],
        "balloons": [],
        "datum_links": [],
        "notes": [],
    }
    val = validate_items(assoc, {"title_block": {"metadata": {"units": "mm"}}})
    flags = val["characteristics"][0].get("validation_flags") or []
    assert "angle_quote_confusion" not in flags

    # 5. Vector general tolerance block OCR: 4 PLACE, .XX, WINKEL, leading-dot ±.005
    gt = parse_tolerance_block_tokens(
        [
            {"text": ".XX", "bbox": [10, 10, 40, 16]},
            {"text": "±.010", "bbox": [10, 34, 48, 16]},
            {"text": "4 PLACE", "bbox": [90, 10, 65, 16]},
            {"text": "±.005", "bbox": [90, 34, 48, 16]},
            {"text": "WINKEL", "bbox": [180, 10, 60, 16]},
            {"text": "±1°", "bbox": [180, 34, 34, 16]},
        ]
    )
    assert gt is not None
    assert gt["place_tolerances"]["2"] == pytest.approx(0.01)
    assert gt["place_tolerances"]["4"] == pytest.approx(0.005)
    assert gt["angular_tolerance"] == pytest.approx(1.0)

    # 6. A0 border zone grid (rows up to P, cols up to 24)
    tokens = [
        {"text": "L", "bbox": [10, 150, 18, 20]},
        {"text": "K", "bbox": [10, 450, 18, 20]},
        {"text": "20", "bbox": [150, 10, 24, 20]},
        {"text": "19", "bbox": [450, 10, 24, 20]},
    ]
    grid = detect_zone_grid(tokens, [40, 40, 920, 720], 1000, 800)
    assert grid["detected"] is True
    assert [r["label"] for r in grid["rows"]] == ["L", "K"]
    assert [c["label"] for c in grid["cols"]] == ["20", "19"]

    # 7. DrawTo3D surface-finish skip guard recognizes Rmax / RMS / Sz / N7
    for sf in ("Rmax 12.5", "RMS 32 µin", "Sz 4.0", "N7"):
        assert _contains_gdt_symbol(sf), f"DrawTo3D guard missed {sf!r}"


def test_single_unit_preference_and_dual_leak_suppression():
    import numpy as np
    from inspection.detect import detect_items

    gray = np.full((1000, 1200), 255, dtype=np.uint8)
    layout = {
        "sheet_size": [1200, 1000],
        "sheet_border": [20, 20, 1160, 960],
        "title_block": {"bbox": [850, 820, 320, 150], "metadata": {"units": "mm"}},
        "views": [{"id": 1, "label": "Front", "type": "front", "bbox": [60, 60, 760, 700]}],
    }
    tokens = [
        {"text": "162-0,2", "bbox": [200, 200, 120, 42], "confidence": 0.96, "source": "ocr"},
        {"text": "+.000", "bbox": [310, 248, 86, 28], "confidence": 0.98, "source": "ocr"},
        {"text": ". 007", "bbox": [312, 280, 72, 26], "confidence": 0.91, "source": "ocr"},
        {"text": "2X85", "bbox": [520, 200, 110, 40], "confidence": 0.92, "source": "ocr"},
        {"text": "3465 +.0013", "bbox": [540, 250, 150, 34], "confidence": 0.92, "source": "ocr"},
        {"text": "0+.0006", "bbox": [560, 288, 115, 30], "confidence": 0.92, "source": "ocr"},
    ]

    det_mm = detect_items(gray, tokens, [], layout, preferred_unit="mm")
    assert det_mm["preferred_unit"] == "mm"
    mm_dims = [it for it in det_mm["items"] if it["cls"] in ("linear_dim", "diameter_dim", "radius_dim")]
    assert len(mm_dims) == 2, f"Expected only 2 primary mm dims, got {[x['text'] for x in mm_dims]}"
    assert all((it["parsed"] or {}).get("unit") == "mm" for it in mm_dims)
    texts_mm = [it["text"] for it in mm_dims]
    assert all(bad not in t for t in texts_mm for bad in ("+.000", ". 007", "3465", "0+.0006"))

    det_in = detect_items(gray, tokens, [], layout, preferred_unit="in")
    assert det_in["preferred_unit"] == "in"
    in_dims = [it for it in det_in["items"] if it["cls"] in ("linear_dim", "diameter_dim", "radius_dim")]
    assert len(in_dims) == 2, f"Expected only 2 primary in dims, got {[x['text'] for x in in_dims]}"
    assert all((it["parsed"] or {}).get("unit") == "in" for it in in_dims)
    noms_in = sorted(round(float(it["parsed"]["nominal"]), 3) for it in in_dims)
    assert noms_in == [3.346, 6.378]


def test_four_crop_fixes_notes_bbox_stacked_tol_and_fit():
    import numpy as np
    from inspection.detect import detect_items

    gray = np.full((1200, 1600), 255, dtype=np.uint8)
    layout = {
        "sheet_size": [1600, 1200],
        "sheet_border": [20, 20, 1560, 1160],
        "title_block": {"bbox": [1150, 980, 420, 180], "metadata": {"units": "mm", "general_tolerance_text": "ISO 2768-mK"}},
        "notes_area": {
            "bbox": [60, 760, 620, 260],
            "numbered_notes": [
                {"number": 3, "text": "T.S.C. = TO THEORETICAL SHARP CORNER.", "bbox": [120, 860, 460, 28]},
                {"number": 4, "text": "UNLESS OTHERWISE SPECIFIED, SURFACE ROUGHNESS:", "bbox": [120, 920, 520, 28]},
            ],
        },
        "views": [{"id": 1, "label": "Front", "type": "front", "bbox": [60, 60, 1460, 660]}],
    }
    tokens = [
        # Crop 1: NOTES block
        {"text": "3", "bbox": [76, 864, 18, 18], "confidence": 0.98, "source": "ocr"},
        {"text": "T.S.C. = TO THEORETICAL SHARP CORNER.", "bbox": [120, 860, 460, 28], "confidence": 0.98, "source": "ocr"},
        {"text": "UNLESS OTHERWISE SPECIFIED, SURFACE ROUGHNESS:", "bbox": [120, 920, 520, 28], "confidence": 0.98, "source": "ocr"},
        {"text": "Ra 6.3", "bbox": [660, 918, 90, 28], "confidence": 0.92, "source": "ocr"},
        # Crop 2: 162-0,2 with overlapping dual +.000
        {"text": "162-0,2", "bbox": [180, 160, 144, 74], "confidence": 0.96, "source": "ocr"},
        {"text": "+.000", "bbox": [316, 224, 95, 32], "confidence": 0.98, "source": "ocr"},
        # Crop 3: 2X85 +0.035/+0,013 (m6)
        {"text": "2X85", "bbox": [600, 180, 131, 45], "confidence": 0.90, "source": "ocr"},
        {"text": "+0.035", "bbox": [706, 160, 131, 47], "confidence": 0.92, "source": "ocr"},
        {"text": "+0,013", "bbox": [715, 199, 116, 37], "confidence": 0.99, "source": "ocr"},
        {"text": "(m6)", "bbox": [990, 185, 72, 34], "confidence": 0.99, "source": "ocr"},
        # Crop 4: 2x Ø85, 41 +0,72/+0,37
        {"text": "2x Ø85, 41", "bbox": [180, 420, 171, 38], "confidence": 0.85, "source": "ocr"},
        {"text": "+0,72", "bbox": [351, 408, 92, 28], "confidence": 0.99, "source": "ocr"},
        {"text": "+0,37", "bbox": [352, 442, 91, 28], "confidence": 0.99, "source": "ocr"},
    ]

    det = detect_items(gray, tokens, [], layout, preferred_unit="mm")
    items = det["items"]

    # 1. No note index '3' and no global UOS 'Ra 6.3'
    assert not any(it["text"].strip() in ("3", "3.") and it["bbox"][1] > 750 for it in items)
    assert not any(it["cls"] == "surface_finish" for it in items)

    # 2. 162-0,2 bbox snapped back to primary token height (74px, not stretched over +.000)
    d162 = [it for it in items if "162" in it["text"]][0]
    assert d162["bbox"] == [180, 160, 144, 74]
    assert d162["parsed"]["nominal"] == pytest.approx(162.0)
    assert d162["parsed"]["tol_plus"] == pytest.approx(0.0)
    assert d162["parsed"]["tol_minus"] == pytest.approx(0.2)

    # 3. 2X85 gets UPPER +0.035 AND LOWER +0.013 AND fit_class='m6' (no standalone '(m6)' ref)
    d85 = [it for it in items if "2X85" in it["text"]][0]
    assert d85["parsed"]["tol_plus"] == pytest.approx(0.035)
    assert d85["parsed"]["tol_minus"] == pytest.approx(-0.013)
    assert d85["parsed"].get("fit_class") == "m6"
    assert not any(it["text"].strip().lower() == "(m6)" for it in items)

    # 4. 2x Ø85,41 gets +0.72/+0.37 and no fake duplicate '4 +0.72/+0.37'
    d8541 = [it for it in items if "85, 41" in it["text"] or "85.41" in it["text"]][0]
    assert d8541["parsed"]["tol_plus"] == pytest.approx(0.72)
    assert d8541["parsed"]["tol_minus"] == pytest.approx(-0.37)
    assert not any("4 +0.72" in it["text"] for it in items)


def test_pattern_gap_report_step1_p0_p1():
    from inspection.pdf_vector_extract import decode_cad_symbol_text

    # P0 #1: space after decimal dot (1000x error fix)
    r1 = parse_dimension("24X R. 125 ±.020")
    assert r1 is not None and r1["type"] == "radius" and r1["qty"] == 24
    assert r1["nominal"] == pytest.approx(0.125) and r1["tol_plus"] == pytest.approx(0.02)

    # P0 #2 & #3: S0 spherical diameter OCR
    r2 = parse_dimension("2XS01.250±.008")
    assert r2 is not None and r2["type"] == "diameter" and r2.get("sub_type") == "spherical_diameter"
    assert r2["qty"] == 2 and r2["nominal"] == pytest.approx(1.25)
    for s0_raw, exp_nom in (("S047", 47.0), ("S052.0", 52.0)):
        rs = parse_dimension(s0_raw)
        assert rs is not None and rs.get("sub_type") == "spherical_diameter" and rs["nominal"] == pytest.approx(exp_nom)

    # P0 #4: OCR L/V counterbore + depth
    r4 = parse_dimension("L0.625 ±.020 V.50 ±.02")
    assert r4 is not None and r4.get("sub_type") == "counterbore"
    assert r4["nominal"] == pytest.approx(0.625) and r4["tol_plus"] == pytest.approx(0.02) and r4["depth"] == pytest.approx(0.5)

    # P0 #5: chamfer 10 x 45° Typ
    r5 = parse_dimension("10 x 45° Typ")
    assert r5 is not None and r5["type"] == "chamfer" and r5["nominal"] == pytest.approx(10.0)

    # P0 #6: Profile Surface shorthand GD&T
    g6 = parse_gdt_frame("Profile Surface .04|A|B|C")
    assert g6 is not None and g6["characteristic"] == "profile_of_surface" and g6["value"] == pytest.approx(0.04) and g6["datums"] == ["A", "B", "C"]

    # P0 #7: unilateral tolerance in parens after ISO fit
    r7 = parse_dimension("10N9 (0/-0.036)")
    assert r7 is not None and r7.get("fit_class") == "N9"
    assert r7["tol_plus"] == pytest.approx(0.0) and r7["tol_minus"] == pytest.approx(0.036)

    # P0 #8: CAD backtick depth glyph
    assert decode_cad_symbol_text("M6 ` 12") == "M6 ↧ 12"
    r8 = parse_dimension("M6 ` 12")
    assert r8 is not None and r8["type"] == "thread" and r8["depth"] == pytest.approx(12.0)

    # P0 #9: leading em-dash / hyphen arrow line
    assert parse_dimension("—27")["nominal"] == pytest.approx(27.0)
    assert parse_dimension("-51")["nominal"] == pytest.approx(51.0)

    # P0 #10: NIST element IDs
    r10a = parse_dimension("D14 (SR.500)")
    assert r10a is not None and r10a.get("sub_type") == "spherical_radius" and r10a["nominal"] == pytest.approx(0.5)
    r10b = parse_dimension("D12-1 -L/ 0.40 ±.01 T.31 ±.02 D12-2")
    assert r10b is not None and r10b.get("sub_type") == "counterbore"
    assert r10b["nominal"] == pytest.approx(0.40) and r10b["depth"] == pytest.approx(0.31)

    # P1 #11-14: general tolerances
    gt_flat = parse_general_tolerance("±0.1 UNLESS STATED")
    assert gt_flat.default_tolerance == pytest.approx(0.1)
    assert gt_flat.get_general_tolerance(25.0) == pytest.approx(0.1)
    assert parse_dimension("±0.1 UNLESS STATED") is None

    gt_1804 = parse_general_tolerance("GB/T 1804-2000-m级")
    assert gt_1804.iso_class == "m" and "GB/T 1804" in gt_1804.standard
    gt_1184 = parse_general_tolerance("GB/T 1184-1996-K")
    assert "GB/T 1184" in gt_1184.standard

    gt_rng = parse_general_tolerance("0-6 ±0.1\n6-30 ±0.2\n30-120 ±0.3\n4000-8000 ±3.0")
    assert gt_rng.get_general_tolerance(3.0) == pytest.approx(0.1)
    assert gt_rng.get_general_tolerance(25.0) == pytest.approx(0.2)
    assert gt_rng.get_general_tolerance(5000.0) == pytest.approx(3.0)

    # P1 #15-17: non-dimension exclusions
    assert parse_dimension("4 No.s") is None
    assert parse_dimension("265 g") is None
    assert parse_dimension("1.5:1") is None

    # P1 #18-19: hardness sub_type & GD&T 0.025M
    assert parse_dimension("220~250HBW").get("sub_type") == "hardness"
    assert parse_dimension("45~52HRC").get("sub_type") == "hardness"
    assert parse_dimension("0.025M") is None
    g19 = parse_gdt_frame("0.025M")
    assert g19 is not None and g19["value"] == pytest.approx(0.025) and "MMC" in g19["modifiers"]


def test_step2_fused_splitter_and_layout_table_exclusions():
    import numpy as np
    from inspection.detect import _extract_general_tolerance_from_layout, _is_non_dimension_noise, _split_fused_callouts, detect_items
    from inspection.layout import analyze_layout

    # 1. Fused callout splitter & stray leader dash cleanup
    split = _split_fused_callouts(
        [
            {"text": "R.38 Ø.4", "bbox": [100, 100, 120, 24], "confidence": 0.95, "source": "pymupdf"},
            {"text": "Ø11 R25", "bbox": [100, 140, 100, 24], "confidence": 0.95, "source": "pymupdf"},
            {"text": "N8 38", "bbox": [100, 180, 80, 24], "confidence": 0.95, "source": "pymupdf"},
            {"text": "-Q 3 THRU", "bbox": [100, 220, 110, 24], "confidence": 0.95, "source": "ocr"},
            {"text": "-4X 7", "bbox": [100, 260, 70, 24], "confidence": 0.95, "source": "ocr"},
            {"text": "6Thru", "bbox": [100, 300, 70, 24], "confidence": 0.95, "source": "ocr"},
        ]
    )
    texts = [c["text"] for c in split]
    assert texts == ["R.38", "Ø.4", "Ø11", "R25", "N8", "38", "Ø3 THRU", "4X 7", "6 Thru"]
    assert _is_non_dimension_noise("4 No.s") is True

    # 2. Unruled border general-tolerance range table detected, excluded from balloons, and feeds gen_tol
    gray = np.full((900, 1200), 255, dtype=np.uint8)
    tokens = [
        {"text": "0-6 ±0.1", "bbox": [60, 120, 120, 20], "confidence": 0.95, "source": "pymupdf"},
        {"text": "6-30 ±0.2", "bbox": [60, 148, 125, 20], "confidence": 0.95, "source": "pymupdf"},
        {"text": "30-120 ±0.3", "bbox": [60, 176, 140, 20], "confidence": 0.95, "source": "pymupdf"},
        {"text": "120-400 ±0.5", "bbox": [60, 204, 150, 20], "confidence": 0.95, "source": "pymupdf"},
        {"text": "50.0", "bbox": [520, 420, 70, 24], "confidence": 0.98, "source": "pymupdf"},
    ]
    layout = analyze_layout(gray, tokens, [])
    assert layout["general_tolerance_table"] is not None
    gt, _ = _extract_general_tolerance_from_layout(layout)
    assert gt is not None and gt.get_general_tolerance(50.0) == pytest.approx(0.3)

    det = detect_items(gray, tokens, [], layout)
    # Only the real 50.0 dim should be detected (with ±0.3 from range table), NOT the 4 table rows!
    dim_items = [it for it in det["items"] if it["cls"] in ("linear_dim", "diameter_dim", "radius_dim")]
    assert len(dim_items) == 1
    assert dim_items[0]["parsed"]["nominal"] == pytest.approx(50.0)
    assert dim_items[0]["parsed"]["tol_plus"] == pytest.approx(0.3)
    assert dim_items[0]["parsed"]["tol_minus"] == pytest.approx(0.3)


def test_step3_rotated_columnar_border_tolerance_table():
    import numpy as np
    from inspection.detect import _extract_general_tolerance_from_layout, detect_items
    from inspection.layout import analyze_layout

    gray = np.full((1200, 1600), 255, dtype=np.uint8)
    tokens = [
        {"text": "0-6", "bbox": [90, 960, 22, 26], "confidence": 0.99, "source": "pymupdf"},
        {"text": "±0.1", "bbox": [52, 955, 22, 34], "confidence": 0.99, "source": "pymupdf"},
        {"text": "6-30", "bbox": [90, 890, 22, 32], "confidence": 0.99, "source": "pymupdf"},
        {"text": "±0.2", "bbox": [52, 885, 22, 34], "confidence": 0.99, "source": "pymupdf"},
        {"text": "30-120", "bbox": [90, 800, 22, 48], "confidence": 0.99, "source": "pymupdf"},
        {"text": "±0.3", "bbox": [52, 805, 22, 34], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Tolerance", "bbox": [82, 1040, 28, 70], "confidence": 0.99, "source": "pymupdf"},
        {"text": "80.0", "bbox": [650, 500, 70, 24], "confidence": 0.99, "source": "pymupdf"},
    ]
    layout = analyze_layout(gray, tokens, [])
    assert layout["general_tolerance_table"] is not None
    gt, _ = _extract_general_tolerance_from_layout(layout)
    assert gt is not None and gt.get_general_tolerance(80.0) == pytest.approx(0.3)
    det = detect_items(gray, tokens, [], layout)
    dims = [it for it in det["items"] if it["cls"] in ("linear_dim", "diameter_dim", "radius_dim")]
    assert len(dims) == 1
    assert dims[0]["parsed"]["nominal"] == pytest.approx(80.0)
    assert dims[0]["parsed"]["tol_plus"] == pytest.approx(0.3)


def test_trpulley_limit_pair_separation_and_angle_tol_merge():
    import numpy as np
    from inspection.detect import detect_items
    from inspection.validate import validate_items, verify_and_recover_results

    # 1. Bare signed tolerance fragment '+1°' must NOT parse as a standalone angle balloon
    assert parse_dimension("+1°") is None
    assert parse_dimension("-0.5°") is None

    # 2. '#18 0.46' (linear_dim) and '#19 R0.5' (radius_dim) must NEVER merge into 'R0.46-0.5'
    gray = np.full((600, 800), 255, dtype=np.uint8)
    assoc = {
        "characteristics": [
            {
                "id": "c18",
                "cls": "linear_dim",
                "balloon_number": 18,
                "text": "0.46",
                "original_value": "0.46",
                "bbox": [220, 200, 75, 54],
                "confidence": 0.95,
                "parsed": {"type": "linear", "nominal": 0.46, "unit": "mm", "qty": 1},
            },
            {
                "id": "c19",
                "cls": "radius_dim",
                "balloon_number": 19,
                "text": "R0.5",
                "original_value": "R0.5",
                "bbox": [217, 261, 76, 54],
                "confidence": 0.95,
                "parsed": {"type": "radius", "nominal": 0.5, "unit": "mm", "qty": 1},
            },
        ],
        "reference_items": [],
        "balloons": [],
        "datum_links": [],
        "notes": [],
    }
    val = validate_items(assoc, {"title_block": {"metadata": {"units": "mm"}}})
    val = verify_and_recover_results(val, assoc["characteristics"], [], {}, gray)
    texts = [c["text"] for c in val["characteristics"]]
    assert texts == ["0.46", "R0.5"]

    # 3. '40°' + '+1°' + '0' merges cleanly into '40° +1°/0' (no bare '+1°' balloon)
    layout = {
        "sheet_size": [800, 600],
        "sheet_border": [10, 10, 780, 580],
        "title_block": {"bbox": [600, 480, 180, 100], "metadata": {"units": "mm"}},
        "views": [{"id": 1, "label": "Detail", "type": "detail", "bbox": [40, 40, 540, 420]}],
    }
    toks = [
        {"text": "40°", "bbox": [200, 200, 95, 54], "confidence": 0.96, "source": "pymupdf"},
        {"text": "+1°", "bbox": [255, 182, 95, 54], "confidence": 0.96, "source": "pymupdf"},
        {"text": "0", "bbox": [274, 218, 19, 54], "confidence": 0.96, "source": "pymupdf"},
    ]
    det = detect_items(gray, toks, [], layout)
    angs = [it for it in det["items"] if it["cls"] == "angle_dim"]
    assert len(angs) == 1
    assert angs[0]["parsed"]["nominal"] == pytest.approx(40.0)
    assert angs[0]["parsed"]["tol_plus"] == pytest.approx(1.0)
    assert angs[0]["parsed"]["tol_minus"] == pytest.approx(0.0)


def test_remaining_gaps_bom_gtol_dash_split_eq_and_c0():
    import numpy as np
    from inspection.detect import _split_fused_callouts
    from inspection.layout import analyze_layout

    # Zero-nominal chamfer rejected & leading '=' stripped
    assert parse_dimension("2xC0.") is None
    r_eq = parse_dimension("= 152 -0.08/-0.1")
    assert r_eq is not None and r_eq["nominal"] == pytest.approx(152.0) and r_eq["tol_plus"] == pytest.approx(-0.08)

    # Dash-fused '—26.0 — S052.0' splits cleanly
    sp = _split_fused_callouts([{"text": "—26.0 — S052.0", "bbox": [100, 100, 180, 24], "confidence": 0.95, "source": "ocr"}])
    assert [c["text"] for c in sp] == ["26.0", "S052.0"]

    # Bottom-up right-side BOM table + global general tolerance scan ('±0.1 UNLESS STATED' & '1184-K')
    gray = np.full((1200, 1800), 255, dtype=np.uint8)
    tokens = [
        {"text": "Item", "bbox": [1280, 1020, 48, 22], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Qty", "bbox": [1360, 1020, 40, 22], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Part", "bbox": [1440, 1020, 50, 22], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Screw(6) M2.5x6", "bbox": [1340, 880, 160, 22], "confidence": 0.99, "source": "pymupdf"},
        {"text": "±0.1 UNLESS STATED", "bbox": [820, 1060, 180, 20], "confidence": 0.95, "source": "ocr"},
    ]
    ly = analyze_layout(gray, tokens, [])
    assert any(t["label"] == "BOM / PARTS LIST TABLE" for t in (ly.get("extra_excluded_tables") or []))
    gt = (ly.get("title_block") or {}).get("metadata", {}).get("general_tolerance") or {}
    assert gt.get("default_tolerance") == pytest.approx(0.1)










