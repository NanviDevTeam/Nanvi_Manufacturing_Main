"""Engineering logic layer: deterministic Python. Reference records here remain
illustrative until replaced by approved records (Supabase tables materials / machine_capabilities)."""
import re

from . import cad_knowledge

STANDARD_MATERIALS = {
    "mild steel": {"density_kg_mm3": 7.85e-6, "price_per_kg": 65.0},
    "carbon steel": {"density_kg_mm3": 7.85e-6, "price_per_kg": 72.0},
    "aluminium 6061": {"density_kg_mm3": 2.70e-6, "price_per_kg": 320.0},
    "stainless steel 304": {"density_kg_mm3": 8.00e-6, "price_per_kg": 212.0},
    "stainless steel 316": {"density_kg_mm3": 8.00e-6, "price_per_kg": 465.0},
}
ALIASES = {
    "mild steel": "mild steel",
    "is 2062": "mild steel",
    "is2062": "mild steel",
    "carbon steel": "carbon steel",
    "astm 1040": "carbon steel",
    "1040": "carbon steel",
    "en8": "carbon steel",
    "en 8": "carbon steel",
    "aluminium": "aluminium 6061",
    "aluminum": "aluminium 6061",
    "6061": "aluminium 6061",
    "7075": "aluminium 6061",
    "ss 316": "stainless steel 316",
    "ss316": "stainless steel 316",
    "316": "stainless steel 316",
    "stainless": "stainless steel 304",
    "ss 304": "stainless steel 304",
    "ss304": "stainless steel 304",
}
STANDARD_MACHINES = {
    "CNC milling": {"min_tol_mm": 0.01, "max_dim_mm": 500},
    "CNC turning": {"min_tol_mm": 0.01, "max_dim_mm": 300},
    "Manual drilling": {"min_tol_mm": 0.10, "max_dim_mm": 200},
}
ALLOWED_OPS = [
    "Face milling", "Contour milling", "Pocket milling", "Drilling", "Reaming",
    "Tapping", "Boring", "Turning", "Facing", "Grinding", "Deburring", "Surface treatment",
]
STANDARD_RATES = {
    "currency": "INR",
    "machine_per_hour": 1200.0,
    "setup_per_operation": 400.0,
    "minutes_per_operation": 30,
    "finishing_pct": 0.10,
    "overhead_pct": 0.15,
    "scrap_factor": 1.15,
}
STANDARD_SUPPLIERS = [
    {
        "name": "Standard Steel & Alloys Supply",
        "materials": ["mild steel", "carbon steel", "stainless steel 304", "stainless steel 316"],
        "price_per_kg": 65.0,
        "lead_days": 5,
    },
    {
        "name": "Precision Aluminium & Non-Ferrous Supply",
        "materials": ["aluminium 6061"],
        "price_per_kg": 320.0,
        "lead_days": 7,
    },
]
MOCK_MATERIALS = STANDARD_MATERIALS
MOCK_MACHINES = STANDARD_MACHINES
MOCK_RATES = STANDARD_RATES
MOCK_SUPPLIERS = STANDARD_SUPPLIERS


def find_material(text):
    low = (text or "").lower()
    for a, m in ALIASES.items():
        if a in low:
            return m
    return ""


def _f(x):
    return float(x)


def regex_extract(text, structured_records=None):
    dims, tols = [], []
    thread_specs, reference_weight = [], None
    # Remove redundant bracketed imperial conversions (e.g. "[.945 in]", "[2.559 in]") when metric mm exists
    has_metric = bool(re.search(r"\b\d+(?:\.\d+)?\s*mm\b", text, re.I))
    clean_text = re.sub(r"\[[^\]]*\b(?:in|inch|inches)\b[^\]]*\]", " ", text, flags=re.I) if has_metric else text
    unit_pattern = r"(mm|inch|inches)" if has_metric else r"(mm|inch|inches|in)"
    dim_seen = set()
    for m in re.finditer(rf"(Ø|⌀|dia(?:meter)?\.?\s*)?(?<![.+\-\d])(\d+(?:\.\d+)?|\.\d+)\s*{unit_pattern}\b", clean_text, re.I):
        raw_num = m.group(2)
        if raw_num.startswith("."):
            raw_num = "0" + raw_num
        v = _f(raw_num) * (25.4 if m.group(3).lower() != "mm" else 1)
        rounded = round(v, 4)
        key = ("diameter" if m.group(1) else "dimension", rounded)
        if key not in dim_seen:
            dim_seen.add(key)
            dims.append({
                "name": key[0],
                "value_mm": rounded,
                "original_text": m.group(0).strip(),
            })
    for m in re.finditer(r"(?:±|\+/-|\+\/-)\s*(\d+(?:\.\d+)?)\s*(mm|µm|um)?", clean_text):
        v = _f(m.group(1)) / (1000 if (m.group(2) or "").lower() in ("µm", "um") else 1)
        tols.append({"value_mm": round(v, 5), "original_text": m.group(0)})
        tols.append({
            "value_mm": round(v, 5),
            "band_mm": round(2 * v, 5),
            "half_band_mm": round(v, 5),
            "tolerance_type": "bilateral",
            "original_text": m.group(0),
        })
    s = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*(\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*(\d+(?:\.\d+)?)",
        clean_text,
        re.I,
    )
    stock = [_f(g) for g in s.groups()] if s else None
    if not stock:
        cyl = re.search(
            r"(?:Ø|⌀|dia(?:meter)?\.?\s*)(\d+(?:\.\d+)?)\s*(?:mm\s*)?[x×]\s*(\d+(?:\.\d+)?)\s*(?:mm\b)?",
            clean_text,
            re.I,
        )
        if cyl:
            d_val, l_val = _f(cyl.group(1)), _f(cyl.group(2))
            stock = [d_val, d_val, l_val]
    low = clean_text.lower()
    feature_keywords = [
        ("hole", r"\bholes?\b"),
        ("bore", r"\bbores?\b"),
        ("recess", r"\brecess(?:es)?\b"),
        ("flange", r"\bflanges?\b"),
        ("neck", r"\bnecks?\b"),
        ("cylinder", r"\bcylinders?\b"),
        ("flats", r"\b(?:wrench\s+flats|across\s+flats)\b"),
        ("slot", r"\bslots?\b"),
        ("pocket", r"\bpockets?\b"),
        ("thread", r"\bthreads?\b|\btapped\b"),
        ("chamfer", r"\bchamfers?\b"),
        ("fillet", r"\bfillets?\b"),
    ]
    feats = {
        name: len(re.findall(pat, low))
        for name, pat in feature_keywords
        if re.search(pat, low)
    }
    cad_annotations = cad_knowledge.extract_cad_annotations(clean_text)
    cad_geometry = cad_knowledge.classify_cad_geometry(clean_text, feats)
    mat = find_material(text)
    w_match = re.search(r"\b(?:Reference\s+Part\s+)?Weight(?:\s*\(\s*Reference\s*\))?\s*:?\s*(\d+(?:\.\d+)?)\s*(kg|g)\b", text, re.I)
    if w_match:
        reference_weight = {
            "original_text": w_match.group(0),
            "value": w_match.group(1),
            "unit": w_match.group(2),
            "page_number": None,
        }
    for record in structured_records or []:
        category = record.get("feature_category")
        original = record.get("original_text", "")
        if category == "tolerance" and record.get("nominal_value") is not None:
            nominal = float(record["nominal_value"])
            if not any(d.get("value_mm") == nominal and d.get("original_text") == original for d in dims):
                dims.append({"name": "dimension", "value_mm": nominal, "original_text": original})
            upper = record.get("upper_deviation")
            lower = record.get("lower_deviation")
            tol_type = record.get("tolerance_type")
            values = [abs(float(value)) for value in (upper, lower) if value is not None]
            if values and not any(t.get("original_text") == original for t in tols):
                if upper is not None and lower is not None and tol_type == "unilateral":
                    band = abs(float(upper) - float(lower))
                else:
                    band = 2 * max(values)
                tols.append({
                    "value_mm": round(max(values), 5),
                    "band_mm": round(band, 5),
                    "half_band_mm": round(band / 2.0, 5),
                    "nominal_mm": nominal,
                    "upper_deviation": upper,
                    "lower_deviation": lower,
                    "tolerance_type": record.get("tolerance_type"),
                    "tolerance_type": tol_type,
                    "original_text": original,
                    "page_number": record.get("page_number"),
                })
        elif category == "material" and (not mat or len(original) > len(mat)):
            mat = original
        elif category == "thread":
            feats["thread"] = max(feats.get("thread", 0), 1)
            thread_specs.append({"original_text": original, "page_number": record.get("page_number")})
        elif category == "reference_weight":
            reference_weight = {
                "original_text": original,
                "value": record.get("normalised_value"),
                "unit": record.get("unit"),
                "page_number": record.get("page_number"),
            }
    missing = [
        m for c, m in [
            (not tols, "No tolerance found"),
            (not mat, "No material found"),
            (not dims and not stock, "No dimensions found"),
        ] if c
    ]
    return {
        "dimensions": dims,
        "tolerances": tols,
        "material": mat,
        "thread_specs": thread_specs,
        "reference_weight": reference_weight,
        "stock_size_mm": stock,
        "feature_counts": feats,
        "cad_annotations": cad_annotations,
        "cad_geometry": cad_geometry,
        "missing_information": missing,
    }


def check_feasibility(drawing):
    tols = [t["value_mm"] for t in drawing.get("tolerances", []) if isinstance(t.get("value_mm"), (int, float))]
    dims = [d["value_mm"] for d in drawing.get("dimensions", []) if isinstance(d.get("value_mm"), (int, float))]
    dims += [s for s in (drawing.get("stock_size_mm") or []) if isinstance(s, (int, float))]
    if not tols and not dims:
        return {
            "status": "insufficient_data",
            "findings": ["No dimensions or tolerances available."],
            "data_basis": "machine capability reference data",
        }
    tight, big, per = (min(tols) if tols else None), max(dims or [0]), []
    for name, m in MOCK_MACHINES.items():
        why = []
        if tight is not None and tight < m["min_tol_mm"]:
            why.append(f"tightest tolerance ±{tight} mm is finer than machine limit ±{m['min_tol_mm']} mm")
        if big > m["max_dim_mm"]:
            why.append(f"largest size {big} mm exceeds machine limit {m['max_dim_mm']} mm")
        per.append({"machine": name, "ok": not why, "reasons": why})
    ok = [p["machine"] for p in per if p["ok"]]
    return {
        "status": "feasible" if ok else "not_feasible",
        "feasible_machines": ok,
        "per_machine": per,
        "tightest_tolerance_mm": tight,
        "data_basis": "machine capability reference data",
    }


def format_tolerance_label(tol: dict | None, fallback_val: float | None = None) -> str:
    """Format a tolerance accurately, preserving unilateral (+0 / -0.062) vs bilateral (±)."""
    if tol:
        u = tol.get("upper_deviation")
        l = tol.get("lower_deviation")
        t_type = tol.get("tolerance_type")
        band = tol.get("band_mm")
        if u is not None and l is not None and t_type == "unilateral":
            u_str = "+0" if float(u) == 0 else f"{float(u):+g}"
            l_str = "0" if float(l) == 0 else f"{float(l):+g}"
            b_val = band if band is not None else round(abs(float(u) - float(l)), 5)
            return f"{u_str} / {l_str} mm (unilateral, {b_val:g} mm total band)"
        if tol.get("value_mm") is not None:
            return f"±{tol['value_mm']:g} mm (bilateral)"
    if fallback_val is not None:
        return f"±{fallback_val:g} mm"
    return "none specified"


def _select_tightest_tolerance(tol_records: list[dict]) -> dict | None:
    best = None
    best_band = None
    for t in tol_records:
        val = t.get("value_mm")
        if not isinstance(val, (int, float)):
            continue
        band = t.get("band_mm")
        if not isinstance(band, (int, float)):
            u, l = t.get("upper_deviation"), t.get("lower_deviation")
            if isinstance(u, (int, float)) and isinstance(l, (int, float)) and t.get("tolerance_type") == "unilateral":
                band = abs(float(u) - float(l))
            else:
                band = 2.0 * float(val)
        if best is None or band < best_band:
            best = t
            best_band = band
    return best


def check_feasibility_from_records(drawing, machines):
    tols = [t["value_mm"] for t in drawing.get("tolerances", []) if isinstance(t.get("value_mm"), (int, float))]
    tol_records = [t for t in drawing.get("tolerances", []) if isinstance(t.get("value_mm"), (int, float))]
    tight_rec = _select_tightest_tolerance(tol_records)
    stock_dims = [s for s in (drawing.get("stock_size_mm") or []) if isinstance(s, (int, float))]
    raw_dims = [d["value_mm"] for d in drawing.get("dimensions", []) if isinstance(d.get("value_mm"), (int, float))]
    if stock_dims:
        envelope_max = max(stock_dims)
        # Filter out physically impossible OCR outlier numbers (e.g. "930.0" misread for "Ø30.0" on a 67.5mm part)
        sane_dims = [d for d in raw_dims if d <= envelope_max * 1.5]
        outliers = [d for d in raw_dims if d > envelope_max * 1.5]
        dims = stock_dims + sane_dims
    else:
        outliers = []
        dims = raw_dims
    if not machines:
        return {"status": "insufficient_data", "findings": ["No machine capability records are available."]}
    if not tol_records and not dims:
        return {"status": "insufficient_data", "findings": ["No dimensions or tolerances available."]}
    tight = tight_rec["value_mm"] if tight_rec else None
    tight_half = tight_rec.get("half_band_mm") if tight_rec else None
    if tight_half is None and tight_rec:
        u, l = tight_rec.get("upper_deviation"), tight_rec.get("lower_deviation")
        if isinstance(u, (int, float)) and isinstance(l, (int, float)) and tight_rec.get("tolerance_type") == "unilateral":
            tight_half = abs(float(u) - float(l)) / 2.0
        else:
            tight_half = tight
    tight_label = format_tolerance_label(tight_rec, tight) if tight is not None else "none specified"
    big, per = max(dims or [0]), []
    has_any_verified = any(m.get("verification_status") == "VERIFIED" for m in machines)
    for machine in machines:
        props = machine.get("properties", {})
        mname = machine["entity_name"]
        low_name = mname.casefold()
        why = []
        conditions = []
        if "manual" in low_name and "drill" in low_name:
            why.append(
                "Unsupported from generic machine limits alone — manual drilling suitability depends on specific hole tolerance, setup, tool size, material, and GD&T datum alignment"
            )
            assessment_status = "unsupported"
            machine_ok = False
        elif props.get("min_tol_mm") is None or props.get("max_dim_mm") is None:
            why.append("machine capability record is incomplete")
            assessment_status = "insufficient_data"
            machine_ok = False
        else:
            if tight_half is not None and tight_half < float(props["min_tol_mm"]):
                why.append(f"tightest tolerance {tight_label} exceeds machine capability ±{props['min_tol_mm']} mm")
            if big > float(props["max_dim_mm"]):
                why.append(f"largest size {big} mm exceeds machine limit {props['max_dim_mm']} mm")
            is_verified = machine.get("verification_status") == "VERIFIED"
            machine_ok = (not why) and (is_verified if has_any_verified else True)
            if machine_ok:
                assessment_status = "conditional"
                if "turn" in low_name:
                    conditions.append("Conditional: requires suitable workholding, single-setup coaxiality control, and live tooling or secondary milling for flats/non-cylindrical features")
                elif "mill" in low_name:
                    conditions.append("Conditional: requires verified machine capability, rigid fixturing, tool access, and rotary/turning setup for cylindrical surfaces")
                else:
                    conditions.append("Conditional: requires verified machine capability, setup, tool access, and inspection equipment check")
            else:
                assessment_status = "not_feasible"
            if not is_verified:
                why.append("machine record is not verified")
        per.append({
            "machine": mname,
            "ok": machine_ok,
            "assessment_status": assessment_status,
            "conditions": conditions,
            "reasons": why,
            "verification_status": machine.get("verification_status", "PENDING_APPROVAL"),
        })
    ok = [p["machine"] for p in per if p["ok"]]
    has_complete_record = any("machine capability record is incomplete" not in p["reasons"] for p in per)
    status = "feasible" if ok else ("not_feasible" if has_complete_record else "insufficient_data")
    return {
        "status": status,
        "engineering_verdict": "Conditional" if ok else ("Not Feasible" if status == "not_feasible" else "Insufficient Data"),
        "feasible_machines": ok,
        "per_machine": per,
        "tightest_tolerance_mm": tight,
        "tightest_tolerance_band_mm": tight_rec.get("band_mm") if tight_rec else None,
        "tightest_tolerance_type": tight_rec.get("tolerance_type") if tight_rec else None,
        "tightest_tolerance_display": tight_label,
        "largest_dimension_mm": big if dims else None,
        "outlier_dimensions_ignored_mm": sorted(set(outliers)),
        "verification_required": not has_any_verified,
        "verification_required": True,
        "setup_checks_required": [
            "Component workholding and fixture rigidity",
            "Tool access for internal bores, threads, and reliefs",
            "Coaxial / concentric machining in a single setup where required",
            "Machine demonstrated tolerance capability vs drawing IT/GD&T requirements",
            "Inspection equipment capability and measurement uncertainty",
        ],
        "data_basis": "engineering graph machine records" if has_any_verified else "preliminary engineering graph machine records",
    }


def cost_estimate(material, stock, n_ops, qty):
    miss = []
    mat = MOCK_MATERIALS.get(find_material(material))
    if not mat:
        miss.append("material (not in rate card)")
    if not stock:
        miss.append("stock size L x W x H")
    if not n_ops:
        miss.append("process operations")
    if miss:
        return {"missing": miss}
    R = MOCK_RATES
    kg = stock[0] * stock[1] * stock[2] * mat["density_kg_mm3"]
    material_c = kg * R["scrap_factor"] * mat["price_per_kg"] * qty
    machining = n_ops * R["minutes_per_operation"] / 60 * R["machine_per_hour"] * qty
    setup = n_ops * R["setup_per_operation"]
    finishing = machining * R["finishing_pct"]
    sub = material_c + machining + setup + finishing
    overhead = sub * R["overhead_pct"]
    r2 = lambda x: round(x, 2)
    return {
        "currency": R["currency"],
        "quantity": qty,
        "material_cost": r2(material_c),
        "setup_cost": r2(setup),
        "machining_cost": r2(machining),
        "finishing_cost": r2(finishing),
        "overhead": r2(overhead),
        "total_estimated_cost": r2(sub + overhead),
        "per_part": r2((sub + overhead) / qty),
        "assumptions": [
            f"Stock = bounding block {stock} mm, scrap allowance x{R['scrap_factor']}",
            f"{R['minutes_per_operation']} min machining per operation",
        ],
    }


def cost_estimate_from_records(material_record, rate_record, stock, n_ops, qty, reference_weight_kg=None):
    """Calculate from graph properties; callers must provide the source records."""
    miss = []
    density = material_record.get("density_kg_mm3")
    material_price = material_record.get("price_per_kg")
    if (density is None and reference_weight_kg is None) or material_price is None:
        miss.append("material density/price properties")
    if not stock and reference_weight_kg is None:
        miss.append("stock size L x W x H")
    if not n_ops:
        miss.append("process operations")
    required_rates = (
        "currency", "machine_per_hour", "setup_per_operation",
        "minutes_per_operation", "finishing_pct", "overhead_pct", "scrap_factor",
    )
    if any(rate_record.get(key) is None for key in required_rates):
        miss.append("complete cost record")
    if miss:
        return {"missing": miss}
    if stock:
        kg = stock[0] * stock[1] * stock[2] * float(density)
        stock_assumption = f"Stock = bounding block {stock} mm"
    else:
        kg = float(reference_weight_kg)
        stock_assumption = f"Part reference weight = {kg} kg (used in place of bounding block)"
    material_c = kg * float(rate_record["scrap_factor"]) * float(material_price) * qty
    machining = n_ops * float(rate_record["minutes_per_operation"]) / 60 * float(rate_record["machine_per_hour"]) * qty
    setup = n_ops * float(rate_record["setup_per_operation"])
    finishing = machining * float(rate_record["finishing_pct"])
    sub = material_c + machining + setup + finishing
    overhead = sub * float(rate_record["overhead_pct"])
    r2 = lambda x: round(x, 2)
    return {
        "currency": rate_record["currency"],
        "quantity": qty,
        "material_cost": r2(material_c),
        "setup_cost": r2(setup),
        "machining_cost": r2(machining),
        "finishing_cost": r2(finishing),
        "overhead": r2(overhead),
        "total_estimated_cost": r2(sub + overhead),
        "per_part": r2((sub + overhead) / qty),
        "assumptions": [
            stock_assumption,
            f"{rate_record['minutes_per_operation']} min machining per operation (graph record)",
        ],
    }
