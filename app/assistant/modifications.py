"""Validated, User-Confirmed Modification Workflow for Nanvi AI Assistant.

Enforces a strict separation between:
1. Read-only engineering data (original drawing measurements, YOLO/OpenCV detections, extracted dimensions, 3D model)
2. Editable commercial data (material price/kg, raw material unit cost, batch quantity, labour cost,
   machining rate/cost, setup cost, overhead cost, customer details, material specification override)
3. User-approved project changes (stored with full version history and audit trail)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from typing import Any
from sqlalchemy.orm import Session

from app.db import DrawingProject
from app.modules.drawing_to_3d import services as d3_services
from app.modules.drawing_to_3d import intelligence as d3_intel
from .store import Store


COMMERCIAL_FIELD_LABELS = {
    "material_price_per_kg": "Material Price (₹ / kg)",
    "raw_material_per_unit": "Raw Material Cost (₹ / unit)",
    "quantity": "Batch Quantity (Units)",
    "labour_per_unit": "Labour Cost (₹ / unit)",
    "machining_per_unit": "CNC Machining Cost (₹ / unit)",
    "machine_rate_per_hour": "Machining Rate (₹ / hour)",
    "setup_cost": "Setup & Fixturing Cost (₹ total)",
    "overhead_per_unit": "Quality & Overhead Cost (₹ / unit)",
    "customer_name": "Customer Name",
    "customer_email": "Customer Email",
    "material_spec": "Quotation Material Specification",
}


def _extract_number(text: str) -> float | None:
    m = re.search(r"(?:₹|rs\.?|inr|\$)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)", text, re.I)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _current_commercial_state(snapshot: dict[str, Any]) -> dict[str, Any]:
    quote = snapshot.get("quotation") or {}
    bd = quote.get("breakdown") or {}
    overrides = snapshot.get("commercial_overrides") or {}
    mat = snapshot.get("material") or {}
    part = snapshot.get("part_details") or {}

    mass_kg = float(part.get("estimated_mass_kg") or 1.0)
    price_per_kg = float(overrides.get("material_price_per_kg") or mat.get("price_per_kg_inr") or 120.0)
    raw_unit = float(bd.get("raw_material_per_unit") if bd.get("raw_material_per_unit") is not None else 120.0)
    mach_unit = float(bd.get("machining_per_unit") if bd.get("machining_per_unit") is not None else 350.0)
    labour_unit = float(overrides.get("labour_per_unit") if overrides.get("labour_per_unit") is not None else bd.get("labour_per_unit", 0.0))
    machine_hr = float(overrides.get("machine_rate_per_hour") or 1200.0)
    qty = int(quote.get("quantity") or overrides.get("quantity") or 10)
    setup_total = float(overrides.get("setup_cost") or bd.get("setup_cost") or round(float(bd.get("amortized_setup_per_unit", 80.0)) * max(1, qty), 2))
    overhead_unit = float(bd.get("quality_and_overhead_per_unit") if bd.get("quality_and_overhead_per_unit") is not None else 70.0)
    cust_name = str(quote.get("customer_name") or overrides.get("customer_name") or "Engineering Client")
    cust_email = str(quote.get("customer_email") or overrides.get("customer_email") or "")
    mat_spec = str(quote.get("material_spec") or mat.get("name") or "Carbon Steel ASTM 1040")

    amort_setup = round(setup_total / max(1, qty), 2)
    unit_price = round(raw_unit + mach_unit + labour_unit + amort_setup + overhead_unit, 2)
    batch_total = round(unit_price * max(1, qty), 2)

    return {
        "material_price_per_kg": price_per_kg,
        "raw_material_per_unit": raw_unit,
        "quantity": qty,
        "labour_per_unit": labour_unit,
        "machining_per_unit": mach_unit,
        "machine_rate_per_hour": machine_hr,
        "setup_cost": setup_total,
        "amortized_setup_per_unit": amort_setup,
        "overhead_per_unit": overhead_unit,
        "customer_name": cust_name,
        "customer_email": cust_email,
        "material_spec": mat_spec,
        "estimated_mass_kg": mass_kg,
        "total_unit_price": unit_price,
        "batch_total_price": batch_total,
    }


def _recalculate_preview(current: dict[str, Any], changes: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    updated = dict(current)
    updated.update(changes)

    mass_kg = max(0.25, float(updated.get("estimated_mass_kg") or 1.0))
    scrap_factor = 1.15

    # If material_price_per_kg changed and raw_material_per_unit wasn't explicitly set at the same time
    if "material_price_per_kg" in changes and "raw_material_per_unit" not in changes:
        # Calculate unit raw material cost from price/kg (if mass is known, use max(mass_kg * scrap_factor, 1.0 kg) or direct 1kg reference when part mass is ~1kg)
        eff_kg = round(mass_kg * scrap_factor, 3) if snapshot.get("part_details", {}).get("estimated_mass_kg") else 1.0
        updated["raw_material_per_unit"] = round(float(changes["material_price_per_kg"]) * eff_kg, 2)

    # If machine_rate_per_hour changed and machining_per_unit wasn't explicitly set
    if "machine_rate_per_hour" in changes and "machining_per_unit" not in changes:
        ops = (snapshot.get("quotation") or {}).get("operations") or []
        cycle_mins = sum(float(op.get("time_min") or 0) for op in ops) or 17.5
        updated["machining_per_unit"] = round((cycle_mins / 60.0) * float(changes["machine_rate_per_hour"]), 2)

    qty = max(1, int(updated["quantity"]))
    updated["quantity"] = qty
    raw_u = round(float(updated["raw_material_per_unit"]), 2)
    mach_u = round(float(updated["machining_per_unit"]), 2)
    lab_u = round(float(updated.get("labour_per_unit") or 0.0), 2)
    setup_tot = round(float(updated["setup_cost"]), 2)
    over_u = round(float(updated["overhead_per_unit"]), 2)
    amort_setup = round(setup_tot / qty, 2)

    unit_price = round(raw_u + mach_u + lab_u + amort_setup + over_u, 2)
    batch_total = round(unit_price * qty, 2)

    updated["amortized_setup_per_unit"] = amort_setup
    updated["total_unit_price"] = unit_price
    updated["batch_total_price"] = batch_total
    return updated


def get_pending_modifications(store: Store, project_id: str) -> list[dict[str, Any]]:
    rows = store.select("project_modifications", project_id=project_id, status="PENDING")
    return sorted(rows, key=lambda r: r.get("created_at", ""), reverse=True)


def detect_modification_intent(
    query: str,
    snapshot: dict[str, Any],
    store: Store,
    session_id: str = "",
) -> dict[str, Any] | None:
    """Inspect user query for modification requests, confirmation, or cancellation."""
    q = (query or "").strip()
    q_low = q.lower()
    project_id = snapshot.get("project_id") or ""

    # 1. Check if user is confirming or cancelling a pending modification via text
    pending = get_pending_modifications(store, project_id) if project_id else []
    if pending:
        if re.fullmatch(r"(?:yes|y|confirm|confirmed|apply|approve|proceed|ok|do it|save|update(?: it)?)", q_low) or (
            any(p in q_low for p in (
                "update the quotation using these revised prices",
                "generate a new quotation with these changes",
                "confirm modification",
                "apply these changes",
                "confirm the change",
            ))
            and not re.search(r"\b\d+\b", q_low)
        ):
            return {"action": "confirm_pending", "modification": pending[0]}
        if re.fullmatch(r"(?:no|n|cancel|abort|discard|stop)", q_low):
            return {"action": "cancel_pending", "modification": pending[0]}

    # 2. Check if query contains a modification verb or commercial update phrase
    mod_verb = bool(re.search(
        r"\b(change|update|modify|set|revise|adjust|make|recalculate|regenerate)\b",
        q_low,
    ))
    if not mod_verb:
        return None

    # Exclude pure read/show queries like "show me the quotation" or "what is the material price"
    if re.match(r"^(?:what|which|how|show|display|give|list|tell|explain|compare)\b", q_low) and not re.search(
        r"\b(change|update|modify|set|revise)\b", q_low
    ):
        return None

    current = _current_commercial_state(snapshot)
    changes: dict[str, Any] = {}
    validation_errors: list[str] = []
    missing_value_fields: list[str] = []

    # Check for attempt to modify read-only engineering measurement
    if re.search(r"\b(hole\s+diameter|bore\s+diameter|overall\s+length|overall\s+width|thickness|dimension|3d\s+model|yolo)\b", q_low) and not re.search(
        r"\b(price|cost|rate|qty|quantity|batch|quotation|quote|labour|labor|customer|material\s+price)\b",
        q_low,
    ):
        return {
            "action": "engineering_protected",
            "message": (
                "**Engineering Data Protection Notice:**\n"
                "Original extracted drawing measurements, feature detections, and 3D CAD geometry are **read-only engineering data** "
                "and are never silently altered by chat requests.\n\n"
                "- To edit commercial pricing (material price, batch quantity, machining rate, labour cost, customer details), ask me directly (e.g. *'Change material price to ₹120 per kg'* or *'Change batch quantity to 500'*).\n"
                "- To verify or adjust a drawing dimension for 3D modeling, use **Step 3 (Measurements)** or **Step 4 (Part Details)** where original extracted values are preserved alongside user overrides."
            ),
        }

    # A. Material price per kg OR raw material cost
    if re.search(r"\bmaterial\s+(?:price|cost|rate)\b|\bprice\s+per\s+kg\b|\bper\s+kg\b", q_low):
        m_val = re.search(
            r"(?:material\s+(?:price|cost|rate)|price)\s*(?:to|as|=|:|of)?\s*(?:₹|rs\.?|inr)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:per\s*kg|/\s*kg)?",
            q_low,
        ) or re.search(r"(?:₹|rs\.?|inr)\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:per\s*kg|/\s*kg)", q_low)
        if m_val:
            val = float(m_val.group(1).replace(",", ""))
            if val <= 0:
                validation_errors.append("Material price must be greater than ₹0.")
            elif "kg" in q_low:
                changes["material_price_per_kg"] = val
            else:
                changes["raw_material_per_unit"] = val
        else:
            missing_value_fields.append("material_price_per_kg")

    # B. Batch quantity / quotation quantity
    if re.search(r"\b(?:batch\s+quantity|quotation\s+quantity|production\s+quantity|batch\s+size|quantity|qty)\b", q_low):
        m_qty = re.search(
            r"(?:batch\s+quantity|quotation\s+quantity|production\s+quantity|batch\s+size|quantity|qty)\s*(?:to|as|=|:|of)?\s*([+\-]?\d+)",
            q_low,
        ) or re.search(r"\bto\s+([+\-]?\d+)\s*(?:pcs|pieces|units|nos)\b", q_low)
        if m_qty:
            q_val = int(m_qty.group(1))
            if q_val <= 0:
                validation_errors.append("Batch quantity must be at least 1 unit.")
            elif q_val > 1_000_000:
                validation_errors.append("Batch quantity exceeds maximum single-order limit (1,000,000 units).")
            else:
                changes["quantity"] = q_val
        else:
            missing_value_fields.append("quantity")

    # C. Labour cost
    if re.search(r"\b(?:labour|labor)\s*(?:cost|rate|charge|price)?\b", q_low):
        m_lab = re.search(
            r"(?:labour|labor)\s*(?:cost|rate|charge|price)?\s*(?:to|as|=|:|of)?\s*(?:₹|rs\.?|inr)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            q_low,
        )
        if m_lab:
            val = float(m_lab.group(1).replace(",", ""))
            if val < 0:
                validation_errors.append("Labour cost cannot be negative.")
            else:
                changes["labour_per_unit"] = val
        else:
            missing_value_fields.append("labour_per_unit")

    # D. Machining rate / machining cost
    if re.search(r"\b(?:machining|machine|cnc)\s*(?:rate|cost|price|charge|hourly)\b", q_low):
        m_mach = re.search(
            r"(?:machining|machine|cnc)\s*(?:rate|cost|price|charge|hourly)\s*(?:to|as|=|:|of)?\s*(?:₹|rs\.?|inr)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            q_low,
        )
        if m_mach:
            val = float(m_mach.group(1).replace(",", ""))
            if val <= 0:
                validation_errors.append("Machining rate/cost must be greater than ₹0.")
            elif "hour" in q_low or "/hr" in q_low or "per hr" in q_low:
                changes["machine_rate_per_hour"] = val
            else:
                changes["machining_per_unit"] = val
        else:
            missing_value_fields.append("machining_per_unit")

    # E. Setup cost
    if re.search(r"\bsetup\s*(?:cost|charge|price|fee)\b", q_low):
        m_set = re.search(
            r"setup\s*(?:cost|charge|price|fee)\s*(?:to|as|=|:|of)?\s*(?:₹|rs\.?|inr)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            q_low,
        )
        if m_set:
            val = float(m_set.group(1).replace(",", ""))
            if val < 0:
                validation_errors.append("Setup cost cannot be negative.")
            else:
                changes["setup_cost"] = val
        else:
            missing_value_fields.append("setup_cost")

    # F. Overhead / inspection cost
    if re.search(r"\b(?:overhead|inspection|metrology)\s*(?:cost|charge|price)\b", q_low):
        m_ov = re.search(
            r"(?:overhead|inspection|metrology)\s*(?:cost|charge|price)\s*(?:to|as|=|:|of)?\s*(?:₹|rs\.?|inr)?\s*([+\-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            q_low,
        )
        if m_ov:
            val = float(m_ov.group(1).replace(",", ""))
            if val < 0:
                validation_errors.append("Overhead cost cannot be negative.")
            else:
                changes["overhead_per_unit"] = val
        else:
            missing_value_fields.append("overhead_per_unit")

    # G. Customer details
    if re.search(r"\bcustomer\s*(?:details|name|client|company|info|in\s+the\s+quotation)?\b", q_low):
        m_email = re.search(r"([a-zA-Z0-9_.+\-]+@[a-zA-Z0-9\-]+\.[a-zA-Z0-9\-.]+)", q)
        if m_email:
            changes["customer_email"] = m_email.group(1).strip()
        m_cust = re.search(
            r"customer(?:\s+details|\s+name|\s+company)?(?:\s+in\s+the\s+quotation)?\s+(?:to|as|=|:)\s+([A-Za-z0-9 &.,_\-()]+)",
            q,
            re.I,
        )
        if m_cust:
            cname = m_cust.group(1).strip().rstrip(".")
            if cname and "@" not in cname:
                changes["customer_name"] = cname
        if "customer_name" not in changes and "customer_email" not in changes:
            missing_value_fields.append("customer_name")

    # H. Material grade change (e.g. "Change material to Stainless Steel 316")
    if re.search(r"\b(?:change|update|set|modify)\s+(?:the\s+)?material\s+(?:to|as)\s+", q_low) and "price" not in q_low and "cost" not in q_low:
        m_mat = re.search(r"\b(?:change|update|set|modify)\s+(?:the\s+)?material\s+(?:to|as)\s+([A-Za-z0-9 \-_/]+)", q, re.I)
        if m_mat:
            new_mat = m_mat.group(1).strip().rstrip(".")
            if new_mat:
                changes["material_spec"] = new_mat

    # I. Generic "Update the quotation using these revised prices" / "Generate a new quotation with these changes"
    if not changes and not validation_errors and not missing_value_fields:
        if any(p in q_low for p in (
            "update the quotation",
            "revised prices",
            "new quotation with these changes",
            "recalculate quotation",
            "regenerate quotation",
        )):
            if pending:
                return {"action": "confirm_pending", "modification": pending[0]}
            return {
                "action": "prompt_value",
                "fields": ["raw_material_per_unit", "quantity", "machining_per_unit"],
                "current": current,
                "message": (
                    f"**Current Active Quotation (`{snapshot.get('quotation', {}).get('quote_id', 'Draft')}`):**\n"
                    f"- **Material:** {current['material_spec']} (₹{current['raw_material_per_unit']:,.2f} / unit | ₹{current['material_price_per_kg']:,.2f} / kg)\n"
                    f"- **Batch Quantity:** {current['quantity']} units\n"
                    f"- **CNC Machining:** ₹{current['machining_per_unit']:,.2f} / unit (Rate: ₹{current['machine_rate_per_hour']:,.2f} / hr)\n"
                    f"- **Labour Cost:** ₹{current['labour_per_unit']:,.2f} / unit\n"
                    f"- **Amortized Setup:** ₹{current['amortized_setup_per_unit']:,.2f} / unit (₹{current['setup_cost']:,.2f} total)\n"
                    f"- **Quality & Overhead:** ₹{current['overhead_per_unit']:,.2f} / unit\n"
                    f"- **Unit Price:** **₹{current['total_unit_price']:,.2f}**\n"
                    f"- **Batch Total ({current['quantity']} units):** **₹{current['batch_total_price']:,.2f}**\n\n"
                    "Specify the exact field and value you want to modify (for example: *'Change the material price to ₹120 per kg'*, *'Change the batch quantity to 500'*, or *'Update the labour cost to ₹150'*)."
                ),
            }
        return None

    if validation_errors:
        return {
            "action": "validation_error",
            "errors": validation_errors,
            "current": current,
            "message": "⚠️ **Modification Validation Failed:**\n" + "\n".join(f"- {e}" for e in validation_errors),
        }

    if not changes and missing_value_fields:
        lines = ["**Current Commercial Values for Active Project:**"]
        for f in missing_value_fields:
            lbl = COMMERCIAL_FIELD_LABELS.get(f, f)
            cur_v = current.get(f)
            val_str = f"₹{cur_v:,.2f}" if isinstance(cur_v, float) else str(cur_v)
            lines.append(f"- **{lbl}:** `{val_str}` (Source: active project quotation)")
        examples = {
            "labour_per_unit": "Update the labour cost to ₹150",
            "machining_per_unit": "Modify the machining rate to ₹1500 per hour",
            "material_price_per_kg": "Change the material price to ₹120 per kg",
            "quantity": "Change the batch quantity to 500",
            "customer_name": "Change the customer details in the quotation to Acme Precision Pvt Ltd",
            "setup_cost": "Change the setup cost to ₹1000",
            "overhead_per_unit": "Change the overhead cost to ₹90",
        }
        ex_str = examples.get(missing_value_fields[0], "Change the batch quantity to 500")
        lines.append(f"\nPlease specify the target value to propose this modification — for example: **\"{ex_str}\"**.")
        return {
            "action": "prompt_value",
            "fields": missing_value_fields,
            "current": current,
            "message": "\n".join(lines),
        }

    # Build proposed modification preview and save as PENDING in store
    preview = _recalculate_preview(current, changes, snapshot)
    diff_rows = []
    for k, new_v in changes.items():
        lbl = COMMERCIAL_FIELD_LABELS.get(k, k)
        old_v = current.get(k)
        fmt_old = f"₹{old_v:,.2f}" if isinstance(old_v, float) else str(old_v)
        fmt_new = f"₹{new_v:,.2f}" if isinstance(new_v, float) else str(new_v)
        diff_rows.append({
            "field": k,
            "label": lbl,
            "previous": old_v,
            "proposed": new_v,
            "previous_display": fmt_old,
            "proposed_display": fmt_new,
        })

    # If material_price_per_kg changed, also show the recalculated raw_material_per_unit
    if "material_price_per_kg" in changes and "raw_material_per_unit" not in changes:
        diff_rows.append({
            "field": "raw_material_per_unit",
            "label": COMMERCIAL_FIELD_LABELS["raw_material_per_unit"],
            "previous": current["raw_material_per_unit"],
            "proposed": preview["raw_material_per_unit"],
            "previous_display": f"₹{current['raw_material_per_unit']:,.2f}",
            "proposed_display": f"₹{preview['raw_material_per_unit']:,.2f}",
        })
    if "machine_rate_per_hour" in changes and "machining_per_unit" not in changes:
        diff_rows.append({
            "field": "machining_per_unit",
            "label": COMMERCIAL_FIELD_LABELS["machining_per_unit"],
            "previous": current["machining_per_unit"],
            "proposed": preview["machining_per_unit"],
            "previous_display": f"₹{current['machining_per_unit']:,.2f}",
            "proposed_display": f"₹{preview['machining_per_unit']:,.2f}",
        })

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    mod_record = store.insert("project_modifications", {
        "project_id": project_id,
        "session_id": session_id,
        "field_category": "commercial_quotation",
        "field_name": ",".join(changes.keys()),
        "previous_value": current,
        "new_value": {
            "changes": changes,
            "preview": preview,
            "diff_rows": diff_rows,
        },
        "status": "PENDING",
        "requested_query": q,
        "confirmed_by": "",
        "updated_at": now_iso,
    })

    summary_lines = [
        f"**Proposed Commercial Modification (Project: `{snapshot.get('drawing_name')}`)**",
        "",
    ]
    for r in diff_rows:
        summary_lines.append(f"- **{r['label']}:** `{r['previous_display']}` → **`{r['proposed_display']}`**")
    summary_lines.extend([
        "",
        "**Recalculated Quotation Preview:**",
        f"- **Unit Price:** ₹{current['total_unit_price']:,.2f} → **₹{preview['total_unit_price']:,.2f}**",
        f"- **Batch Total ({preview['quantity']} units):** ₹{current['batch_total_price']:,.2f} → **₹{preview['batch_total_price']:,.2f}**",
        "",
        "🔒 *Original drawing measurements, detected features, and 3D CAD geometry remain untouched.*",
        "Please **Confirm** below (or reply **\"confirm\"**) to apply this change and generate the updated quotation.",
    ])

    return {
        "action": "propose_modification",
        "modification_id": mod_record["id"],
        "project_id": project_id,
        "drawing_name": snapshot.get("drawing_name"),
        "changes": changes,
        "diff_rows": diff_rows,
        "current": current,
        "preview": preview,
        "message": "\n".join(summary_lines),
    }


def confirm_modification(
    db: Session,
    p: DrawingProject,
    store: Store,
    mod_id: str,
    confirmed_by: str = "engineer",
) -> dict[str, Any]:
    """Commit a user-confirmed commercial modification, preserve version history, and regenerate quotation."""
    rows = store.select("project_modifications", id=mod_id)
    if not rows:
        raise ValueError(f"Modification request '{mod_id}' not found.")
    mod = rows[0]
    if mod.get("project_id") != p.id:
        raise ValueError("Project ownership mismatch for modification request.")
    if mod.get("status") == "CONFIRMED":
        raise ValueError("This modification has already been confirmed and applied.")

    analysis = json.loads(p.analysis_json or "{}")
    intel = analysis.get("intelligence") or d3_services.compute_project_intelligence(db, p, analysis_dict=analysis)
    prev_quote = dict(intel.get("quotation") or {})

    # 1. Preserve previous quotation version in history
    history_list = list(intel.get("quotation_history") or [])
    if prev_quote and prev_quote.get("quote_id"):
        if not any(q.get("quote_id") == prev_quote.get("quote_id") for q in history_list if isinstance(q, dict)):
            history_list.append(prev_quote)
        existing_db_vers = store.select("quotation_versions", project_id=p.id)
        if not any(v.get("quote_id") == prev_quote.get("quote_id") for v in existing_db_vers):
            store.insert("quotation_versions", {
                "project_id": p.id,
                "quote_id": prev_quote["quote_id"],
                "version_number": len(existing_db_vers) + 1,
                "quotation_data": prev_quote,
                "pdf_path": str(d3_services.OUTPUTS / p.id / f"quotation_{prev_quote['quote_id']}.pdf"),
                "change_summary": "Previous quotation version preserved before user-confirmed modification",
            })

    new_payload = mod.get("new_value") or {}
    changes = new_payload.get("changes") or {}
    preview = new_payload.get("preview") or {}
    diff_rows = new_payload.get("diff_rows") or []

    # 2. Update commercial_overrides in analysis_json (never touching dimensions/models/recognition)
    overrides = dict(analysis.get("commercial_overrides") or {})
    overrides.update(changes)
    for k in ("raw_material_per_unit", "machining_per_unit", "labour_per_unit", "setup_cost", "overhead_per_unit", "quantity", "customer_name", "customer_email", "material_spec", "material_price_per_kg", "machine_rate_per_hour"):
        if k in preview:
            overrides[k] = preview[k]
    analysis["commercial_overrides"] = overrides

    # 3. Generate new updated quotation record
    notes_info = analysis.get("notes_info") or {}
    part_title = notes_info.get("part_title") or p.drawing_name or "Machined Component"
    qty = max(1, int(preview.get("quantity") or prev_quote.get("quantity") or 10))
    raw_u = float(preview.get("raw_material_per_unit", 120.0))
    mach_u = float(preview.get("machining_per_unit", 350.0))
    lab_u = float(preview.get("labour_per_unit", 0.0))
    setup_tot = float(preview.get("setup_cost", 800.0))
    over_u = float(preview.get("overhead_per_unit", 70.0))
    mat_spec = str(preview.get("material_spec") or prev_quote.get("material_spec") or notes_info.get("material") or "Carbon Steel ASTM 1040")
    cust_name = str(preview.get("customer_name") or prev_quote.get("customer_name") or "Engineering Client")
    cust_email = str(preview.get("customer_email") or prev_quote.get("customer_email") or "")

    new_quote = d3_intel.generate_manufacturing_quote(
        context={},
        agent_results={
            "cost": {
                "raw_material_cost": raw_u,
                "machining_cost": round(mach_u + lab_u, 2),
                "setup_cost": setup_tot,
                "overhead_cost": over_u,
            },
            "material": {"material_name": mat_spec},
            "process": {"operations": prev_quote.get("operations", [])},
            "extract": {"projection": intel.get("projection", {})},
        },
        customer_name=cust_name,
        quantity=qty,
        part_name=part_title,
    )
    new_quote["customer_email"] = cust_email
    new_quote["breakdown"]["machining_per_unit"] = round(mach_u, 2)
    new_quote["breakdown"]["labour_per_unit"] = round(lab_u, 2)
    new_quote["breakdown"]["setup_cost"] = round(setup_tot, 2)
    new_quote["breakdown"]["material_price_per_kg"] = float(preview.get("material_price_per_kg", 120.0))
    new_quote["breakdown"]["machine_rate_per_hour"] = float(preview.get("machine_rate_per_hour", 1200.0))
    new_quote["breakdown"]["total_unit_price"] = round(
        raw_u + mach_u + lab_u + new_quote["breakdown"]["amortized_setup_per_unit"] + over_u, 2
    )
    new_quote["breakdown"]["batch_total_price"] = round(new_quote["breakdown"]["total_unit_price"] * qty, 2)
    new_quote["previous_quote_id"] = prev_quote.get("quote_id")

    # Export updated PDF
    pdf_path = d3_services.OUTPUTS / p.id / f"quotation_{new_quote['quote_id']}.pdf"
    try:
        d3_intel.export_quotation_pdf(new_quote, pdf_path)
    except Exception:
        pass

    # Save new version to quotation_versions
    existing_db_vers = store.select("quotation_versions", project_id=p.id)
    change_desc = "; ".join(f"{r['label']}: {r['previous_display']} -> {r['proposed_display']}" for r in diff_rows)
    store.insert("quotation_versions", {
        "project_id": p.id,
        "quote_id": new_quote["quote_id"],
        "version_number": len(existing_db_vers) + 1,
        "quotation_data": new_quote,
        "pdf_path": str(pdf_path),
        "change_summary": change_desc or "User-confirmed quotation update",
    })

    intel["quotation"] = new_quote
    intel["quotation_history"] = history_list
    analysis["intelligence"] = intel
    p.analysis_json = json.dumps(analysis, default=str)
    d3_services.log(db, p.id, "quotation-update", f"Confirmed modification ({new_quote['quote_id']}): {change_desc}")
    db.commit()
    db.refresh(p)

    store.update("project_modifications", mod_id, {
        "status": "CONFIRMED",
        "confirmed_by": confirmed_by,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    })

    bd = new_quote["breakdown"]
    msg = (
        f"✅ **Modification Confirmed & Quotation Updated (`{new_quote['quote_id']}`)**\n\n"
        + "\n".join(f"- **{r['label']}:** `{r['previous_display']}` → **`{r['proposed_display']}`**" for r in diff_rows)
        + f"\n\n**Updated Commercial Quotation Summary:**\n"
        f"- **Customer:** {new_quote['customer_name']}" + (f" ({cust_email})" if cust_email else "") + "\n"
        f"- **Material Spec:** {new_quote['material_spec']}\n"
        f"- **Batch Quantity:** {new_quote['quantity']} units\n"
        f"- **Raw Material:** ₹{bd['raw_material_per_unit']:,.2f} / unit\n"
        f"- **CNC Machining:** ₹{bd['machining_per_unit']:,.2f} / unit\n"
        + (f"- **Labour Cost:** ₹{bd['labour_per_unit']:,.2f} / unit\n" if bd.get("labour_per_unit") else "")
        + f"- **Amortized Setup:** ₹{bd['amortized_setup_per_unit']:,.2f} / unit (₹{setup_tot:,.2f} total)\n"
        f"- **Quality & Overhead:** ₹{bd['quality_and_overhead_per_unit']:,.2f} / unit\n"
        f"- **Updated Unit Price:** **₹{bd['total_unit_price']:,.2f}**\n"
        f"- **Updated Batch Total ({new_quote['quantity']} units):** **₹{bd['batch_total_price']:,.2f}**\n"
        + (f"\n*Previous quotation `{prev_quote.get('quote_id')}` (₹{prev_quote.get('breakdown', {}).get('total_unit_price', 0):,.2f}/unit) is preserved in version history.*" if prev_quote.get("quote_id") else "")
    )

    return {
        "modification_id": mod_id,
        "status": "CONFIRMED",
        "quotation": {
            **new_quote,
            "download_pdf_url": f"/api/d3/projects/{p.id}/quotation/pdf",
        },
        "previous_quotation": prev_quote,
        "diff_rows": diff_rows,
        "message": msg,
    }


def cancel_modification(store: Store, project_id: str, mod_id: str) -> dict[str, Any]:
    rows = store.select("project_modifications", id=mod_id)
    if not rows:
        raise ValueError(f"Modification request '{mod_id}' not found.")
    mod = rows[0]
    if mod.get("project_id") != project_id:
        raise ValueError("Project ownership mismatch.")
    store.update("project_modifications", mod_id, {
        "status": "CANCELLED",
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    return {
        "modification_id": mod_id,
        "status": "CANCELLED",
        "message": "Modification request cancelled. Existing quotation and project records remain unchanged.",
    }


def compare_quotations(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Compare the previous quotation version and the current active quotation."""
    current_q = snapshot.get("quotation") or {}
    history = snapshot.get("quotation_history") or []
    # Find the most recent previous quotation that has a different quote_id from current_q
    prev_q = None
    for h in reversed(history):
        if isinstance(h, dict) and h.get("quote_id") and h.get("quote_id") != current_q.get("quote_id"):
            prev_q = h
            break
    if not prev_q and len(history) >= 2:
        prev_q = history[-2]

    if not current_q:
        return {
            "has_comparison": False,
            "message": "No active quotation found for this project yet.",
        }
    if not prev_q:
        bd = current_q.get("breakdown") or {}
        return {
            "has_comparison": False,
            "current": current_q,
            "message": (
                f"Only one quotation version (`{current_q.get('quote_id', 'Current')}`) exists for **{snapshot.get('drawing_name')}** so far "
                f"(Batch: {current_q.get('quantity', 10)} units | Unit Price: ₹{bd.get('total_unit_price', 0):,.2f} | "
                f"Batch Total: ₹{bd.get('batch_total_price', 0):,.2f}).\n"
                "Once you modify a price or quantity and confirm the update, I can compare the old and new quotations side by side."
            ),
        }

    old_bd = prev_q.get("breakdown") or {}
    new_bd = current_q.get("breakdown") or {}
    old_qty = int(prev_q.get("quantity") or 10)
    new_qty = int(current_q.get("quantity") or 10)

    def _delta(n_val: float, o_val: float) -> str:
        diff = round(n_val - o_val, 2)
        if diff > 0:
            return f"+₹{diff:,.2f}"
        if diff < 0:
            return f"-₹{abs(diff):,.2f}"
        return "No change"

    old_raw = float(old_bd.get("raw_material_per_unit", 0))
    new_raw = float(new_bd.get("raw_material_per_unit", 0))
    old_mach = float(old_bd.get("machining_per_unit", 0))
    new_mach = float(new_bd.get("machining_per_unit", 0))
    old_lab = float(old_bd.get("labour_per_unit", 0))
    new_lab = float(new_bd.get("labour_per_unit", 0))
    old_set = float(old_bd.get("amortized_setup_per_unit", 0))
    new_set = float(new_bd.get("amortized_setup_per_unit", 0))
    old_ov = float(old_bd.get("quality_and_overhead_per_unit", 0))
    new_ov = float(new_bd.get("quality_and_overhead_per_unit", 0))
    old_unit = float(old_bd.get("total_unit_price", 0))
    new_unit = float(new_bd.get("total_unit_price", 0))
    old_batch = float(old_bd.get("batch_total_price", 0))
    new_batch = float(new_bd.get("batch_total_price", 0))

    comparison_rows = [
        {"metric": "Quote ID", "old": prev_q.get("quote_id", "-"), "new": current_q.get("quote_id", "-"), "delta": "Revised"},
        {"metric": "Material Specification", "old": prev_q.get("material_spec", "-"), "new": current_q.get("material_spec", "-"), "delta": "Changed" if prev_q.get("material_spec") != current_q.get("material_spec") else "Same"},
        {"metric": "Batch Quantity", "old": f"{old_qty} units", "new": f"{new_qty} units", "delta": f"{new_qty - old_qty:+d} units" if new_qty != old_qty else "No change"},
        {"metric": "Raw Material / Unit", "old": f"₹{old_raw:,.2f}", "new": f"₹{new_raw:,.2f}", "delta": _delta(new_raw, old_raw)},
        {"metric": "CNC Machining / Unit", "old": f"₹{old_mach:,.2f}", "new": f"₹{new_mach:,.2f}", "delta": _delta(new_mach, old_mach)},
    ]
    if old_lab or new_lab:
        comparison_rows.append({"metric": "Labour / Unit", "old": f"₹{old_lab:,.2f}", "new": f"₹{new_lab:,.2f}", "delta": _delta(new_lab, old_lab)})
    comparison_rows.extend([
        {"metric": "Amortized Setup / Unit", "old": f"₹{old_set:,.2f}", "new": f"₹{new_set:,.2f}", "delta": _delta(new_set, old_set)},
        {"metric": "Quality & Overhead / Unit", "old": f"₹{old_ov:,.2f}", "new": f"₹{new_ov:,.2f}", "delta": _delta(new_ov, old_ov)},
        {"metric": "Total Unit Price", "old": f"₹{old_unit:,.2f}", "new": f"₹{new_unit:,.2f}", "delta": _delta(new_unit, old_unit)},
        {"metric": "Total Batch Cost", "old": f"₹{old_batch:,.2f}", "new": f"₹{new_batch:,.2f}", "delta": _delta(new_batch, old_batch)},
    ])

    lines = [
        f"**Quotation Comparison: Old (`{prev_q.get('quote_id')}`) vs New (`{current_q.get('quote_id')}`)**",
        f"- **Batch Quantity:** {old_qty} units → **{new_qty} units** ({new_qty - old_qty:+d} units)",
        f"- **Raw Material Cost:** ₹{old_raw:,.2f} → **₹{new_raw:,.2f} / unit** ({_delta(new_raw, old_raw)})",
        f"- **CNC Machining Cost:** ₹{old_mach:,.2f} → **₹{new_mach:,.2f} / unit** ({_delta(new_mach, old_mach)})",
    ]
    if old_lab or new_lab:
        lines.append(f"- **Labour Cost:** ₹{old_lab:,.2f} → **₹{new_lab:,.2f} / unit** ({_delta(new_lab, old_lab)})")
    lines.extend([
        f"- **Amortized Setup:** ₹{old_set:,.2f} → **₹{new_set:,.2f} / unit** ({_delta(new_set, old_set)})",
        f"- **Unit Price:** ₹{old_unit:,.2f} → **₹{new_unit:,.2f}** (**{_delta(new_unit, old_unit)}**)",
        f"- **Batch Total:** ₹{old_batch:,.2f} → **₹{new_batch:,.2f}** (**{_delta(new_batch, old_batch)}**)",
        "Source: active project quotation history. Verification: verified.",
    ])

    return {
        "has_comparison": True,
        "previous": prev_q,
        "current": current_q,
        "comparison_rows": comparison_rows,
        "unit_price_delta": round(new_unit - old_unit, 2),
        "batch_total_delta": round(new_batch - old_batch, 2),
        "message": "\n".join(lines),
    }
