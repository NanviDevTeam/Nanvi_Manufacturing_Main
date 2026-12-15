"""Persistence layer for Multi-Format Quotations, Revision History, and Master Data.

Local-first SQLite storage inside data/nanvi.db with optional Supabase REST mirroring
when SUPABASE_URL and SUPABASE_KEY are configured.
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import json
import os
from pathlib import Path
import sqlite3
import uuid
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DB_PATH = DATA_DIR / "nanvi.db"

MASTER_CATEGORIES = {
    "materials",
    "machines",
    "operations",
    "overheads",
    "transport_presets",
    "packing_presets",
}

DEFAULT_MASTER_DATA: dict[str, list[dict[str, Any]]] = {
    "materials": [
        {
            "id": "mat_en8d",
            "name": "EN8D",
            "data": {
                "grade": "EN8D",
                "description": "Medium Carbon Steel EN8D (Bar / Forging)",
                "density_g_cm3": 7.85,
                "landed_price_per_kg": 70.0,
                "scrap_rate_per_kg": 24.0,
                "scrap_ratio_pct": 80.0,
            },
        },
        {
            "id": "mat_sae1018",
            "name": "SAE 1018",
            "data": {
                "grade": "SAE 1018",
                "description": "Low Carbon Steel SAE 1018 / 1020",
                "density_g_cm3": 7.85,
                "landed_price_per_kg": 68.0,
                "scrap_rate_per_kg": 24.0,
                "scrap_ratio_pct": 80.0,
            },
        },
        {
            "id": "mat_en19",
            "name": "EN19",
            "data": {
                "grade": "EN19",
                "description": "Alloy Steel EN19 / AISI 4140",
                "density_g_cm3": 7.85,
                "landed_price_per_kg": 98.0,
                "scrap_rate_per_kg": 26.0,
                "scrap_ratio_pct": 80.0,
            },
        },
        {
            "id": "mat_en24",
            "name": "EN24",
            "data": {
                "grade": "EN24",
                "description": "Nickel-Chromium-Molybdenum Steel EN24",
                "density_g_cm3": 7.85,
                "landed_price_per_kg": 118.0,
                "scrap_rate_per_kg": 28.0,
                "scrap_ratio_pct": 80.0,
            },
        },
        {
            "id": "mat_ms_2062",
            "name": "Mild Steel IS 2062",
            "data": {
                "grade": "Mild Steel IS 2062",
                "description": "Structural Mild Steel E250",
                "density_g_cm3": 7.85,
                "landed_price_per_kg": 62.0,
                "scrap_rate_per_kg": 22.0,
                "scrap_ratio_pct": 80.0,
            },
        },
        {
            "id": "mat_ss304",
            "name": "SS 304",
            "data": {
                "grade": "SS 304",
                "description": "Austenitic Stainless Steel 304",
                "density_g_cm3": 7.93,
                "landed_price_per_kg": 225.0,
                "scrap_rate_per_kg": 95.0,
                "scrap_ratio_pct": 85.0,
            },
        },
        {
            "id": "mat_al6061",
            "name": "Aluminum 6061-T6",
            "data": {
                "grade": "Aluminum 6061-T6",
                "description": "Aerospace Grade Aluminum Alloy 6061",
                "density_g_cm3": 2.70,
                "landed_price_per_kg": 310.0,
                "scrap_rate_per_kg": 140.0,
                "scrap_ratio_pct": 85.0,
            },
        },
    ],
    "machines": [
        {"id": "mac_bandsaw", "name": "BAND SAW", "data": {"mhr": 180.0, "mode": "timed", "default_et_pct": 50.0, "notes": "Raw stock cutting"}},
        {"id": "mac_cnclathe", "name": "CNC LATHE", "data": {"mhr": 180.0, "mode": "timed", "default_et_pct": 50.0, "notes": "2-axis CNC turning center"}},
        {"id": "mac_vmc", "name": "VMC", "data": {"mhr": 350.0, "mode": "timed", "default_et_pct": 50.0, "notes": "3-axis Vertical Machining Center"}},
        {"id": "mac_hmc", "name": "HMC", "data": {"mhr": 520.0, "mode": "timed", "default_et_pct": 50.0, "notes": "Horizontal Machining Center"}},
        {"id": "mac_grinder", "name": "CYLINDRICAL GRINDER", "data": {"mhr": 280.0, "mode": "timed", "default_et_pct": 50.0, "notes": "Precision OD/ID grinding"}},
        {"id": "mac_outsource", "name": "outsource", "data": {"mhr": None, "mode": "fixed", "default_et_pct": 0.0, "notes": "Subcontracted operation"}},
        {"id": "mac_os", "name": "O/S", "data": {"mhr": None, "mode": "fixed", "default_et_pct": 0.0, "notes": "Outside surface treatment / plating"}},
    ],
    "operations": [
        {"id": "op_cutting", "name": "CUTTING", "data": {"operation": "CNC #05", "machine": "BAND SAW", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 750.0, "et_ratio_pct": 50.0}},
        {"id": "op_turn_pre1", "name": "CNC TURNING FACE 1 PRE M/C", "data": {"operation": "CNC #06", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 300.0, "et_ratio_pct": 50.0}},
        {"id": "op_turn_pre2", "name": "CNC TURNING FACE 2 PRE M/C", "data": {"operation": "CNC #07", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 300.0, "et_ratio_pct": 50.0}},
        {"id": "op_turn1", "name": "CNC TURNING FACE 1", "data": {"operation": "CNC #10", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 600.0, "et_ratio_pct": 50.0}},
        {"id": "op_turn2", "name": "CNC TURNING FACE 2", "data": {"operation": "CNC #20", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 600.0, "et_ratio_pct": 50.0}},
        {"id": "op_groove", "name": "OD GROOVE PROFILE", "data": {"operation": "CNC #30", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 1500.0, "et_ratio_pct": 50.0}},
        {"id": "op_vmc_thread", "name": "3/8\"x 5/8 SCREW AND THREAD FORMING", "data": {"operation": "VMC #40", "machine": "VMC", "mhr": 350.0, "mode": "fixed", "manual_cost_pc": 50.0}},
        {"id": "op_taper_bore", "name": "ID TAPER BORING", "data": {"operation": "CNC #50", "machine": "CNC LATHE", "mhr": 180.0, "mode": "timed", "nett_ct_secs": 600.0, "et_ratio_pct": 50.0}},
        {"id": "op_balancing", "name": "BALANCING", "data": {"operation": "CNC #60", "machine": "outsource", "mhr": None, "mode": "fixed", "manual_cost_pc": 500.0}},
        {"id": "op_plating", "name": "ZINC TV COATING", "data": {"operation": "PLATING", "machine": "O/S", "mhr": None, "mode": "fixed", "manual_cost_pc": 92.5}},
    ],
    "overheads": [
        {
            "id": "oh_guic_std",
            "name": "GUIC Standard (NSK Automotive)",
            "data": {"icc_pct": 2.5, "admin_pct": 2.5, "oh_pct": 5.0, "rejection_pct": 2.0, "profit_pct": 10.0},
        },
        {
            "id": "oh_high_prec",
            "name": "High-Precision Aerospace / Defense",
            "data": {"icc_pct": 3.0, "admin_pct": 3.5, "oh_pct": 7.5, "rejection_pct": 3.0, "profit_pct": 12.0},
        },
        {
            "id": "oh_high_vol",
            "name": "High-Volume Automotive Tier-1",
            "data": {"icc_pct": 2.0, "admin_pct": 2.0, "oh_pct": 4.0, "rejection_pct": 1.5, "profit_pct": 8.0},
        },
    ],
    "transport_presets": [
        {
            "id": "tr_local_150",
            "name": "Local Milk-Run (150 km / 50 pcs)",
            "data": {
                "no_of_pcs": 50,
                "distance_km": 150.0,
                "mileage_km_per_ltr": 4.0,
                "fuel_cost_per_ltr": 95.0,
                "exp_per_trip": 3000.0,
                "driver_wages": 800.0,
                "depreciation_cost": 240.0,
                "maintenance_cost": 404.0,
                "toll_fee": 300.0,
                "profit_on_trip_pct": 10.0,
            },
        },
        {
            "id": "tr_regional_300",
            "name": "Regional Dispatch (300 km / 100 pcs)",
            "data": {
                "no_of_pcs": 100,
                "distance_km": 300.0,
                "mileage_km_per_ltr": 4.5,
                "fuel_cost_per_ltr": 95.0,
                "exp_per_trip": 6333.33,
                "driver_wages": 1200.0,
                "depreciation_cost": 350.0,
                "maintenance_cost": 550.0,
                "toll_fee": 650.0,
                "profit_on_trip_pct": 10.0,
            },
        },
    ],
    "packing_presets": [
        {
            "id": "pk_ret_bin_std",
            "name": "Returnable Plastic Bin (360×260×175)",
            "data": {
                "bin_l_mm": 360.0,
                "bin_w_mm": 260.0,
                "bin_h_mm": 175.0,
                "price_per_bin": 400.0,
                "bins_reqd": 100.0,
                "assumed_bin_life_years": 1.0,
                "annual_vol": 30000.0,
                "packing_items": [
                    {"id": "pk1", "item_name": "Plastic Bin& PACKING MATERIAL", "price_pc": 30.0, "qty": 1},
                    {"id": "pk2", "item_name": "RP OIL", "price_pc": 0.0, "qty": 1},
                    {"id": "pk3", "item_name": "Identification tag", "price_pc": 2.0, "qty": 1},
                ],
            },
        },
        {
            "id": "pk_export_corrugated",
            "name": "Export Corrugated + VCI Polybag",
            "data": {
                "bin_l_mm": 400.0,
                "bin_w_mm": 300.0,
                "bin_h_mm": 200.0,
                "price_per_bin": 180.0,
                "bins_reqd": 50.0,
                "assumed_bin_life_years": 1.0,
                "annual_vol": 12000.0,
                "packing_items": [
                    {"id": "pk1", "item_name": "5-Ply Corrugated Box & Partition", "price_pc": 45.0, "qty": 1},
                    {"id": "pk2", "item_name": "VCI Anti-Rust Bag + RP Oil", "price_pc": 12.0, "qty": 1},
                    {"id": "pk3", "item_name": "Barcode Label & Tag", "price_pc": 3.0, "qty": 1},
                ],
            },
        },
    ],
}


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class QuotationStore:
    """SQLite-backed store for multi-format quotations, revisions, and master data."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_master_data()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS mf_quotations (
                    id TEXT PRIMARY KEY,
                    quote_number TEXT NOT NULL UNIQUE,
                    format_id TEXT NOT NULL,
                    format_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    project_id TEXT DEFAULT '',
                    owner_user_id TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    customer_name TEXT NOT NULL DEFAULT '',
                    supplier_name TEXT NOT NULL DEFAULT '',
                    part_name TEXT NOT NULL DEFAULT '',
                    part_number TEXT NOT NULL DEFAULT '',
                    quotation_date TEXT NOT NULL DEFAULT '',
                    total_unit_cost REAL NOT NULL DEFAULT 0.0,
                    currency TEXT NOT NULL DEFAULT 'INR',
                    inputs_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_mf_quotations_status ON mf_quotations(status);
                CREATE INDEX IF NOT EXISTS idx_mf_quotations_format ON mf_quotations(format_id);
                CREATE INDEX IF NOT EXISTS idx_mf_quotations_partno ON mf_quotations(part_number);

                CREATE TABLE IF NOT EXISTS mf_quotation_revisions (
                    id TEXT PRIMARY KEY,
                    quotation_id TEXT NOT NULL REFERENCES mf_quotations(id) ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    change_summary TEXT NOT NULL DEFAULT '',
                    inputs_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mf_master_data (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    name TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_mf_master_cat ON mf_master_data(category);
                """
            )
            q_cols = [r[1] for r in conn.execute("PRAGMA table_info(mf_quotations)").fetchall()]
            if "owner_user_id" not in q_cols:
                conn.execute("ALTER TABLE mf_quotations ADD COLUMN owner_user_id TEXT NOT NULL DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mf_quotations_owner ON mf_quotations(owner_user_id)")

    def _seed_master_data(self):
        now = _now_iso()
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM mf_master_data").fetchone()[0]
            if count > 0:
                return
            for category, items in DEFAULT_MASTER_DATA.items():
                for item in items:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO mf_master_data (id, category, name, data_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (item["id"], category, item["name"], json.dumps(item["data"]), now, now),
                    )

    # ── Master Data CRUD ──────────────────────────────────────────────────────
    def list_master_data(self, category: str | None = None) -> dict[str, list[dict[str, Any]]]:
        with self._connect() as conn:
            if category:
                if category not in MASTER_CATEGORIES:
                    raise ValueError(f"Unknown master data category: {category}")
                rows = conn.execute(
                    "SELECT * FROM mf_master_data WHERE category = ? ORDER BY name ASC", (category,)
                ).fetchall()
                return {category: [self._row_to_master(r) for r in rows]}
            rows = conn.execute("SELECT * FROM mf_master_data ORDER BY category ASC, name ASC").fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {cat: [] for cat in sorted(MASTER_CATEGORIES)}
            for r in rows:
                grouped.setdefault(r["category"], []).append(self._row_to_master(r))
            return grouped

    def upsert_master_data(self, category: str, name: str, data: dict[str, Any], item_id: str | None = None) -> dict[str, Any]:
        if category not in MASTER_CATEGORIES:
            raise ValueError(f"Unknown master data category: {category}")
        now = _now_iso()
        rid = item_id or f"{category[:3]}_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            existing = conn.execute("SELECT id, created_at FROM mf_master_data WHERE id = ?", (rid,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE mf_master_data SET name = ?, data_json = ?, updated_at = ? WHERE id = ?",
                    (name, json.dumps(data), now, rid),
                )
            else:
                conn.execute(
                    "INSERT INTO mf_master_data (id, category, name, data_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (rid, category, name, json.dumps(data), now, now),
                )
            row = conn.execute("SELECT * FROM mf_master_data WHERE id = ?", (rid,)).fetchone()
            return self._row_to_master(row)

    def delete_master_data(self, category: str, item_id: str) -> bool:
        if category not in MASTER_CATEGORIES:
            raise ValueError(f"Unknown master data category: {category}")
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM mf_master_data WHERE id = ? AND category = ?", (item_id, category))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_master(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "category": row["category"],
            "name": row["name"],
            "data": json.loads(row["data_json"] or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ── Quotations CRUD & History ─────────────────────────────────────────────
    def _next_quote_number(self) -> str:
        stamp = dt.datetime.now().strftime("%Y%m%d")
        return f"NVQ-{stamp}-{uuid.uuid4().hex[:6].upper()}"

    def create_quotation(
        self,
        *,
        format_id: str,
        format_name: str,
        status: str,
        project_id: str | None,
        title: str,
        inputs: dict[str, Any],
        result: dict[str, Any],
        change_summary: str = "Initial quotation created",
        owner_user_id: str = "",
    ) -> dict[str, Any]:
        qid = f"q_{uuid.uuid4().hex[:12]}"
        qnum = self._next_quote_number()
        now = _now_iso()
        hdr = result.get("header") or inputs.get("header") or {}
        customer = str(hdr.get("customer_name") or hdr.get("supplier_name") or "").strip()
        supplier = str(hdr.get("supplier_name") or "").strip()
        part_name = str(hdr.get("part_name") or "").strip()
        part_number = str(hdr.get("part_number") or "").strip()
        q_date = str(hdr.get("quotation_date") or dt.date.today().strftime("%d.%m.%Y"))
        total_cost = float((result.get("summary") or {}).get("total_cost_per_piece_rs") or 0.0)
        eff_title = title.strip() or f"{part_name or 'Quotation'} ({part_number or qnum})"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mf_quotations (
                    id, quote_number, format_id, format_name, status, project_id, owner_user_id, title,
                    customer_name, supplier_name, part_name, part_number, quotation_date,
                    total_unit_cost, currency, inputs_json, result_json, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'INR', ?, ?, 1, ?, ?)
                """,
                (
                    qid, qnum, format_id, format_name, status, project_id or "", owner_user_id or "", eff_title,
                    customer, supplier, part_name, part_number, q_date,
                    total_cost, json.dumps(inputs), json.dumps(result), now, now,
                ),
            )
            conn.execute(
                """
                INSERT INTO mf_quotation_revisions (id, quotation_id, version, change_summary, inputs_json, result_json, created_at)
                VALUES (?, ?, 1, ?, ?, ?, ?)
                """,
                (f"rev_{uuid.uuid4().hex[:10]}", qid, change_summary, json.dumps(inputs), json.dumps(result), now),
            )
        return self.get_quotation(qid)  # type: ignore[return-value]

    def update_quotation(
        self,
        qid: str,
        *,
        status: str | None = None,
        title: str | None = None,
        inputs: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        change_summary: str = "Updated quotation",
    ) -> dict[str, Any] | None:
        existing = self.get_quotation(qid)
        if not existing:
            return None
        now = _now_iso()
        new_inputs = inputs if inputs is not None else existing["inputs"]
        new_result = result if result is not None else existing["result"]
        new_status = status or existing["status"]
        hdr = new_result.get("header") or new_inputs.get("header") or {}
        customer = str(hdr.get("customer_name") or hdr.get("supplier_name") or existing["customer_name"]).strip()
        supplier = str(hdr.get("supplier_name") or existing["supplier_name"]).strip()
        part_name = str(hdr.get("part_name") or existing["part_name"]).strip()
        part_number = str(hdr.get("part_number") or existing["part_number"]).strip()
        q_date = str(hdr.get("quotation_date") or existing["quotation_date"])
        total_cost = float((new_result.get("summary") or {}).get("total_cost_per_piece_rs") or existing["total_unit_cost"])
        new_title = (title.strip() if title is not None else existing["title"]) or f"{part_name} ({part_number})"
        new_ver = int(existing["version"]) + 1

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE mf_quotations
                SET status = ?, title = ?, customer_name = ?, supplier_name = ?,
                    part_name = ?, part_number = ?, quotation_date = ?,
                    total_unit_cost = ?, inputs_json = ?, result_json = ?,
                    version = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_status, new_title, customer, supplier, part_name, part_number, q_date,
                    total_cost, json.dumps(new_inputs), json.dumps(new_result), new_ver, now, qid,
                ),
            )
            conn.execute(
                """
                INSERT INTO mf_quotation_revisions (id, quotation_id, version, change_summary, inputs_json, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (f"rev_{uuid.uuid4().hex[:10]}", qid, new_ver, change_summary, json.dumps(new_inputs), json.dumps(new_result), now),
            )
        return self.get_quotation(qid)

    def get_quotation(self, qid: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM mf_quotations WHERE id = ?", (qid,)).fetchone()
            if not row:
                return None
            revs = conn.execute(
                "SELECT id, version, change_summary, created_at FROM mf_quotation_revisions WHERE quotation_id = ? ORDER BY version DESC",
                (qid,),
            ).fetchall()
            out = self._row_to_quote(row, include_payload=True)
            out["revisions"] = [dict(r) for r in revs]
            return out

    def list_quotations(
        self,
        *,
        status: str | None = None,
        format_id: str | None = None,
        search: str | None = None,
        project_id: str | None = None,
        owner_user_id: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if owner_user_id is not None:
            clauses.append("owner_user_id = ?")
            params.append(owner_user_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if format_id:
            clauses.append("format_id = ?")
            params.append(format_id)
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if search:
            like = f"%{search.strip()}%"
            clauses.append(
                "(customer_name LIKE ? OR supplier_name LIKE ? OR part_name LIKE ? OR part_number LIKE ? OR quote_number LIKE ? OR title LIKE ?)"
            )
            params.extend([like] * 6)
        if date_from:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(date_to)
        sql = f"SELECT * FROM mf_quotations WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_quote(r, include_payload=False) for r in rows]

    def duplicate_quotation(self, qid: str, owner_user_id: str | None = None) -> dict[str, Any] | None:
        orig = self.get_quotation(qid)
        if not orig:
            return None
        inputs = dict(orig["inputs"])
        hdr = dict(inputs.get("header") or {})
        hdr["quotation_date"] = dt.date.today().strftime("%d.%m.%Y")
        inputs["header"] = hdr
        return self.create_quotation(
            format_id=orig["format_id"],
            format_name=orig["format_name"],
            status="draft",
            project_id=orig.get("project_id") or None,
            title=f"{orig['title']} (Copy)",
            inputs=inputs,
            result=orig["result"],
            change_summary=f"Duplicated from {orig['quote_number']}",
            owner_user_id=orig.get("owner_user_id", "") if owner_user_id is None else owner_user_id,
        )

    def delete_quotation(self, qid: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM mf_quotations WHERE id = ?", (qid,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_quote(row: sqlite3.Row, *, include_payload: bool) -> dict[str, Any]:
        item = {
            "id": row["id"],
            "quote_number": row["quote_number"],
            "format_id": row["format_id"],
            "format_name": row["format_name"],
            "status": row["status"],
            "project_id": row["project_id"],
            "owner_user_id": row["owner_user_id"] if "owner_user_id" in row.keys() else "",
            "title": row["title"],
            "customer_name": row["customer_name"],
            "supplier_name": row["supplier_name"],
            "part_name": row["part_name"],
            "part_number": row["part_number"],
            "quotation_date": row["quotation_date"],
            "total_unit_cost": row["total_unit_cost"],
            "currency": row["currency"],
            "version": row["version"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if include_payload:
            item["inputs"] = json.loads(row["inputs_json"] or "{}")
            item["result"] = json.loads(row["result_json"] or "{}")
        return item
