"""Reusable Company Logo & Digital Signature Asset Manager for Quotations and Feasibility Reports."""
from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
from io import BytesIO
from pathlib import Path
import sqlite3
import uuid
from typing import Any

from PIL import Image

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DB_PATH = DATA_DIR / "nanvi.db"
ASSETS_DIR = DATA_DIR / "assets" / "branding"


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mf_branding_assets (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                file_name TEXT NOT NULL,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        with conn:
            yield conn
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "label": row["label"],
        "file_name": row["file_name"],
        "is_default": bool(row["is_default"]),
        "url": f"/api/quotations-v2/branding/{row['id']}/image",
        "created_at": row["created_at"],
    }


def list_branding_assets(kind: str | None = None) -> list[dict[str, Any]]:
    with _connect() as conn:
        if kind:
            rows = conn.execute(
                "SELECT * FROM mf_branding_assets WHERE kind = ? ORDER BY is_default DESC, created_at DESC",
                (kind,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM mf_branding_assets ORDER BY kind ASC, is_default DESC, created_at DESC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def save_branding_asset(
    *,
    kind: str,
    label: str,
    raw_bytes: bytes,
    is_default: bool = True,
) -> dict[str, Any]:
    if kind not in ("logo", "signature"):
        raise ValueError("kind must be 'logo' or 'signature'")
    img = Image.open(BytesIO(raw_bytes))
    if img.mode not in ("RGBA", "RGB"):
        img = img.convert("RGBA")
    # Keep images crisp and lightweight for Excel/PDF embedding
    max_w = 500 if kind == "logo" else 400
    max_h = 220 if kind == "logo" else 160
    img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    asset_id = f"br_{kind[:3]}_{uuid.uuid4().hex[:8]}"
    file_name = f"{asset_id}.png"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / file_name
    img.save(out_path, format="PNG", optimize=True)

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with _connect() as conn:
        if is_default:
            conn.execute("UPDATE mf_branding_assets SET is_default = 0 WHERE kind = ?", (kind,))
        conn.execute(
            """
            INSERT INTO mf_branding_assets (id, kind, label, file_name, is_default, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (asset_id, kind, label.strip() or kind.title(), file_name, 1 if is_default else 0, now),
        )
        row = conn.execute("SELECT * FROM mf_branding_assets WHERE id = ?", (asset_id,)).fetchone()
        return _row_to_dict(row)


def get_branding_asset_path(asset_id: str | None) -> Path | None:
    if not asset_id:
        return None
    with _connect() as conn:
        row = conn.execute("SELECT file_name FROM mf_branding_assets WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        p = ASSETS_DIR / row["file_name"]
        return p if p.is_file() else None


def get_default_branding_asset(kind: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM mf_branding_assets WHERE kind = ? ORDER BY is_default DESC, created_at DESC LIMIT 1",
            (kind,),
        ).fetchone()
        return _row_to_dict(row) if row else None


def set_default_branding_asset(asset_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM mf_branding_assets WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        conn.execute("UPDATE mf_branding_assets SET is_default = 0 WHERE kind = ?", (row["kind"],))
        conn.execute("UPDATE mf_branding_assets SET is_default = 1 WHERE id = ?", (asset_id,))
        updated = conn.execute("SELECT * FROM mf_branding_assets WHERE id = ?", (asset_id,)).fetchone()
        return _row_to_dict(updated)


def delete_branding_asset(asset_id: str) -> bool:
    with _connect() as conn:
        row = conn.execute("SELECT file_name FROM mf_branding_assets WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return False
        p = ASSETS_DIR / row["file_name"]
        if p.is_file():
            try:
                p.unlink()
            except Exception:
                pass
        conn.execute("DELETE FROM mf_branding_assets WHERE id = ?", (asset_id,))
        return True
