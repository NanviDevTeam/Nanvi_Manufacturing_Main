"""Local-first SQLite storage with optional Supabase persistence and safe fallback."""
from contextlib import contextmanager
import datetime as dt
import json
import logging
from pathlib import Path
import re
import sqlite3
import uuid

from . import config

logger = logging.getLogger("nanvi.store")

TABLES = {
    "folders", "documents", "analysis_runs", "agent_executions", "human_approvals",
    "engineering_entities", "engineering_relationships", "engineering_evidence",
    "engineering_entity_versions", "specification_selections",
    "assistant_conversations", "project_modifications", "quotation_versions",
}
TABLE_COLUMNS = {
    "folders": {"id", "name", "created_at", "data_source"},
    "documents": {
        "id", "folder_id", "name", "text", "pages", "engineering_records",
        "document_type", "ingestion_status", "created_at", "data_source",
    },
    "analysis_runs": {"id", "folder_id", "query", "status", "answer", "created_at"},
    "agent_executions": {"id", "run_id", "agent_id", "status", "output", "data_source", "created_at"},
    "human_approvals": {"id", "run_id", "agent_id", "decision", "approved_by", "created_at"},
    "engineering_entities": {
        "id", "entity_type", "entity_name", "normalized_name", "description", "properties",
        "project_id", "source_document_id", "source_status", "verification_status",
        "created_at", "updated_at",
    },
    "engineering_relationships": {
        "id", "source_entity_id", "relationship_type", "target_entity_id", "properties",
        "source_document_id", "evidence_id", "verification_status", "approval_status", "created_at",
    },
    "engineering_evidence": {
        "id", "entity_id", "relationship_id", "source_document_id", "evidence_text",
        "page_number", "source_location", "evidence_type", "verification_status", "created_at",
    },
    "engineering_entity_versions": {
        "id", "entity_id", "version_number", "previous_properties", "new_properties",
        "change_reason", "changed_by", "approval_status", "created_at",
    },
    "specification_selections": {
        "id", "session_id", "folder_id", "source_document_id", "field_name",
        "entity_id", "selected_value", "provenance", "created_at",
    },
    "assistant_conversations": {
        "id", "project_id", "session_id", "role", "content", "run_id", "metadata", "owner_user_id", "created_at",
    },
    "project_modifications": {
        "id", "project_id", "session_id", "field_category", "field_name",
        "previous_value", "new_value", "status", "requested_query",
        "confirmed_by", "created_at", "updated_at",
    },
    "quotation_versions": {
        "id", "project_id", "quote_id", "version_number", "quotation_data",
        "pdf_path", "change_summary", "created_at",
    },
}
MIGRATION_TABLES = ("folders", "documents", "analysis_runs", "agent_executions", "human_approvals")
JSON_COLUMNS = {
    "output", "properties", "previous_properties", "new_properties",
    "selected_value", "pages", "engineering_records", "metadata",
    "previous_value", "new_value", "quotation_data",
}
_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_INITIALIZED_DBS: set[Path] = set()


def _validate_table_and_columns(table: str, columns) -> None:
    if table not in TABLES:
        raise ValueError(f"Unknown table: {table}")
    allowed = TABLE_COLUMNS[table]
    for col in columns:
        if not isinstance(col, str) or not _IDENTIFIER_RE.match(col) or col not in allowed:
            raise ValueError(f"Invalid column '{col}' for table '{table}'")


class _SupabaseRestResponse:
    def __init__(self, data):
        self.data = data


class _SupabaseRestQuery:
    """Lightweight httpx-backed PostgREST query builder compatible with supabase-py."""
    def __init__(self, url: str, key: str, table: str):
        self.base_url = f"{url.rstrip('/')}/rest/v1/{table}"
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        self._op = "select"
        self._payload = None
        self._params: dict[str, str] = {}

    def select(self, columns: str = "*"):
        self._op = "select"
        self._params["select"] = columns
        return self

    def insert(self, row: dict):
        self._op = "insert"
        self._payload = row
        return self

    def update(self, patch: dict):
        self._op = "update"
        self._payload = patch
        return self

    def delete(self):
        self._op = "delete"
        return self

    def eq(self, column: str, value):
        self._params[column] = f"eq.{value}"
        return self

    def execute(self) -> _SupabaseRestResponse:
        import httpx
        with httpx.Client(timeout=8.0) as client:
            if self._op == "select":
                resp = client.get(self.base_url, headers=self.headers, params=self._params)
            elif self._op == "insert":
                resp = client.post(self.base_url, headers=self.headers, json=self._payload)
            elif self._op == "update":
                resp = client.patch(self.base_url, headers=self.headers, params=self._params, json=self._payload)
            elif self._op == "delete":
                resp = client.delete(self.base_url, headers=self.headers, params=self._params)
            else:
                raise ValueError(f"Unsupported operation: {self._op}")
            resp.raise_for_status()
            try:
                data = resp.json() if resp.content else []
            except Exception:
                data = []
            return _SupabaseRestResponse(data if isinstance(data, list) else [data])


class _SupabaseRestClient:
    def __init__(self, url: str, key: str):
        self.url = url
        self.key = key

    def table(self, name: str) -> _SupabaseRestQuery:
        return _SupabaseRestQuery(self.url, self.key, name)


def _create_supabase_client(url: str, key: str):
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return _SupabaseRestClient(url, key)


class Store:
    def __init__(self):
        self.sb = None
        self.sb_error: str | None = None
        # Always ensure local SQLite is initialized for local-first persistence and fallback
        self._ensure_sqlite()
        if config.SUPABASE_URL and config.SUPABASE_KEY:
            try:
                self.sb = _create_supabase_client(config.SUPABASE_URL, config.SUPABASE_KEY)
            except Exception as exc:
                self.sb = None
                self.sb_error = str(exc)
                logger.warning("Supabase client initialization failed, falling back to local SQLite: %s", exc)

    @contextmanager
    def _connect(self):
        self._ensure_sqlite()
        connection = sqlite3.connect(config.DB_FILE, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _ensure_sqlite(self):
        db_path = Path(config.DB_FILE).resolve()
        if db_path in _INITIALIZED_DBS and db_path.exists():
            return
        self._init_sqlite(db_path)
        _INITIALIZED_DBS.add(db_path)

    def _init_sqlite(self, db_path: Path | None = None):
        target = db_path or Path(config.DB_FILE).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        is_new = not target.exists()
        connection = sqlite3.connect(target, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            with connection as db:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS folders (
                        id TEXT PRIMARY KEY, name TEXT NOT NULL,
                        created_at TEXT NOT NULL, data_source TEXT DEFAULT 'user'
                    );
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY, folder_id TEXT REFERENCES folders(id) ON DELETE CASCADE,
                        name TEXT NOT NULL, text TEXT, pages TEXT DEFAULT '[]',
                        engineering_records TEXT DEFAULT '[]', document_type TEXT DEFAULT 'text',
                        ingestion_status TEXT DEFAULT 'ready', created_at TEXT NOT NULL,
                        data_source TEXT DEFAULT 'user'
                    );
                    CREATE TABLE IF NOT EXISTS analysis_runs (
                        id TEXT PRIMARY KEY, folder_id TEXT, query TEXT,
                        status TEXT, answer TEXT, created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS agent_executions (
                        id TEXT PRIMARY KEY, run_id TEXT REFERENCES analysis_runs(id) ON DELETE CASCADE,
                        agent_id TEXT, status TEXT, output TEXT, data_source TEXT,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS human_approvals (
                        id TEXT PRIMARY KEY, run_id TEXT, agent_id TEXT, decision TEXT,
                        approved_by TEXT, created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS engineering_entities (
                        id TEXT PRIMARY KEY, entity_type TEXT NOT NULL, entity_name TEXT NOT NULL,
                        normalized_name TEXT NOT NULL, description TEXT, properties TEXT NOT NULL DEFAULT '{}',
                        project_id TEXT, source_document_id TEXT, source_status TEXT NOT NULL DEFAULT 'MOCK',
                        verification_status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                    );
                    CREATE UNIQUE INDEX IF NOT EXISTS engineering_entities_identity
                        ON engineering_entities(entity_type, normalized_name, COALESCE(project_id, ''));
                    CREATE INDEX IF NOT EXISTS engineering_entities_type
                        ON engineering_entities(entity_type);
                    CREATE TABLE IF NOT EXISTS engineering_relationships (
                        id TEXT PRIMARY KEY, source_entity_id TEXT NOT NULL REFERENCES engineering_entities(id) ON DELETE CASCADE,
                        relationship_type TEXT NOT NULL, target_entity_id TEXT NOT NULL REFERENCES engineering_entities(id) ON DELETE CASCADE,
                        properties TEXT NOT NULL DEFAULT '{}', source_document_id TEXT, evidence_id TEXT,
                        verification_status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                        approval_status TEXT NOT NULL DEFAULT 'PENDING',
                        created_at TEXT NOT NULL,
                        UNIQUE(source_entity_id, relationship_type, target_entity_id)
                    );
                    CREATE INDEX IF NOT EXISTS engineering_relationships_source
                        ON engineering_relationships(source_entity_id);
                    CREATE INDEX IF NOT EXISTS engineering_relationships_target
                        ON engineering_relationships(target_entity_id);
                    CREATE TABLE IF NOT EXISTS engineering_evidence (
                        id TEXT PRIMARY KEY, entity_id TEXT REFERENCES engineering_entities(id) ON DELETE CASCADE,
                        relationship_id TEXT REFERENCES engineering_relationships(id) ON DELETE CASCADE,
                        source_document_id TEXT, evidence_text TEXT NOT NULL, page_number INTEGER,
                        source_location TEXT, evidence_type TEXT NOT NULL DEFAULT 'EXTRACTED',
                        verification_status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                        created_at TEXT NOT NULL,
                        CHECK ((entity_id IS NOT NULL AND relationship_id IS NULL)
                            OR (entity_id IS NULL AND relationship_id IS NOT NULL))
                    );
                    CREATE INDEX IF NOT EXISTS engineering_evidence_entity
                        ON engineering_evidence(entity_id);
                    CREATE INDEX IF NOT EXISTS engineering_evidence_relationship
                        ON engineering_evidence(relationship_id);
                    CREATE TABLE IF NOT EXISTS engineering_entity_versions (
                        id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES engineering_entities(id) ON DELETE CASCADE,
                        version_number INTEGER NOT NULL, previous_properties TEXT NOT NULL DEFAULT '{}',
                        new_properties TEXT NOT NULL DEFAULT '{}', change_reason TEXT, changed_by TEXT,
                        approval_status TEXT NOT NULL DEFAULT 'PENDING',
                        created_at TEXT NOT NULL,
                        UNIQUE(entity_id, version_number)
                    );
                    CREATE TABLE IF NOT EXISTS specification_selections (
                        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, folder_id TEXT,
                        source_document_id TEXT, field_name TEXT NOT NULL, entity_id TEXT,
                        selected_value TEXT, provenance TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS specification_selections_session
                        ON specification_selections(session_id);
                    CREATE TABLE IF NOT EXISTS assistant_conversations (
                        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, session_id TEXT,
                        role TEXT NOT NULL, content TEXT NOT NULL, run_id TEXT,
                        metadata TEXT DEFAULT '{}', owner_user_id TEXT DEFAULT '', created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS assistant_conversations_project
                        ON assistant_conversations(project_id);
                    CREATE TABLE IF NOT EXISTS project_modifications (
                        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, session_id TEXT,
                        field_category TEXT NOT NULL, field_name TEXT NOT NULL,
                        previous_value TEXT DEFAULT '{}', new_value TEXT DEFAULT '{}',
                        status TEXT NOT NULL DEFAULT 'PENDING', requested_query TEXT,
                        confirmed_by TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS project_modifications_project
                        ON project_modifications(project_id);
                    CREATE TABLE IF NOT EXISTS quotation_versions (
                        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, quote_id TEXT NOT NULL,
                        version_number INTEGER NOT NULL, quotation_data TEXT NOT NULL DEFAULT '{}',
                        pdf_path TEXT, change_summary TEXT, created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS quotation_versions_project
                        ON quotation_versions(project_id);
                    """
                )
                existing_doc_cols = {
                    row["name"] for row in db.execute("PRAGMA table_info(documents)").fetchall()
                }
                for col_name, col_def in (
                    ("pages", "TEXT DEFAULT '[]'"),
                    ("engineering_records", "TEXT DEFAULT '[]'"),
                    ("document_type", "TEXT DEFAULT 'text'"),
                    ("ingestion_status", "TEXT DEFAULT 'ready'"),
                ):
                    if col_name not in existing_doc_cols:
                        db.execute(f"ALTER TABLE documents ADD COLUMN {col_name} {col_def}")
                existing_conv_cols = {
                    row["name"] for row in db.execute("PRAGMA table_info(assistant_conversations)").fetchall()
                }
                if "owner_user_id" not in existing_conv_cols:
                    db.execute("ALTER TABLE assistant_conversations ADD COLUMN owner_user_id TEXT DEFAULT ''")
                db.execute(
                    "CREATE INDEX IF NOT EXISTS assistant_conversations_owner ON assistant_conversations(owner_user_id)"
                )
                row_count = db.execute(
                    "SELECT SUM(n) FROM ("
                    "SELECT COUNT(*) AS n FROM folders UNION ALL "
                    "SELECT COUNT(*) FROM documents UNION ALL "
                    "SELECT COUNT(*) FROM analysis_runs UNION ALL "
                    "SELECT COUNT(*) FROM agent_executions UNION ALL "
                    "SELECT COUNT(*) FROM human_approvals)"
                ).fetchone()[0]
        finally:
            connection.close()
        _INITIALIZED_DBS.add(target)
        if (is_new or row_count == 0) and config.DATA_FILE.exists():
            self._migrate_json()

    def _migrate_json(self):
        try:
            legacy = json.loads(config.DATA_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for table in MIGRATION_TABLES:
            for row in legacy.get(table, []):
                self.insert(table, row)

    @staticmethod
    def _encode(row):
        encoded = dict(row)
        for key in JSON_COLUMNS:
            if key in encoded and not isinstance(encoded[key], str):
                encoded[key] = json.dumps(encoded[key])
        return encoded

    @staticmethod
    def _decode(row):
        result = dict(row)
        for key in JSON_COLUMNS:
            if key in result and isinstance(result[key], str):
                try:
                    result[key] = json.loads(result[key])
                except ValueError:
                    pass
        return result

    def _insert_sqlite(self, table: str, row: dict) -> dict:
        encoded = self._encode(row)
        columns, values = list(encoded), list(encoded.values())
        with self._connect() as db:
            db.execute(
                f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in values)})",
                values,
            )
        return row

    def insert(self, table, row):
        row = {"id": str(uuid.uuid4()), "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), **row}
        _validate_table_and_columns(table, row.keys())
        # Always persist locally first so local data is never lost
        self._insert_sqlite(table, row)
        if self.sb:
            try:
                self.sb.table(table).insert(row).execute()
            except Exception as exc:
                self.sb_error = str(exc)
                logger.warning("Supabase insert into %s failed (local SQLite record preserved): %s", table, exc)
        return row

    def select(self, table, **eq):
        _validate_table_and_columns(table, eq.keys())
        if self.sb:
            try:
                q = self.sb.table(table).select("*")
                for key, value in eq.items():
                    q = q.eq(key, value)
                data = q.execute().data
                if data is not None:
                    return data
            except Exception as exc:
                self.sb_error = str(exc)
                logger.warning("Supabase select on %s failed (falling back to local SQLite): %s", table, exc)
        clauses = " AND ".join(f"{key} = ?" for key in eq) or "1 = 1"
        with self._connect() as db:
            rows = db.execute(f"SELECT * FROM {table} WHERE {clauses}", list(eq.values())).fetchall()
        return [self._decode(row) for row in rows]

    def update(self, table, id, patch):
        _validate_table_and_columns(table, patch.keys())
        encoded = self._encode(patch)
        if encoded:
            assignments = ", ".join(f"{key} = ?" for key in encoded)
            with self._connect() as db:
                db.execute(f"UPDATE {table} SET {assignments} WHERE id = ?", [*encoded.values(), id])
        if self.sb:
            try:
                self.sb.table(table).update(patch).eq("id", id).execute()
            except Exception as exc:
                self.sb_error = str(exc)
                logger.warning("Supabase update on %s failed (local SQLite updated): %s", table, exc)

    def delete(self, table, **eq):
        _validate_table_and_columns(table, eq.keys())
        if not eq:
            raise ValueError("Refusing to delete without filter conditions")
        clauses = " AND ".join(f"{key} = ?" for key in eq)
        with self._connect() as db:
            db.execute(f"DELETE FROM {table} WHERE {clauses}", list(eq.values()))
        if self.sb:
            try:
                q = self.sb.table(table).delete()
                for key, value in eq.items():
                    q = q.eq(key, value)
                q.execute()
            except Exception as exc:
                self.sb_error = str(exc)
                logger.warning("Supabase delete on %s failed (local SQLite deleted): %s", table, exc)

    def folder_documents(self, folder_id):
        if not folder_id:
            return []
        out = []
        for r in self.select("documents", folder_id=folder_id):
            doc = {"name": r["name"], "text": r.get("text", "")}
            if r.get("pages"):
                doc["pages"] = r["pages"]
            if r.get("engineering_records"):
                doc["engineering_records"] = r["engineering_records"]
            out.append(doc)
        return out

    def log_run(self, req, results, answer, status):
        folder_id = getattr(req, "folder_id", "") or getattr(req, "project_id", "")
        query = getattr(req, "query", "")
        run = self.insert("analysis_runs", {
            "folder_id": folder_id, "query": query, "status": status, "answer": answer,
        })
        for aid, result in results.items():
            self.insert("agent_executions", {
                "run_id": run["id"], "agent_id": aid, "status": result["status"],
                "output": result, "data_source": "llm" if result.get("model_used") else "deterministic",
            })
        return run["id"]
