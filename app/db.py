"""SQLite database (free, local). Follows SQLAlchemy 2.0 style."""
from datetime import datetime
import json
from pathlib import Path
import uuid
from sqlalchemy import create_engine, event, String, Integer, Float, Boolean, DateTime, Text, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session, sessionmaker, relationship

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
engine = create_engine(f"sqlite:///{DATA_DIR / 'nanvi.db'}", connect_args={"check_same_thread": False, "timeout": 30})


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        pass
    finally:
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class DrawingProject(Base):
    __tablename__ = "drawing_projects"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    owner_user_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    drawing_name: Mapped[str] = mapped_column(String(255))
    original_file: Mapped[str] = mapped_column(String(500))
    file_type: Mapped[str] = mapped_column(String(20))
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    processing_status: Mapped[str] = mapped_column(String(40), default="uploaded")
    analysis_json: Mapped[str] = mapped_column(Text, default="{}")
    dimensions = relationship("ExtractedDimension", cascade="all, delete-orphan")
    models = relationship("GeneratedModel", cascade="all, delete-orphan")
    history = relationship("ReconstructionHistory", cascade="all, delete-orphan")
    parameters = relationship("DrawingParameter", cascade="all, delete-orphan")
    gdt_feasibility = relationship("GdtFeasibilityRecord", cascade="all, delete-orphan")
    tfc_records = relationship("TfcDecisionRecord", cascade="all, delete-orphan")


class ExtractedDimension(Base):
    __tablename__ = "extracted_dimensions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"))
    dimension_name: Mapped[str] = mapped_column(String(80))
    dimension_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str] = mapped_column(String(16), default="unspecified")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source_location: Mapped[str] = mapped_column(String(200), default="")
    manually_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    original_text: Mapped[str] = mapped_column(String(120), default="")
    original_value: Mapped[float | None] = mapped_column(Float, nullable=True)  # kept when user corrects
    original_value_str: Mapped[str] = mapped_column(String(200), default="")  # immutable raw string
    interpreted_value_json: Mapped[str] = mapped_column(Text, default="{}")
    parameter_description: Mapped[str] = mapped_column(String(255), default="")
    measurement_system: Mapped[str] = mapped_column(String(200), default="")
    manufacturing_process: Mapped[str] = mapped_column(String(200), default="")
    feasibility_status: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    engineer_comments: Mapped[str] = mapped_column(Text, default="")


class DrawingParameter(Base):
    """Normalized drawing parameter with immutable original specification and engineer feasibility decisions."""
    __tablename__ = "drawing_parameters"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"), index=True)
    serial_number: Mapped[int] = mapped_column(Integer, default=1)
    parameter_key: Mapped[str] = mapped_column(String(100), index=True)
    parameter_description: Mapped[str] = mapped_column(String(255), default="")
    original_value: Mapped[str] = mapped_column(String(255), default="")  # immutable source drawing string
    interpreted_value: Mapped[str] = mapped_column(Text, default="{}")  # JSON structured interpretation
    category: Mapped[str] = mapped_column(String(40), default="linear")
    source_dim_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inspection_row_id: Mapped[str] = mapped_column(String(64), default="")
    balloon_number: Mapped[str] = mapped_column(String(32), default="")
    measurement_system: Mapped[str] = mapped_column(String(200), default="")
    measurement_system_assessment: Mapped[str] = mapped_column(String(255), default="")
    manufacturing_process: Mapped[str] = mapped_column(String(200), default="")
    measurement_feasibility: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    measurement_comments: Mapped[str] = mapped_column(Text, default="")
    manufacturing_feasibility: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    manufacturing_comments: Mapped[str] = mapped_column(Text, default="")
    work_standard_status: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    work_standard_comments: Mapped[str] = mapped_column(Text, default="")
    internal_meta_json: Mapped[str] = mapped_column(Text, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class GdtFeasibilityRecord(Base):
    """GD&T feature control frame capability assessment + persisted engineer Yes/No and comments."""
    __tablename__ = "gdt_feasibility_records"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"), index=True)
    characteristic_key: Mapped[str] = mapped_column(String(120), index=True)
    category: Mapped[str] = mapped_column(String(40), default="")
    symbol: Mapped[str] = mapped_column(String(16), default="")
    control_name: Mapped[str] = mapped_column(String(80), default="")
    original_value: Mapped[str] = mapped_column(String(255), default="")  # immutable original FCF string
    interpreted_value: Mapped[str] = mapped_column(Text, default="{}")
    tolerance_zone: Mapped[str] = mapped_column(String(80), default="")
    modifier: Mapped[str] = mapped_column(String(20), default="RFS")
    datums_json: Mapped[str] = mapped_column(Text, default="[]")
    inspection_instrument: Mapped[str] = mapped_column(String(200), default="")
    recommended_process: Mapped[str] = mapped_column(String(200), default="")
    machine_capability: Mapped[str] = mapped_column(String(200), default="")
    tooling_fixture_notes: Mapped[str] = mapped_column(Text, default="")
    system_achievable: Mapped[str] = mapped_column(String(40), default="Verification Required")
    system_reason: Mapped[str] = mapped_column(Text, default="")
    engineer_achievable: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    engineer_comments: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TfcDecisionRecord(Base):
    """Technical Feasibility Commitment (TFC) persisted checklist items and sign-off."""
    __tablename__ = "tfc_decision_records"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"), index=True)
    item_key: Mapped[str] = mapped_column(String(80), index=True)
    item_title: Mapped[str] = mapped_column(String(200), default="")
    criteria: Mapped[str] = mapped_column(Text, default="")
    system_status: Mapped[str] = mapped_column(String(60), default="Verification Required")
    system_reason: Mapped[str] = mapped_column(Text, default="")
    feasibility_status: Mapped[str] = mapped_column(String(40), default="Pending Verification")
    engineer_comments: Mapped[str] = mapped_column(Text, default="")
    sign_off_status: Mapped[str] = mapped_column(String(60), default="Pending Verification")
    signed_by: Mapped[str] = mapped_column(String(120), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class GeneratedModel(Base):
    __tablename__ = "generated_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"))
    model_name: Mapped[str] = mapped_column(String(120))
    model_format: Mapped[str] = mapped_column(String(10))
    model_path: Mapped[str] = mapped_column(String(500))
    geometry_valid: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ReconstructionHistory(Base):
    __tablename__ = "reconstruction_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drawing_id: Mapped[str] = mapped_column(ForeignKey("drawing_projects.id"))
    processing_stage: Mapped[str] = mapped_column(String(60))
    result: Mapped[str] = mapped_column(Text, default="")
    warnings: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    username: Mapped[str] = mapped_column(String(60), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(120), default="")
    full_name: Mapped[str] = mapped_column(String(120), default="")
    role: Mapped[str] = mapped_column(String(80), default="Tier 1")
    company: Mapped[str] = mapped_column(String(120), default="Nanvi Manufacturing AI")
    password_hash: Mapped[str] = mapped_column(String(255), default="")
    preferred_unit: Mapped[str] = mapped_column(String(10), default="mm")
    avatar_color: Mapped[str] = mapped_column(String(20), default="#10b981")
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    revoked_reason: Mapped[str] = mapped_column(String(255), default="")
    created_by: Mapped[str] = mapped_column(String(60), default="system")
    permissions: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_login: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        from app.security import can_create_users, can_view_audit_logs, get_role_profile, is_admin_role, normalize_role
        canonical_role = normalize_role(self.role)
        profile = get_role_profile(canonical_role)
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name or self.username,
            "role": canonical_role,
            "role_name": profile.get("display_name", canonical_role),
            "role_subtitle": profile.get("subtitle", ""),
            "role_label": profile["label"],
            "tier": profile["tier"],
            "tier_level": profile["level"],
            "access_summary": profile["access_summary"],
            "allowed_steps": list(profile["allowed_steps"]),
            "is_admin": is_admin_role(canonical_role),
            "can_create_users": can_create_users(canonical_role),
            "can_view_audit_logs": can_view_audit_logs(canonical_role),
            "company": self.company or "Nanvi Manufacturing AI",
            "preferred_unit": self.preferred_unit or "mm",
            "avatar_color": self.avatar_color or "#0c6980",
            "must_change_password": bool(self.must_change_password),
            "is_active": True if self.is_active is None else bool(self.is_active),
            "revoked_at": self.revoked_at.isoformat() if self.revoked_at else None,
            "revoked_reason": self.revoked_reason or "",
            "created_by": self.created_by or "system",
            "permissions": list(profile["permissions"]),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_login": self.last_login.isoformat() if self.last_login else None,
        }


def seed_default_users():
    from app.security import hash_password, ROLE_PERMISSIONS
    with SessionLocal() as s:
        try:
            # 1. Provision initial CEO / Admin administrator account securely
            ceo_user = s.query(User).filter(User.username.ilike("ceo")).first()
            if not ceo_user:
                ceo_perms = ",".join(ROLE_PERMISSIONS.get("Admin", []))
                ceo = User(
                    id="usr_ceo",
                    username="CEO",
                    email="ceo@nanvi.ai",
                    full_name="Chief Executive Officer",
                    role="Admin",
                    company="Nanvi Manufacturing AI",
                    password_hash=hash_password("ceo@123"),
                    preferred_unit="mm",
                    avatar_color="#0c6980",
                    must_change_password=True,
                    is_active=True,
                    created_by="system",
                    permissions=ceo_perms,
                )
                s.add(ceo)
            elif (ceo_user.role or "").strip().lower() == "ceo":
                ceo_user.role = "Admin"
                ceo_user.permissions = ",".join(ROLE_PERMISSIONS.get("Admin", []))

            # 2. Seeded Tier 1-4 accounts (preserving existing logins muthu / inspector / client)
            defaults = [
                User(
                    id="usr_client",
                    username="client",
                    email="client@partner.com",
                    full_name="Tier 1 Reviewer",
                    role="Tier 1",
                    company="Client Engineering Partner",
                    password_hash=hash_password("client123"),
                    preferred_unit="mm",
                    avatar_color="#8b5cf6",
                    must_change_password=False,
                    is_active=True,
                    created_by="system",
                    permissions=",".join(ROLE_PERMISSIONS.get("Tier 1", [])),
                ),
                User(
                    id="usr_quality",
                    username="inspector",
                    email="quality@nanvi.ai",
                    full_name="Tier 2 Quality Inspector",
                    role="Tier 2",
                    company="Nanvi Manufacturing AI",
                    password_hash=hash_password("quality123"),
                    preferred_unit="mm",
                    avatar_color="#0284c7",
                    must_change_password=False,
                    is_active=True,
                    created_by="system",
                    permissions=",".join(ROLE_PERMISSIONS.get("Tier 2", [])),
                ),
                User(
                    id="usr_tier3",
                    username="engineer",
                    email="engineer@nanvi.ai",
                    full_name="Tier 3 Manufacturing Engineer",
                    role="Tier 3",
                    company="Nanvi Manufacturing AI",
                    password_hash=hash_password("engineer123"),
                    preferred_unit="mm",
                    avatar_color="#f59e0b",
                    must_change_password=False,
                    is_active=True,
                    created_by="system",
                    permissions=",".join(ROLE_PERMISSIONS.get("Tier 3", [])),
                ),
                User(
                    id="usr_muthu",
                    username="muthu",
                    email="muthu@nanvi.ai",
                    full_name="Muthu",
                    role="Tier 4",
                    company="Nanvi Manufacturing AI",
                    password_hash=hash_password("muthu123"),
                    preferred_unit="mm",
                    avatar_color="#10b981",
                    must_change_password=False,
                    is_active=True,
                    created_by="system",
                    permissions=",".join(ROLE_PERMISSIONS.get("Tier 4", [])),
                ),
            ]
            for u in defaults:
                existing = s.query(User).filter(User.username.ilike(u.username)).first()
                if not existing:
                    s.add(u)
            s.commit()
        except Exception:
            s.rollback()


class UserSession(Base):
    __tablename__ = "user_sessions"
    token: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(32), index=True)
    username: Mapped[str] = mapped_column(String(60))
    role: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[float] = mapped_column(Float)
    expires_at: Mapped[float] = mapped_column(Float)
    last_activity: Mapped[float] = mapped_column(Float)


class ActivityLog(Base):
    __tablename__ = "activity_logs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    log_date: Mapped[str] = mapped_column(String(16), index=True)
    actor_user_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    actor_username: Mapped[str] = mapped_column(String(80), default="")
    actor_email: Mapped[str] = mapped_column(String(120), default="")
    actor_role: Mapped[str] = mapped_column(String(40), default="")
    category: Mapped[str] = mapped_column(String(40), default="General", index=True)
    action: Mapped[str] = mapped_column(String(80), default="", index=True)
    project_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    file_name: Mapped[str] = mapped_column(String(255), default="")
    status: Mapped[str] = mapped_column(String(24), default="success")
    summary: Mapped[str] = mapped_column(Text, default="")
    details_json: Mapped[str] = mapped_column(Text, default="{}")

    def to_dict(self):
        try:
            details = json.loads(self.details_json or "{}")
        except Exception:
            details = {"raw": self.details_json or ""}
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "log_date": self.log_date or "",
            "actor_user_id": self.actor_user_id or "",
            "actor_username": self.actor_username or "anonymous",
            "actor_email": self.actor_email or "",
            "actor_role": self.actor_role or "",
            "category": self.category or "General",
            "action": self.action or "",
            "project_id": self.project_id or "",
            "file_name": self.file_name or "",
            "status": self.status or "success",
            "summary": self.summary or "",
            "details": details,
        }


def record_activity(
    *,
    db: Session | None = None,
    sess: dict | None = None,
    user_id: str = "",
    username: str = "",
    email: str = "",
    role: str = "",
    category: str = "General",
    action: str = "",
    project_id: str = "",
    file_name: str = "",
    status: str = "success",
    summary: str = "",
    details: dict | None = None,
) -> None:
    """Persist an audit log row safely without ever breaking caller operations."""
    try:
        sess_dict = sess if isinstance(sess, dict) else None
        uid = str(user_id or (sess_dict.get("user_id") if sess_dict else "") or "").strip()
        uname = str(username or (sess_dict.get("username") if sess_dict else "") or "").strip()
        urole = str(role or (sess_dict.get("role") if sess_dict else "") or "").strip()
        uemail = str(email or ((sess_dict.get("user") or {}).get("email") if sess_dict else "") or "").strip()

        bind_engine = db.get_bind() if db is not None else engine
        LogSession = sessionmaker(bind=bind_engine, autoflush=False, expire_on_commit=False)
        now = datetime.utcnow()
        with LogSession() as ls:
            if uid and (not uname or not urole or not uemail):
                u = ls.get(User, uid)
                if u:
                    uname = uname or u.username or ""
                    urole = urole or u.role or ""
                    uemail = uemail or u.email or ""
            row = ActivityLog(
                id="log_" + uuid.uuid4().hex[:14],
                created_at=now,
                log_date=now.strftime("%Y-%m-%d"),
                actor_user_id=uid or "anonymous",
                actor_username=uname or (uid or "anonymous"),
                actor_email=uemail,
                actor_role=urole or "Public",
                category=category or "General",
                action=action or "EVENT",
                project_id=str(project_id or ""),
                file_name=str(file_name or ""),
                status=status or "success",
                summary=str(summary or ""),
                details_json=json.dumps(details or {}, default=str),
            )
            ls.add(row)
            ls.commit()
    except Exception:
        pass


def _migrate_users_schema():
    """Ensure newly introduced columns exist in SQLite tables without breaking existing DBs."""
    with engine.connect() as conn:
        try:
            from sqlalchemy import text
            cols = [row[1] for row in conn.execute(text("PRAGMA table_info(users)"))]
            if "must_change_password" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN must_change_password BOOLEAN DEFAULT 0"))
            if "permissions" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN permissions TEXT DEFAULT ''"))
            if "is_active" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN is_active BOOLEAN DEFAULT 1"))
            if "revoked_at" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN revoked_at DATETIME"))
            if "revoked_reason" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN revoked_reason TEXT DEFAULT ''"))
            if "created_by" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN created_by TEXT DEFAULT 'system'"))

            proj_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(drawing_projects)"))]
            if "owner_user_id" not in proj_cols:
                conn.execute(text("ALTER TABLE drawing_projects ADD COLUMN owner_user_id TEXT DEFAULT ''"))

            dim_cols = [row[1] for row in conn.execute(text("PRAGMA table_info(extracted_dimensions)"))]
            dim_additions = (
                ("original_value_str", "TEXT DEFAULT ''"),
                ("interpreted_value_json", "TEXT DEFAULT '{}'"),
                ("parameter_description", "TEXT DEFAULT ''"),
                ("measurement_system", "TEXT DEFAULT ''"),
                ("manufacturing_process", "TEXT DEFAULT ''"),
                ("feasibility_status", "TEXT DEFAULT 'Pending Verification'"),
                ("engineer_comments", "TEXT DEFAULT ''"),
            )
            for cname, ctype in dim_additions:
                if cname not in dim_cols:
                    conn.execute(text(f"ALTER TABLE extracted_dimensions ADD COLUMN {cname} {ctype}"))
            conn.commit()
        except Exception:
            pass


def init_db():
    Base.metadata.create_all(engine)
    _migrate_users_schema()
    seed_default_users()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
