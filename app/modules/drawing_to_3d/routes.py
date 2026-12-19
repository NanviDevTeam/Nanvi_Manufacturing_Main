import os
from pathlib import Path
import secrets
import shutil
import uuid
from datetime import datetime
import concurrent.futures
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Request, Response
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session
from pydantic import BaseModel
from app.db import get_db, SessionLocal, ActivityLog, DrawingProject, User, record_activity
from app.email_service import (
    get_smtp_config,
    save_smtp_config,
    send_credentials_email,
    send_email,
)
from app.security import (
    hash_password,
    verify_password,
    create_session,
    validate_session,
    revoke_session,
    revoke_user_sessions,
    update_user_sessions_role,
    get_permissions_for_role,
    get_role_profile,
    can_create_users,
    can_view_audit_logs,
    is_admin_role,
    list_all_role_profiles,
    normalize_role,
    reset_role_profiles,
    role_allows_step,
    update_role_profile,
    ROLE_PERMISSIONS,
    ROLE_PROFILES,
)
from . import services, cad, ingest, intelligence, tasks, feasibility_service

router = APIRouter(prefix="/api/d3", tags=["drawing-to-3d"])
executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

PART_HELP = {
    "plate": {"label": "Plate / Machined Block (with holes, slots, bosses, chamfers)", "fields": [("length", "Length (X)"), ("width", "Width (Y)"), ("thickness", "Thickness (Z)"), ("bore_diameter", "Centre bore diameter (optional)"), ("corner_chamfer", "Corner chamfer 45° (optional)"), ("corner_radius", "Corner fillet radius (optional)")], "lists": ["holes", "slots"]},
    "diamond_flange": {"label": "2-Bolt Diamond / Oval Flange + Hub Pipe", "fields": [("hole_spacing", "Mounting hole spacing"), ("flange_thickness", "Flange thickness"), ("hub_outer_diameter", "Central hub outer diameter"), ("bore_diameter", "Central bore diameter"), ("total_height", "Total pipe height"), ("bottom_extension", "Bottom extension"), ("end_radius", "Ear radius (R)"), ("center_radius", "Middle radius (R)"), ("mount_hole_diameter", "Mounting hole diameter")], "lists": []},
    "slotted_flange": {"label": "Circular Slotted Flange + Hub", "fields": [("outer_diameter", "Outer disc diameter"), ("disc_thickness", "Disc thickness"), ("hub_outer_diameter", "Central hub outer diameter"), ("bore_diameter", "Central bore diameter"), ("total_height", "Total hub height"), ("bolt_circle_diameter", "Bolt circle diameter (PCD)"), ("hole_diameter", "Bolt hole diameter"), ("slot_width", "Radial slot width")], "lists": []},
    "conical_ring": {"label": "Conical / Bevelled Shim Ring (with Bolt Holes)", "fields": [("outer_diameter", "Outer diameter (large end)"), ("inner_diameter", "Inner diameter (small end)"), ("height", "Overall axial height"), ("wall_thickness", "Wall thickness"), ("num_holes", "Number of holes"), ("hole_diameter", "Hole diameter")], "lists": []},
    "nist_block": {"label": "Machined Prismatic Test Block (Hex Boss + Slots + Holes)", "fields": [("length", "Length (X)"), ("width", "Width (Y)"), ("thickness", "Thickness (Z)"), ("hex_across_flats", "Hex boss across flats"), ("hex_height", "Hex boss height"), ("corner_hole_dia", "Corner hole diameter"), ("pin_hole_dia", "Pin hole diameter"), ("slot_length", "Slot length"), ("slot_width", "Slot width")], "lists": []},
    "cylinder": {"label": "Cylinder / Bush", "fields": [("diameter", "Outer diameter"), ("height", "Height"), ("bore_diameter", "Bore diameter (optional)")], "lists": []},
    "pipe": {"label": "Pipe / Tube", "fields": [("outer_diameter", "Outer diameter"), ("inner_diameter", "Inner diameter"), ("length", "Length")], "lists": []},
    "shaft": {"label": "Stepped Shaft", "fields": [("end_chamfer", "End chamfer (optional)")], "lists": ["segments"]},
    "bracket": {"label": "L-Bracket", "fields": [("base_length", "Base length"), ("width", "Width"), ("thickness", "Thickness"), ("height", "Leg height")], "lists": ["holes"]},
    "profile_block": {"label": "Two-view part (auto)", "fields": [], "lists": []},
    "hex_nut": {"label": "Hex Nut", "fields": [("across_flats", "Across flats"), ("thickness", "Thickness"), ("bore_diameter", "Bore diameter (optional)")], "lists": []},
    "pin": {"label": "Machined / Conical Tapered Pin (with counterbore, thread, & spherical tip)", "fields": [("length", "Total length / height"), ("head_diameter", "Head outer diameter"), ("head_length", "Head length / rim thickness"), ("tip_diameter", "Small end / tip diameter"), ("bore_diameter", "Top counterbore diameter (optional)"), ("bore_depth", "Counterbore depth (optional)"), ("thread_diameter", "Internal thread diameter (optional)"), ("thread_depth", "Thread depth (optional)"), ("drill_depth", "Tap drill depth (optional)"), ("tip_radius", "Tip end fillet radius (optional)"), ("head_chamfer", "Head chamfer 45° (optional)")], "lists": []},
    "gear": {"label": "Simple Spur Gear", "fields": [("module", "Module"), ("teeth", "Teeth"), ("thickness", "Thickness"), ("bore_diameter", "Bore (optional)")], "lists": []},
}


def _as_sess(sess) -> dict | None:
    return sess if isinstance(sess, dict) else None


def _get(db, pid, sess: dict | None = None):
    sess = _as_sess(sess)
    p = db.get(DrawingProject, pid)
    if not p:
        raise HTTPException(404, "Drawing project not found")
    owner = (p.owner_user_id or "").strip()
    if sess:
        if owner != sess.get("user_id"):
            raise HTTPException(403, "Access denied: this drawing belongs to another user workspace.")
    else:
        if owner:
            raise HTTPException(403, "Authentication required to access this user workspace.")
    return p


@router.get("/part-types")
def part_types():
    return PART_HELP


# --- USER AUTHENTICATION & PROFILE MODELS & ENDPOINTS ---
class LoginReq(BaseModel):
    username: str
    password: str = ""
    remember_me: bool = False
    selected_role: str | None = None


class LogoutReq(BaseModel):
    token: str | None = None


class ForgotPasswordReq(BaseModel):
    identifier: str


class ChangePasswordReq(BaseModel):
    username: str
    current_password: str
    new_password: str


class RegisterReq(BaseModel):
    username: str = ""
    password: str = ""
    full_name: str = ""
    email: str = ""
    role: str = "Tier 1"
    company: str = "Nanvi Manufacturing AI"
    preferred_unit: str = "mm"


class AdminCreateUserReq(BaseModel):
    full_name: str = ""
    username: str = ""
    email: str
    password: str = ""
    role: str = "Tier 1"
    company: str = "Nanvi Manufacturing AI"
    preferred_unit: str = "mm"
    must_change_password: bool = True
    send_email: bool = True


class AdminUpdateUserReq(BaseModel):
    full_name: str | None = None
    email: str | None = None
    role: str | None = None
    company: str | None = None
    preferred_unit: str | None = None
    is_active: bool | None = None
    must_change_password: bool | None = None


class AdminRevokeReq(BaseModel):
    reason: str = "Access revoked by administrator"


class AdminResetPasswordReq(BaseModel):
    new_password: str = ""
    must_change_password: bool = True
    send_email: bool = True


class SmtpConfigReq(BaseModel):
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    from_email: str = ""
    use_tls: bool = True
    use_ssl: bool = False
    app_base_url: str = ""


class SmtpTestReq(BaseModel):
    to_email: str


class UpdateProfileReq(BaseModel):
    full_name: str | None = None
    email: str | None = None
    role: str | None = None
    company: str | None = None
    preferred_unit: str | None = None
    avatar_color: str | None = None


def _extract_token(request: Request | None, explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token.strip()
    if request is None:
        return None
    auth_hdr = request.headers.get("Authorization") or ""
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    cookie_tok = request.cookies.get("nanvi_session")
    return cookie_tok.strip() if cookie_tok else None


def _enrich_active_session(sess: dict, db: Session | None = None) -> dict:
    own_db = db is None
    s = db or SessionLocal()
    try:
        u = s.get(User, sess.get("user_id"))
        if not u:
            revoke_user_sessions(sess.get("user_id", ""))
            raise HTTPException(401, "User account no longer exists. Please sign in again.")
        if u.is_active is False:
            revoke_user_sessions(u.id)
            raise HTTPException(403, "Your account access has been revoked by an administrator.")
        canonical = normalize_role(u.role)
        out = dict(sess)
        out["role"] = canonical
        out["username"] = u.username
        out["user"] = u.to_dict()
        return out
    finally:
        if own_db:
            s.close()


def require_authenticated_session(request: Request, db: Session = Depends(get_db)) -> dict:
    tok = _extract_token(request)
    sess = validate_session(tok) if tok else None
    if not sess:
        raise HTTPException(401, "Authentication required. Please sign in to access this workspace.")
    return _enrich_active_session(sess, db)


def optional_authenticated_session(request: Request = None, db: Session = Depends(get_db)) -> dict | None:
    if request is None:
        return None
    tok = _extract_token(request)
    if not tok:
        return None
    sess = validate_session(tok)
    if not sess:
        raise HTTPException(401, "Session expired or invalid. Please sign in again.")
    return _enrich_active_session(sess, db)


def require_step_access(sess: dict | None, step) -> None:
    sess = _as_sess(sess)
    if not sess:
        return
    if not role_allows_step(sess.get("role"), step):
        prof = get_role_profile(sess.get("role"))
        raise HTTPException(
            403,
            f"Access denied for {prof['label']}. Your tier does not include this module.",
        )


def require_ceo_role(sess: dict = Depends(require_authenticated_session)) -> dict:
    if not is_admin_role(sess.get("role")):
        raise HTTPException(403, "Insufficient permissions. Admin access required.")
    return sess


require_admin_role = require_ceo_role


def require_user_creator_role(sess: dict = Depends(require_authenticated_session)) -> dict:
    if not can_create_users(sess.get("role")):
        raise HTTPException(403, "Insufficient permissions. Admin, Tier 1, or Tier 2 access required.")
    return sess


def require_audit_log_role(sess: dict = Depends(require_authenticated_session)) -> dict:
    if not can_view_audit_logs(sess.get("role")):
        raise HTTPException(403, "Insufficient permissions. Admin or Tier 1 access required to view activity logs.")
    return sess


def _set_session_cookie(response: Response | None, session_token: str, max_age: int = 86400) -> None:
    if response is not None:
        cookie_secure = (
            os.getenv("COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes", "on")
            or bool(os.getenv("RENDER"))
        )
        response.set_cookie(
            key="nanvi_session",
            value=session_token,
            httponly=True,
            samesite="lax",
            secure=cookie_secure,
            max_age=max_age,
            path="/",
        )


def _login_url_from_request(request: Request | None) -> str:
    cfg = get_smtp_config(mask_secret=False)
    if cfg.get("app_base_url"):
        return cfg["app_base_url"].rstrip("/") + "/login"
    if request is not None:
        return str(request.base_url).rstrip("/") + "/login"
    return "/login"


class RoleUpdateReq(BaseModel):
    display_name: str | None = None
    subtitle: str | None = None
    allowed_steps: list[int | str] | None = None
    can_create_users: bool | None = None
    can_view_audit_logs: bool | None = None


@router.get("/auth/roles")
def list_roles_matrix():
    return {"roles": list_all_role_profiles()}


@router.put("/auth/admin/roles/{role_key}")
def admin_update_role_config(
    role_key: str,
    body: RoleUpdateReq,
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    try:
        updated = update_role_profile(
            role_key,
            display_name=body.display_name,
            subtitle=body.subtitle,
            allowed_steps=body.allowed_steps,
            can_create_users_flag=body.can_create_users,
            can_view_audit_logs_flag=body.can_view_audit_logs,
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "already used" in msg else 400
        raise HTTPException(status_code, msg) from exc
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_UPDATE_ROLE_CONFIG",
        file_name=role_key,
        status="success",
        summary=f"Updated role '{role_key}' -> '{updated.get('display_name')}' ({updated.get('access_summary')})",
        details=updated,
    )
    return {"updated": updated, "roles": list_all_role_profiles()}


@router.post("/auth/admin/roles/reset")
def admin_reset_role_configs(
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    roles = reset_role_profiles()
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_RESET_ROLES",
        file_name="role_configs",
        status="warning",
        summary="Reset all roles and tier permissions back to default configuration",
        details={"role_count": len(roles)},
    )
    return {"roles": roles}


@router.get("/auth/users")
def get_users(sess: dict = Depends(require_admin_role), db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.created_at.desc()).all()
    return [u.to_dict() for u in users]


@router.get("/auth/admin/users")
def admin_list_users(sess: dict = Depends(require_user_creator_role), db: Session = Depends(get_db)):
    from app.modules.quotations.store import QuotationStore
    qstore = QuotationStore()
    caller_is_admin = is_admin_role(sess.get("role"))
    users = db.query(User).order_by(User.created_at.desc()).all()
    if not caller_is_admin:
        users = [u for u in users if not is_admin_role(u.role)]
    proj_counts = dict(
        db.query(DrawingProject.owner_user_id, func.count(DrawingProject.id))
        .group_by(DrawingProject.owner_user_id)
        .all()
    )
    out = []
    for u in users:
        d = u.to_dict()
        d["project_count"] = int(proj_counts.get(u.id, 0))
        d["quotation_count"] = len(qstore.list_quotations(owner_user_id=u.id))
        out.append(d)
    return {
        "users": out,
        "summary": {
            "total": len(out),
            "active": sum(1 for u in out if u["is_active"]),
            "revoked": sum(1 for u in out if not u["is_active"]),
            "admins": sum(1 for u in out if u["is_admin"]),
        },
        "smtp_configured": get_smtp_config(mask_secret=True)["configured"],
    }


@router.post("/auth/admin/users")
def admin_create_user(
    body: AdminCreateUserReq,
    request: Request,
    sess: dict = Depends(require_user_creator_role),
    db: Session = Depends(get_db),
):
    canonical_role = normalize_role(body.role)
    if not is_admin_role(sess.get("role")) and is_admin_role(canonical_role):
        raise HTTPException(403, "Only Admin accounts can provision Admin users.")
    em = (body.email or "").strip().lower()
    if not em or "@" not in em or "." not in em.split("@", 1)[-1]:
        raise HTTPException(422, "Please provide a valid employee email address.")

    raw_un = (body.username or "").strip().lower() or em.split("@")[0]
    un = "".join(c for c in raw_un if c.isalnum() or c in ("_", "-", ".")) or ("usr_" + uuid.uuid4().hex[:6])

    if db.query(User).filter(func.lower(User.email) == em).first():
        raise HTTPException(409, f"An account with email '{em}' already exists.")
    if db.query(User).filter(func.lower(User.username) == un).first():
        un = f"{un}_{uuid.uuid4().hex[:4]}"

    plain_pw = (body.password or "").strip()
    if not plain_pw:
        plain_pw = f"Nanvi@{secrets.token_urlsafe(6)}"
    elif len(plain_pw) < 6:
        raise HTTPException(422, "Password must be at least 6 characters long.")

    profile = get_role_profile(canonical_role)
    color_by_tier = {
        "admin": "#0c6980",
        "tier_4": "#10b981",
        "tier_3": "#f59e0b",
        "tier_2": "#0284c7",
        "tier_1": "#8b5cf6",
    }

    u = User(
        id="usr_" + uuid.uuid4().hex[:8],
        username=un,
        email=em,
        full_name=(body.full_name or "").strip() or un.replace("_", " ").title(),
        role=canonical_role,
        company=(body.company or "").strip() or "Nanvi Manufacturing AI",
        password_hash=hash_password(plain_pw),
        preferred_unit=body.preferred_unit if body.preferred_unit in ("mm", "cm", "in") else "mm",
        avatar_color=color_by_tier.get(profile["tier"], "#0c6980"),
        must_change_password=bool(body.must_change_password),
        is_active=True,
        created_by=sess.get("username") or "Admin",
        permissions=",".join(profile["permissions"]),
    )
    db.add(u)
    db.commit()
    db.refresh(u)

    email_delivery = {"sent": False, "configured": get_smtp_config()["configured"], "recipient": em, "skipped": not body.send_email}
    if body.send_email:
        email_delivery = send_credentials_email(
            to_email=em,
            full_name=u.full_name,
            username=u.username,
            password=plain_pw,
            role_label=profile["label"],
            access_summary=profile["access_summary"],
            login_url=_login_url_from_request(request),
            must_change_password=bool(u.must_change_password),
            is_reset=False,
        )

    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_CREATE_USER",
        file_name=u.username,
        status="success",
        summary=f"Created user '{u.username}' ({canonical_role}) for {u.email}",
        details={
            "target_user_id": u.id,
            "target_username": u.username,
            "target_email": u.email,
            "assigned_role": canonical_role,
            "must_change_password": bool(u.must_change_password),
            "email_delivery": email_delivery,
        },
    )

    return {
        "user": u.to_dict(),
        "email_delivery": email_delivery,
        "generated_password": plain_pw if not (body.password or "").strip() else None,
    }


@router.put("/auth/admin/users/{uid}")
def admin_update_user(
    uid: str,
    body: AdminUpdateUserReq,
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")

    if body.email is not None:
        em = body.email.strip().lower()
        if not em or "@" not in em:
            raise HTTPException(422, "Invalid email address.")
        clash = db.query(User).filter(func.lower(User.email) == em, User.id != uid).first()
        if clash:
            raise HTTPException(409, f"Email '{em}' is already used by another user.")
        u.email = em

    if body.full_name is not None:
        u.full_name = body.full_name.strip() or u.username
    if body.company is not None:
        u.company = body.company.strip()
    if body.preferred_unit is not None and body.preferred_unit in ("mm", "cm", "in"):
        u.preferred_unit = body.preferred_unit
    if body.must_change_password is not None:
        u.must_change_password = bool(body.must_change_password)

    if body.role is not None:
        new_role = normalize_role(body.role)
        if u.id == sess.get("user_id") and not is_admin_role(new_role):
            raise HTTPException(400, "You cannot downgrade your own Admin account.")
        if is_admin_role(u.role) and not is_admin_role(new_role):
            other_admins = [
                x for x in db.query(User).filter(User.id != uid).all()
                if is_admin_role(x.role) and (x.is_active is not False)
            ]
            if not other_admins:
                raise HTTPException(400, "Cannot downgrade the last active Admin account.")
        u.role = new_role
        u.permissions = ",".join(get_permissions_for_role(new_role))
        update_user_sessions_role(u.id, new_role)

    if body.is_active is not None:
        if u.id == sess.get("user_id") and not body.is_active:
            raise HTTPException(400, "You cannot revoke your own currently active Admin account.")
        if is_admin_role(u.role) and not body.is_active:
            other_admins = [
                x for x in db.query(User).filter(User.id != uid).all()
                if is_admin_role(x.role) and (x.is_active is not False)
            ]
            if not other_admins:
                raise HTTPException(400, "Cannot revoke the last active Admin account.")
        u.is_active = bool(body.is_active)
        if not u.is_active:
            u.revoked_at = datetime.utcnow()
            revoke_user_sessions(u.id)
        else:
            u.revoked_at = None
            u.revoked_reason = ""

    db.commit()
    db.refresh(u)
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_UPDATE_USER",
        file_name=u.username,
        status="success",
        summary=f"Updated user '{u.username}' -> role={u.role}, active={u.is_active}",
        details={"target_user_id": u.id, "target_username": u.username, "role": u.role, "is_active": u.is_active},
    )
    return {"user": u.to_dict()}


@router.post("/auth/admin/users/{uid}/revoke")
def admin_revoke_user(
    uid: str,
    body: AdminRevokeReq | None = None,
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if u.id == sess.get("user_id"):
        raise HTTPException(400, "You cannot revoke your own Admin account.")
    if is_admin_role(u.role):
        other_admins = [
            x for x in db.query(User).filter(User.id != uid).all()
            if is_admin_role(x.role) and (x.is_active is not False)
        ]
        if not other_admins:
            raise HTTPException(400, "Cannot revoke the last active Admin account.")
    u.is_active = False
    u.revoked_at = datetime.utcnow()
    u.revoked_reason = (body.reason if body else "") or "Access revoked by administrator"
    db.commit()
    killed = revoke_user_sessions(u.id)
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_REVOKE_USER",
        file_name=u.username,
        status="warning",
        summary=f"Revoked access for '{u.username}' ({killed} session(s) closed)",
        details={"target_user_id": u.id, "reason": u.revoked_reason, "sessions_revoked": killed},
    )
    return {"status": "revoked", "sessions_revoked": killed, "user": u.to_dict()}


@router.post("/auth/admin/users/{uid}/reinstate")
def admin_reinstate_user(
    uid: str,
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    u.is_active = True
    u.revoked_at = None
    u.revoked_reason = ""
    db.commit()
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_REINSTATE_USER",
        file_name=u.username,
        status="success",
        summary=f"Reinstated access for '{u.username}'",
        details={"target_user_id": u.id, "target_username": u.username},
    )
    return {"status": "active", "user": u.to_dict()}


@router.post("/auth/admin/users/{uid}/reset-password")
def admin_reset_user_password(
    uid: str,
    body: AdminResetPasswordReq,
    request: Request,
    sess: dict = Depends(require_user_creator_role),
    db: Session = Depends(get_db),
):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if not is_admin_role(sess.get("role")) and is_admin_role(u.role):
        raise HTTPException(403, "Only Admin accounts can reset an Admin password.")
    plain_pw = (body.new_password or "").strip() or f"Nanvi@{secrets.token_urlsafe(6)}"
    if len(plain_pw) < 6:
        raise HTTPException(422, "Password must be at least 6 characters long.")
    u.password_hash = hash_password(plain_pw)
    u.must_change_password = bool(body.must_change_password)
    db.commit()
    revoke_user_sessions(u.id)
    profile = get_role_profile(u.role)

    email_delivery = {"sent": False, "configured": get_smtp_config()["configured"], "recipient": u.email, "skipped": not body.send_email}
    if body.send_email and u.email:
        email_delivery = send_credentials_email(
            to_email=u.email,
            full_name=u.full_name,
            username=u.username,
            password=plain_pw,
            role_label=profile["label"],
            access_summary=profile["access_summary"],
            login_url=_login_url_from_request(request),
            must_change_password=bool(u.must_change_password),
            is_reset=True,
        )
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_RESET_PASSWORD",
        file_name=u.username,
        status="success",
        summary=f"Reset password for '{u.username}' (email sent={email_delivery.get('sent')})",
        details={"target_user_id": u.id, "target_username": u.username, "email_delivery": email_delivery},
    )
    return {"user": u.to_dict(), "email_delivery": email_delivery, "temporary_password": plain_pw}


@router.delete("/auth/admin/users/{uid}")
def admin_delete_user(
    uid: str,
    purge_data: bool = False,
    sess: dict = Depends(require_admin_role),
    db: Session = Depends(get_db),
):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "User not found")
    if u.id == sess.get("user_id"):
        raise HTTPException(400, "You cannot delete your own Admin account.")
    if is_admin_role(u.role):
        other_admins = [
            x for x in db.query(User).filter(User.id != uid).all()
            if is_admin_role(x.role) and (x.is_active is not False)
        ]
        if not other_admins:
            raise HTTPException(400, "Cannot delete the last active Admin account.")

    revoke_user_sessions(u.id)
    deleted_projects = 0
    deleted_quotes = 0
    if purge_data:
        projs = db.query(DrawingProject).filter(DrawingProject.owner_user_id == u.id).all()
        for p in projs:
            pid = p.id
            db.delete(p)
            for base in (services.UPLOADS, services.OUTPUTS):
                shutil.rmtree(base / pid, ignore_errors=True)
            deleted_projects += 1
        from app.modules.quotations.store import QuotationStore
        qstore = QuotationStore()
        for q in qstore.list_quotations(owner_user_id=u.id):
            if qstore.delete_quotation(q["id"]):
                deleted_quotes += 1

    uname = u.username
    db.delete(u)
    db.commit()
    record_activity(
        db=db,
        sess=sess,
        category="Admin",
        action="ADMIN_DELETE_USER",
        file_name=uname,
        status="warning",
        summary=f"Deleted user '{uname}' (purged {deleted_projects} drawings, {deleted_quotes} quotes)",
        details={
            "target_user_id": uid,
            "deleted_projects": deleted_projects,
            "deleted_quotations": deleted_quotes,
            "purge_data": purge_data,
        },
    )
    return {
        "deleted": uid,
        "username": uname,
        "deleted_projects": deleted_projects,
        "deleted_quotations": deleted_quotes,
    }


@router.get("/auth/admin/logs")
def admin_get_activity_logs(
    date: str = "",
    user_id: str = "",
    category: str = "",
    search: str = "",
    limit: int = 500,
    sess: dict = Depends(require_audit_log_role),
    db: Session = Depends(get_db),
):
    """Return newest-first activity logs plus date buckets for the Excel-style log viewer."""
    date_clean = (date or "").strip()
    uid_clean = (user_id or "").strip()
    cat_clean = (category or "").strip()
    q_clean = (search or "").strip().lower()
    cap = max(1, min(int(limit or 500), 2000))

    date_rows = (
        db.query(ActivityLog.log_date, func.count(ActivityLog.id))
        .group_by(ActivityLog.log_date)
        .order_by(ActivityLog.log_date.desc())
        .all()
    )
    dates = [{"date": d, "count": int(cnt)} for d, cnt in date_rows if d]

    actor_rows = (
        db.query(ActivityLog.actor_user_id, ActivityLog.actor_username, ActivityLog.actor_role)
        .distinct()
        .all()
    )
    actors = sorted(
        [
            {"user_id": uid, "username": uname or uid, "role": r or ""}
            for uid, uname, r in actor_rows
            if uid
        ],
        key=lambda a: (a["username"] or "").lower(),
    )

    query = db.query(ActivityLog)
    if date_clean and date_clean.lower() != "all":
        query = query.filter(ActivityLog.log_date == date_clean)
    if uid_clean:
        query = query.filter(ActivityLog.actor_user_id == uid_clean)
    if cat_clean:
        query = query.filter(func.lower(ActivityLog.category) == cat_clean.lower())

    rows = query.order_by(ActivityLog.created_at.desc()).limit(cap).all()
    items = [r.to_dict() for r in rows]
    if q_clean:
        items = [
            it for it in items
            if q_clean in " ".join([
                it.get("actor_username", ""),
                it.get("actor_user_id", ""),
                it.get("actor_role", ""),
                it.get("action", ""),
                it.get("category", ""),
                it.get("file_name", ""),
                it.get("project_id", ""),
                it.get("summary", ""),
            ]).lower()
        ]

    return {
        "logs": items,
        "dates": dates,
        "actors": actors,
        "today": datetime.utcnow().strftime("%Y-%m-%d"),
        "total": len(items),
    }


@router.get("/auth/admin/smtp")
def admin_get_smtp(sess: dict = Depends(require_admin_role)):
    return get_smtp_config(mask_secret=True)


@router.put("/auth/admin/smtp")
def admin_save_smtp(body: SmtpConfigReq, sess: dict = Depends(require_admin_role)):
    return save_smtp_config(body.model_dump())


@router.post("/auth/admin/smtp/test")
def admin_test_smtp(body: SmtpTestReq, request: Request, sess: dict = Depends(require_admin_role)):
    return send_email(
        body.to_email,
        "Nanvi Manufacturing AI — SMTP Test Email",
        f"SMTP email configuration is working.\nLogin URL: {_login_url_from_request(request)}",
    )


@router.get("/auth/session")
def get_protected_session(sess: dict = Depends(require_authenticated_session)):
    return {"authenticated": True, "session": sess, "user": sess.get("user")}


@router.get("/auth/admin/overview")
def get_ceo_admin_overview(sess: dict = Depends(require_admin_role), db: Session = Depends(get_db)):
    user_count = db.query(User).count()
    project_count = db.query(DrawingProject).count()
    return {
        "status": "authorized",
        "role": sess.get("role"),
        "permissions": ROLE_PERMISSIONS.get("Admin", []),
        "metrics": {"users": user_count, "projects": project_count},
    }


@router.post("/auth/login")
def login(body: LoginReq, response: Response = None, db: Session = Depends(get_db)):
    raw_un = (body.username or "").strip().lower()
    raw_pw = (body.password or "").strip()
    if not raw_un:
        raise HTTPException(422, "Please enter your username or corporate email address.")
    if not raw_pw:
        raise HTTPException(422, "Please enter your password.")

    u = db.query(User).filter(
        (func.lower(User.username) == raw_un) | (func.lower(User.email) == raw_un)
    ).first()

    if u:
        if not verify_password(raw_pw, u.password_hash):
            raise HTTPException(401, "Invalid credentials. Please verify your username and password.")
        if u.is_active is False:
            raise HTTPException(403, "Your account access has been revoked by an administrator.")

        if not u.password_hash.startswith(("$argon2", "$pbkdf2")):
            u.password_hash = hash_password(raw_pw)

        canonical_role = normalize_role(u.role)
        if body.selected_role is not None:
            sel_clean = (body.selected_role or "").strip()
            if not sel_clean:
                raise HTTPException(422, "Please select your Role / Tier before signing in.")
            requested_role = normalize_role(sel_clean)
            if requested_role != canonical_role:
                raise HTTPException(
                    403,
                    f"Access denied: this account is assigned to {canonical_role}, not {requested_role}. Please select your assigned role.",
                )
        if u.role != canonical_role:
            u.role = canonical_role
            u.permissions = ",".join(get_permissions_for_role(canonical_role))

        ttl_seconds = 604800 if body.remember_me else 86400
        session_token = create_session(u.id, u.username, canonical_role, ttl_seconds=ttl_seconds)
        u.last_login = datetime.utcnow()
        db.commit()
        _set_session_cookie(response, session_token, max_age=ttl_seconds)
        user_dict = u.to_dict()
        record_activity(
            db=db,
            user_id=u.id,
            username=u.username,
            email=u.email,
            role=canonical_role,
            category="Auth",
            action="LOGIN",
            status="success",
            summary=f"User '{u.username}' ({canonical_role}) signed in",
            details={"selected_role": body.selected_role, "remember_me": bool(body.remember_me)},
        )
        return {
            "token": session_token,
            "user": user_dict,
            "role": user_dict["role"],
            "permissions": user_dict.get("permissions", []),
            "must_change_password": bool(u.must_change_password),
            "status": "authenticated",
        }
    else:
        raise HTTPException(401, "Invalid credentials. Please verify your username and password.")


@router.post("/auth/logout")
def logout(body: LogoutReq | None = None, request: Request = None, response: Response = None):
    tok = _extract_token(request, body.token if body else None)
    if tok:
        revoke_session(tok)
    if response is not None:
        response.delete_cookie("nanvi_session", path="/")
    return {"status": "ok", "message": "Session terminated successfully."}


@router.post("/auth/forgot-password")
def forgot_password(body: ForgotPasswordReq, request: Request, db: Session = Depends(get_db)):
    ident = (body.identifier or "").strip().lower()
    if not ident:
        raise HTTPException(422, "Please provide your corporate username or email address.")
    u = db.query(User).filter(
        (func.lower(User.username) == ident) | (func.lower(User.email) == ident)
    ).first()
    if u and u.is_active is not False and u.email and get_smtp_config()["configured"]:
        temp_pw = f"Nanvi@{secrets.token_urlsafe(6)}"
        u.password_hash = hash_password(temp_pw)
        u.must_change_password = True
        db.commit()
        revoke_user_sessions(u.id)
        prof = get_role_profile(u.role)
        send_credentials_email(
            to_email=u.email,
            full_name=u.full_name,
            username=u.username,
            password=temp_pw,
            role_label=prof["label"],
            access_summary=prof["access_summary"],
            login_url=_login_url_from_request(request),
            must_change_password=True,
            is_reset=True,
        )
    return {
        "status": "ok",
        "message": "If an active account matches that username or email, reset credentials have been sent (or contact your Admin).",
    }


@router.post("/auth/change-password")
def change_password(body: ChangePasswordReq, response: Response = None, db: Session = Depends(get_db)):
    raw_un = (body.username or "").strip().lower()
    u = db.query(User).filter(func.lower(User.username) == raw_un).first()
    if not u:
        raise HTTPException(404, "User not found")
    if u.is_active is False:
        raise HTTPException(403, "Your account access has been revoked by an administrator.")
    if not verify_password(body.current_password, u.password_hash):
        raise HTTPException(400, "Current password does not match.")
    if len(body.new_password.strip()) < 6:
        raise HTTPException(400, "New password must be at least 6 characters long.")
    u.password_hash = hash_password(body.new_password.strip())
    u.must_change_password = False
    db.commit()
    return {"status": "ok", "message": "Password updated successfully.", "user": u.to_dict()}


@router.get("/auth/verify-session")
def verify_session_endpoint(token: str | None = None, request: Request = None, db: Session = Depends(get_db)):
    tok = _extract_token(request, token)
    sess = validate_session(tok) if tok else None
    if not sess:
        return {"valid": False, "message": "Session expired or invalid"}
    try:
        enriched = _enrich_active_session(sess, db)
    except HTTPException as exc:
        return {"valid": False, "message": exc.detail}
    return {"valid": True, "session": enriched, "user": enriched.get("user")}


@router.post("/auth/register")
def register(body: RegisterReq, response: Response = None, db: Session = Depends(get_db)):
    raw_un = (body.username or "").strip().lower()
    em = (body.email or "").strip().lower()
    if not raw_un and em:
        raw_un = em.split("@")[0]
    if not raw_un:
        raw_un = (body.full_name or "").strip().lower().replace(" ", "_")
    if not raw_un:
        raise HTTPException(422, "Please enter a username or email address.")
    un = "".join(c for c in raw_un if c.isalnum() or c in ("_", "-")) or ("usr_" + uuid.uuid4().hex[:6])

    existing = db.query(User).filter(
        (func.lower(User.username) == un) | (func.lower(User.email) == em if em else False)
    ).first()
    if existing:
        raise HTTPException(409, "An account with this username or email already exists. Please sign in instead.")

    pw_val = (body.password or "").strip()
    if len(pw_val) < 6:
        raise HTTPException(422, "Password must be at least 6 characters long.")

    # Self-registration always provisions lowest-privilege Tier 1 isolated workspace
    tier1_profile = get_role_profile("Tier 1")
    u = User(
        id="usr_" + uuid.uuid4().hex[:8],
        username=un,
        email=em or f"{un}@nanvi.ai",
        full_name=(body.full_name or "").strip() or un.replace("_", " ").title(),
        role="Tier 1",
        company=(body.company or "").strip() or "Client Organization",
        password_hash=hash_password(pw_val),
        preferred_unit=body.preferred_unit if body.preferred_unit in ("mm", "cm", "in") else "mm",
        avatar_color="#8b5cf6",
        must_change_password=False,
        is_active=True,
        created_by="self_register",
        permissions=",".join(tier1_profile["permissions"]),
    )
    db.add(u)
    db.commit()
    session_token = create_session(u.id, u.username, "Tier 1")
    _set_session_cookie(response, session_token)
    return {"token": session_token, "user": u.to_dict()}


@router.get("/auth/me")
def get_me(username: str | None = None, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    if sess:
        return sess["user"]
    if username:
        u = db.query(User).filter(func.lower(User.username) == username.strip().lower()).first()
        if u:
            return u.to_dict()
    raise HTTPException(401, "Authentication required.")


@router.put("/auth/profile")
def update_profile(body: UpdateProfileReq, sess: dict = Depends(require_authenticated_session), db: Session = Depends(get_db)):
    u = db.get(User, sess.get("user_id"))
    if not u:
        raise HTTPException(404, "User profile not found")
    if body.full_name is not None:
        u.full_name = body.full_name.strip()
    if body.email is not None:
        u.email = body.email.strip().lower()
    if body.company is not None:
        u.company = body.company.strip()
    if body.preferred_unit is not None and body.preferred_unit in ("mm", "cm", "in"):
        u.preferred_unit = body.preferred_unit
    if body.avatar_color is not None:
        u.avatar_color = body.avatar_color
    db.commit()
    return u.to_dict()


# --- ASYNC UPLOAD & CHECKPOINT PROGRESS ENDPOINTS ---
def _run_upload_worker(task_id: str, filename: str, data: bytes, owner_user_id: str = ""):
    with SessionLocal() as db:
        def _cb(step_id, status, detail, pct):
            tasks.update_task_checkpoint(task_id, step_id, status, detail, pct)
        try:
            p = services.process_upload(db, filename, data, progress_cb=_cb)
            if owner_user_id:
                p.owner_user_id = owner_user_id
                db.commit()
                db.refresh(p)
            p_dict = services.project_dict(p)
            tasks.complete_upload_task(task_id, p_dict)
            record_activity(
                db=db,
                user_id=owner_user_id or "anonymous",
                category="Drawing",
                action="UPLOAD_DRAWING",
                project_id=p.id,
                file_name=p.drawing_name,
                status="failed" if p.processing_status == "failed" else "success",
                summary=f"Uploaded '{p.drawing_name}' ({p.file_type.upper()}) -> {len(p_dict.get('dimensions') or [])} dimensions, status: {p.processing_status}",
                details={
                    "project_id": p.id,
                    "drawing_name": p.drawing_name,
                    "file_type": p.file_type,
                    "processing_status": p.processing_status,
                    "dimension_count": len(p_dict.get("dimensions") or []),
                    "part_type": (p_dict.get("recognition") or {}).get("part_type"),
                    "unit": (p_dict.get("analysis") or {}).get("unit_note"),
                },
            )
        except Exception as e:
            tasks.fail_upload_task(task_id, str(e))
            record_activity(
                db=db,
                user_id=owner_user_id or "anonymous",
                category="Drawing",
                action="UPLOAD_DRAWING",
                file_name=filename,
                status="failed",
                summary=f"Failed uploading '{filename}': {e}",
                details={"filename": filename, "error": str(e)},
            )


@router.post("/upload-async")
def upload_async(file: UploadFile = File(...), sess: dict | None = Depends(optional_authenticated_session)):
    sess = _as_sess(sess)
    require_step_access(sess, 1)
    filename = file.filename or "drawing.png"
    data = file.file.read()
    owner_id = sess["user_id"] if sess else ""
    task_id = tasks.create_upload_task(filename, owner_user_id=owner_id)
    executor.submit(_run_upload_worker, task_id, filename, data, owner_id)
    return {"task_id": task_id, "filename": filename}


@router.get("/upload-task/{task_id}")
def get_upload_task_status(task_id: str, sess: dict | None = Depends(optional_authenticated_session)):
    sess = _as_sess(sess)
    t = tasks.get_upload_task(task_id)
    if not t:
        return {
            "id": task_id,
            "status": "expired",
            "progress_pct": 0,
            "elapsed_s": 0.0,
            "error": "Upload task session expired or server was redeployed. Please select your drawing again.",
            "checkpoints": [],
            "project": None,
        }
    task_owner = t.get("owner_user_id") or ""
    if sess and task_owner != sess["user_id"]:
        raise HTTPException(403, "Access denied: upload task belongs to another user workspace.")
    if not sess and task_owner:
        raise HTTPException(403, "Authentication required to access this upload task.")
    return t


@router.post("/upload")
def upload(file: UploadFile = File(...), sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    sess = _as_sess(sess)
    require_step_access(sess, 1)
    try:
        data = file.file.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read uploaded drawing file: {e}")
    try:
        p = services.process_upload(db, file.filename or "drawing", data)
        if sess:
            p.owner_user_id = sess["user_id"]
            db.commit()
            db.refresh(p)
    except ingest.IngestError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Drawing analysis error: {e}")
    p_out = services.project_dict(p)
    record_activity(
        db=db,
        sess=sess,
        category="Drawing",
        action="UPLOAD_DRAWING",
        project_id=p.id,
        file_name=p.drawing_name,
        status="failed" if p.processing_status == "failed" else "success",
        summary=f"Uploaded '{p.drawing_name}' ({p.file_type.upper()}) -> {len(p_out.get('dimensions') or [])} dimensions, status: {p.processing_status}",
        details={
            "project_id": p.id,
            "drawing_name": p.drawing_name,
            "file_type": p.file_type,
            "processing_status": p.processing_status,
            "dimension_count": len(p_out.get("dimensions") or []),
            "part_type": (p_out.get("recognition") or {}).get("part_type"),
            "unit": (p_out.get("analysis") or {}).get("unit_note"),
        },
    )
    return p_out


@router.get("/projects")
def projects(sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    sess = _as_sess(sess)
    require_step_access(sess, 1)
    q = db.query(DrawingProject)
    if sess:
        q = q.filter(DrawingProject.owner_user_id == sess["user_id"])
    else:
        q = q.filter((DrawingProject.owner_user_id == "") | (DrawingProject.owner_user_id.is_(None)))
    rows = q.order_by(DrawingProject.uploaded_at.desc()).all()
    return [services.project_dict(p, full=False) for p in rows]


@router.get("/projects/{pid}")
def project(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 1)
    return services.project_dict(_get(db, pid, sess))


@router.delete("/projects/{pid}")
def delete_project(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 1)
    p = _get(db, pid, sess)
    db.delete(p); db.commit()
    for base in (services.UPLOADS, services.OUTPUTS):
        shutil.rmtree(base / pid, ignore_errors=True)
    return {"deleted": pid}


class DimItem(BaseModel):
    id: int
    name: str | None = None
    value: float | None = None
    unit: str | None = None
    manually_verified: bool | None = None


@router.put("/projects/{pid}/dimensions")
def save_dims(pid: str, items: list[DimItem], sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 2)
    p = _get(db, pid, sess)
    try:
        services.update_dimensions(db, p, [i.model_dump(exclude_unset=True) for i in items])
    except ValueError as e:
        raise HTTPException(422, str(e))
    return services.project_dict(p)


class NewDim(BaseModel):
    name: str
    value: float
    unit: str


@router.post("/projects/{pid}/dimensions")
def new_dim(pid: str, body: NewDim, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 2)
    p = _get(db, pid, sess)
    if body.value <= 0:
        raise HTTPException(422, "Value must be greater than 0")
    services.add_dimension(db, p, body.name, body.value, body.unit)
    return services.project_dict(p)


class GenBody(BaseModel):
    part_type: str
    unit: str | None = None
    params: dict


@router.post("/projects/{pid}/generate")
def generate(pid: str, body: GenBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 4)
    p = _get(db, pid, sess)
    try:
        res = services.generate_model(db, p, body.part_type, body.params, body.unit or "")
        record_activity(
            db=db,
            sess=sess,
            category="3D CAD",
            action="GENERATE_3D_CAD",
            project_id=p.id,
            file_name=p.drawing_name,
            status="success",
            summary=f"Generated {body.part_type} 3D CAD for '{p.drawing_name}' ({body.unit or 'mm'})",
            details={
                "part_type": body.part_type,
                "unit": body.unit or "mm",
                "params": body.params,
                "result": {k: v for k, v in (res or {}).items() if k in ("status", "volume_mm3", "bbox", "warnings", "model_id")},
            },
        )
        return res
    except cad.DimensionError as e:
        raise HTTPException(422, {"message": str(e), "missing": e.missing})
    except Exception as e:
        raise HTTPException(500, f"CAD generation failed: {e}")


@router.get("/projects/{pid}/file/{kind}")
def image_file(pid: str, kind: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 1)
    p = _get(db, pid, sess)
    folder = services.get_project_folder(p)

    if kind == "original":
        for cand in folder.glob("original.*"):
            if cand.is_file():
                return FileResponse(cand, filename=p.drawing_name)
        if p.original_file and Path(p.original_file).exists():
            return FileResponse(p.original_file, filename=p.drawing_name)
        raise HTTPException(404, "Original drawing file not found")

    candidates = []
    if kind == "annotated":
        candidates = ["annotated.png", "enhanced.png", "preview.png", "page_1.png", "dxf_render.png"]
    elif kind == "enhanced":
        candidates = ["enhanced.png", "preview.png", "annotated.png", "page_1.png", "dxf_render.png"]
    elif kind == "preview":
        candidates = ["preview.png", "enhanced.png", "annotated.png", "page_1.png", "dxf_render.png"]
    else:
        candidates = [f"{kind}.png", f"{kind}"]

    for cand_name in candidates:
        cand_path = folder / cand_name
        if cand_path.exists() and cand_path.is_file() and cand_path.stat().st_size > 0:
            return FileResponse(cand_path, media_type="image/png")

    if p.file_type in ("png", "jpg", "jpeg", "webp"):
        for cand in folder.glob("original.*"):
            if cand.is_file() and cand.stat().st_size > 0:
                return FileResponse(cand, media_type=f"image/{p.file_type}")

    raise HTTPException(404, f"Image '{kind}' not available for drawing {pid}")


@router.get("/projects/{pid}/download/{fmt}")
def download(pid: str, fmt: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 4)
    p = _get(db, pid, sess)
    if fmt not in ("step", "stl", "obj", "glb", "dxf"):
        raise HTTPException(400, "Format must be step, stl, obj, glb or dxf")
    path = services.latest_model_path(p, fmt)
    if not path or not path.exists():
        raise HTTPException(404, f"No {fmt.upper()} file yet - generate the model first")
    return FileResponse(path, filename=path.name)


@router.post("/projects/{pid}/auto-build")
def auto_build(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Read measurements from the drawing and propose a 3D part (nothing is built until the user confirms)."""
    import json, cv2
    from . import autobuild, ocr
    require_step_access(sess, 2)
    p = _get(db, pid, sess)
    a = json.loads(p.analysis_json or "{}")
    folder = services.get_project_folder(p)
    img = folder / "preview.png"
    if not img.exists():
        for fn in ("enhanced.png", "annotated.png", "page_1.png"):
            if (folder / fn).exists():
                img = folder / fn
                break
    if not img.exists():
        raise HTTPException(400, "Drawing image is not available")
    gray = cv2.imread(str(img), 0)
    res = ocr.extract_dimensions(gray)
    unit = res.get("unit_note") or a.get("unit_note")
    out = autobuild.autobuild(gray, res["words"], res["items"], unit, notes_info=res.get("notes_info"))
    if not out.get("ok"):
        sb = autobuild.smart_fallback_build(gray, a.get("recognition"), res["items"], unit, notes_info=res.get("notes_info"))
        if sb:
            out["smart_build"] = sb
    record_activity(
        db=db,
        sess=sess,
        category="3D CAD",
        action="AUTO_BUILD_3D",
        project_id=p.id,
        file_name=p.drawing_name,
        status="success" if out.get("ok") else "warning",
        summary=f"Auto-build analysis on '{p.drawing_name}' -> part: {out.get('part_type') or 'unknown'}, ok={bool(out.get('ok'))}",
        details={"ok": out.get("ok"), "part_type": out.get("part_type"), "unit": unit, "params": out.get("params")},
    )
    return out


class RegionSelectBody(BaseModel):
    drawing_regions: list[dict] = []
    notes_regions: list[dict] = []
    auto_generate: bool = True


@router.post("/projects/{pid}/select-region")
def select_region(pid: str, body: RegionSelectBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """User drew one or more Red Circles/Boxes around the Drawing Views and/or Yellow Circles/Boxes around Notes.
    Re-runs OCR & 3D reconstruction strictly using the selected regions."""
    require_step_access(sess, 2)
    p = _get(db, pid, sess)
    try:
        return services.reanalyse_with_user_roi(
            db, p,
            {"drawing_regions": body.drawing_regions, "notes_regions": body.notes_regions},
            auto_generate=body.auto_generate,
        )
    except Exception as e:
        raise HTTPException(400, f"Region detection failed: {e}")


# --- Engineering Intelligence & GD&T Endpoints ---

class BonusCalcBody(BaseModel):
    feature_type: str = "hole"  # "hole" or "shaft"
    nominal_size: float = 20.0
    tol_plus: float = 0.2
    tol_minus: float = 0.2
    base_gdt_tolerance: float = 0.3
    modifier: str = "MMC"  # "MMC", "LMC", "RFS"
    actual_produced_size: float | None = None


class QuoteReqBody(BaseModel):
    customer_name: str = "Engineering Client"
    quantity: int = 10
    material_name: str | None = None
    raw_material_cost: float | None = None
    machining_cost: float | None = None


@router.get("/projects/{pid}/intelligence")
def get_intelligence(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Retrieve engineering intelligence, GD&T with persisted feasibility decisions, projection angles, and manufacturing data."""
    sess = _as_sess(sess)
    if sess and not any(role_allows_step(sess.get("role"), st) for st in (3, 5, 6, 7)):
        require_step_access(sess, 5)
    p = _get(db, pid, sess)
    import json
    analysis = json.loads(p.analysis_json or "{}")
    intel = analysis.get("intelligence")
    if not intel:
        intel = services.compute_project_intelligence(db, p)
        analysis["intelligence"] = intel
        p.analysis_json = json.dumps(analysis, default=str)
        db.commit()
    gdt_records = feasibility_service.sync_project_gdt_feasibility(db, p)
    enriched = dict(intel)
    enriched["gdt_controls"] = gdt_records
    return enriched


@router.post("/projects/{pid}/intelligence/orchestrate")
def run_orchestration(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Run full 8-agent LangGraph workflow on the drawing."""
    require_step_access(sess, 5)
    p = _get(db, pid, sess)
    try:
        res = services.run_full_intelligence_orchestration(db, p)
        return res
    except Exception as e:
        raise HTTPException(500, f"Orchestration failed: {e}")


@router.post("/gdt/bonus-tolerance")
def calc_bonus(body: BonusCalcBody, sess: dict | None = Depends(optional_authenticated_session)):
    """Calculate dynamic MMC / LMC bonus tolerance and total allowable tolerance."""
    require_step_access(sess, 5)
    return intelligence.calculate_bonus_tolerance(
        feature_type=body.feature_type,
        nominal_size=body.nominal_size,
        tol_plus=body.tol_plus,
        tol_minus=body.tol_minus,
        base_gdt_tolerance=body.base_gdt_tolerance,
        modifier=body.modifier,
        actual_produced_size=body.actual_produced_size,
    )


@router.post("/projects/{pid}/quotation")
def update_quote(pid: str, body: QuoteReqBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Calculate commercial quotation with user-supplied material amount and batch quantity."""
    require_step_access(sess, 7)
    p = _get(db, pid, sess)
    import json
    from app.assistant.routes import store as assistant_store
    analysis = json.loads(p.analysis_json or "{}")
    intel = analysis.get("intelligence") or services.compute_project_intelligence(db, p)
    prev_quote = dict(intel.get("quotation") or {})

    # Preserve previous quotation version in history before updating
    history_list = list(intel.get("quotation_history") or [])
    if prev_quote and prev_quote.get("quote_id"):
        if not any(q.get("quote_id") == prev_quote.get("quote_id") for q in history_list if isinstance(q, dict)):
            history_list.append(prev_quote)
        try:
            existing_db_vers = assistant_store.select("quotation_versions", project_id=p.id)
            if not any(v.get("quote_id") == prev_quote.get("quote_id") for v in existing_db_vers):
                assistant_store.insert("quotation_versions", {
                    "project_id": p.id,
                    "quote_id": prev_quote["quote_id"],
                    "version_number": len(existing_db_vers) + 1,
                    "quotation_data": prev_quote,
                    "pdf_path": str(services.OUTPUTS / p.id / f"quotation_{prev_quote['quote_id']}.pdf"),
                    "change_summary": "Previous quotation version preserved before manual price update",
                })
        except Exception:
            pass

    notes_info = analysis.get("notes_info") or {}
    detected_mat = notes_info.get("material") or "Carbon Steel ASTM 1040"
    mat_name = (body.material_name or "").strip() or prev_quote.get("material_spec") or detected_mat

    prev_bd = prev_quote.get("breakdown") or {}
    raw_u = float(body.raw_material_cost) if body.raw_material_cost is not None and body.raw_material_cost >= 0 else float(prev_bd.get("raw_material_per_unit", 120.0))
    mach_u = float(body.machining_cost) if body.machining_cost is not None and body.machining_cost >= 0 else float(prev_bd.get("machining_per_unit", 350.0))
    setup_u = float(prev_bd.get("setup_cost", 800.0))
    over_u = float(prev_bd.get("quality_and_overhead_per_unit", 70.0))

    cost_dict = {
        "raw_material_cost": raw_u,
        "machining_cost": mach_u,
        "setup_cost": setup_u,
        "overhead_cost": over_u,
    }

    quote = intelligence.generate_manufacturing_quote(
        context={},
        agent_results={
            "cost": cost_dict,
            "material": {"material_name": mat_name},
            "process": {"operations": prev_quote.get("operations", [])},
            "extract": {"projection": intel.get("projection", {})},
        },
        customer_name=body.customer_name,
        quantity=max(1, body.quantity),
        part_name=notes_info.get("part_title") or p.drawing_name or "Machined Component",
    )
    quote["previous_quote_id"] = prev_quote.get("quote_id")
    intel["quotation"] = quote
    intel["quotation_history"] = history_list
    analysis["intelligence"] = intel
    overrides = dict(analysis.get("commercial_overrides") or {})
    overrides.update({
        "raw_material_per_unit": raw_u,
        "machining_per_unit": mach_u,
        "quantity": max(1, body.quantity),
        "material_spec": mat_name,
        "customer_name": body.customer_name,
    })
    analysis["commercial_overrides"] = overrides
    p.analysis_json = json.dumps(analysis, default=str)
    try:
        existing_db_vers = assistant_store.select("quotation_versions", project_id=p.id)
        assistant_store.insert("quotation_versions", {
            "project_id": p.id,
            "quote_id": quote["quote_id"],
            "version_number": len(existing_db_vers) + 1,
            "quotation_data": quote,
            "pdf_path": str(services.OUTPUTS / p.id / f"quotation_{quote['quote_id']}.pdf"),
            "change_summary": f"Manual quotation update: {mat_name} @ ₹{raw_u}/unit, Batch {max(1, body.quantity)}",
        })
    except Exception:
        pass
    db.commit()
    return quote


@router.get("/projects/{pid}/quotation/pdf")
def download_quote_pdf(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Generate and download formal quotation PDF."""
    require_step_access(sess, 7)
    p = _get(db, pid, sess)
    import json
    analysis = json.loads(p.analysis_json or "{}")
    intel = analysis.get("intelligence") or services.compute_project_intelligence(db, p)
    quote = intel.get("quotation")
    if not quote:
        quote = intelligence.generate_manufacturing_quote(
            context={},
            part_name=p.drawing_name,
        )
        intel["quotation"] = quote
        analysis["intelligence"] = intel
        p.analysis_json = json.dumps(analysis, default=str)
        db.commit()

    pdf_path = services.OUTPUTS / pid / f"quotation_{quote.get('quote_id', 'quote')}.pdf"
    intelligence.export_quotation_pdf(quote, pdf_path)
    if not pdf_path.exists():
        html_path = pdf_path.with_suffix(".html")
        if html_path.exists():
            return FileResponse(html_path, filename=html_path.name, media_type="text/html")
        raise HTTPException(500, "Could not generate quotation file")
    dl_name = f"Quotation_{p.drawing_name or 'Part'}_{quote.get('quote_id', 'doc')}.pdf"
    return FileResponse(pdf_path, filename=dl_name, media_type="application/pdf")


@router.get("/yolo/health")
def yolo_remote_health():
    """Verify connectivity and GPU/CPU device status on the remote Hugging Face YOLO service (never exposes tokens)."""
    from .yolo_client import default_client
    return default_client.health_check()


# ── 9. NANVI AI ASSISTANT (13-AGENT LANGGRAPH ORCHESTRATOR) ───────────────────
class ChatBody(BaseModel):
    question: str = ""
    query: str = ""
    session_id: str = ""
    confirm_modification_id: str | None = None
    cancel_modification_id: str | None = None


@router.post("/projects/{pid}/chat")
async def project_chat(pid: str, body: ChatBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Nanvi AI Assistant endpoint backed by the 13-agent LangGraph orchestrator."""
    require_step_access(sess, "assistant")
    _get(db, pid, sess)
    from app.assistant.routes import project_assistant_chat
    from app.assistant.schemas import AssistantChatRequest
    req = AssistantChatRequest(
        question=body.question,
        query=body.query,
        session_id=body.session_id,
        confirm_modification_id=body.confirm_modification_id,
        cancel_modification_id=body.cancel_modification_id,
    )
    return await project_assistant_chat(pid=pid, body=req, sess=sess, db=db)


# ── 10. IMMUTABLE PARAMETERS, FEASIBILITY VERIFICATION, TFC, STATS & IWS ─────

class ParameterFeasibilityItem(BaseModel):
    id: str | None = None
    parameter_key: str | None = None
    parameter_description: str | None = None
    measurement_system: str | None = None
    manufacturing_process: str | None = None
    measurement_feasibility: str | None = None
    measurement_comments: str | None = None
    manufacturing_feasibility: str | None = None
    manufacturing_comments: str | None = None
    work_standard_status: str | None = None
    work_standard_comments: str | None = None
    proposed_interpretation: str | None = None


class ParameterFeasibilityBody(BaseModel):
    items: list[ParameterFeasibilityItem] = []


class GdtFeasibilityItem(BaseModel):
    id: str | None = None
    characteristic_key: str | None = None
    engineer_achievable: str = "Pending Verification"
    engineer_comments: str = ""
    inspection_instrument: str | None = None


class GdtFeasibilityBody(BaseModel):
    items: list[GdtFeasibilityItem] = []


class CustomGdtBody(BaseModel):
    raw_text: str


class TfcItemUpdate(BaseModel):
    id: str | None = None
    item_key: str | None = None
    feasibility_status: str = "Pending Verification"
    engineer_comments: str = ""


class TfcUpdateBody(BaseModel):
    items: list[TfcItemUpdate] = []
    sign_off_status: str | None = None
    signed_by: str | None = None


@router.get("/projects/{pid}/parameters")
def get_project_parameters(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    sess = _as_sess(sess)
    if sess and not any(role_allows_step(sess.get("role"), st) for st in (2, 3, 8, 9)):
        require_step_access(sess, 3)
    p = _get(db, pid, sess)
    params = feasibility_service.sync_project_parameters(db, p)
    return {"project_id": p.id, "drawing_name": p.drawing_name, "parameters": params}


@router.put("/projects/{pid}/parameters/feasibility")
def save_parameter_feasibility(pid: str, body: ParameterFeasibilityBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    sess = _as_sess(sess)
    if sess and not any(role_allows_step(sess.get("role"), st) for st in (3, 9)):
        require_step_access(sess, 3)
    p = _get(db, pid, sess)
    updated = feasibility_service.update_parameter_feasibility(
        db, p, [item.model_dump(exclude_unset=True) for item in body.items]
    )
    gdts = feasibility_service.sync_project_gdt_feasibility(db, p)
    return {"project_id": p.id, "parameters": updated, "gdt_controls": gdts}


@router.get("/projects/{pid}/gdt/feasibility")
def get_gdt_feasibility(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 5)
    p = _get(db, pid, sess)
    controls = feasibility_service.sync_project_gdt_feasibility(db, p)
    return {"project_id": p.id, "drawing_name": p.drawing_name, "gdt_controls": controls}


@router.put("/projects/{pid}/gdt/feasibility")
def save_gdt_feasibility(pid: str, body: GdtFeasibilityBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 5)
    p = _get(db, pid, sess)
    controls = feasibility_service.update_gdt_feasibility_decisions(
        db, p, [item.model_dump(exclude_unset=True) for item in body.items]
    )
    params = feasibility_service.sync_project_parameters(db, p)
    return {"project_id": p.id, "gdt_controls": controls, "parameters": params}


@router.post("/projects/{pid}/gdt/characteristics")
def add_custom_gdt(pid: str, body: CustomGdtBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 5)
    p = _get(db, pid, sess)
    try:
        rec = feasibility_service.add_and_evaluate_gdt_characteristic(db, p, body.raw_text)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"project_id": p.id, "record": rec, "gdt_controls": feasibility_service.sync_project_gdt_feasibility(db, p)}


@router.get("/projects/{pid}/tfc")
def get_tfc(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 6)
    p = _get(db, pid, sess)
    return feasibility_service.get_or_init_tfc(db, p)


@router.put("/projects/{pid}/tfc")
def save_tfc(pid: str, body: TfcUpdateBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 6)
    p = _get(db, pid, sess)
    return feasibility_service.update_tfc_decisions(
        db,
        p,
        [it.model_dump() for it in body.items],
        sign_off_status=body.sign_off_status,
        signed_by=body.signed_by,
    )


@router.get("/projects/{pid}/inspection-statistics")
def get_inspection_statistics(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 8)
    p = _get(db, pid, sess)
    return feasibility_service.compute_inspection_statistics(db, p)


@router.get("/projects/{pid}/inspection-work-standard")
def get_inspection_work_standard(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 9)
    p = _get(db, pid, sess)
    return feasibility_service.get_inspection_work_standard(db, p)


class Egf01ReportUpdateBody(BaseModel):
    header: dict = {}
    rows: list[dict] = []
    signoff: dict = {}


def _require_egf01_access(sess: dict | None) -> None:
    sess = _as_sess(sess)
    if sess and not any(role_allows_step(sess.get("role"), st) for st in (3, 8)):
        require_step_access(sess, 8)


@router.get("/projects/{pid}/feasibility-report")
def get_egf01_feasibility_report(pid: str, refresh: bool = False, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    from app.modules.feasibility_report import get_or_create_egf01
    _require_egf01_access(sess)
    p = _get(db, pid, sess)
    return get_or_create_egf01(db, p, refresh=refresh)


@router.put("/projects/{pid}/feasibility-report")
def update_egf01_feasibility_report(pid: str, body: Egf01ReportUpdateBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    from app.modules.feasibility_report.generator import get_or_create_egf01, save_egf01_report, sync_egf01_edits_to_project
    _require_egf01_access(sess)
    p = _get(db, pid, sess)
    current = get_or_create_egf01(db, p, refresh=False)
    if body.header:
        current["header"] = body.header
    if body.rows is not None:
        current["rows"] = body.rows
    if body.signoff:
        current["signoff"] = body.signoff
    saved_rep = save_egf01_report(pid, current)
    if body.rows is not None:
        try:
            sync_egf01_edits_to_project(db, p, body.rows)
            saved_rep = get_or_create_egf01(db, p, refresh=False)
        except Exception:
            pass
    record_activity(
        db=db,
        sess=sess,
        category="Quality",
        action="FEASIBILITY_REPORT_SAVE",
        project_id=p.id,
        file_name=p.drawing_name,
        status="success",
        summary=f"Saved EG-F-01 Feasibility Report for '{p.drawing_name}' ({len(current.get('rows') or [])} rows)",
        details={"project_id": p.id, "row_count": len(current.get("rows") or []), "signoff": body.signoff},
    )
    return saved_rep


@router.get("/projects/{pid}/feasibility-report/export/excel")
def export_egf01_feasibility_excel(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    from fastapi.responses import Response
    from app.modules.feasibility_report import export_egf01_excel, get_or_create_egf01
    _require_egf01_access(sess)
    p = _get(db, pid, sess)
    report = get_or_create_egf01(db, p, refresh=False)
    data = export_egf01_excel(report)
    part_no = (report.get("header") or {}).get("part_no") or p.drawing_name or pid
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(part_no)).strip("_") or "EG-F-01"
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="EG-F-01_{safe}.xlsx"'},
    )


@router.get("/projects/{pid}/feasibility-report/export/pdf")
def export_egf01_feasibility_pdf(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    from fastapi.responses import Response
    from app.modules.feasibility_report import export_egf01_pdf, get_or_create_egf01
    _require_egf01_access(sess)
    p = _get(db, pid, sess)
    report = get_or_create_egf01(db, p, refresh=False)
    data = export_egf01_pdf(report)
    part_no = (report.get("header") or {}).get("part_no") or p.drawing_name or pid
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(part_no)).strip("_") or "EG-F-01"
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="EG-F-01_{safe}.pdf"'},
    )


_SECTION_STEP_MAP: dict[str, tuple[int, ...]] = {
    "model_3d": (4,),
    "ballooning": (2,),
    "characteristics": (3, 2),
    "feasibility_study": (3,),
    "gdt": (5,),
    "tfc": (6,),
    "inspection_stats": (8,),
    "metrology_halved": (10,),
    "metrology_calc": (10,),
    "metrology_cmm": (10,),
    "metrology_spc": (10,),
    "metrology_log": (10,),
}


def _require_section_export_access(sess: dict | None, section: str) -> None:
    sess = _as_sess(sess)
    if not sess:
        return
    allowed = _SECTION_STEP_MAP.get(section.lower(), (1,))
    if not any(role_allows_step(sess.get("role"), st) for st in allowed):
        require_step_access(sess, allowed[0])


class SectionExportBody(BaseModel):
    project_id: str | None = None
    filename_stem: str | None = None
    sheet_name: str | None = None
    title: str | None = None
    subtitle: str | None = None
    meta: list[list[str]] | dict | None = None
    tables: list[dict] | None = None


def _build_section_export_response(spec: dict, fmt: str):
    from fastapi.responses import Response
    from app.modules.drawing_to_3d.section_exporters import render_report_pdf, render_report_xlsx

    fmt_l = str(fmt or "").strip().lower()
    if fmt_l in ("xlsx", "excel"):
        data = render_report_xlsx(spec)
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ext = "xlsx"
    elif fmt_l == "pdf":
        data = render_report_pdf(spec)
        media = "application/pdf"
        ext = "pdf"
    else:
        raise HTTPException(400, f"Unsupported export format: {fmt}")

    raw_stem = str(spec.get("filename_stem") or "Report")
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_stem).strip("_") or "Report"
    return Response(
        content=data,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{safe}.{ext}"'},
    )


@router.get("/projects/{pid}/exports/{section}/{fmt}")
def export_project_section(
    pid: str,
    section: str,
    fmt: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    from app.modules.drawing_to_3d.section_exporters import build_section_report_spec

    _require_section_export_access(sess, section)
    p = _get(db, pid, sess)
    try:
        spec = build_section_report_spec(db, p, section)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _build_section_export_response(spec, fmt)


@router.post("/exports/section/{section}/{fmt}")
def export_dynamic_section(
    section: str,
    fmt: str,
    body: SectionExportBody,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    from app.modules.drawing_to_3d.section_exporters import build_section_report_spec

    _require_section_export_access(sess, section)
    p = _get(db, body.project_id, sess) if body.project_id else None
    try:
        spec = build_section_report_spec(db, p, section, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _build_section_export_response(spec, fmt)


