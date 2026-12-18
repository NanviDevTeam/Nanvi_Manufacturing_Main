"""Enterprise-grade security and authentication service for Nanvi Manufacturing AI.
Provides Argon2id password hashing, PBKDF2 fallback, session token management,
role-based permissions, and safe credential verification.
"""
import copy
import json
import os
from pathlib import Path
import time
import secrets
import hashlib
import hmac
from typing import Optional, Dict, Any, List

# Try importing Argon2 with Type.ID (Argon2id)
try:
    from argon2 import PasswordHasher, Type
    from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError
    _ARGON2_AVAILABLE = True
    # Argon2id with enterprise-recommended parameters (3 passes, 64MB memory, 4 lanes)
    _ph = PasswordHasher(
        time_cost=3,
        memory_cost=65536,
        parallelism=4,
        hash_len=32,
        type=Type.ID
    )
except Exception:
    _ARGON2_AVAILABLE = False
    _ph = None

# Canonical Tier 1-4 + Admin Role Matrix
ROLE_PROFILES: Dict[str, Dict[str, Any]] = {
    "Admin": {
        "canonical": "Admin",
        "display_name": "Admin",
        "subtitle": "Full Access + Admin Panel",
        "tier": "admin",
        "level": 5,
        "label": "Admin — Full Access + Admin Panel",
        "access_summary": "All Modules (Steps 1-10), AI Assistant & Admin Panel",
        "allowed_steps": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "assistant", "admin"],
        "permissions": [
            "admin:full_access",
            "admin:users",
            "admin:user_create",
            "manufacturing:intelligence",
            "cad:reconstruction_3d",
            "drawing:ballooning",
            "inspection:metrology",
            "feasibility:manufacturing",
            "gdt:feasibility",
            "tfc:commitment",
            "quotation:engineering",
            "reports:executive_export",
            "assistant:access",
            "system:configuration",
            "audit:logs",
        ],
    },
    "Tier 4": {
        "canonical": "Tier 4",
        "display_name": "Tier 4",
        "subtitle": "Senior Engineer & Quotation",
        "tier": "tier_4",
        "level": 4,
        "label": "Tier 4 — Senior Engineer & Quotation",
        "access_summary": "All Engineering, CAD, Feasibility, GD&T, TFC, Quotation, Inspection & Metrology (Steps 1-10) + AI Assistant",
        "allowed_steps": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "assistant"],
        "permissions": [
            "manufacturing:intelligence",
            "cad:reconstruction_3d",
            "drawing:ballooning",
            "inspection:metrology",
            "feasibility:manufacturing",
            "gdt:feasibility",
            "tfc:commitment",
            "quotation:engineering",
            "reports:executive_export",
            "assistant:access",
        ],
    },
    "Tier 3": {
        "canonical": "Tier 3",
        "display_name": "Tier 3",
        "subtitle": "Mfg & GD&T Engineer",
        "tier": "tier_3",
        "level": 3,
        "label": "Tier 3 — Mfg & GD&T Engineer",
        "access_summary": "Upload, Ballooning, 3D CAD, Mfg Feasibility, GD&T, TFC, Inspection, Metrology & AI Assistant (No Quotation/Admin)",
        "allowed_steps": [1, 2, 3, 4, 5, 6, 8, 9, 10, "assistant"],
        "permissions": [
            "manufacturing:intelligence",
            "cad:reconstruction_3d",
            "drawing:ballooning",
            "inspection:metrology",
            "feasibility:manufacturing",
            "gdt:feasibility",
            "tfc:commitment",
            "reports:executive_export",
            "assistant:access",
        ],
    },
    "Tier 2": {
        "canonical": "Tier 2",
        "display_name": "Tier 2",
        "subtitle": "CAD & Quality Inspector",
        "tier": "tier_2",
        "level": 2,
        "label": "Tier 2 — CAD & Quality Inspector",
        "access_summary": "Upload, Ballooning, 3D Model, Inspection Stats, Work Standard, Measurement Calc (Steps 1, 2, 4, 8, 9, 10) + User/Password Creation",
        "allowed_steps": [1, 2, 4, 8, 9, 10, "admin"],
        "permissions": [
            "cad:reconstruction_3d",
            "drawing:ballooning",
            "inspection:metrology",
            "reports:view",
            "admin:user_create",
        ],
    },
    "Tier 1": {
        "canonical": "Tier 1",
        "display_name": "Tier 1",
        "subtitle": "Viewer, Provisioning & Activity Log",
        "tier": "tier_1",
        "level": 1,
        "label": "Tier 1 — Viewer, Provisioning & Activity Log",
        "access_summary": "Upload, Drawing Ballooning, 3D Model View (Steps 1, 2, 4) + User/Password Creation + Activity Log",
        "allowed_steps": [1, 2, 4, "admin"],
        "permissions": [
            "cad:reconstruction_3d",
            "drawing:ballooning",
            "admin:user_create",
            "audit:logs",
        ],
    },
}

DEFAULT_ROLE_PROFILES: Dict[str, Dict[str, Any]] = copy.deepcopy(ROLE_PROFILES)
ROLE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "role_configs.json"

ROLE_ALIASES: Dict[str, str] = {
    "admin": "Admin",
    "administrator": "Admin",
    "ceo": "Admin",
    "tier 4": "Tier 4",
    "tier4": "Tier 4",
    "tier_4": "Tier 4",
    "lead cad & manufacturing engineer": "Tier 4",
    "lead cad engineer": "Tier 4",
    "tier 3": "Tier 3",
    "tier3": "Tier 3",
    "tier_3": "Tier 3",
    "manufacturing cad engineer": "Tier 3",
    "tier 2": "Tier 2",
    "tier2": "Tier 2",
    "tier_2": "Tier 2",
    "shop-floor metrology inspector": "Tier 2",
    "quality inspector": "Tier 2",
    "tier 1": "Tier 1",
    "tier1": "Tier 1",
    "tier_1": "Tier 1",
    "client reviewer & cad engineer": "Tier 1",
    "client cad reviewer": "Tier 1",
    "cad reviewer": "Tier 1",
    "client": "Tier 1",
}

# Backwards-compatible map (includes both canonical Tier/Admin keys and legacy labels)
ROLE_PERMISSIONS: Dict[str, List[str]] = {
    **{k: v["permissions"] for k, v in ROLE_PROFILES.items()},
    "CEO": ROLE_PROFILES["Admin"]["permissions"],
    "Lead CAD & Manufacturing Engineer": ROLE_PROFILES["Tier 4"]["permissions"],
    "Manufacturing CAD Engineer": ROLE_PROFILES["Tier 3"]["permissions"],
    "Shop-Floor Metrology Inspector": ROLE_PROFILES["Tier 2"]["permissions"],
    "Client Reviewer & CAD Engineer": ROLE_PROFILES["Tier 1"]["permissions"],
}

DEFAULT_PERMISSIONS: List[str] = list(ROLE_PROFILES["Tier 1"]["permissions"])


def _build_access_summary(steps: List[Any], can_create: bool, can_logs: bool, is_adm: bool) -> str:
    if is_adm:
        return "All Modules (Steps 1-10), AI Assistant & Full Admin Panel"
    nums = sorted(s for s in steps if isinstance(s, int))
    parts = [f"Steps {', '.join(str(n) for n in nums)}" if nums else "No Workspace Steps"]
    if "assistant" in steps:
        parts.append("AI Assistant")
    if can_create:
        parts.append("User/Password Creation")
    if can_logs:
        parts.append("Activity Log")
    return " + ".join(parts)


def _derive_permissions_from_steps(steps: List[Any], can_create: bool, can_logs: bool, is_adm: bool) -> List[str]:
    if is_adm:
        return list(DEFAULT_ROLE_PROFILES["Admin"]["permissions"])
    perms: List[str] = []
    if 1 in steps or 4 in steps:
        perms.append("cad:reconstruction_3d")
    if 2 in steps:
        perms.append("drawing:ballooning")
    if 3 in steps:
        perms.append("feasibility:manufacturing")
    if 5 in steps:
        perms.append("gdt:feasibility")
    if 6 in steps:
        perms.append("tfc:commitment")
    if 7 in steps:
        perms.append("quotation:engineering")
    if 8 in steps or 9 in steps or 10 in steps:
        perms.append("inspection:metrology")
        perms.append("reports:view")
    if "assistant" in steps:
        perms.append("assistant:access")
    if can_create:
        perms.append("admin:user_create")
    if can_logs:
        perms.append("audit:logs")
    return perms


def _sync_role_profiles() -> Dict[str, Dict[str, Any]]:
    merged = copy.deepcopy(DEFAULT_ROLE_PROFILES)
    if ROLE_CONFIG_PATH.is_file():
        try:
            raw = json.loads(ROLE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, patch in raw.items():
                    if key not in merged or not isinstance(patch, dict):
                        continue
                    prof = merged[key]
                    disp = str(patch.get("display_name") or prof["display_name"]).strip() or prof["display_name"]
                    sub = str(patch.get("subtitle") if patch.get("subtitle") is not None else prof["subtitle"]).strip()
                    prof["display_name"] = disp
                    prof["subtitle"] = sub
                    prof["label"] = f"{disp} — {sub}" if sub else disp
                    if key != "Admin":
                        raw_steps = patch.get("allowed_steps")
                        if isinstance(raw_steps, list):
                            cleaned_steps: List[Any] = []
                            for st in raw_steps:
                                if st == "assistant":
                                    if "assistant" not in cleaned_steps:
                                        cleaned_steps.append("assistant")
                                else:
                                    try:
                                        iv = int(st)
                                        if 1 <= iv <= 10 and iv not in cleaned_steps:
                                            cleaned_steps.append(iv)
                                    except (TypeError, ValueError):
                                        pass
                        else:
                            cleaned_steps = [s for s in prof["allowed_steps"] if s != "admin"]
                        can_create = bool(patch.get("can_create_users", "admin:user_create" in prof["permissions"]))
                        can_logs = bool(patch.get("can_view_audit_logs", "audit:logs" in prof["permissions"]))
                        if (can_create or can_logs) and "admin" not in cleaned_steps:
                            cleaned_steps.append("admin")
                        cleaned_steps.sort(key=lambda x: (0, x) if isinstance(x, int) else (1, 0 if x == "assistant" else 1))
                        prof["allowed_steps"] = cleaned_steps
                        prof["permissions"] = _derive_permissions_from_steps(cleaned_steps, can_create, can_logs, False)
                        prof["access_summary"] = str(patch.get("access_summary") or _build_access_summary(cleaned_steps, can_create, can_logs, False))
                    else:
                        prof["access_summary"] = str(patch.get("access_summary") or prof["access_summary"])
        except Exception:
            pass
    for k, v in merged.items():
        ROLE_PROFILES[k] = copy.deepcopy(v)
    return merged


def _resolve_canonical_key(role: str | None, profiles: Dict[str, Dict[str, Any]]) -> str:
    clean = (role or "").strip()
    if not clean:
        return "Tier 1"
    low = clean.lower()
    mapped = ROLE_ALIASES.get(low)
    if mapped and mapped in profiles:
        return mapped
    for k in profiles:
        if k.lower() == low:
            return k
    for k, prof in profiles.items():
        if (prof.get("display_name") or "").strip().lower() == low:
            return k
    return "Tier 1"


def normalize_role(role: str | None) -> str:
    """Normalize any Tier/Admin/custom display name/legacy string into canonical Admin or Tier 1..4."""
    profiles = _sync_role_profiles()
    return _resolve_canonical_key(role, profiles)


def get_role_profile(role: str | None) -> Dict[str, Any]:
    profiles = _sync_role_profiles()
    return copy.deepcopy(profiles[_resolve_canonical_key(role, profiles)])


def list_all_role_profiles() -> List[Dict[str, Any]]:
    profiles = _sync_role_profiles()
    out: List[Dict[str, Any]] = []
    for k, v in profiles.items():
        d = copy.deepcopy(v)
        d["role"] = k
        d["can_create_users"] = is_admin_role(k) or ("admin:user_create" in d["permissions"])
        d["can_view_audit_logs"] = is_admin_role(k) or ("audit:logs" in d["permissions"])
        out.append(d)
    return out


def update_role_profile(
    role_key: str,
    *,
    display_name: str | None = None,
    subtitle: str | None = None,
    allowed_steps: List[Any] | None = None,
    can_create_users_flag: bool | None = None,
    can_view_audit_logs_flag: bool | None = None,
) -> Dict[str, Any]:
    profiles = _sync_role_profiles()
    key = None
    for k in profiles:
        if k.lower() == (role_key or "").strip().lower():
            key = k
            break
    if not key:
        raise ValueError(f"Unknown role key: {role_key}")

    cur = copy.deepcopy(profiles[key])
    new_disp = (display_name if display_name is not None else cur["display_name"]).strip()
    if not new_disp or len(new_disp) > 48:
        raise ValueError("Role name must be between 1 and 48 characters.")
    for other_k, other_prof in profiles.items():
        if other_k != key and (
            other_k.lower() == new_disp.lower()
            or (other_prof.get("display_name") or "").strip().lower() == new_disp.lower()
        ):
            raise ValueError(f"Role name '{new_disp}' is already used by {other_k}.")

    new_sub = (subtitle if subtitle is not None else cur.get("subtitle", "")).strip()

    existing_overrides: Dict[str, Any] = {}
    if ROLE_CONFIG_PATH.is_file():
        try:
            loaded = json.loads(ROLE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_overrides = loaded
        except Exception:
            existing_overrides = {}

    if key == "Admin":
        patch: Dict[str, Any] = {
            "display_name": new_disp,
            "subtitle": new_sub,
        }
    else:
        steps_in = allowed_steps if allowed_steps is not None else [s for s in cur["allowed_steps"] if s != "admin"]
        cleaned: List[Any] = []
        for st in steps_in:
            if st == "assistant":
                if "assistant" not in cleaned:
                    cleaned.append("assistant")
            else:
                try:
                    iv = int(st)
                    if 1 <= iv <= 10 and iv not in cleaned:
                        cleaned.append(iv)
                except (TypeError, ValueError):
                    pass
        can_c = bool(can_create_users_flag if can_create_users_flag is not None else ("admin:user_create" in cur["permissions"]))
        can_l = bool(can_view_audit_logs_flag if can_view_audit_logs_flag is not None else ("audit:logs" in cur["permissions"]))
        if (can_c or can_l) and "admin" not in cleaned:
            cleaned.append("admin")
        cleaned.sort(key=lambda x: (0, x) if isinstance(x, int) else (1, 0 if x == "assistant" else 1))
        patch = {
            "display_name": new_disp,
            "subtitle": new_sub,
            "allowed_steps": cleaned,
            "can_create_users": can_c,
            "can_view_audit_logs": can_l,
            "access_summary": _build_access_summary(cleaned, can_c, can_l, False),
        }

    existing_overrides[key] = patch
    ROLE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ROLE_CONFIG_PATH.write_text(json.dumps(existing_overrides, indent=2), encoding="utf-8")
    _sync_role_profiles()
    return get_role_profile(key)


def reset_role_profiles() -> List[Dict[str, Any]]:
    if ROLE_CONFIG_PATH.is_file():
        try:
            ROLE_CONFIG_PATH.unlink()
        except Exception:
            ROLE_CONFIG_PATH.write_text("{}", encoding="utf-8")
    _sync_role_profiles()
    return list_all_role_profiles()


def is_admin_role(role: str | None) -> bool:
    return normalize_role(role) == "Admin"


def role_allows_step(role: str | None, step: Any) -> bool:
    profile = get_role_profile(role)
    allowed = profile["allowed_steps"]
    if isinstance(step, str) and step.isdigit():
        step = int(step)
    return step in allowed


def role_has_permission(role: str | None, permission: str) -> bool:
    perms = get_permissions_for_role(role)
    return "admin:full_access" in perms or permission in perms


def can_create_users(role: str | None) -> bool:
    return is_admin_role(role) or role_has_permission(role, "admin:user_create")


def can_view_audit_logs(role: str | None) -> bool:
    return is_admin_role(role) or role_has_permission(role, "audit:logs")


def hash_password(password: str) -> str:
    """Hash a password using Argon2id with PBKDF2-SHA256 fallback."""
    if not password:
        raise ValueError("Password cannot be empty")
    
    if _ARGON2_AVAILABLE and _ph is not None:
        try:
            return _ph.hash(password)
        except Exception:
            pass

    # Robust cryptographic fallback: PBKDF2-HMAC-SHA256 (260,000 iterations)
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 260000)
    return f"$pbkdf2-sha256$260000${salt}${dk.hex()}"


def verify_password(plain_password: str, hashed_or_legacy: str) -> bool:
    """Verify plain password against stored hash (Argon2id, PBKDF2, or legacy seed)."""
    if not plain_password or not hashed_or_legacy:
        return False
    
    plain_password = plain_password.strip()
    hashed_or_legacy = hashed_or_legacy.strip()

    # 1. Argon2id hash check
    if hashed_or_legacy.startswith("$argon2"):
        if _ARGON2_AVAILABLE and _ph is not None:
            try:
                return _ph.verify(hashed_or_legacy, plain_password)
            except Exception:
                return False
        return False

    # 2. PBKDF2 check
    if hashed_or_legacy.startswith("$pbkdf2-sha256$"):
        try:
            parts = hashed_or_legacy.split("$")
            # Format: '', 'pbkdf2-sha256', iterations, salt, hex_hash
            iterations = int(parts[2])
            salt = parts[3]
            expected_hash = parts[4]
            dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), iterations)
            return hmac.compare_digest(dk.hex(), expected_hash)
        except Exception:
            return False

    # 3. Legacy plaintext seed check (constant time)
    return hmac.compare_digest(plain_password, hashed_or_legacy)


def get_permissions_for_role(role: str) -> List[str]:
    """Retrieve granted capabilities for a user role."""
    return list(get_role_profile(role)["permissions"])


# Persistent SQLite-backed session manager with 24h default TTL (7d when Remember Me is enabled)
_SESSIONS: Dict[str, Dict[str, Any]] = {}
SESSION_TTL_SECONDS = 86400  # 24 hours


def create_session(user_id: str, username: str, role: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Generate a high-entropy session token and persist session metadata."""
    token = f"nanvi_sec_{secrets.token_urlsafe(36)}"
    now = time.time()
    meta = {
        "user_id": user_id,
        "username": username,
        "role": role,
        "created_at": now,
        "expires_at": now + ttl_seconds,
        "last_activity": now,
    }
    _SESSIONS[token] = meta
    try:
        from app.db import SessionLocal, UserSession
        with SessionLocal() as db:
            db.add(UserSession(token=token, **meta))
            db.commit()
    except Exception:
        pass
    return token


def validate_session(token: str) -> Optional[Dict[str, Any]]:
    """Validate token existence and expiry across memory and SQLite store."""
    if not token:
        return None
    now = time.time()
    session = _SESSIONS.get(token)
    if session is None:
        try:
            from app.db import SessionLocal, UserSession
            with SessionLocal() as db:
                row = db.get(UserSession, token)
                if row:
                    session = {
                        "user_id": row.user_id,
                        "username": row.username,
                        "role": row.role,
                        "created_at": row.created_at,
                        "expires_at": row.expires_at,
                        "last_activity": row.last_activity,
                    }
                    _SESSIONS[token] = session
        except Exception:
            pass
    if not session:
        return None
    if now > session["expires_at"]:
        revoke_session(token)
        return None
    session["last_activity"] = now
    try:
        from app.db import SessionLocal, UserSession
        with SessionLocal() as db:
            row = db.get(UserSession, token)
            if row:
                row.last_activity = now
                db.commit()
    except Exception:
        pass
    return session


def revoke_session(token: str) -> bool:
    """Revoke and invalidate an active session token from memory and SQLite."""
    removed = token in _SESSIONS
    _SESSIONS.pop(token, None)
    try:
        from app.db import SessionLocal, UserSession
        with SessionLocal() as db:
            row = db.get(UserSession, token)
            if row:
                db.delete(row)
                db.commit()
                removed = True
    except Exception:
        pass
    return removed


def revoke_user_sessions(user_id: str) -> int:
    """Revoke all active sessions belonging to `user_id` (used when revoking or deleting a user)."""
    if not user_id:
        return 0
    to_del = [t for t, meta in _SESSIONS.items() if meta.get("user_id") == user_id]
    for t in to_del:
        _SESSIONS.pop(t, None)
    count = len(to_del)
    try:
        from app.db import SessionLocal, UserSession
        with SessionLocal() as db:
            rows = db.query(UserSession).filter(UserSession.user_id == user_id).all()
            for r in rows:
                db.delete(r)
                count += 1
            db.commit()
    except Exception:
        pass
    return count


def update_user_sessions_role(user_id: str, new_role: str) -> None:
    """Propagate an Admin role upgrade/downgrade into active sessions immediately."""
    if not user_id:
        return
    for meta in _SESSIONS.values():
        if meta.get("user_id") == user_id:
            meta["role"] = new_role
    try:
        from app.db import SessionLocal, UserSession
        with SessionLocal() as db:
            db.query(UserSession).filter(UserSession.user_id == user_id).update({"role": new_role})
            db.commit()
    except Exception:
        pass
