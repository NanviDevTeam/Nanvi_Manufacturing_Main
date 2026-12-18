"""Tests for Tier 1-4 + Admin RBAC, strict per-user workspace isolation, Admin Panel lifecycle, and SMTP credential delivery."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.db as db_mod
import app.email_service as email_mod
import app.security as security_mod
from app.main import app
from app.modules.quotations import routes as quote_routes
from app.modules.quotations.store import QuotationStore
from app.security import ROLE_PROFILES, hash_password


def _make_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 480, 300], outline="black", width=3)
    draw.text((250, 70), "120 +/-0.1 mm", fill="black")
    draw.text((50, 200), "60 mm", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Run all API routes against an isolated SQLite DB, quotation store, and mocked SMTP config."""
    db_file = tmp_path / "test_rbac.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db_mod.Base.metadata.create_all(bind=engine)

    # Patch email config file & role config path so nothing touches production data/
    smtp_file = tmp_path / "smtp_config.json"
    monkeypatch.setattr(email_mod, "SMTP_CONFIG_PATH", smtp_file)
    monkeypatch.setattr(email_mod, "ENV_FILE_PATH", tmp_path / ".env")
    role_cfg_file = tmp_path / "role_configs.json"
    monkeypatch.setattr(security_mod, "ROLE_CONFIG_PATH", role_cfg_file)
    security_mod._sync_role_profiles()

    qstore = QuotationStore(db_path=tmp_path / "quotations.db")
    monkeypatch.setattr(quote_routes, "store", qstore)
    # Prevent quotation tests or admin user deletion from reading/modifying real store
    import app.modules.quotations.store as qstore_mod
    monkeypatch.setattr(qstore_mod, "QuotationStore", lambda *a, **kw: qstore)

    def _override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[db_mod.get_db] = _override_get_db

    # Seed Admin + Tier 1-4 test accounts in the isolated DB
    with TestingSessionLocal() as s:
        admin_u = db_mod.User(
            id="usr_test_admin",
            username="ceo_admin",
            email="ceo@nanvi.local",
            full_name="CEO Admin",
            role="Admin",
            company="Nanvi Test",
            password_hash=hash_password("AdminPass123!"),
            is_active=True,
            must_change_password=False,
        )
        s.add(admin_u)
        for idx, (uname, email, role) in enumerate(
            [
                ("tier1_a", "t1a@nanvi.local", "Tier 1"),
                ("tier2_a", "t2a@nanvi.local", "Tier 2"),
                ("tier3_a", "t3a@nanvi.local", "Tier 3"),
                ("tier4_a", "t4a@nanvi.local", "Tier 4"),
                ("tier4_b", "t4b@nanvi.local", "Tier 4"),
            ],
            start=1,
        ):
            s.add(
                db_mod.User(
                    id=f"usr_seed_{idx}",
                    username=uname,
                    email=email,
                    full_name=f"User {uname}",
                    role=role,
                    company="Nanvi Test",
                    password_hash=hash_password("Pass123!"),
                    is_active=True,
                    must_change_password=False,
                )
            )
        s.commit()

    from fastapi.testclient import TestClient

    try:
        client = TestClient(app)
        yield SimpleNamespace(
            client=client,
            SessionLocal=TestingSessionLocal,
            qstore=qstore,
            smtp_file=smtp_file,
        )
    finally:
        app.dependency_overrides.clear()


def _login(client, username: str, password: str) -> dict:
    r = client.post("/api/d3/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def _auth_hdr(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_role_matrix_and_self_register_locked_to_tier1(isolated_env):
    c = isolated_env.client

    r_roles = c.get("/api/d3/auth/roles")
    assert r_roles.status_code == 200
    role_names = [x["role"] for x in r_roles.json()["roles"]]
    assert set(role_names) == {"Admin", "Tier 4", "Tier 3", "Tier 2", "Tier 1"}
    assert "admin" in ROLE_PROFILES["Admin"]["allowed_steps"]
    assert 7 in ROLE_PROFILES["Tier 4"]["allowed_steps"]
    assert 7 not in ROLE_PROFILES["Tier 3"]["allowed_steps"]
    assert ROLE_PROFILES["Tier 2"]["allowed_steps"] == [1, 2, 4, 8, 9, 10, "admin"]
    assert ROLE_PROFILES["Tier 1"]["allowed_steps"] == [1, 2, 4, "admin"]

    # Public signup trying to pass "Admin" must be strictly locked down to Tier 1
    reg = c.post(
        "/api/d3/auth/register",
        json={
            "username": "self_signup_user",
            "full_name": "Self Signup",
            "email": "selfsignup@example.com",
            "role": "Admin",
            "password": "UserPass123!",
        },
    )
    assert reg.status_code == 200, reg.text
    reg_data = reg.json()
    assert reg_data["user"]["role"] == "Tier 1"
    assert reg_data["user"]["is_admin"] is False
    assert reg_data["user"]["allowed_steps"] == [1, 2, 4, "admin"]

    # Login selected_role dropdown validation: empty -> 422, wrong role -> 403, matching role -> 200
    r_empty = c.post("/api/d3/auth/login", json={"username": "tier1_a", "password": "Pass123!", "selected_role": ""})
    assert r_empty.status_code == 422
    r_wrong = c.post("/api/d3/auth/login", json={"username": "tier1_a", "password": "Pass123!", "selected_role": "Admin"})
    assert r_wrong.status_code == 403
    r_ok = c.post("/api/d3/auth/login", json={"username": "tier1_a", "password": "Pass123!", "selected_role": "Tier 1"})
    assert r_ok.status_code == 200
    assert r_ok.json()["user"]["role"] == "Tier 1"


def test_tier_access_cutting_backend_enforcement(isolated_env):
    c = isolated_env.client
    png_bytes = _make_sample_png_bytes()

    t1 = _login(c, "tier1_a", "Pass123!")["token"]
    t2 = _login(c, "tier2_a", "Pass123!")["token"]
    t3 = _login(c, "tier3_a", "Pass123!")["token"]
    t4 = _login(c, "tier4_a", "Pass123!")["token"]

    # Tier 1 uploads a drawing (Step 1 allowed) and views project (Step 1/2/4 allowed)
    up1 = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(t1),
        files={"file": ("part_t1.png", png_bytes, "image/png")},
    )
    assert up1.status_code == 200, up1.text
    pid1 = up1.json()["id"]

    assert c.get(f"/api/d3/projects/{pid1}", headers=_auth_hdr(t1)).status_code == 200
    # Tier 1 is blocked from Step 3 Intelligence, Step 5 GD&T, Step 6 TFC, Step 7 Quotations, Step 8 Report, AI Assistant, Admin
    assert c.get(f"/api/d3/projects/{pid1}/intelligence", headers=_auth_hdr(t1)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid1}/gdt/feasibility", headers=_auth_hdr(t1)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid1}/tfc", headers=_auth_hdr(t1)).status_code == 403
    assert c.get("/api/quotations-v2/records", headers=_auth_hdr(t1)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid1}/feasibility-report", headers=_auth_hdr(t1)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid1}/inspection-statistics", headers=_auth_hdr(t1)).status_code == 403
    assert c.get("/api/assistant/history", headers=_auth_hdr(t1)).status_code == 403
    # Tier 1 gets user creation & activity log access, but NOT Admin-only SMTP config
    assert c.get("/api/d3/auth/admin/users", headers=_auth_hdr(t1)).status_code == 200
    assert c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(t1)).status_code == 200
    assert c.get("/api/d3/auth/admin/smtp", headers=_auth_hdr(t1)).status_code == 403

    # Tier 2 uploads a drawing -> allowed Step 8/9 inspection feasibility report, still blocked on Step 3/5/6/7 & AI Assistant
    up2 = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(t2),
        files={"file": ("part_t2.png", png_bytes, "image/png")},
    )
    assert up2.status_code == 200
    pid2 = up2.json()["id"]
    assert c.get(f"/api/d3/projects/{pid2}/feasibility-report", headers=_auth_hdr(t2)).status_code == 200
    assert c.get(f"/api/d3/projects/{pid2}/inspection-statistics", headers=_auth_hdr(t2)).status_code == 200
    assert c.get(f"/api/d3/projects/{pid2}/inspection-work-standard", headers=_auth_hdr(t2)).status_code == 200
    assert c.get(f"/api/d3/projects/{pid2}/intelligence", headers=_auth_hdr(t2)).status_code == 403
    assert c.get("/api/quotations-v2/records", headers=_auth_hdr(t2)).status_code == 403
    assert c.get("/api/assistant/history", headers=_auth_hdr(t2)).status_code == 403

    # Tier 3 uploads a drawing -> allowed Step 3/5/6 & AI Assistant, blocked on Step 7 Quotation & Admin
    up3 = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(t3),
        files={"file": ("part_t3.png", png_bytes, "image/png")},
    )
    assert up3.status_code == 200
    pid3 = up3.json()["id"]
    assert c.get(f"/api/d3/projects/{pid3}/intelligence", headers=_auth_hdr(t3)).status_code == 200
    assert c.get(f"/api/d3/projects/{pid3}/gdt/feasibility", headers=_auth_hdr(t3)).status_code == 200
    assert c.get(f"/api/d3/projects/{pid3}/tfc", headers=_auth_hdr(t3)).status_code == 200
    assert c.get("/api/assistant/history", headers=_auth_hdr(t3)).status_code == 200
    assert c.get("/api/quotations-v2/records", headers=_auth_hdr(t3)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid3}/quotation/history", headers=_auth_hdr(t3)).status_code == 403
    assert c.get("/api/d3/auth/admin/users", headers=_auth_hdr(t3)).status_code == 403

    # Tier 4 -> allowed Step 7 Quotation & AI Assistant, still blocked on Admin Panel
    assert c.get("/api/quotations-v2/records", headers=_auth_hdr(t4)).status_code == 200
    assert c.get("/api/assistant/history", headers=_auth_hdr(t4)).status_code == 200
    assert c.get("/api/d3/auth/admin/users", headers=_auth_hdr(t4)).status_code == 403


def test_strict_per_user_workspace_isolation(isolated_env):
    c = isolated_env.client
    png_bytes = _make_sample_png_bytes()

    tok_a = _login(c, "tier4_a", "Pass123!")["token"]
    tok_b = _login(c, "tier4_b", "Pass123!")["token"]
    tok_admin = _login(c, "ceo_admin", "AdminPass123!")["token"]

    # User A uploads a drawing and creates a quotation
    up_a = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(tok_a),
        files={"file": ("secret_a.png", png_bytes, "image/png")},
    )
    assert up_a.status_code == 200
    pid_a = up_a.json()["id"]

    # User A creates a quotation record
    q_tpl = c.get(
        "/api/quotations-v2/templates/format_01/starter?mode=sample",
        headers=_auth_hdr(tok_a),
    )
    assert q_tpl.status_code == 200, q_tpl.text
    q_inputs = q_tpl.json()["inputs"]
    q_save = c.post(
        "/api/quotations-v2/records",
        headers=_auth_hdr(tok_a),
        json={"format_id": "format_01", "status": "draft", "inputs": q_inputs},
    )
    assert q_save.status_code == 200, q_save.text
    qid_a = q_save.json()["id"]

    # User B (same Tier 4) lists projects and quotations -> sees NEITHER of User A's items
    projs_b = c.get("/api/d3/projects", headers=_auth_hdr(tok_b)).json()
    assert all(p["id"] != pid_a for p in projs_b)

    quotes_b = c.get("/api/quotations-v2/records", headers=_auth_hdr(tok_b)).json()["records"]
    assert all(q["id"] != qid_a for q in quotes_b)

    # Even Admin cannot access User A's isolated workspace data directly
    assert c.get(f"/api/d3/projects/{pid_a}", headers=_auth_hdr(tok_b)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid_a}", headers=_auth_hdr(tok_admin)).status_code == 403
    assert c.get(f"/api/inspection/projects/{pid_a}", headers=_auth_hdr(tok_b)).status_code == 403
    assert c.get(f"/api/d3/projects/{pid_a}/assistant/history", headers=_auth_hdr(tok_b)).status_code == 403
    assert c.get(f"/api/quotations-v2/records/{qid_a}", headers=_auth_hdr(tok_b)).status_code == 403
    assert c.get(f"/api/quotations-v2/records/{qid_a}", headers=_auth_hdr(tok_admin)).status_code == 403
    assert c.delete(f"/api/d3/projects/{pid_a}", headers=_auth_hdr(tok_b)).status_code == 403
    assert c.delete(f"/api/quotations-v2/records/{qid_a}", headers=_auth_hdr(tok_b)).status_code == 403

    # Unauthenticated access to owned workspace items must also be blocked
    assert c.get(f"/api/d3/projects/{pid_a}").status_code == 403
    assert c.get(f"/api/quotations-v2/records/{qid_a}").status_code == 403
    assert all(p["id"] != pid_a for p in c.get("/api/d3/projects").json())


def test_admin_panel_crud_role_upgrade_revoke_delete_and_auto_email(isolated_env, monkeypatch):
    c = isolated_env.client
    sent_messages = []

    class DummySMTP:
        def __init__(self, host, port, timeout=15):
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def ehlo(self):
            pass

        def starttls(self, context=None):
            pass

        def login(self, user, password):
            self.logged_in = (user, password)

        def send_message(self, msg):
            sent_messages.append(
                {
                    "to": msg["To"],
                    "from": msg["From"],
                    "subject": msg["Subject"],
                    "body": msg.get_body(preferencelist=("plain",)).get_content(),
                }
            )

    monkeypatch.setattr(email_mod.smtplib, "SMTP", DummySMTP)

    admin_tok = _login(c, "ceo_admin", "AdminPass123!")["token"]

    # 1. Configure SMTP via Admin endpoint
    smtp_res = c.put(
        "/api/d3/auth/admin/smtp",
        headers=_auth_hdr(admin_tok),
        json={
            "smtp_host": "smtp.test.local",
            "smtp_port": 587,
            "smtp_user": "noreply@nanvi.local",
            "smtp_password": "secret-smtp-password",
            "from_email": "noreply@nanvi.local",
            "use_tls": True,
            "use_ssl": False,
            "app_base_url": "https://cad.nanvi.local",
        },
    )
    assert smtp_res.status_code == 200
    assert smtp_res.json()["configured"] is True

    # 2. Admin creates an employee account -> must dispatch credentials email automatically
    create_res = c.post(
        "/api/d3/auth/admin/users",
        headers=_auth_hdr(admin_tok),
        json={
            "full_name": "Priya Engineer",
            "email": "priya.eng@company.com",
            "username": "priya_eng",
            "company": "Nanvi Precision",
            "role": "Tier 3",
            "send_email": True,
            "must_change_password": False,
        },
    )
    assert create_res.status_code == 200, create_res.text
    c_data = create_res.json()
    uid = c_data["user"]["id"]
    gen_pw = c_data["generated_password"]
    assert gen_pw
    assert c_data["user"]["role"] == "Tier 3"
    assert c_data["email_delivery"]["sent"] is True
    assert len(sent_messages) == 1
    assert sent_messages[0]["to"] == "priya.eng@company.com"
    assert "priya_eng" in sent_messages[0]["body"]
    assert gen_pw in sent_messages[0]["body"]
    assert "Tier 3" in sent_messages[0]["body"]

    # 3. Employee signs in with emailed password & verified as Tier 3 (no Quotation)
    emp_login = _login(c, "priya_eng", gen_pw)
    emp_tok = emp_login["token"]
    assert c.get("/api/quotations-v2/templates", headers=_auth_hdr(emp_tok)).status_code == 403

    # 4. Admin upgrades Priya from Tier 3 to Tier 4 -> active session updates immediately
    up_res = c.put(
        f"/api/d3/auth/admin/users/{uid}",
        headers=_auth_hdr(admin_tok),
        json={"role": "Tier 4", "full_name": "Priya Lead"},
    )
    assert up_res.status_code == 200
    assert up_res.json()["user"]["role"] == "Tier 4"
    v_res = c.get(f"/api/d3/auth/verify-session?token={emp_tok}")
    assert v_res.status_code == 200 and v_res.json()["user"]["role"] == "Tier 4"
    assert c.get("/api/quotations-v2/templates", headers=_auth_hdr(emp_tok)).status_code == 200

    # 5. Admin resets password & emails new credentials -> old token revoked, new password works
    rst_res = c.post(
        f"/api/d3/auth/admin/users/{uid}/reset-password",
        headers=_auth_hdr(admin_tok),
        json={"send_email": True, "must_change_password": False},
    )
    assert rst_res.status_code == 200
    new_pw = rst_res.json()["temporary_password"]
    assert rst_res.json()["email_delivery"]["sent"] is True
    assert len(sent_messages) == 2
    assert new_pw in sent_messages[1]["body"]
    assert c.get("/api/quotations-v2/templates", headers=_auth_hdr(emp_tok)).status_code == 401

    emp_tok2 = _login(c, "priya_eng", new_pw)["token"]
    # Upload a drawing in Priya's workspace to verify purge_data later
    up_p = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(emp_tok2),
        files={"file": ("priya.png", _make_sample_png_bytes(), "image/png")},
    )
    assert up_p.status_code == 200
    priya_pid = up_p.json()["id"]

    # 6. Admin revokes Priya -> active session killed & login blocked
    rev_res = c.post(
        f"/api/d3/auth/admin/users/{uid}/revoke",
        headers=_auth_hdr(admin_tok),
        json={"reason": "Left department"},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["user"]["is_active"] is False
    assert c.get("/api/quotations-v2/templates", headers=_auth_hdr(emp_tok2)).status_code == 401
    blocked_login = c.post("/api/d3/auth/login", json={"username": "priya_eng", "password": new_pw})
    assert blocked_login.status_code == 403

    # 7. Admin reinstates Priya -> login allowed again
    rein_res = c.post(f"/api/d3/auth/admin/users/{uid}/reinstate", headers=_auth_hdr(admin_tok))
    assert rein_res.status_code == 200
    assert rein_res.json()["user"]["is_active"] is True
    _login(c, "priya_eng", new_pw)

    # 8. Self-revoke / self-delete / last-admin protection
    assert c.post("/api/d3/auth/admin/users/usr_test_admin/revoke", headers=_auth_hdr(admin_tok)).status_code == 400
    assert c.delete("/api/d3/auth/admin/users/usr_test_admin", headers=_auth_hdr(admin_tok)).status_code == 400

    # 9. Admin deletes user with purge_data=True -> user and owned drawing deleted
    del_res = c.delete(f"/api/d3/auth/admin/users/{uid}?purge_data=true", headers=_auth_hdr(admin_tok))
    assert del_res.status_code == 200
    assert del_res.json()["deleted_projects"] == 1
    with isolated_env.SessionLocal() as s:
        assert s.get(db_mod.User, uid) is None
        assert s.get(db_mod.DrawingProject, priya_pid) is None


def test_tier1_tier2_provisioning_and_activity_log_excel_view(isolated_env):
    c = isolated_env.client
    png_bytes = _make_sample_png_bytes()

    admin_tok = _login(c, "ceo_admin", "AdminPass123!")["token"]
    t1_tok = _login(c, "tier1_a", "Pass123!")["token"]
    t2_tok = _login(c, "tier2_a", "Pass123!")["token"]
    t3_tok = _login(c, "tier3_a", "Pass123!")["token"]
    t4_tok = _login(c, "tier4_a", "Pass123!")["token"]

    # Tier 1 & Tier 2 CAN create non-Admin users and reset passwords, but CANNOT create Admin, edit roles, revoke, delete, or edit SMTP
    r_t1_create = c.post(
        "/api/d3/auth/admin/users",
        headers=_auth_hdr(t1_tok),
        json={"full_name": "Created By T1", "email": "by_t1@company.com", "role": "Tier 3", "send_email": False},
    )
    assert r_t1_create.status_code == 200, r_t1_create.text
    uid_t1 = r_t1_create.json()["user"]["id"]

    r_t2_create = c.post(
        "/api/d3/auth/admin/users",
        headers=_auth_hdr(t2_tok),
        json={"full_name": "Created By T2", "email": "by_t2@company.com", "role": "Tier 4", "send_email": False},
    )
    assert r_t2_create.status_code == 200, r_t2_create.text
    uid_t2 = r_t2_create.json()["user"]["id"]

    # Non-Admin cannot provision Admin accounts, edit roles, revoke, delete, or change SMTP
    assert c.post(
        "/api/d3/auth/admin/users",
        headers=_auth_hdr(t1_tok),
        json={"full_name": "Rogue Admin", "email": "rogue@company.com", "role": "Admin", "send_email": False},
    ).status_code == 403
    assert c.put(f"/api/d3/auth/admin/users/{uid_t1}", headers=_auth_hdr(t1_tok), json={"role": "Tier 4"}).status_code == 403
    assert c.post(f"/api/d3/auth/admin/users/{uid_t2}/revoke", headers=_auth_hdr(t2_tok)).status_code == 403
    assert c.delete(f"/api/d3/auth/admin/users/{uid_t2}", headers=_auth_hdr(t2_tok)).status_code == 403
    assert c.get("/api/d3/auth/admin/smtp", headers=_auth_hdr(t2_tok)).status_code == 403

    # Tier 1 & Tier 2 can reset password for non-Admin users, but not for Admin
    assert c.post(
        f"/api/d3/auth/admin/users/{uid_t2}/reset-password",
        headers=_auth_hdr(t2_tok),
        json={"send_email": False},
    ).status_code == 200
    assert c.post(
        "/api/d3/auth/admin/users/usr_test_admin/reset-password",
        headers=_auth_hdr(t1_tok),
        json={"send_email": False},
    ).status_code == 403

    # Tier 3 & Tier 4 cannot create users or read logs
    assert c.get("/api/d3/auth/admin/users", headers=_auth_hdr(t3_tok)).status_code == 403
    assert c.get("/api/d3/auth/admin/users", headers=_auth_hdr(t4_tok)).status_code == 403
    assert c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(t2_tok)).status_code == 403
    assert c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(t3_tok)).status_code == 403
    assert c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(t4_tok)).status_code == 403

    # User uploads a file -> Activity Log must record file name, actor user_id, summary, and full details payload
    up_t3 = c.post(
        "/api/d3/upload",
        headers=_auth_hdr(t3_tok),
        files={"file": ("bracket_audit_test.png", png_bytes, "image/png")},
    )
    assert up_t3.status_code == 200

    # Both Admin and Tier 1 see cross-user logs ordered newest-first, plus date buckets for dropdown filtering
    for tok in (admin_tok, t1_tok):
        logs_res = c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(tok))
        assert logs_res.status_code == 200, logs_res.text
        payload = logs_res.json()
        assert len(payload["dates"]) >= 1
        today_str = payload["dates"][0]["date"]
        upload_rows = [r for r in payload["logs"] if r["action"] == "UPLOAD_DRAWING" and r["file_name"] == "bracket_audit_test.png"]
        assert len(upload_rows) == 1
        row = upload_rows[0]
        assert row["actor_username"] == "tier3_a"
        assert "bracket_audit_test.png" in row["summary"]
        assert "dimension_count" in row["details"]

        # Date dropdown filter returns matching date records cleanly
        by_date = c.get(f"/api/d3/auth/admin/logs?date={today_str}&user_id={row['actor_user_id']}", headers=_auth_hdr(tok))
        assert by_date.status_code == 200
        assert any(r["id"] == row["id"] for r in by_date.json()["logs"])


def test_editable_roles_names_permissions_and_login_sync(isolated_env):
    c = isolated_env.client
    admin_tok = _login(c, "ceo_admin", "AdminPass123!")["token"]

    # Non-Admin cannot edit role definitions
    t1_tok = _login(c, "tier1_a", "Pass123!")["token"]
    assert c.put(
        "/api/d3/auth/admin/roles/Tier%201",
        headers=_auth_hdr(t1_tok),
        json={"display_name": "Hacked Role"},
    ).status_code == 403

    # Admin renames Tier 1 -> "Floor Operator", adds Step 7 & AI Assistant, disables Activity Log
    upd = c.put(
        "/api/d3/auth/admin/roles/Tier%201",
        headers=_auth_hdr(admin_tok),
        json={
            "display_name": "Floor Operator",
            "subtitle": "Shop Floor + Quotation",
            "allowed_steps": [1, 2, 4, 7, "assistant"],
            "can_create_users": True,
            "can_view_audit_logs": False,
        },
    )
    assert upd.status_code == 200, upd.text
    roles_list = c.get("/api/d3/auth/roles").json()["roles"]
    t1_entry = next(r for r in roles_list if r["role"] == "Tier 1")
    assert t1_entry["display_name"] == "Floor Operator"
    assert t1_entry["subtitle"] == "Shop Floor + Quotation"
    assert 7 in t1_entry["allowed_steps"]
    assert "assistant" in t1_entry["allowed_steps"]
    assert t1_entry["can_view_audit_logs"] is False

    # Login page using the new custom role name ("Floor Operator") must work cleanly
    login_custom = c.post(
        "/api/d3/auth/login",
        json={"username": "tier1_a", "password": "Pass123!", "selected_role": "Floor Operator"},
    )
    assert login_custom.status_code == 200, login_custom.text
    custom_tok = login_custom.json()["token"]
    assert login_custom.json()["user"]["role_name"] == "Floor Operator"

    # Updated access takes effect immediately on backend endpoints
    assert c.get("/api/quotations-v2/templates", headers=_auth_hdr(custom_tok)).status_code == 200
    assert c.get("/api/assistant/history", headers=_auth_hdr(custom_tok)).status_code == 200
    assert c.get("/api/d3/auth/admin/logs", headers=_auth_hdr(custom_tok)).status_code == 403

    # Duplicate role display name must be rejected
    dup = c.put(
        "/api/d3/auth/admin/roles/Tier%202",
        headers=_auth_hdr(admin_tok),
        json={"display_name": "Floor Operator"},
    )
    assert dup.status_code == 409

    # Reset restores defaults
    rst = c.post("/api/d3/auth/admin/roles/reset", headers=_auth_hdr(admin_tok))
    assert rst.status_code == 200
    t1_reset = next(r for r in rst.json()["roles"] if r["role"] == "Tier 1")
    assert t1_reset["display_name"] == "Tier 1"
    assert t1_reset["can_view_audit_logs"] is True
