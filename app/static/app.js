import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";
import { GLTFLoader } from "/static/vendor/GLTFLoader.js";
import { initQuotationModule, onExternalQuotationUpdated, switchQuoteView } from "/static/quotations.js?v=2.8.0";
import { initMetrologyModule, refreshMetrologyWorkspace } from "/static/metrology.js?v=1.3.0";
import { initUxSuite, nanviConfirm, openPdfPreviewModal, updateBreadcrumbs } from "/static/ux-suite.js";
import { initAllExcelGrids } from "/static/excel-grid.js?v=2.3.5";
import { buildDrawTo3DAnnotations, createDrawTo3DMaterial, getStudioEnvMap } from "/static/drawto3d-viewer.js?v=1.0.1";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const API = "/api/d3";
const STEPS = [
  "1. Upload",
  "2. Drawing Ballooning",
  "3. Measurement & Manufacturing Feasibility Study",
  "4. 3D Model",
  "5. GD&T",
  "6. TFC",
  "7. Quotation",
  "8. Inspection Statistics",
  "9. Inspection Work Standard",
  "10. Measurement Calculation",
];
const state = { step: 1, project: null, partTypes: {}, lastGen: null, maxStep: 1, currentView: "iso", dimFilter: "all", user: null };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (bad ? " bad" : "");
  t.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (t.hidden = true), bad ? 6500 : 3500);
}

async function api(path, opts = {}) {
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let d = await r.text();
    try { const j = JSON.parse(d); d = j.detail?.message || j.detail || d; } catch { }
    if (typeof d === "string" && /^\s*<(?:!doctype|html)/i.test(d)) {
      d = `Server temporarily busy (HTTP ${r.status}). Please retry in a few seconds.`;
    }
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  return r.json();
}

/* ---------- Global Loading Bar & Click Micro-Feedback ---------- */
(function installGlobalLoadingFeedback() {
  let activeRequests = 0;
  let lastClick = { el: null, ts: 0 };

  document.addEventListener("click", (e) => {
    const target = e.target.closest("button, a.btn, .mfq-action-card, .auth-role-chip, .hero-mod-chip, .hub-btn");
    if (!target) return;
    lastClick = { el: target, ts: Date.now() };
    target.classList.remove("btn-clicked");
    void target.offsetWidth;
    target.classList.add("btn-clicked");
    setTimeout(() => target.classList.remove("btn-clicked"), 240);
  }, true);

  function setGlobalBusy(on) {
    const bar = $("#nanviTopLoader");
    const pill = $("#nanviBusyPill");
    if (bar) bar.classList.toggle("active", on);
    if (pill) pill.hidden = !on;
  }

  const origFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const urlStr = typeof input === "string" ? input : (input?.url || "");
    const isApiCall = urlStr.startsWith("/api/") || urlStr.startsWith(`${window.location.origin}/api/`);
    let nextInit = init;
    if (isApiCall) {
      const tok = sessionStorage.getItem("nanvi_session_token") || localStorage.getItem("nanvi_session_token") || "";
      if (tok) {
        const hdrs = new Headers((init && init.headers) || (typeof Request !== "undefined" && input instanceof Request ? input.headers : undefined) || {});
        if (!hdrs.has("Authorization")) {
          hdrs.set("Authorization", `Bearer ${tok}`);
        }
        nextInit = { ...(init || {}), headers: hdrs };
      }
    }
    const isSilentCalc =
      urlStr.includes("/quotations-v2/calculate") ||
      urlStr.includes("/drawto3d/material") ||
      urlStr.includes("/drawto3d/validate-values") ||
      urlStr.includes("/api/health") ||
      urlStr.includes("/api/assistant/health") ||
      urlStr.includes("/api/assistant/history") ||
      urlStr.includes("/auth/verify-session") ||
      urlStr.includes("/yolo/health");
    const isHeavyCall =
      urlStr.includes("/build3d") ||
      urlStr.includes("/upload") ||
      urlStr.includes("/select-region") ||
      urlStr.includes("/drawto3d/convert") ||
      urlStr.includes("/drawto3d/manual") ||
      urlStr.includes("/feature-tree/answers") ||
      urlStr.includes("/settings") ||
      urlStr.includes("/feasibility-report/export/") ||
      urlStr.includes("/download/");
    let clickedBtn = null;
    let loadingUnlockTimer = null;
    const isNavControl = (el) =>
      !el ||
      el.matches("[data-step], [data-go], .hub-btn, #stepper button, .substeps button, [data-mfg-tab]");
    if (
      !isSilentCalc &&
      lastClick.el &&
      !isNavControl(lastClick.el) &&
      (Date.now() - lastClick.ts) < 350 &&
      document.contains(lastClick.el)
    ) {
      clickedBtn = lastClick.el;
      clickedBtn.classList.add("is-loading");
      // Safety valve: never leave a button unclickable indefinitely if a request stalls.
      loadingUnlockTimer = setTimeout(() => {
        if (clickedBtn) clickedBtn.classList.remove("is-loading");
      }, 12000);
    }
    if (!isSilentCalc) {
      activeRequests += 1;
      setGlobalBusy(true);
    }
    let timeoutId = null;
    const existingSignal = (nextInit && nextInit.signal) || (typeof Request !== "undefined" && input instanceof Request ? input.signal : undefined);
    if (isApiCall && !existingSignal && typeof AbortController !== "undefined") {
      const controller = new AbortController();
      const timeoutMs = isHeavyCall ? 120000 : 45000;
      timeoutId = setTimeout(() => controller.abort(), timeoutMs);
      nextInit = { ...(nextInit || {}), signal: controller.signal };
    }
    try {
      const resp = await origFetch(input, nextInit);
      if (resp.status === 401 && isApiCall && !urlStr.includes("/auth/login") && !urlStr.includes("/auth/register") && !urlStr.includes("/auth/verify-session")) {
        setTimeout(() => {
          if (typeof logoutUser === "function" && (sessionStorage.getItem("nanvi_session_token") || localStorage.getItem("nanvi_session_token"))) {
            logoutUser(true);
          }
        }, 0);
      }
      return resp;
    } finally {
      if (timeoutId) clearTimeout(timeoutId);
      if (loadingUnlockTimer) clearTimeout(loadingUnlockTimer);
      if (!isSilentCalc) {
        activeRequests = Math.max(0, activeRequests - 1);
        if (activeRequests === 0) setGlobalBusy(false);
      }
      if (clickedBtn) clickedBtn.classList.remove("is-loading");
    }
  };
})();

/* ---------- Theme Toggle ---------- */
const THEME_KEY = "nanvi_theme";
function syncThemeUI() {
  const isDark = document.body.classList.contains("dark-theme");
  const lbl = $("#sideThemeModeLbl");
  if (lbl) lbl.textContent = isDark ? "DARK CAD MODE" : "OCR ENGINE v2.4";
}
if (localStorage.getItem(THEME_KEY) === "dark") {
  document.body.classList.add("dark-theme");
}
syncThemeUI();
$("#themeBtn").onclick = () => {
  const isDark = document.body.classList.toggle("dark-theme");
  localStorage.setItem(THEME_KEY, isDark ? "dark" : "light");
  syncThemeUI();
};


/* ---------- Authentication ---------- */
const AUTH_SESSION_KEY = "nanvi_auth_user";
const CURRENT_USER_KEY = "nanvi_current_user";
const AUTH_TOKEN_KEY = "nanvi_session_token";
const REMEMBERED_USER_KEY = "nanvi_remembered_username";

function getAuthToken() {
  return sessionStorage.getItem(AUTH_TOKEN_KEY) || localStorage.getItem(AUTH_TOKEN_KEY) || "";
}

function isAuthenticated() {
  const hasUser = !!(sessionStorage.getItem(AUTH_SESSION_KEY) || localStorage.getItem(CURRENT_USER_KEY));
  return hasUser && !!getAuthToken();
}

function getAuthenticatedUser() {
  try {
    if (!getAuthToken()) return null;
    const raw = sessionStorage.getItem(AUTH_SESSION_KEY) || localStorage.getItem(CURRENT_USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    return null;
  }
}

function clearWorkspaceData() {
  state.lastGen = null;
  state.edit = null;
  state.auto = null;
  state.maxStep = 1;
  state.maxDisplayIdx = 0;
  if (typeof setProject === "function") setProject(null);
  if ($("#histTbl tbody")) {
    $("#histTbl tbody").innerHTML = `<tr><td colspan="6" class="hint" style="padding:16px">No drawings uploaded yet.</td></tr>`;
  }
  if ($("#histLog")) $("#histLog").innerHTML = "";
  if ($("#chatLog")) $("#chatLog").innerHTML = "";
  window.dispatchEvent(new CustomEvent("nanvi:user-changed", { detail: { user: state.user } }));
}

function setAuthenticatedUser(u, token = null, remember = true) {
  const prevUid = state.user?.id || getAuthenticatedUser()?.id || "";
  sessionStorage.setItem(AUTH_SESSION_KEY, JSON.stringify(u));
  if (token) {
    sessionStorage.setItem(AUTH_TOKEN_KEY, token);
  }
  if (remember) {
    localStorage.setItem(CURRENT_USER_KEY, JSON.stringify(u));
    if (token) localStorage.setItem(AUTH_TOKEN_KEY, token);
  } else {
    localStorage.removeItem(CURRENT_USER_KEY);
    localStorage.removeItem(AUTH_TOKEN_KEY);
  }
  if (prevUid && u?.id && prevUid !== u.id) {
    state.user = u;
    clearWorkspaceData();
  }
  setUser(u);
}

async function logoutUser(expired = false) {
  const tok = getAuthToken();
  if (tok && !expired) {
    try {
      await api("/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: tok }),
      });
    } catch (e) { }
  }
  sessionStorage.removeItem(AUTH_SESSION_KEY);
  localStorage.removeItem(CURRENT_USER_KEY);
  sessionStorage.removeItem(AUTH_TOKEN_KEY);
  localStorage.removeItem(AUTH_TOKEN_KEY);
  state.user = null;
  clearWorkspaceData();
  setLockedUI();
  toast(expired ? "Your session has expired or was revoked. Please sign in again." : "You have been signed out. Please sign in to continue.", !!expired);
  if (window.nanviNavigate) window.nanviNavigate("/login");
}

function showAuthAlert(msg, isSuccess = false) {
  const alertEl = $("#authAlert");
  const textEl = $("#authAlertText");
  if (!alertEl || !textEl) return;
  textEl.textContent = msg;
  alertEl.className = "auth-alert-banner" + (isSuccess ? " info" : "");
  alertEl.style.display = "flex";
}

function clearAuthAlert() {
  const alertEl = $("#authAlert");
  if (alertEl) alertEl.style.display = "none";
}

function initAuthVideo() {
  const vid = $("#authIndustrialVideo");
  if (!vid || !document.body.classList.contains("auth-mode")) return;
  const targetSrc = vid.dataset.src || "";
  const curSrc = vid.querySelector("source")?.getAttribute("src") || vid.getAttribute("src") || "";
  if (targetSrc && curSrc !== targetSrc) {
    vid.innerHTML = `<source src="${targetSrc}" type="video/mp4" />`;
    vid.preload = "metadata";
    vid.load();
  }
  vid.muted = true;
  vid.playsInline = true;
  vid.loop = true;
  vid.setAttribute("loop", "");
  if (!vid.dataset.bound) {
    vid.dataset.bound = "1";
    let jumping = false;
    const restartAuthVid = () => {
      if (jumping || !document.body.classList.contains("auth-mode")) return;
      jumping = true;
      try {
        vid.currentTime = 0;
      } catch { }
      vid.play().catch(() => { });
      setTimeout(() => { jumping = false; }, 350);
    };
    vid.addEventListener("error", () => {
      vid.style.opacity = "0";
    });
    vid.addEventListener("loadeddata", () => {
      vid.style.opacity = "1";
    });
    vid.addEventListener("ended", restartAuthVid);
    vid.addEventListener("timeupdate", () => {
      if (vid.duration && Number.isFinite(vid.duration) && vid.currentTime >= vid.duration - 0.12) {
        restartAuthVid();
      }
    });
  }
  const p = vid.play();
  if (p !== undefined) {
    p.catch(() => {
      vid.style.opacity = "0";
    });
  }
}

function setLockedUI() {
  document.body.classList.add("auth-mode");
  clearAuthAlert();
  if ($("#authGateway")) $("#authGateway").style.display = "flex";
  if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "block";
  if ($("#gatewayRegisterCard")) $("#gatewayRegisterCard").style.display = "none";
  if ($("#gatewayForgotCard")) $("#gatewayForgotCard").style.display = "none";
  if ($("#gatewayChangePwCard")) $("#gatewayChangePwCard").style.display = "none";

  const title = $("#authMainTitle");
  const desc = $("#authMainDesc");
  if (title) title.textContent = "Welcome Back";
  if (desc) desc.textContent = "Sign in to access your Nanvi Manufacturing AI workspace.";

  initAuthVideo();

  // Restore remembered username if set
  if (typeof window.__resetGatewayRoleDd === "function") window.__resetGatewayRoleDd();
  if (typeof refreshDynamicRoles === "function") refreshDynamicRoles().catch(() => { });
  const remembered = localStorage.getItem(REMEMBERED_USER_KEY);
  if (remembered && $("#gatewayEmail")) {
    $("#gatewayEmail").value = remembered;
    if ($("#gatewayRememberMe")) $("#gatewayRememberMe").checked = true;
    setTimeout(() => $("#gatewayRoleTrigger")?.focus(), 100);
  } else {
    setTimeout(() => $("#gatewayRoleTrigger")?.focus(), 100);
  }

  if ($("#stepper")) $("#stepper").hidden = true;
  if ($("#modensisHubs")) {
    $("#modensisHubs").style.opacity = "0.35";
    $("#modensisHubs").style.pointerEvents = "none";
  }
}

function setUnlockedUI(u) {
  const user = u || getAuthenticatedUser() || state.user;
  if (!user) return;
  document.body.classList.remove("auth-mode");
  if ($("#authGateway")) $("#authGateway").style.display = "none";
  try {
    const authVid = $("#authIndustrialVideo");
    if (authVid && !authVid.paused) authVid.pause();
    document.querySelectorAll(".site-bg-video").forEach((v) => {
      if (!v.paused) v.pause();
    });
  } catch { }
  if ($("#stepper")) $("#stepper").hidden = false;
  if ($("#modensisHubs")) {
    $("#modensisHubs").style.opacity = "1";
    $("#modensisHubs").style.pointerEvents = "auto";
  }
  setUser(user);
}

const DEFAULT_TIER_STEPS = {
  Admin: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "assistant", "admin"],
  "Tier 4": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "assistant"],
  "Tier 3": [1, 2, 3, 4, 5, 6, 8, 9, 10, "assistant"],
  "Tier 2": [1, 2, 4, 8, 9, 10, "admin"],
  "Tier 1": [1, 2, 4, "admin"],
};

function isAdminUser(u = state.user) {
  return !!(u && (u.is_admin || u.role === "Admin" || u.role === "CEO"));
}

function canCreateUsers(u = state.user) {
  if (!u) return false;
  return !!(isAdminUser(u) || u.can_create_users || u.role === "Tier 1" || u.role === "Tier 2");
}

function canViewAuditLogs(u = state.user) {
  if (!u) return false;
  return !!(isAdminUser(u) || u.can_view_audit_logs || u.role === "Tier 1");
}

function getAllowedSteps(u = state.user) {
  if (!u) return DEFAULT_TIER_STEPS["Tier 1"];
  if (Array.isArray(u.allowed_steps) && u.allowed_steps.length) return u.allowed_steps;
  return DEFAULT_TIER_STEPS[u.role] || DEFAULT_TIER_STEPS["Tier 1"];
}

// Temporarily hidden modules (remove 9 from this Set to re-enable Inspection Work Standard)
const HIDDEN_STEPS = new Set([9]);

function isStepHidden(step) {
  return HIDDEN_STEPS.has(Number(step));
}

function canAccessStep(step, u = state.user) {
  if (isStepHidden(step)) return false;
  if (!u) return false;
  if (isAdminUser(u)) return true;
  return getAllowedSteps(u).some((s) => String(s) === String(step));
}

function applyRoleUI(u = state.user) {
  const stepperBtns = $$("#stepper button[data-step]");
  stepperBtns.forEach((btn) => {
    const ok = canAccessStep(Number(btn.dataset.step), u);
    btn.hidden = !ok;
  });

  const hubMap = { cad: 1, meas: 2, mfg: 3, quote: 7, quality: 8 };
  $$("#modensisHubs .hub-btn").forEach((btn) => {
    const ds = btn.dataset.step;
    if (ds === "assistant") {
      btn.hidden = !canAccessStep(ds, u);
      return;
    }
    if (ds === "admin") {
      const canAdmScreen = canCreateUsers(u) || canViewAuditLogs(u);
      btn.hidden = !canAdmScreen;
      const lbl = btn.querySelector(".hub-lbl");
      const tag = btn.querySelector(".hub-step-tag");
      if (isAdminUser(u)) {
        if (lbl) lbl.textContent = "Admin Panel";
        if (tag) tag.textContent = "ADM";
      } else if (canViewAuditLogs(u)) {
        if (lbl) lbl.textContent = "Users & Activity Log";
        if (tag) tag.textContent = "LOG";
      } else if (canCreateUsers(u)) {
        if (lbl) lbl.textContent = "User & Password Setup";
        if (tag) tag.textContent = "USR";
      }
      return;
    }
    const targetStep = hubMap[btn.dataset.hub] ?? Number(btn.dataset.go || 1);
    btn.hidden = !canAccessStep(targetStep, u);
  });

  $$("[data-go]").forEach((el) => {
    if (el.closest("#modensisHubs") || el.id === "sideWorkpackageBtn") return;
    const raw = el.dataset.go;
    const step = (raw === "assistant" || raw === "admin") ? raw : Number(raw);
    if (!Number.isNaN(step) || raw === "assistant" || raw === "admin") {
      el.hidden = !canAccessStep(step, u);
    }
  });

  if (u && !canAccessStep(state.step, u) && state.step !== "login") {
    go(1);
  }
}

function setUser(u) {
  state.user = u;
  const initials = (u.full_name || u.username || "C").split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase() || "C";
  const col = u.avatar_color || "var(--acc)";
  if ($("#sideUserAvatar")) {
    $("#sideUserAvatar").textContent = initials;
    $("#sideUserAvatar").style.background = col;
  }
  if ($("#sideUserName")) $("#sideUserName").textContent = u.full_name || u.username;
  const roleDisplay = u.role_label || u.role || "Tier 1";
  if ($("#sideUserRole")) $("#sideUserRole").textContent = u.company ? `${roleDisplay} · ${u.company}` : roleDisplay;
  if ($("#sideLogoutBtn")) $("#sideLogoutBtn").onclick = () => logoutUser(false);
  applyRoleUI(u);
}

function setupPasswordToggle(inputEl, btnEl) {
  if (!inputEl || !btnEl) return;
  btnEl.onclick = (e) => {
    e.preventDefault();
    const isPw = inputEl.type === "password";
    inputEl.type = isPw ? "text" : "password";
    const showIcon = btnEl.querySelector(".eye-icon-show");
    const hideIcon = btnEl.querySelector(".eye-icon-hide");
    if (showIcon && hideIcon) {
      showIcon.style.display = isPw ? "none" : "block";
      hideIcon.style.display = isPw ? "block" : "none";
    }
    inputEl.focus();
  };
}

let pendingPasswordChangeUser = null;

function initAuthListeners() {
  setupPasswordToggle($("#gatewayPassword"), $("#gatewayEyeBtn"));
  setupPasswordToggle($("#gatewayRegPassword"), $("#gatewayRegEyeBtn"));

  // Custom Role / Tier Dropdown Logic (event-delegated + live server role sync)
  (() => {
    const dd = $("#gatewayRoleDd");
    const trigger = $("#gatewayRoleTrigger");
    const menu = $("#gatewayRoleMenu");
    const hiddenInp = $("#gatewayLoginRole");
    const icoEl = $("#gatewayRoleTriggerIco");
    const titleEl = $("#gatewayRoleTriggerTitle");
    const subEl = $("#gatewayRoleTriggerSub");
    const pillEl = $("#gatewayRoleTriggerPill");

    const getOpts = () => $$(".role-dd-opt", menu || document);

    const setOpen = (open) => {
      if (!dd || !menu || !trigger) return;
      menu.hidden = !open;
      dd.classList.toggle("open", open);
      trigger.setAttribute("aria-expanded", open ? "true" : "false");
    };

    const applyRoleSelection = (optEl, focusNext = false) => {
      if (!hiddenInp) return;
      getOpts().forEach((o) => o.classList.remove("selected"));
      if (!optEl) {
        hiddenInp.value = "";
        dd?.classList.remove("has-value");
        if (icoEl) {
          icoEl.className = "role-dd-badge-ico is-empty";
          icoEl.innerHTML = `<span class="material-symbols-outlined">shield_person</span>`;
        }
        if (titleEl) {
          titleEl.textContent = "Choose your Role / Tier";
          titleEl.classList.add("is-placeholder");
        }
        if (subEl) subEl.textContent = "Required before entering User ID & Password";
        if (pillEl) {
          pillEl.hidden = true;
          pillEl.textContent = "";
          pillEl.className = "role-dd-pill";
        }
        return;
      }

      optEl.classList.add("selected");
      const val = optEl.dataset.roleVal || "";
      const tier = optEl.dataset.tier || "t1";
      hiddenInp.value = val;
      dd?.classList.add("has-value");
      if (icoEl) {
        icoEl.className = `role-dd-badge-ico tier-${tier}`;
        const optIco = optEl.querySelector(".role-dd-badge-ico")?.innerHTML || "";
        icoEl.innerHTML = optIco;
      }
      if (titleEl) {
        titleEl.textContent = optEl.dataset.title || val;
        titleEl.classList.remove("is-placeholder");
      }
      if (subEl) subEl.textContent = optEl.dataset.sub || "";
      if (pillEl) {
        pillEl.hidden = false;
        pillEl.textContent = optEl.dataset.pill || val.toUpperCase();
        pillEl.className = `role-dd-pill tier-${tier}`;
      }
      clearAuthAlert();
      setOpen(false);
      if (focusNext) {
        if (!($("#gatewayEmail")?.value || "").trim()) $("#gatewayEmail")?.focus();
        else $("#gatewayPassword")?.focus();
      }
    };

    window.__resetGatewayRoleDd = () => {
      setOpen(false);
      applyRoleSelection(null, false);
    };

    window.__syncLoginRoleDropdown = (roles = []) => {
      if (!menu || !Array.isArray(roles) || !roles.length) return;
      const tierVisuals = {
        Admin: { tier: "admin", icon: "admin_panel_settings" },
        "Tier 4": { tier: "t4", icon: "workspace_premium" },
        "Tier 3": { tier: "t3", icon: "precision_manufacturing" },
        "Tier 2": { tier: "t2", icon: "fact_check" },
        "Tier 1": { tier: "t1", icon: "visibility" },
      };
      const prevVal = hiddenInp?.value || "";
      menu.innerHTML = roles.map((r) => {
        const key = r.role || "Tier 1";
        const disp = r.display_name || key;
        const sub = r.subtitle || r.access_summary || "";
        const vis = tierVisuals[key] || tierVisuals["Tier 1"];
        const nums = (r.allowed_steps || []).filter((x) => typeof x === "number");
        const badgeTxt = key === "Admin"
          ? "FULL + ADMIN"
          : (nums.length ? `STEPS ${nums.join(",")}` : "CUSTOM") + (r.allowed_steps?.includes("assistant") ? " + AI" : "");
        return `
          <button type="button" class="role-dd-opt" role="option"
            data-role-val="${esc(key)}" data-tier="${esc(vis.tier)}"
            data-title="${esc(disp)}${sub ? " — " + esc(sub) : ""}"
            data-sub="${esc(r.access_summary || sub)}" data-pill="${esc(disp.toUpperCase())}">
            <span class="role-dd-badge-ico tier-${esc(vis.tier)}"><span class="material-symbols-outlined" aria-hidden="true">${esc(vis.icon)}</span></span>
            <span class="role-dd-opt-body">
              <span class="role-dd-opt-top"><strong>${esc(disp)}${sub ? " &mdash; " + esc(sub) : ""}</strong><span class="role-dd-mini tier-${esc(vis.tier)}">${esc(badgeTxt)}</span></span>
              <span class="role-dd-opt-desc">${esc(r.access_summary || sub)}</span>
            </span>
            <span class="role-dd-check material-symbols-outlined" aria-hidden="true">check_circle</span>
          </button>
        `;
      }).join("");
      if (prevVal) {
        const match = menu.querySelector(`.role-dd-opt[data-role-val="${CSS.escape(prevVal)}"]`);
        if (match) applyRoleSelection(match, false);
      }
    };

    trigger?.addEventListener("click", (e) => {
      e.preventDefault();
      setOpen(menu?.hidden !== false);
    });

    menu?.addEventListener("click", (e) => {
      const opt = e.target.closest(".role-dd-opt");
      if (opt) {
        e.preventDefault();
        applyRoleSelection(opt, true);
      }
    });

    trigger?.addEventListener("keydown", (e) => {
      const opts = getOpts();
      if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        setOpen(true);
        (menu?.querySelector(".role-dd-opt.selected") || opts[0])?.focus();
      } else if (e.key === "Escape") {
        setOpen(false);
      }
    });

    menu?.addEventListener("keydown", (e) => {
      const opts = getOpts();
      if (!opts.length) return;
      const idx = opts.indexOf(document.activeElement);
      if (e.key === "ArrowDown") {
        e.preventDefault();
        opts[(idx + 1) % opts.length]?.focus();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        opts[(idx - 1 + opts.length) % opts.length]?.focus();
      } else if (e.key === "Escape") {
        e.preventDefault();
        setOpen(false);
        trigger?.focus();
      }
    });

    document.addEventListener("click", (e) => {
      if (dd && !dd.contains(e.target)) setOpen(false);
    });
  })();

  // Toggle views between Sign In, Register, and Forgot Password
  if ($("#gatewayToRegisterBtn")) {
    $("#gatewayToRegisterBtn").onclick = () => {
      clearAuthAlert();
      if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "none";
      if ($("#gatewayForgotCard")) $("#gatewayForgotCard").style.display = "none";
      if ($("#gatewayChangePwCard")) $("#gatewayChangePwCard").style.display = "none";
      if ($("#gatewayRegisterCard")) $("#gatewayRegisterCard").style.display = "block";
      if ($("#authMainTitle")) $("#authMainTitle").textContent = "Create Enterprise Account";
      if ($("#authMainDesc")) $("#authMainDesc").textContent = "Provision access to Nanvi Drawing-to-3D and Inspection workspace.";
      $("#gatewayRegFullName")?.focus();
    };
  }
  if ($("#gatewayToSignInBtn")) {
    $("#gatewayToSignInBtn").onclick = () => {
      clearAuthAlert();
      if ($("#gatewayRegisterCard")) $("#gatewayRegisterCard").style.display = "none";
      if ($("#gatewayForgotCard")) $("#gatewayForgotCard").style.display = "none";
      if ($("#gatewayChangePwCard")) $("#gatewayChangePwCard").style.display = "none";
      if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "block";
      if ($("#authMainTitle")) $("#authMainTitle").textContent = "Welcome Back";
      if ($("#authMainDesc")) $("#authMainDesc").textContent = "Sign in to access your Nanvi Manufacturing AI workspace.";
      $("#gatewayEmail")?.focus();
    };
  }

  // Forgot Password flow
  if ($("#gatewayForgotLink")) {
    $("#gatewayForgotLink").onclick = (e) => {
      e.preventDefault();
      clearAuthAlert();
      if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "none";
      if ($("#gatewayRegisterCard")) $("#gatewayRegisterCard").style.display = "none";
      if ($("#gatewayChangePwCard")) $("#gatewayChangePwCard").style.display = "none";
      if ($("#gatewayForgotCard")) $("#gatewayForgotCard").style.display = "block";
      if ($("#authMainTitle")) $("#authMainTitle").textContent = "Reset Password";
      if ($("#authMainDesc")) $("#authMainDesc").textContent = "Enter your username or registered work email to receive reset instructions.";
      const currentVal = $("#gatewayEmail")?.value || "";
      if ($("#gatewayForgotEmail") && currentVal) $("#gatewayForgotEmail").value = currentVal;
      $("#gatewayForgotEmail")?.focus();
    };
  }

  if ($("#gatewayForgotBackBtn")) {
    $("#gatewayForgotBackBtn").onclick = () => {
      clearAuthAlert();
      if ($("#gatewayForgotCard")) $("#gatewayForgotCard").style.display = "none";
      if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "block";
      if ($("#authMainTitle")) $("#authMainTitle").textContent = "Welcome Back";
      if ($("#authMainDesc")) $("#authMainDesc").textContent = "Sign in to access your Nanvi Manufacturing AI workspace.";
      $("#gatewayEmail")?.focus();
    };
  }

  if ($("#gatewayForgotForm")) {
    $("#gatewayForgotForm").onsubmit = async (e) => {
      e.preventDefault();
      clearAuthAlert();
      const ident = ($("#gatewayForgotEmail")?.value || "").trim();
      if (!ident) {
        showAuthAlert("Please enter your corporate username or email address.");
        $("#gatewayForgotEmail")?.focus();
        return;
      }
      const btn = $("#gatewayForgotSubmit");
      const btnText = btn?.querySelector(".btn-text");
      const btnSpinner = btn?.querySelector(".btn-spinner");
      if (btn) btn.disabled = true;
      if (btnText) btnText.textContent = "Transmitting Request...";
      if (btnSpinner) btnSpinner.style.display = "inline-block";

      try {
        const res = await api("/auth/forgot-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ identifier: ident }),
        });
        showAuthAlert(res.message || "Password reset instructions dispatched.", true);
        toast("Password reset instructions dispatched.");
      } catch (err) {
        showAuthAlert(err.message || "Failed to process reset request.");
      } finally {
        if (btn) btn.disabled = false;
        if (btnText) btnText.textContent = "Send Password Reset Instructions";
        if (btnSpinner) btnSpinner.style.display = "none";
      }
    };
  }

  // Mandatory Initial Password Change Submission
  if ($("#gatewayChangePwForm")) {
    $("#gatewayChangePwForm").onsubmit = async (e) => {
      e.preventDefault();
      clearAuthAlert();
      const newPw = $("#gatewayNewPassword")?.value || "";
      const confirmPw = $("#gatewayConfirmPassword")?.value || "";
      if (!newPw || newPw.length < 6) {
        showAuthAlert("New password must be at least 6 characters in length.");
        $("#gatewayNewPassword")?.focus();
        return;
      }
      if (newPw !== confirmPw) {
        showAuthAlert("Password confirmation does not match.");
        $("#gatewayConfirmPassword")?.focus();
        return;
      }

      const btn = $("#gatewayChangePwSubmit");
      const btnText = btn?.querySelector(".btn-text");
      const btnSpinner = btn?.querySelector(".btn-spinner");
      if (btn) btn.disabled = true;
      if (btnText) btnText.textContent = "Updating Password...";
      if (btnSpinner) btnSpinner.style.display = "inline-block";

      try {
        const res = await api("/auth/change-password", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: pendingPasswordChangeUser?.username || "",
            current_password: pendingPasswordChangeUser?.tempPassword || "",
            new_password: newPw,
          }),
        });

        const activeUser = res.user;
        setAuthenticatedUser(activeUser, pendingPasswordChangeUser?.token, !!pendingPasswordChangeUser?.remember);
        setUnlockedUI(activeUser);
        toast(`Password established! Welcome to your Nanvi workspace, ${activeUser.full_name || activeUser.username}.`);
        pendingPasswordChangeUser = null;
        go(1);
        if (window.nanviNavigate) window.nanviNavigate("/dashboard");
      } catch (err) {
        showAuthAlert(err.message || "Failed to update password.");
      } finally {
        if (btn) btn.disabled = false;
        if (btnText) btnText.textContent = "Update Password & Enter Workspace";
        if (btnSpinner) btnSpinner.style.display = "none";
      }
    };
  }

  // Sign In Submission
  const handleGatewayLogin = async () => {
    clearAuthAlert();
    const selRole = ($("#gatewayLoginRole")?.value || "").trim();
    const un = ($("#gatewayEmail")?.value || "").trim();
    const pw = $("#gatewayPassword")?.value || "";
    const isRemember = !!$("#gatewayRememberMe")?.checked;

    if (!selRole) {
      showAuthAlert("Please select your Role / Tier first.");
      $("#gatewayRoleTrigger")?.click();
      $("#gatewayRoleTrigger")?.focus();
      return;
    }
    if (!un) {
      showAuthAlert("Please enter your username or email address.");
      $("#gatewayEmail")?.focus();
      return;
    }
    if (!pw) {
      showAuthAlert("Please enter your password.");
      $("#gatewayPassword")?.focus();
      return;
    }

    const btn = $("#gatewaySignInSubmit");
    const btnText = btn?.querySelector(".btn-text");
    const btnSpinner = btn?.querySelector(".btn-spinner");

    if (btn) btn.disabled = true;
    if (btnText) btnText.textContent = "Authenticating...";
    if (btnSpinner) btnSpinner.style.display = "inline-block";

    try {
      const res = await api("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: un, password: pw, remember_me: isRemember, selected_role: selRole }),
      });

      // Remember me handling
      if (isRemember) {
        localStorage.setItem(REMEMBERED_USER_KEY, un);
      } else {
        localStorage.removeItem(REMEMBERED_USER_KEY);
      }

      // Check if password change is mandatory before production entry
      if (res.must_change_password) {
        pendingPasswordChangeUser = {
          username: res.user.username,
          tempPassword: pw,
          token: res.token,
          user: res.user,
          remember: isRemember,
        };
        if ($("#gatewaySignInCard")) $("#gatewaySignInCard").style.display = "none";
        if ($("#gatewayChangePwCard")) $("#gatewayChangePwCard").style.display = "block";
        if ($("#authMainTitle")) $("#authMainTitle").textContent = "Security Compliance";
        if ($("#authMainDesc")) $("#authMainDesc").textContent = "Initial credentials detected. Set your private production password.";
        $("#gatewayNewPassword")?.focus();
        return;
      }

      setAuthenticatedUser(res.user, res.token, isRemember);
      setUnlockedUI(res.user);
      toast(`Welcome back, ${res.user.full_name || res.user.username}! CAD desk is ready.`);
      go(1);
      if (window.nanviNavigate) window.nanviNavigate("/dashboard");
    } catch (err) {
      const errMsg = err.message || "Invalid credentials. Please verify your username and password.";
      showAuthAlert(errMsg);
      toast(errMsg, true);
    } finally {
      if (btn) btn.disabled = false;
      if (btnText) btnText.textContent = "Sign In";
      if (btnSpinner) btnSpinner.style.display = "none";
    }
  };

  if ($("#gatewaySignInSubmit")) $("#gatewaySignInSubmit").onclick = handleGatewayLogin;
  if ($("#gatewaySignInForm")) $("#gatewaySignInForm").onsubmit = (e) => { e.preventDefault(); handleGatewayLogin(); };
  const onEnterLogin = (e) => { if (e.key === "Enter") handleGatewayLogin(); };
  $("#gatewayEmail")?.addEventListener("keydown", onEnterLogin);
  $("#gatewayPassword")?.addEventListener("keydown", onEnterLogin);

  // Registration Submission (Preserved Workflow)
  const handleGatewayRegister = async () => {
    clearAuthAlert();
    const fn = ($("#gatewayRegFullName")?.value || "").trim();
    let un = ($("#gatewayRegUsername")?.value || "").trim();
    const co = ($("#gatewayRegCompany")?.value || "").trim();
    const em = ($("#gatewayRegEmail")?.value || "").trim();
    const un_unit = $("#gatewayRegUnit")?.value || "mm";
    const pw = $("#gatewayRegPassword")?.value || "";

    if (!un && !em) {
      showAuthAlert("Please enter a username or work email.");
      $("#gatewayRegUsername")?.focus();
      return;
    }
    if (!pw) {
      showAuthAlert("Please create a password for your account.");
      $("#gatewayRegPassword")?.focus();
      return;
    }
    if (!un && em) {
      un = em.split("@")[0].toLowerCase().replace(/[^a-z0-9_]/g, "");
    }

    const btn = $("#gatewayRegisterSubmit");
    const btnText = btn?.querySelector(".btn-text");
    const btnSpinner = btn?.querySelector(".btn-spinner");
    if (btn) btn.disabled = true;
    if (btnText) btnText.textContent = "Creating Account...";
    if (btnSpinner) btnSpinner.style.display = "inline-block";

    try {
      toast("Creating your CAD account...");
      const regRes = await api("/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: un,
          full_name: fn || un.replace(/_/g, " "),
          email: em,
          role: "Tier 1",
          company: co || "Manufacturing Partner",
          preferred_unit: un_unit,
          password: pw,
        }),
      });

      const user = regRes.user;
      setAuthenticatedUser(user, regRes.token);
      setUnlockedUI(user);
      toast(`Welcome, ${user.full_name || user.username}! Account created and CAD desk unlocked.`);
      go(1);
      if (window.nanviNavigate) window.nanviNavigate("/dashboard");
    } catch (err) {
      showAuthAlert(err.message || "Account creation failed.");
      toast(err.message, true);
    } finally {
      if (btn) btn.disabled = false;
      if (btnText) btnText.textContent = "Create Account & Sign in";
      if (btnSpinner) btnSpinner.style.display = "none";
    }
  };

  if ($("#gatewayRegisterSubmit")) $("#gatewayRegisterSubmit").onclick = handleGatewayRegister;
  if ($("#gatewayRegisterForm")) $("#gatewayRegisterForm").onsubmit = (e) => { e.preventDefault(); handleGatewayRegister(); };
}


/* ---------- Navigation ---------- */
const STEPPER_DISPLAY_ORDER = [1, 4, 2, 3, 10, 5, 6, 7, 8, 9].filter((s) => !HIDDEN_STEPS.has(s));

function buildStepper() {
  $("#stepper").innerHTML = STEPPER_DISPLAY_ORDER.map((stepNum, idx) => {
    const raw = STEPS[stepNum - 1] || `${stepNum}`;
    const label = raw.replace(/^\d+\.\s*/, "");
    return `<button type="button" data-step="${stepNum}" title="${idx + 1}. ${esc(label)}"><span class="stepper-idx">${idx + 1}</span><span>${esc(label)}</span></button>`;
  }).join("");
}

function go(n) {
  if (n === "login") {
    setLockedUI();
    return;
  }
  if (!isAuthenticated()) {
    toast("Please sign in or create an account to access the CAD workspace.", true);
    setLockedUI();
    return;
  }
  if (isStepHidden(n)) {
    n = 10;
  }
  if (!canAccessStep(n)) {
    const roleName = state.user?.role || "Tier 1";
    toast(`Access denied for ${roleName}. Your tier does not include this module.`, true);
    n = 1;
  }
  const isNum = typeof n === "number" && !Number.isNaN(n);
  if (isNum && n > 1 && n <= 10 && n !== 7 && n !== 10 && !state.project) {
    toast("Please upload a drawing first.", true);
    n = 1;
  }
  state.step = n;
  if (isNum) {
    state.maxStep = Math.max(state.maxStep, n);
    const dispIdx = STEPPER_DISPLAY_ORDER.indexOf(n);
    if (dispIdx >= 0) state.maxDisplayIdx = Math.max(state.maxDisplayIdx || 0, dispIdx);
  }
  $$(".screen").forEach((s) => {
    const scr = s.dataset.screen;
    s.hidden = String(scr) !== String(n);
  });
  $$("#stepper button, #openAssistantBtn, #openAdminPanelBtn").forEach((b) => {
    const ds = b.dataset.step;
    const match = String(ds) === String(n);
    b.classList.toggle("on", match);
    const k = +ds;
    const kDisp = STEPPER_DISPLAY_ORDER.indexOf(k);
    b.classList.toggle("done", isNum && !Number.isNaN(k) && kDisp >= 0 && kDisp < (state.maxDisplayIdx || 0) && k !== n && state.project);
  });
  const activeHub =
    n === "admin" ? "admin"
      : n === "assistant" ? "assistant"
        : n === 2 || n === 5 ? "meas"
          : n === 3 || n === 6 ? "mfg"
            : n === 7 ? "quote"
              : n === 8 || n === 9 || n === 10 ? "quality"
                : "cad";
  $$("#modensisHubs .hub-btn").forEach((b) => {
    const isAst = b.id === "openAssistantBtn";
    const isAdm = b.id === "openAdminPanelBtn";
    const match = isAdm ? activeHub === "admin" : isAst ? activeHub === "assistant" : b.dataset.hub === activeHub;
    b.classList.toggle("on", match);
  });
  const titles = [
    "Upload",
    "Drawing Ballooning",
    "Measurement & Manufacturing Feasibility Study",
    "3D Model",
    "GD&T",
    "TFC",
    "Quotation",
    "Inspection Statistics",
    "Inspection Work Standard",
    "Measurement Calculation",
  ];
  const pageLabel = n === "admin" ? "Admin Panel" : n === "assistant" ? "Nanvi AI Assistant" : (titles[(n || 1) - 1] || "Upload");
  const displayStepNum = isNum ? (STEPPER_DISPLAY_ORDER.indexOf(n) + 1 || n) : n;
  $("#pageTitle").textContent = pageLabel;
  updateBreadcrumbs([
    { label: "Workspace", onClick: () => go(1) },
    ...(n !== "admin" && state.project ? [{ label: state.project.drawing_name, onClick: () => go(4) }] : []),
    { label: isNum ? `Step ${displayStepNum} · ${pageLabel}` : pageLabel },
  ]);
  const runDestination = () => {
    if (n === 1) loadHistory();
    if (n === 2) { renderAnalysis(); renderDims(); }
    if (n === 3) renderManufacturingFeasibility();
    if (n === 4) renderPreview();
    if (n === 5) renderGdtModule();
    if (n === 6) renderTfcModule();
    if (n === 7) renderQuotationModule();
    if (n === 8) renderInspectionStatisticsModule();
    if (n === 9 && !isStepHidden(9)) { renderInspectionWorkStandardModule(); renderExports(); }
    if (n === 10) {
      initMetrologyModule({ getProject: () => state.project, getUser: () => state.user, toast });
      refreshMetrologyWorkspace();
    }
    if (n === "assistant") initChat();
    if (n === "admin") initAdminPanel();
  };
  if (typeof hasPendingUniversalSaves === "function" && hasPendingUniversalSaves()) {
    let navDone = false;
    const proceed = () => {
      if (navDone) return;
      navDone = true;
      runDestination();
    };
    const navTimer = setTimeout(proceed, 3000);
    flushPendingUniversalSaves().finally(() => {
      clearTimeout(navTimer);
      proceed();
    });
  } else {
    runDestination();
  }
}

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-step]");
  if (b) {
    const ds = b.dataset.step;
    go(ds === "assistant" || ds === "admin" ? ds : +ds);
  }
  const g = e.target.closest("[data-go]");
  if (g) {
    const dg = g.dataset.go;
    go(dg === "assistant" || dg === "admin" ? dg : +dg);
  }
});

function clearViewer() {
  if (V) {
    V.group.clear();
    V.dims.clear();
    if (V.renderer && V.scene && V.cam) V.renderer.render(V.scene, V.cam);
  }
}

function setProject(p) {
  const changed = !state.project || !p || state.project.id !== p.id;
  state.project = p;
  if (changed) {
    clearViewer();
    state.lastGen = null;
    state.edit = null;
    state.auto = null;
    inspState.selectedRowId = null;
    inspState.popupRowId = null;
    if (typeof hideInspValuePopup === "function") hideInspValuePopup();
    inspState.dirty = false;
    if (inspState._rebuildTimer) {
      clearTimeout(inspState._rebuildTimer);
      inspState._rebuildTimer = null;
    }
    if (typeof universalSyncState !== "undefined") {
      universalSyncState.mfgDirty = false;
      universalSyncState.gdtDirty = false;
      universalSyncState.measDirty = false;
      if (universalSyncState.mfgTimer) { clearTimeout(universalSyncState.mfgTimer); universalSyncState.mfgTimer = null; }
      if (universalSyncState.gdtTimer) { clearTimeout(universalSyncState.gdtTimer); universalSyncState.gdtTimer = null; }
      if (universalSyncState.measTimer) { clearTimeout(universalSyncState.measTimer); universalSyncState.measTimer = null; }
    }
    insp3dState.projectId = null;
    insp3dState.data = null;
    insp3dState.preferTableModel = true;
  }
  if (p) {
    state.lastGen = null;
  }
  $("#projPill").hidden = !p;
  if (p) {
    $("#projName").textContent = p.drawing_name;
    $("#projStatus").textContent = p.processing_status.replace("_", " ");
    if ($("#sideWpName")) $("#sideWpName").textContent = p.drawing_name;
    if ($("#sideWpSub")) {
      const ftype = (p.file_type || "CAD").toUpperCase();
      const status = (p.processing_status || "ready").replace("_", " ");
      $("#sideWpSub").textContent = `${ftype} · ${status}`;
    }
  } else {
    if ($("#sideWpName")) $("#sideWpName").textContent = "NO DRAWING LOADED";
    if ($("#sideWpSub")) $("#sideWpSub").textContent = "Select or upload engineering sheet";
  }
  if (typeof updateAssistantContextBanner === "function") {
    updateAssistantContextBanner();
  }
}

async function refresh() {
  setProject(await api(`/projects/${state.project.id}`));
}

/* ---------- 1. Upload ---------- */
const drop = $("#drop"), fileIn = $("#file");
$("#pickBtn").onclick = (e) => { e.stopPropagation(); fileIn.click(); };
drop.onclick = (e) => { if (e.target === drop || e.target.closest(".drop-ico, h2, p")) fileIn.click(); };
fileIn.onchange = () => fileIn.files[0] && upload(fileIn.files[0]);
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));

async function upload(file) {
  $("#upProg").hidden = false;
  clearViewer();
  state.lastGen = null;
  state.edit = null;
  state.auto = null;
  try {
    const fd = new FormData();
    fd.append("file", file);
    let p;
    try {
      p = await api("/upload", { method: "POST", body: fd });
    } catch (firstErr) {
      if (/HTTP 50[234]|Failed to fetch/i.test(String(firstErr?.message || ""))) {
        $("#upMsg").textContent = "Server warming up — retrying upload...";
        await fetch("/api/health").catch(() => { });
        const fd2 = new FormData();
        fd2.append("file", file);
        p = await api("/upload", { method: "POST", body: fd2 });
      } else {
        throw firstErr;
      }
    }
    state.lastGen = null;
    state.maxStep = 1;
    setProject(p);
    if (p.processing_status === "failed") {
      toast(p.analysis?.error || "Processing failed", true);
      go(2);
    } else {
      $("#upMsg").textContent = "Populating Editable Characteristics Table & building 3D model automatically...";
      const inspData = await fetchInspectionProjectCached(p.id, true);
      const isUnclearImg = inspData?.image_clarity && inspData.image_clarity.is_clear === false;
      let stage3d = inspData?.stage3d?.build3d?.ok ? inspData.stage3d : null;
      if (!stage3d) stage3d = await runInspectionBuild3d(true, false);
      insp3dState.preferTableModel = true;
      renderInspectionReview();
      _renderClarityAndVerificationBanner(inspData);
      await refresh().catch(() => { });
      if (stage3d?.build3d?.ok) {
        const warning = isUnclearImg
          ? ` Provisional model only: ${inspData.clarity_warning || "drawing image clarity is low; verify all dimensions."}`
          : "";
        toast(`3D model built automatically from Editable Characteristics & 3D Build Values Table!${warning}`, isUnclearImg);
        go(4);
      } else if (isUnclearImg) {
        toast(inspData.clarity_warning || "Image is not clear — please upload a clear image.", true);
        go(2);
      } else {
        toast("Drawing analyzed! Review Editable Characteristics Table to complete 3D build.", false);
        go(3);
      }
    }
  } catch (e) {
    toast(e.message, true);
  }
  $("#upMsg").textContent = "Preparing image & extracting measurements...";
  $("#upProg").hidden = true;
  fileIn.value = "";
}

/* ---------- 2. Analysis + Interactive Circle/Box Selector ---------- */
const roiState = {
  mode: null, // "draw_circle" | "draw_rect" | "notes_rect" | null
  drawing: false,
  startX: 0,
  startY: 0,
  curX: 0,
  curY: 0,
  drawingRegions: [], // in normalized [0..1] image coords
  notesRegions: [],
};

function syncRoiCanvasSize() {
  const img = $("#drawImg");
  const cv = $("#roiCanvas");
  if (!img || !cv) return;
  const rect = img.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    cv.width = Math.round(rect.width);
    cv.height = Math.round(rect.height);
    cv.style.width = `${rect.width}px`;
    cv.style.height = `${rect.height}px`;
    drawRoiOverlay();
  }
}

function drawRoiOverlay() {
  const cv = $("#roiCanvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const drawShape = (s, isNotes) => {
    ctx.save();
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = isNotes ? "#eab308" : "#dc2626";
    ctx.fillStyle = isNotes ? "rgba(234, 179, 8, 0.16)" : "rgba(220, 38, 38, 0.12)";
    if (s.type === "circle") {
      const cx = s.cx * W, cy = s.cy * H, r = s.r * Math.min(W, H);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isNotes ? "#b45309" : "#dc2626";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(isNotes ? "NOTES ZONE (YELLOW)" : "DRAWING VIEW (RED CIRCLE)", Math.max(6, cx - r), Math.max(16, cy - r - 6));
    } else {
      const x = s.x * W, y = s.y * H, w = s.w * W, h = s.h * H;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = isNotes ? "#b45309" : "#dc2626";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(isNotes ? "NOTES ZONE (YELLOW BOX)" : "DRAWING VIEW (RED BOX)", Math.max(6, x + 4), Math.max(16, y - 6));
    }
    ctx.restore();
  };

  roiState.drawingRegions.forEach((s) => drawShape(s, false));
  roiState.notesRegions.forEach((s) => drawShape(s, true));

  if (roiState.drawing && roiState.mode) {
    const x0 = roiState.startX, y0 = roiState.startY, x1 = roiState.curX, y1 = roiState.curY;
    const isNotes = roiState.mode === "notes_rect";
    if (roiState.mode === "draw_circle") {
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      const r = Math.hypot(x1 - x0, y1 - y0) / 2;
      drawShape({ type: "circle", cx: cx / W, cy: cy / H, r: r / Math.min(W, H) }, false);
    } else {
      const rx = Math.min(x0, x1), ry = Math.min(y0, y1), rw = Math.abs(x1 - x0), rh = Math.abs(y1 - y0);
      drawShape({ type: "rect", x: rx / W, y: ry / H, w: rw / W, h: rh / H }, isNotes);
    }
  }
}

function setStep2DiagramMode(viewMode) {
  const isRoi = viewMode === "roi";
  if ($("#inspImgPane")) $("#inspImgPane").hidden = isRoi;
  if ($("#roiModePanel")) $("#roiModePanel").hidden = !isRoi;
  if (!isRoi) {
    $$("#imgToggle button, #inspImgModeSeg button[data-k]").forEach((b) => b.classList.remove("on"));
    syncInspCanvasSize();
  } else {
    syncRoiCanvasSize();
  }
}

function setRoiMode(mode) {
  roiState.mode = roiState.mode === mode ? null : mode;
  if (roiState.mode) setStep2DiagramMode("roi");
  $$(".roi-btn").forEach((b) => b.classList.toggle("active", b.dataset.roiMode === roiState.mode));
  const cv = $("#roiCanvas");
  if (cv) cv.classList.toggle("drawing-active", !!roiState.mode);
  if (roiState.mode === "draw_circle") {
    $("#roiStatusText").innerHTML = "&#11093; <b>Click &amp; drag a Red Circle</b> around the Drawing View(s) on the image below.";
    // Switch to preview/original or annotated so user can draw cleanly
  } else if (roiState.mode === "draw_rect") {
    $("#roiStatusText").innerHTML = "&#11036; <b>Click &amp; drag a Red Box</b> around the Drawing View(s) on the image below.";
  } else if (roiState.mode === "notes_rect") {
    $("#roiStatusText").innerHTML = "&#128999; <b>Click &amp; drag a Yellow Box</b> around the Additional Notes / Tables on the image below.";
  } else {
    const cnt = roiState.drawingRegions.length + roiState.notesRegions.length;
    $("#roiStatusText").textContent = cnt
      ? `${roiState.drawingRegions.length} Drawing region(s) & ${roiState.notesRegions.length} Notes region(s) selected. Click 'Analyze Drawing & Generate 3D Model'!`
      : "Tip: Auto-detected Red (Drawing) & Yellow (Notes) zones are shown. Or draw your own Circle/Box!";
  }
}

function initRoiEvents() {
  const cv = $("#roiCanvas");
  const img = $("#drawImg");
  if (!cv || cv.dataset.bound) return;
  cv.dataset.bound = "1";
  img.addEventListener("load", syncRoiCanvasSize);
  window.addEventListener("resize", syncRoiCanvasSize);
  if (img && img.complete && img.naturalWidth > 0) {
    syncRoiCanvasSize();
  }

  $$(".roi-btn").forEach((b) => {
    b.onclick = () => setRoiMode(b.dataset.roiMode);
  });

  $("#roiClearBtn").onclick = () => {
    roiState.drawingRegions = [];
    roiState.notesRegions = [];
    setRoiMode(null);
    drawRoiOverlay();
  };

  const getPt = (e) => {
    const r = cv.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return [Math.max(0, Math.min(cv.width, clientX - r.left)), Math.max(0, Math.min(cv.height, clientY - r.top))];
  };

  const onDown = (e) => {
    if (!roiState.mode) return;
    e.preventDefault();
    syncRoiCanvasSize();
    const [x, y] = getPt(e);
    roiState.drawing = true;
    roiState.startX = roiState.curX = x;
    roiState.startY = roiState.curY = y;
    drawRoiOverlay();
  };
  const onMove = (e) => {
    if (!roiState.drawing) return;
    e.preventDefault();
    const [x, y] = getPt(e);
    roiState.curX = x;
    roiState.curY = y;
    drawRoiOverlay();
  };
  const onUp = (e) => {
    if (!roiState.drawing) return;
    e.preventDefault();
    roiState.drawing = false;
    const W = cv.width || 1, H = cv.height || 1;
    const x0 = roiState.startX, y0 = roiState.startY, x1 = roiState.curX, y1 = roiState.curY;
    if (Math.hypot(x1 - x0, y1 - y0) > 12) {
      if (roiState.mode === "draw_circle") {
        const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
        const r = Math.hypot(x1 - x0, y1 - y0) / 2;
        roiState.drawingRegions.push({ type: "circle", cx: cx / W, cy: cy / H, r: r / Math.min(W, H) });
      } else if (roiState.mode === "draw_rect") {
        roiState.drawingRegions.push({
          type: "rect",
          x: Math.min(x0, x1) / W,
          y: Math.min(y0, y1) / H,
          w: Math.abs(x1 - x0) / W,
          h: Math.abs(y1 - y0) / H,
        });
      } else if (roiState.mode === "notes_rect") {
        roiState.notesRegions.push({
          type: "rect",
          x: Math.min(x0, x1) / W,
          y: Math.min(y0, y1) / H,
          w: Math.abs(x1 - x0) / W,
          h: Math.abs(y1 - y0) / H,
        });
      }
    }
    $("#roiStatusText").textContent = `${roiState.drawingRegions.length} Drawing Circle/Box(es) & ${roiState.notesRegions.length} Notes Box(es) ready — click 'Analyze Drawing & Generate 3D Model'!`;
    drawRoiOverlay();
  };

  cv.addEventListener("mousedown", onDown);
  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
  cv.addEventListener("touchstart", onDown, { passive: false });
  cv.addEventListener("touchmove", onMove, { passive: false });
  cv.addEventListener("touchend", onUp, { passive: false });

  $("#roiApplyBtn").onclick = applyUserRoiSelection;
}

async function applyUserRoiSelection() {
  if (!state.project) return;
  const [imgW, imgH] = state.project.analysis?.image_size_px || [2200, 1700];
  const mapShape = (s) => {
    if (s.type === "circle") {
      return {
        type: "circle",
        cx: Math.round(s.cx * imgW),
        cy: Math.round(s.cy * imgH),
        r: Math.round(s.r * Math.min(imgW, imgH)),
      };
    }
    return {
      type: "rect",
      x: Math.round(s.x * imgW),
      y: Math.round(s.y * imgH),
      w: Math.round(s.w * imgW),
      h: Math.round(s.h * imgH),
    };
  };

  const btn = $("#roiApplyBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing region & generating 3D model...";
  try {
    const res = await api(`/projects/${state.project.id}/select-region`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        drawing_regions: roiState.drawingRegions.map(mapShape),
        notes_regions: roiState.notesRegions.map(mapShape),
        auto_generate: false,
      }),
    });
    setProject(res);
    roiState.drawingRegions = [];
    roiState.notesRegions = [];
    setRoiMode(null);
    await fetchInspectionProjectCached(res.id, true).catch(() => null);
    const stage3d = await runInspectionBuild3d(true, false);
    insp3dState.preferTableModel = true;
    renderAnalysis();
    toast("Detected features from selected region & rebuilt 3D model from table!");
    if (stage3d?.build3d?.ok) {
      go(4);
    }
  } catch (e) {
    toast(e.message, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "&#9889; Analyze Drawing &amp; Generate 3D Model";
  }
}

if ($("#goSelectRegionBtn")) {
  $("#goSelectRegionBtn").onclick = () => {
    go(2);
    setTimeout(() => setRoiMode("draw_circle"), 120);
  };
}

function _ensureBannerBefore(anchorSel, id, styleCss) {
  let el = document.getElementById(id);
  if (el) return el;
  const anchor = $(anchorSel);
  if (!anchor || !anchor.parentElement) return null;
  el = document.createElement("div");
  el.id = id;
  el.style.cssText = styleCss;
  anchor.parentElement.insertBefore(el, anchor);
  return el;
}

function _renderClarityAndVerificationBanner(insp) {
  const clarity = insp?.image_clarity || insp?.drawing_info?.image_clarity || null;
  const verif = insp?.verification || insp?.drawing_info?.verification || null;
  const isUnclear = !!(clarity && clarity.is_clear === false);
  const clarityMsg = isUnclear
    ? (insp?.clarity_warning || clarity?.message || "Image is not clear enough for reliable inspection — please upload a clear image.")
    : "";

  const clarityStyle = "display:none;background:#fee2e2;color:#991b1b;border:2px solid #dc2626;padding:10px 14px;border-radius:8px;font-weight:600;margin-bottom:10px;font-size:13px;";
  for (const [id, anchor] of [["inspClarityBanner", ".cad-hud-bezel"], ["inspReviewClarityBanner", "#inspReviewHybridBanner"]]) {
    const b = _ensureBannerBefore(anchor, id, clarityStyle);
    if (!b) continue;
    if (isUnclear) {
      b.style.display = "block";
      b.textContent = `⚠ UPLOAD A CLEAR IMAGE: ${clarityMsg}`;
    } else {
      b.style.display = "none";
      b.textContent = "";
    }
  }

  let verifMsg = "";
  if (verif && verif.two_step_verified) {
    const rec = verif.step2_recovered || {};
    const parts = [];
    if (rec.split_tolerances_merged) parts.push(`${rec.split_tolerances_merged} split tolerance(s) merged`);
    if (rec.unlinked_balloons_linked) parts.push(`${rec.unlinked_balloons_linked} unlinked balloon(s) linked`);
    if (rec.general_tolerances_applied) parts.push(`${rec.general_tolerances_applied} general tolerance(s) applied`);
    if (rec.bounds_backfilled) parts.push(`${rec.bounds_backfilled} bound(s) filled`);
    verifMsg = parts.length
      ? `✓ 2-Step Verification passed before display (${parts.join(", ")}).`
      : "✓ 2-Step Verification passed before display (all missing-value checks completed).";
  }
  const verifStyle = "display:none;background:#ecfdf5;color:#065f46;border:1px solid #10b981;padding:6px 12px;border-radius:6px;margin-bottom:8px;font-size:12px;";
  for (const [id, anchor] of [["inspVerifBanner", "#inspHybridBanner"], ["inspReviewVerifBanner", "#inspReviewHybridBanner"]]) {
    const vb = _ensureBannerBefore(anchor, id, verifStyle);
    if (!vb) continue;
    if (verifMsg && !isUnclear) {
      vb.style.display = "block";
      vb.textContent = verifMsg;
    } else {
      vb.style.display = "none";
      vb.textContent = "";
    }
  }
}

async function fetchInspectionProjectCached(pid, forceRefresh = false) {
  if (!forceRefresh && inspState.projectId === pid && inspState.data) {
    _renderClarityAndVerificationBanner(inspState.data);
    return inspState.data;
  }
  const res = await fetch(`/api/inspection/projects/${pid}${forceRefresh ? "?refresh=true" : ""}`);
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  inspState.projectId = pid;
  inspState.data = data;
  inspState.rows = (data.rows || []).map((r) => ({ ...r }));
  inspState.deletedIds = [];
  _renderClarityAndVerificationBanner(data);
  return data;
}

function renderInspectionSummaryTable(inspData, stage3d) {
  const el = $("#autoSummary");
  if (!el) return;
  const spec = stage3d?.feature_spec || {};
  const b3d = stage3d?.build3d || {};
  const feats = b3d.feature_tree?.features || spec.features || [];
  if (!feats.length) {
    const rows = (inspData?.rows || []).filter((r) => r.category === "inspectable");
    el.innerHTML = rows.length
      ? `<div class="hint">${rows.length} inspectable callout(s) extracted in <b>Editable Characteristics &amp; 3D Build Values Table</b>. Building 3D summary...</div>`
      : `<div class="hint">Extracting values from <b>Editable Characteristics &amp; 3D Build Values Table</b>...</div>`;
    return;
  }
  const bboxArr = extractBboxArrayMm(b3d, stage3d?.validation3d);
  const bboxTxt = Array.isArray(bboxArr) ? bboxArr.map((v) => Number(v).toFixed(2)).join(" × ") + " mm" : "-";
  const rowsHtml = feats.map((f) => {
    const dimParts = [
      f.diameter != null ? `Ø${f.diameter}` : "",
      f.length != null ? `L=${f.length}` : "",
      f.width != null ? `W=${f.width}` : "",
      f.thickness != null ? `T=${f.thickness}` : "",
      f.depth != null ? `Depth=${f.depth}` : "",
      f.size != null ? `Size=${f.size}` : "",
      f.radius != null ? `R=${f.radius}` : "",
    ].filter(Boolean).join(", ");
    const src = [f.source_text || "", f.length_source_text || "", f.depth_source_text || ""].filter(Boolean).join(" / ");
    return `<tr><td class="s-${b3d.ok ? "ok" : "warn"}">${b3d.ok ? "&#10003;" : "&#9888;"}</td><td><b>${esc(f.type)}</b></td><td><b>${esc(dimParts)} ${esc(spec.unit || "mm")}</b></td><td class="hint">${esc(src || f.source_view_label || "")}</td></tr>`;
  }).join("");
  el.innerHTML = `<div class="hint">Source: <b>Inspection Overlay &amp; Table</b> &middot; Part Class: <b>${esc(spec.part_class || "PART")}</b> &middot; BBox: <b>${esc(bboxTxt)}</b></div><table class="mtbl">${rowsHtml}</table>`;
}

function renderAnalysis() {
  initRoiEvents();
  if (inspState.data) _renderClarityAndVerificationBanner(inspState.data);
  const p = state.project, a = p.analysis || {}, r = a.recognition || {};
  let activeKey = "annotated";
  const setLegacyImg = (k) => {
    const imgEl = $("#drawImg");
    if (!imgEl) return;
    const safeK = k === "annotated" ? "preview" : k;
    imgEl.onerror = () => {
      if (safeK !== "preview") {
        imgEl.onerror = null;
        imgEl.src = `${API}/projects/${p.id}/file/preview?t=${Date.now()}`;
      }
    };
    imgEl.onload = () => { syncRoiCanvasSize(); };
    imgEl.src = `${API}/projects/${p.id}/file/${safeK}?t=${Date.now()}`;
  };
  const set = (k, showRoiPanel = false) => {
    activeKey = k;
    setStep2DiagramMode(showRoiPanel ? "roi" : "diagram");
    $$("#imgToggle button, #inspImgModeSeg button[data-k]").forEach((b) => b.classList.toggle("on", showRoiPanel && b.dataset.k === k));
    if (showRoiPanel) {
      $$("#inspImgModeSeg button[data-mode]").forEach((b) => b.classList.remove("on"));
    } else {
      $$("#inspImgModeSeg button[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === inspState.imgMode));
    }
    if (k === "annotated") {
      if (inspState.projectId === p.id && inspState.data?.urls?.overlay) {
        const imgEl = $("#drawImg");
        if (imgEl) {
          imgEl.onerror = () => setLegacyImg("preview");
          imgEl.onload = () => { syncRoiCanvasSize(); };
          imgEl.src = inspState.data.urls.overlay;
        }
        return;
      }
      setLegacyImg("preview");
      return;
    }
    setLegacyImg(k);
  };
  $$("#imgToggle button, #inspImgModeSeg button[data-k]").forEach((b) => (b.onclick = () => set(b.dataset.k, true)));
  setStep2DiagramMode("diagram");
  loadInspectionReview();
  const ptCount = p.dimensions.filter((d) => d.is_point_value).length;
  const inCount = p.dimensions.filter((d) => d.inside_drawing).length;
  $("#stats").innerHTML = [
    [p.dimensions.length, "Drawing Dimensions"],
    [ptCount, "Precise Measurement Values"],
    [inCount, "Internal Dimensions"],
    [(a.drawing_zones || []).length || (r.views || []).length || 1, "Detected Views"],
    [(a.notes_zones || []).length, "Notes / Table Zones"],
    [(a.file_type || "").toUpperCase(), "File Format"],
  ].map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${l}</span></div>`).join("");
  renderInspectionSummaryTable(inspState.projectId === p.id ? inspState.data : null, insp3dState.projectId === p.id ? insp3dState.data : null);
  set("annotated", false);

  fetchInspectionProjectCached(p.id)
    .then(async (inspData) => {
      if (state.project?.id !== p.id) return;
      if (activeKey === "annotated" && inspData?.urls?.overlay) {
        const imgEl = $("#drawImg");
        if (imgEl) {
          imgEl.onerror = () => setLegacyImg("preview");
          imgEl.onload = () => { syncRoiCanvasSize(); };
          imgEl.src = inspData.urls.overlay;
        }
      }
      const rows = inspData.rows || [];
      const inspRows = rows.filter((x) => x.category === "inspectable");
      const lowRows = inspRows.filter((x) => x.needs_review || (x.confidence != null && x.confidence < 0.7));
      const vs = inspData.validation_summary || {};
      const avgConf = vs.overall_confidence_pct != null
        ? Number(vs.overall_confidence_pct)
        : (inspRows.length ? Math.round((inspRows.reduce((s, x) => s + Number(x.confidence ?? 0.85), 0) / inspRows.length) * 100) : 0);
      const nonIsoViews = ((inspData.layout || {}).views || []).filter((v) => !v.ignore_for_inspection).length;
      const hybridMsg = inspData.hybrid_banner || (inspData.drawing_info && inspData.drawing_info.hybrid_banner) || "";
      const hbEl = $("#inspHybridBanner");
      if (hbEl) {
        hbEl.textContent = hybridMsg;
        hbEl.hidden = !hybridMsg;
      }
      $("#stats").innerHTML = [
        [inspRows.length, "Inspectable Callouts"],
        [rows.filter((x) => x.balloon != null && x.balloon !== "" && x.balloon !== "REF").length, "Numbered Balloons"],
        [nonIsoViews, "Inspection Views"],
        [lowRows.length, "Needs Review"],
        [`${avgConf}%`, "Overall Confidence"],
        [(a.file_type || "").toUpperCase(), "File Format"],
      ].map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${l}</span></div>`).join("");
      const stage3d = insp3dState.projectId === p.id ? insp3dState.data : (inspData.stage3d || null);
      if (state.project?.id === p.id) {
        renderInspectionSummaryTable(inspData, stage3d);
      }
    })
    .catch(() => {
      if (state.project?.id === p.id && activeKey === "annotated") setLegacyImg("preview");
    });
}

/* ---------- 2b/3. Feasibility Verification & Parameter Table Helpers ---------- */
const feasState = { projectId: null, parameters: [], gdtControls: [], tfc: null, iws: null, stats: null };

function feasStatusClass(status) {
  const s = String(status || "").toLowerCase();
  if (s === "yes") return "status-yes";
  if (s === "no") return "status-no";
  return "status-pending";
}

function renderFeasSelectHtml(statusVal, clsName, attrs = "") {
  const cur = statusVal === "Yes" || statusVal === "No" ? statusVal : "Pending Verification";
  return `<select class="feas-select ${clsName} ${feasStatusClass(cur)}" ${attrs}>
    <option value="Pending Verification" ${cur === "Pending Verification" ? "selected" : ""}>Pending Verification</option>
    <option value="Yes" ${cur === "Yes" ? "selected" : ""}>Yes</option>
    <option value="No" ${cur === "No" ? "selected" : ""}>No</option>
  </select>`;
}

function renderSysAssessHtml(statusVal, reasonText) {
  const s = String(statusVal || "Verification Required");
  const cls = s.toLowerCase() === "yes" ? "yes" : s.toLowerCase() === "no" ? "no" : "verify";
  return `<span class="sys-assess-pill ${cls}">${esc(s)}</span>${reasonText ? `<div class="sys-assess-reason">${esc(reasonText)}</div>` : ""}`;
}

document.addEventListener("change", (e) => {
  const sel = e.target.closest(".feas-select");
  if (!sel) return;
  sel.classList.remove("status-yes", "status-no", "status-pending");
  sel.classList.add(feasStatusClass(sel.value));
});

$$("#dimFilter button").forEach((b) => {
  b.onclick = () => {
    state.dimFilter = b.dataset.f;
    $$("#dimFilter button").forEach((x) => x.classList.toggle("on", x === b));
    renderDims();
  };
});

async function renderDims() {
  const p = state.project;
  const tbody = $("#dimTbl tbody");
  if (!p || !tbody) return;
  try {
    const res = await api(`/projects/${p.id}/parameters`);
    feasState.projectId = p.id;
    feasState.parameters = res.parameters || [];
  } catch {
    feasState.parameters = (p.dimensions || []).map((d, i) => ({
      id: `dim_${d.id}`,
      serial_number: i + 1,
      parameter: d.name,
      parameter_description: d.parameter_description || d.name,
      original_value: d.original_value_str || d.original_text || String(d.value ?? ""),
      interpreted_value: d.interpreted_value || {},
      category: d.name,
      measurement_system: d.measurement_system || "Digital Caliper / Micrometer",
      measurement_system_assessment: "",
      measurement_feasibility: d.feasibility_status || "Pending Verification",
      measurement_comments: d.engineer_comments || "",
      internal_meta: { unit: d.unit },
    }));
  }

  const allParams = feasState.parameters;
  const rows = allParams.filter((r) => {
    const cat = String(r.category || "").toLowerCase();
    const spec = String(r.original_value || "");
    if (state.dimFilter === "point") return spec.includes(".") || spec.includes(",");
    if (state.dimFilter === "inside") return String(r.parameter_description || "").toLowerCase().includes("internal") || String(r.parameter_description || "").toLowerCase().includes("bore");
    if (state.dimFilter === "holes") return /dia|hole|rad|fillet|gdt|chamfer/.test(cat) || /[Ø⌀R⌖]/.test(spec);
    return true;
  });

  // Update Measurement System capability summary card in Module 2
  const yesC = allParams.filter((x) => x.measurement_feasibility === "Yes").length;
  const noC = allParams.filter((x) => x.measurement_feasibility === "No").length;
  const pendC = allParams.filter((x) => x.measurement_feasibility === "Pending Verification").length;
  if ($("#measFeasCountBadge")) {
    $("#measFeasCountBadge").textContent = `Yes: ${yesC} | No: ${noC} | Pending: ${pendC}`;
  }
  if ($("#measSystemSummaryBody")) {
    const instSet = Array.from(new Set(allParams.map((x) => x.measurement_system).filter(Boolean)));
    $("#measSystemSummaryBody").innerHTML = instSet.length
      ? `<div><b>Recommended Metrology Instruments:</b> ${instSet.map((i) => `<span class="badge pt" style="margin:2px">${esc(i)}</span>`).join(" ")}</div>` +
      `<div class="hint" style="margin-top:6px">Evaluated ${allParams.length} parameter(s) under 10:1 gauge resolution rule. Approved: <b>${yesC}</b>, Rejected: <b>${noC}</b>, Pending Verification: <b>${pendC}</b>.</div>`
      : `Upload and analyze a drawing to evaluate measurement systems.`;
  }

  // Render Parameter Table with required columns ONLY:
  // Serial Number | Parameter | Parameter Description | Specification | Measurement System | Feasibility Status | Engineer Comments
  // (Unit, Type Badge, Confidence Level are intentionally removed from visible table while preserved internally)
  tbody.innerHTML = rows.map((r) => {
    const interp = r.interpreted_value || {};
    const interpText = interp.clarification || interp.proposed_interpretation || "";
    const showInterp = interpText && interpText !== r.original_value;
    return `<tr data-pid="${esc(r.id)}" data-pkey="${esc(r.parameter_key || r.parameter || "")}">
      <td><b>${esc(r.serial_number)}</b></td>
      <td><code>${esc(r.parameter || r.parameter_key || "")}</code></td>
      <td><input type="text" class="feas-comment-inp pm-desc" value="${esc(r.parameter_description || "")}" style="min-width:190px"/></td>
      <td>
        <span class="spec-immutable" title="Exact immutable original drawing value">${esc(r.original_value || "")}</span>
        ${showInterp ? `<div class="spec-interp-note">Engineering note: ${esc(interpText)}</div>` : ""}
      </td>
      <td>
        <input type="text" class="feas-comment-inp pm-ms" list="measSystemSuggestions" value="${esc(r.measurement_system || "")}" placeholder="Type to search or enter tool..." style="min-width:160px"/>
        ${r.measurement_system_assessment ? `<div class="spec-interp-note">${esc(r.measurement_system_assessment)}</div>` : ""}
      </td>
      <td>${renderFeasSelectHtml(r.measurement_feasibility, "pm-meas-status")}</td>
      <td><textarea rows="2" class="feas-comment-inp pm-meas-cmt" placeholder="Enter measurement / gauge remarks...">${esc(r.measurement_comments || "")}</textarea></td>
    </tr>`;
  }).join("") || `<tr><td colspan="7" class="hint" style="padding:18px">No matching parameters in this filter.</td></tr>`;
}

async function saveMeasurementFeasibility({ rebuild3d = true, silentToast = false, keepFocus = false } = {}) {
  const p = state.project;
  if (!p) return null;
  const items = $$("#dimTbl tbody tr[data-pid]").map((tr) => ({
    id: tr.dataset.pid,
    parameter_key: tr.dataset.pkey,
    parameter_description: $(".pm-desc", tr)?.value || "",
    measurement_system: $(".pm-ms", tr)?.value || "",
    measurement_feasibility: $(".pm-meas-status", tr)?.value || "Pending Verification",
    measurement_comments: $(".pm-meas-cmt", tr)?.value || "",
  }));
  if (!items.length) return null;
  try {
    const res = await api(`/projects/${p.id}/parameters/feasibility`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    feasState.parameters = res.parameters || [];
    if (res?.gdt_controls) feasState.gdtControls = res.gdt_controls;
    if (!keepFocus || !document.activeElement?.closest("#dimTbl")) {
      await renderDims();
    }
    let stage3d = null;
    // DrawTo3D runs directly from the uploaded drawing file — do not trigger 3D rebuild from Step 2 table edits.
    if (!silentToast) {
      toast("Measurement feasibility saved.");
    }
    return stage3d;
  } catch (e) {
    if (!silentToast) toast("Failed to save measurement feasibility: " + (e.message || e), true);
    return null;
  }
}
if ($("#saveMeasFeasBtn")) $("#saveMeasFeasBtn").onclick = () => saveMeasurementFeasibility({ rebuild3d: true });
if ($("#measFeasBuild3dBtn")) {
  $("#measFeasBuild3dBtn").onclick = async () => {
    const stage3d = await saveMeasurementFeasibility({ rebuild3d: false });
    void stage3d;
    const built = await runInspectionBuild3d(true, true);
    if (built?.build3d?.ok) {
      go(4);
    }
  };
}

function collectDims() {
  return [];
}

if ($("#saveDims")) {
  $("#saveDims").onclick = () => saveMeasurementFeasibility({ rebuild3d: true });
}

if ($("#addDim")) {
  $("#addDim").onclick = async () => {
    const name = $("#nName").value.trim(), val = +$("#nVal").value;
    if (!name || !(val > 0)) return toast("Enter a parameter name and a value greater than 0.", true);
    try {
      await api(`/projects/${state.project.id}/dimensions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, value: val, unit: $("#nUnit").value }),
      });
      await refresh();
      await renderDims();
      await runInspectionBuild3d(true, state.step === 4);
      $("#nName").value = $("#nVal").value = "";
      toast("Parameter added & 3D model updated from Measurement Feasibility.");
    } catch (e) {
      toast(e.message, true);
    }
  };
}

/* ---------- 4. Geometry & Part Details ---------- */
/* ---------- 4. Legacy parametric/auto-build widgets removed; 3D builds exclusively from Editable Characteristics Table ---------- */

/* ---------- 5. OpenCascade / PMI 3D Viewer + Below-View Measurements Table ---------- */
let V = null;

function drawTriad(cam) {
  const cv = $("#triadCanvas");
  if (!cv || !cam) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W / 2, cy = H / 2 + 6, len = 34;
  const q = cam.quaternion.clone().invert();
  // CAD axes mapped to Three.js (CAD X = Three +X, CAD Y = Three -Z, CAD Z = Three +Y)
  const axes = [
    { label: "X", col: "#dc2626", v: new THREE.Vector3(1, 0, 0) },
    { label: "Y", col: "#16a34a", v: new THREE.Vector3(0, 0, -1) },
    { label: "Z", col: "#2563eb", v: new THREE.Vector3(0, 1, 0) },
  ];
  axes.forEach((ax) => {
    const p = ax.v.clone().applyQuaternion(q);
    const ex = cx + p.x * len;
    const ey = cy - p.y * len;
    ctx.strokeStyle = ax.col;
    ctx.fillStyle = ax.col;
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    // Arrowhead
    const ang = Math.atan2(ey - cy, ex - cx);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 7 * Math.cos(ang - 0.45), ey - 7 * Math.sin(ang - 0.45));
    ctx.lineTo(ex - 7 * Math.cos(ang + 0.45), ey - 7 * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
    ctx.font = "bold 12px Segoe UI, sans-serif";
    ctx.fillStyle = "#0f172a";
    ctx.fillText(ax.label, ex + (p.x >= 0 ? 5 : -12), ey + (p.y >= 0 ? -4 : 12));
  });
}

function initViewer() {
  if (V) return V;
  const el = $("#viewer"), w = el.clientWidth || 800, h = el.clientHeight || 540;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h);
  el.insertBefore(renderer.domElement, el.firstChild);

  const scene = new THREE.Scene();
  const studioEnv = getStudioEnvMap(THREE, renderer);
  const cam = new THREE.PerspectiveCamera(36, w / h, 0.1, 100000);
  const controls = new OrbitControls(cam, renderer.domElement);
  controls.enableDamping = true;

  // Balanced studio fill lamps (DrawTo3D: with studio env active, lamps only add gentle highlights)
  const amb = new THREE.AmbientLight(0xffffff, 0.55);
  const hemi = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 0.55);
  const d1 = new THREE.DirectionalLight(0xffffff, 0.85);
  d1.position.set(1.8, 2.6, 2.2);
  const d2 = new THREE.DirectionalLight(0xf8fafc, 0.45);
  d2.position.set(-2.0, -1.2, -1.8);
  const d3 = new THREE.DirectionalLight(0xffffff, 0.35);
  d3.position.set(0.0, 2.0, -2.2);
  scene.add(amb, hemi, d1, d2, d3);

  V = {
    renderer,
    scene,
    studioEnv,
    lights: { amb, hemi, d1, d2, d3 },
    cam,
    controls,
    group: new THREE.Group(),
    dims: new THREE.Group(),
    d23Annos: null,
    d23PartSize: 35,
    loadedCutaway: false,
    size: new THREE.Vector3(),
    ctr: new THREE.Vector3(),
    box: new THREE.Box3(),
    fitBox: new THREE.Box3(),
    clipPlane: new THREE.Plane(new THREE.Vector3(0, 0, -1), 0),
    el,
  };
  scene.add(V.group, V.dims);
  const _lastCamSig = { px: NaN, py: NaN, pz: NaN, tx: NaN, ty: NaN, tz: NaN, qx: NaN, qy: NaN, qz: NaN, qw: NaN };
  (function loop() {
    requestAnimationFrame(loop);
    controls.update();
    if (V.d23Annos?.faceCamera) {
      const cp = cam.position, ct = controls.target, cq = cam.quaternion;
      const moved =
        Math.abs(cp.x - _lastCamSig.px) > 1e-4 || Math.abs(cp.y - _lastCamSig.py) > 1e-4 || Math.abs(cp.z - _lastCamSig.pz) > 1e-4 ||
        Math.abs(ct.x - _lastCamSig.tx) > 1e-4 || Math.abs(ct.y - _lastCamSig.ty) > 1e-4 || Math.abs(ct.z - _lastCamSig.tz) > 1e-4 ||
        Math.abs(cq.x - _lastCamSig.qx) > 1e-4 || Math.abs(cq.y - _lastCamSig.qy) > 1e-4 || Math.abs(cq.z - _lastCamSig.qz) > 1e-4 || Math.abs(cq.w - _lastCamSig.qw) > 1e-4;
      if (moved) {
        _lastCamSig.px = cp.x; _lastCamSig.py = cp.y; _lastCamSig.pz = cp.z;
        _lastCamSig.tx = ct.x; _lastCamSig.ty = ct.y; _lastCamSig.tz = ct.z;
        _lastCamSig.qx = cq.x; _lastCamSig.qy = cq.y; _lastCamSig.qz = cq.z; _lastCamSig.qw = cq.w;
        V.d23Annos.faceCamera(cam, ct);
      }
    }
    renderer.render(scene, cam);
    drawTriad(cam);
  })();
  new ResizeObserver(() => {
    const w2 = el.clientWidth, h2 = el.clientHeight;
    if (w2 && h2) {
      renderer.setSize(w2, h2);
      cam.aspect = w2 / h2;
      cam.updateProjectionMatrix();
    }
  }).observe(el);
  return V;
}

function makePMISprite(text, subText = "", datumTag = "") {
  const c = document.createElement("canvas");
  c.width = 360;
  c.height = 96;
  const g = c.getContext("2d");

  // Technical CAD GD&T / PMI Callout frame (clean white/slate technical box with dark crisp border like OpenCascade)
  g.fillStyle = "rgba(248, 250, 252, 0.94)";
  g.strokeStyle = "#0f172a";
  g.lineWidth = 3;
  g.fillRect(6, 8, 348, 80);
  g.strokeRect(6, 8, 348, 80);

  if (datumTag) {
    // Left datum compartment box [A]
    g.fillStyle = "#e0f2fe";
    g.fillRect(6, 8, 62, 80);
    g.strokeRect(6, 8, 62, 80);
    g.fillStyle = "#0c6980";
    g.font = "bold 28px Consolas, Segoe UI, sans-serif";
    g.textAlign = "center";
    g.fillText(datumTag, 37, 58);
  }

  const tx = datumTag ? 210 : 180;
  g.fillStyle = "#0f172a";
  g.font = "bold 27px Segoe UI, Arial, sans-serif";
  g.textAlign = "center";
  g.fillText(text, tx, subText ? 44 : 56);
  if (subText) {
    g.fillStyle = "#0c6980";
    g.font = "bold 20px Consolas, monospace";
    g.fillText(subText, tx, 74);
  }

  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  return s;
}

function buildDims(box, mm, viewMeas) {
  const g = V.dims;
  g.clear();
  const s = box.getSize(new THREE.Vector3()), min = box.min, max = box.max, ctr = box.getCenter(new THREE.Vector3());
  const maxSpan = Math.max(s.x, s.y, s.z, 1);
  const off = maxSpan * 0.14;
  const lineMat = new THREE.LineBasicMaterial({ color: 0x1e293b });
  const leaderMat = new THREE.LineBasicMaterial({ color: 0x0f172a });

  const addDimLine = (a, b, extA, extB, txt, subTxt, datum) => {
    // Extension lines
    if (extA) g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([extA, a]), lineMat));
    if (extB) g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([extB, b]), lineMat));
    // Main dimension line
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), lineMat));
    const sp = makePMISprite(txt, subTxt, datum);
    sp.position.copy(a.clone().add(b).multiplyScalar(0.5));
    const k = maxSpan * 0.34;
    sp.scale.set(k, k * 0.266, 1);
    g.add(sp);
  };

  const addLeader = (anchor, knee, end, txt, subTxt, datum) => {
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([anchor, knee, end]), leaderMat));
    // Small dot at anchor on the 3D surface
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(maxSpan * 0.012, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0x0c6980 })
    );
    dot.position.copy(anchor);
    g.add(dot);
    const sp = makePMISprite(txt, subTxt, datum);
    sp.position.copy(end);
    const k = maxSpan * 0.32;
    sp.scale.set(k, k * 0.266, 1);
    g.add(sp);
  };

  const u = viewMeas?.unit || insp3dState.data?.feature_spec?.unit || "mm";
  const [X, Y, Z] = mm;

  // 1. Overall Width (X), Height (Z), Depth (Y) with extension lines & datum tags
  addDimLine(
    new THREE.Vector3(min.x, min.y - off * 0.6, max.z + off),
    new THREE.Vector3(max.x, min.y - off * 0.6, max.z + off),
    new THREE.Vector3(min.x, min.y, max.z),
    new THREE.Vector3(max.x, min.y, max.z),
    `W (X): ${X} mm`,
    viewMeas?.summary?.width_x || "",
    "A"
  );
  addDimLine(
    new THREE.Vector3(max.x + off, min.y, max.z + off * 0.5),
    new THREE.Vector3(max.x + off, max.y, max.z + off * 0.5),
    new THREE.Vector3(max.x, min.y, max.z),
    new THREE.Vector3(max.x, max.y, max.z),
    `H (Z): ${Z} mm`,
    viewMeas?.summary?.height_z || "",
    "B"
  );
  addDimLine(
    new THREE.Vector3(max.x + off, min.y - off * 0.5, min.z),
    new THREE.Vector3(max.x + off, min.y - off * 0.5, max.z),
    new THREE.Vector3(max.x, min.y, min.z),
    new THREE.Vector3(max.x, min.y, max.z),
    `D (Y): ${Y} mm`,
    viewMeas?.summary?.depth_y || "",
    "C"
  );

  // 2. Add 3D PMI Leader Callouts pointing to top geometric features (skip 0 mm / GD&T / surface-finish rows)
  const geoFeatures = (viewMeas?.all_features || []).filter(
    (f) => !f.is_gdt && !f.is_surface_finish && Number(f.numeric_val) > 0 && !/^0(?:\.0+)?\s*mm$/i.test(String(f.value || "").trim())
  );
  const features = (geoFeatures.length > 5 ? geoFeatures.slice(0, 5) : geoFeatures);
  const anchors = [
    [new THREE.Vector3(ctr.x, max.y, ctr.z), new THREE.Vector3(ctr.x - off * 0.8, max.y + off * 1.1, ctr.z - off * 0.4)],
    [new THREE.Vector3(min.x + s.x * 0.22, max.y, min.z + s.z * 0.25), new THREE.Vector3(min.x - off * 0.7, max.y + off * 0.9, min.z - off * 0.5)],
    [new THREE.Vector3(max.x - s.x * 0.22, max.y, max.z - s.z * 0.25), new THREE.Vector3(max.x + off * 0.6, max.y + off * 1.0, max.z + off * 0.3)],
    [new THREE.Vector3(min.x + s.x * 0.2, ctr.y, max.z), new THREE.Vector3(min.x - off * 0.8, ctr.y - off * 0.5, max.z + off * 0.8)],
    [new THREE.Vector3(ctr.x, max.y, min.z + s.z * 0.2), new THREE.Vector3(ctr.x + off * 0.5, max.y + off * 1.2, min.z - off * 0.8)],
  ];
  features.forEach((f, idx) => {
    const [aPt, kneePt] = anchors[idx % anchors.length];
    const endPt = kneePt.clone().add(new THREE.Vector3(idx % 2 === 0 ? -off * 0.35 : off * 0.35, 0, 0));
    addLeader(aPt, kneePt, endPt, f.value, f.feature.slice(0, 24), `F${idx + 1}`);
  });
}

const VIEW_LABELS = {
  front: { badge: "FRONT VIEW", title: "Front View — 3D Model & Measurement Data Below", sub: "Showing Front View Width (X), Height/Thickness (Z), Front Holes, Diameters & Precise Measurement Values." },
  top: { badge: "TOP VIEW", title: "Top View — 3D Model & Measurement Data Below", sub: "Showing Top View Length (X), Width/Depth (Y), Hole Positions, Bolt Circles, Radii & Precise Measurement Values." },
  side: { badge: "SIDE VIEW", title: "Side View — 3D Model & Measurement Data Below", sub: "Showing Side View Depth (Y), Height/Thickness (Z), Cross Holes, Boss Heights & Precise Measurement Values." },
  back: { badge: "BACK VIEW", title: "Back View — 3D Model & Measurement Data Below", sub: "Showing Rear Width (X), Height (Z), Through-Holes & Precise Measurement Values." },
  iso: { badge: "3D ISOMETRIC VIEW", title: "Isometric 3D View — Complete Measurements Table", sub: "Showing all Widths, Heights, Thicknesses, Holes, Radii, Chamfers, Tolerances, Internal Dimensions & Precise Measurement Values." },
};

function setView(v) {
  state.currentView = v;
  if (V) {
    const w = V.el.clientWidth || 800, h = V.el.clientHeight || 540;
    if (w > 0 && h > 0) {
      V.renderer.setSize(w, h);
      V.cam.aspect = w / h;
    }
    const fitB = V.fitBox && !V.fitBox.isEmpty() ? V.fitBox : V.box;
    const fSize = fitB.isEmpty() ? V.size : fitB.getSize(new THREE.Vector3());
    const fCtr = fitB.isEmpty() ? V.ctr : fitB.getCenter(new THREE.Vector3());
    const maxSpan = Math.max(fSize.x, fSize.y, fSize.z, 1);
    const fovRad = THREE.MathUtils.degToRad(V.cam.fov);
    const distH = (maxSpan * 0.58) / Math.tan(fovRad / 2);
    const d = Math.max(distH * 1.18, maxSpan * 1.55) + 1;
    V.cam.near = Math.max(0.05, maxSpan / 2000);
    V.cam.far = Math.max(100000, maxSpan * 200);
    V.cam.updateProjectionMatrix();
    if (V.controls) {
      V.controls.minDistance = Math.max(0.5, maxSpan * 0.08);
      V.controls.maxDistance = Math.max(500, maxSpan * 25);
    }
    // Exact DrawTo3D views mapped through m.rotation.x = -Math.PI/2 (local Z -> world Y, local Y -> world -Z)
    const viewSpec = {
      iso: { pos: [0.60, 0.42, -0.82], up: [0, 1, 0] },
      side: { pos: [0.0, 0.0001, -1.0], up: [0, 1, 0] },
      front: { pos: [0, 0, 1], up: [0, 1, 0] },
      back: { pos: [0, 0, -1], up: [0, 1, 0] },
      top: { pos: [0, 1, 0.0001], up: [0, 0, -1] },
    }[v] || { pos: [0.60, 0.42, -0.82], up: [0, 1, 0] };
    const prevDamp = V.controls.enableDamping;
    V.controls.enableDamping = false;
    V.cam.up.set(viewSpec.up[0], viewSpec.up[1], viewSpec.up[2]);
    V.cam.position.set(
      fCtr.x + viewSpec.pos[0] * d,
      fCtr.y + viewSpec.pos[1] * d,
      fCtr.z + viewSpec.pos[2] * d
    );
    V.controls.target.copy(fCtr);
    V.controls.update();
    V.controls.enableDamping = prevDamp;
    if (V.d23Annos?.faceCamera) V.d23Annos.faceCamera(V.cam, V.controls.target);
    V.renderer.render(V.scene, V.cam);
    drawTriad(V.cam);
  }
  $$("#viewBtns button").forEach((b) => b.classList.toggle("on", b.dataset.v === v));
  renderBelowViewMeasurements(v);
}

$$("#viewBtns button").forEach((b) => (b.onclick = () => setView(b.dataset.v)));
$("#resetView").onclick = () => setView("iso");
$("#wire").onchange = (e) => V?.group.traverse((o) => { if (o.isMesh && o.userData?.isBody && o.material) o.material.wireframe = e.target.checked; });
$("#dimToggle").onchange = (e) => {
  if (!V) return;
  const on = e.target.checked;
  V.dims.visible = on;
  if (V.d23Annos?.group) V.d23Annos.group.visible = on;
};
if ($("#edgesToggle")) {
  $("#edgesToggle").onchange = (e) => {
    const on = e.target.checked;
    V?.group.traverse((o) => { if (o.isLineSegments && o.userData?.isEdge) o.visible = on; });
  };
}

function applyDrawTo3DLights(matDef) {
  if (!V?.lights) return;
  const isPlain = Boolean(matDef && matDef.plain);
  V.scene.environment = isPlain ? null : V.studioEnv;
  V.lights.amb.intensity = isPlain ? 0.95 : 0.35;
  V.lights.hemi.intensity = isPlain ? 0.85 : 0.45;
  V.lights.d1.intensity = isPlain ? 1.15 : 0.65;
  V.lights.d2.intensity = isPlain ? 0.72 : 0.35;
  V.lights.d3.intensity = isPlain ? 0.55 : 0.25;
}

function applyLiveDrawTo3DMaterial(materialName) {
  if (!V) return;
  const d23 = insp3dState.data?.drawto3d;
  const mats = d23?.materials || [];
  const matDef = mats.find((mt) => mt.name === materialName) || null;
  if (d23) d23.appearance = materialName;
  applyDrawTo3DLights(matDef);
  const wireOn = Boolean($("#wire")?.checked);
  V.group.traverse((o) => {
    if (!o.isMesh || !o.userData?.isBody) return;
    const isCut = Boolean(o.userData?.isCutFace);
    const nextMat = createDrawTo3DMaterial(THREE, matDef, V.d23PartSize || 35, isCut, V.studioEnv);
    nextMat.wireframe = wireOn;
    if (o.material && typeof o.material.dispose === "function") o.material.dispose();
    o.material = nextMat;
  });
}
window.__applyLiveDrawTo3DMaterial = applyLiveDrawTo3DMaterial;

function applySectionCut() {
  if (!V) return;
  const on = Boolean($("#sectionCutToggle")?.checked);
  const data = insp3dState.data;
  // Exact DrawTo3D B-rep quarter cut-away with orange cut faces when available
  if (data?.drawto3d?.cutaway_glb && data?.urls?.cutaway_glb) {
    if ($("#sectionCutSlider")) $("#sectionCutSlider").style.display = "none";
    const wantCut = on;
    if (Boolean(V.loadedCutaway) !== wantCut) {
      const targetUrl = wantCut ? data.urls.cutaway_glb : data.urls.glb;
      loadGlbUrlIntoViewer(targetUrl, data, wantCut);
    }
    return;
  }
  if ($("#sectionCutSlider")) $("#sectionCutSlider").style.display = on ? "inline-block" : "none";
  const frac = +($("#sectionCutSlider")?.value ?? 0);
  if (on && !V.box.isEmpty()) {
    const midZ = V.ctr.z + frac * Math.max(V.size.z * 0.6, 5);
    V.clipPlane.constant = midZ;
  }
  V.group.traverse((o) => {
    if (o.isMesh && o.userData?.isBody && o.material) {
      o.material.clippingPlanes = on ? [V.clipPlane] : [];
      o.material.needsUpdate = true;
    }
  });
}
if ($("#sectionCutToggle")) $("#sectionCutToggle").onchange = applySectionCut;
if ($("#sectionCutSlider")) $("#sectionCutSlider").oninput = applySectionCut;

/* ---------- Stage 6-8 Inspection Feature Builder, Validation & GLB Loader ---------- */
const insp3dState = { projectId: null, data: null, preferTableModel: false };

function extractBboxArrayMm(b3d, v3d) {
  const bb = b3d?.bounding_box_mm;
  if (bb && typeof bb === "object" && !Array.isArray(bb) && bb.xlen != null) {
    return [bb.xlen, bb.ylen, bb.zlen].map((v) => +(v ?? 0));
  }
  if (Array.isArray(bb) && bb.length >= 3) return bb.map((v) => +v);
  if (Array.isArray(v3d?.bbox_mm) && v3d.bbox_mm.length >= 3) return v3d.bbox_mm.map((v) => +v);
  return null;
}

function syncModelInfoFromInspection3d(data) {
  if (!data?.build3d?.ok) return;
  const spec = data.feature_spec || {};
  const b3d = data.build3d || {};
  const v3d = data.validation3d || {};
  const d23 = data.drawto3d || {};
  const bboxMm = extractBboxArrayMm(b3d, v3d);
  const verdict = d23.verdict || v3d.verdict || "BUILT";
  const badgeCls = verdict === "PASS" ? "ok" : (verdict === "PASS WITH CHECKS" ? "warn" : (verdict === "FAIL" ? "err" : "info"));
  if ($("#modelInfo")) {
    const mmText = Array.isArray(bboxMm) ? `${bboxMm.map((n) => Number(n).toFixed(2)).join(" × ")} mm` : "-";
    const vol = b3d.volume_mm3 != null ? Number(b3d.volume_mm3).toFixed(2) : "-";
    const modeLabel = d23.mode === "manual" ? "Manual Entry" : "Auto from Drawing";
    $("#modelInfo").innerHTML =
      `<b>DrawTo3D B-rep Solid (${esc(spec.part_class || "REVOLVED")})</b> <span class="badge ${badgeCls}">${esc(verdict)} [${esc(modeLabel)}]</span>` +
      `<div class="hint" style="margin-top:8px"><b>Bounding Box (mm):</b> ${esc(mmText)}<br/><b>Volume:</b> ${esc(vol)} mm&sup3;</div>`;
  }
  const chks = v3d.checks || [];
  if ($("#checks")) {
    $("#checks").innerHTML = chks.length
      ? chks
        .map((c) => `<li><span class="${c.passed === false ? "f" : "p"}">${c.passed === false ? "&#10007;" : "&#10003;"}</span><span>${esc(c.check)}<div class="hint">${esc(c.message)}</div></span></li>`)
        .join("")
      : "";
  }
}

function loadGlbUrlIntoViewer(url, insp3d = null, isCutaway = null) {
  initViewer();
  const data = insp3d || insp3dState.data;
  const wantCut = isCutaway !== null ? Boolean(isCutaway) : Boolean($("#sectionCutToggle")?.checked && data?.drawto3d?.cutaway_glb && data?.urls?.cutaway_glb);
  const actualUrl = isCutaway === null && wantCut ? data.urls.cutaway_glb : url;
  const d23 = data?.drawto3d || null;
  const matDef = (d23?.materials || []).find((mt) => mt.name === (d23?.appearance || "Polished steel")) || null;
  const edgesOn = $("#edgesToggle") ? Boolean($("#edgesToggle").checked) : true;
  const dimsOn = $("#dimToggle") ? Boolean($("#dimToggle").checked) : true;
  const wireOn = Boolean($("#wire")?.checked);

  applyDrawTo3DLights(matDef);

  new GLTFLoader().load(
    actualUrl,
    (gltf) => {
      V.group.clear();
      V.dims.clear();
      V.d23Annos = null;
      V.loadedCutaway = wantCut;

      const m = gltf.scene;
      m.rotation.x = -Math.PI / 2;

      // Measure part radius/size in local coordinates for accurate wood grain & lathe groove scale
      const localBox = new THREE.Box3().setFromObject(m);
      const localSize = localBox.getSize(new THREE.Vector3());
      const partSize = Math.max(localSize.x, localSize.z, 1) * 0.5;
      V.d23PartSize = partSize;

      m.traverse((o) => {
        if (o.isMesh) {
          if (o.geometry) {
            if (o.geometry.attributes.color) o.geometry.deleteAttribute("color");
            if (!o.geometry.attributes.normal) {
              o.geometry.computeVertexNormals();
            }
          }
          const isCut = /cut_face/i.test(o.name || "") || /cut_face/i.test(o.parent?.name || "");
          o.userData.isBody = true;
          o.userData.isCutFace = isCut;
          const mat = createDrawTo3DMaterial(THREE, matDef, partSize, isCut, V.studioEnv);
          mat.wireframe = wireOn;
          o.material = mat;

          const e = new THREE.LineSegments(
            new THREE.EdgesGeometry(o.geometry, 26),
            new THREE.LineBasicMaterial({ color: 0x2b3440 })
          );
          e.userData.isEdge = true;
          e.visible = edgesOn;
          o.add(e);
        }
      });

      // Exact DrawTo3D CAD-sketch 3D dimension annotations inside the profile plane y = 0
      const hasD23Annos = Boolean(d23?.annotations && Array.isArray(d23.annotations.shapes) && d23.annotations.shapes.length > 0);
      if (hasD23Annos) {
        const annos = buildDrawTo3DAnnotations(THREE, d23.annotations);
        annos.group.visible = dimsOn;
        m.add(annos.group);
        V.d23Annos = annos;
      }

      V.group.add(m);
      m.updateMatrixWorld(true);

      // Compute tight bounding box of the solid itself
      const solidBox = new THREE.Box3();
      m.traverse((o) => {
        if (o.isMesh && o.userData?.isBody) {
          solidBox.expandByObject(o);
        }
      });
      V.box.copy(solidBox);
      solidBox.getSize(V.size);
      solidBox.getCenter(V.ctr);

      // Fit camera to include both the solid and DrawTo3D annotations
      const fitBox = solidBox.clone();
      if (hasD23Annos && dimsOn && V.d23Annos) {
        const inv = m.matrixWorld;
        for (const p of V.d23Annos.extent) {
          fitBox.expandByPoint(p.clone().applyMatrix4(inv));
        }
      }
      V.fitBox.copy(fitBox);

      if (!hasD23Annos && !d23) {
        const b3d = data?.build3d;
        const v3d = data?.validation3d;
        const rawDims = extractBboxArrayMm(b3d, v3d) || [V.size.x, V.size.z, V.size.y];
        const dims = Array.isArray(rawDims) ? rawDims.map((v) => +(+v).toFixed(2)) : [V.size.x, V.size.z, V.size.y].map((v) => +v.toFixed(2));
        buildDims(solidBox, dims, getViewMeasurementsData());
        V.dims.visible = dimsOn;
      }

      setView(state.currentView || "iso");
    },
    undefined,
    (err) => {
      console.error("GLB load error:", err);
      toast("Failed to load 3D mesh in viewport. Try clicking 'Convert with DrawTo3D'.", true);
    }
  );
}

function renderInspection3dPanel(data) {
  if (!data) return;
  insp3dState.data = data;
  const spec = data.feature_spec || {};
  const pc = spec.part_classification || {};
  const b3d = data.build3d || {};
  const v3d = data.validation3d || {};

  if ($("#insp3dClassBadge")) {
    const confPct = pc.confidence != null ? Math.round(pc.confidence * 100) + "%" : "";
    $("#insp3dClassBadge").textContent = `${spec.part_class || "PART"} ${confPct}`.trim();
    $("#insp3dClassBadge").className = `badge ${pc.needs_review ? "warn" : "ok"}`;
  }
  if ($("#inspPartClassText")) {
    $("#inspPartClassText").textContent = `Units: ${spec.unit || "mm"} | Backend: ${b3d.backend || "none"}`;
  }

  const chks = (v3d.checks || []).filter((c) => c.passed === true).map((c) => {
    return `<div style="margin:3px 0;color:#16a34a"><b>&#10003; ${esc(c.check)}:</b> ${esc(c.message)}</div>`;
  }).join("");
  if ($("#insp3dValidationList")) {
    $("#insp3dValidationList").innerHTML = chks || "Validation completed.";
  }

  const feats = spec.features || [];
  if ($("#inspFeatureEditorWrap")) $("#inspFeatureEditorWrap").hidden = feats.length === 0;
  if ($("#inspFeatureTbl tbody")) {
    $("#inspFeatureTbl tbody").innerHTML = feats.map((f, i) => {
      const p1 = f.diameter != null ? `Ø${f.diameter}` : (f.major_diameter != null ? `${f.designation || ("M" + f.major_diameter)}` : (f.across_flats != null ? `${f.across_flats} A/F` : (f.module != null ? `m=${f.module} (z=${f.teeth ?? "-"})` : (f.size != null ? `${f.size}` : (f.radius != null ? `R${f.radius}` : "-")))));
      const p2 = f.length != null ? `${f.length}` : (f.depth != null ? `Depth ${f.depth}` : (f.pitch != null ? `Pitch ${f.pitch}` : "-"));
      const p3 = f.width != null ? `${f.width}` : (f.thickness != null ? `${f.thickness}` : "-");
      const featureRef = esc(f.id || `feature_${String(i + 1).padStart(3, "0")}`);
      const EDITABLE_NUM_KEYS = ["diameter", "major_diameter", "pitch", "tap_drill_diameter", "outer_diameter", "start_diameter", "end_diameter", "groove_diameter", "across_flats", "module", "teeth", "pressure_angle", "length", "width", "thickness", "depth", "height", "radius", "size", "angle", "start_angle", "span_angle", "hole_count", "pcd_diameter", "spacing", "z_center", "axial_offset", "z_offset"];
      const editableFields = Object.entries(f)
        .filter(([key, value]) => EDITABLE_NUM_KEYS.includes(key) && ((typeof value === "number" && Number.isFinite(value)) || (value == null && f.type === "countersink" && ["angle"].includes(key))))
        .map(([key, value]) => {
          const shownValue = value == null ? "" : String(value);
          return `<label class="hint" style="display:inline-flex;align-items:center;gap:4px;margin:2px 8px 2px 0">${esc(key.replaceAll("_", " "))}<input type="number" step="any" data-feature-ref="${featureRef}" data-field="${esc(key)}" data-default="${esc(shownValue)}" value="${esc(shownValue)}" style="width:90px" /></label>`;
        });
      ["position", "center"].forEach((arrayField) => {
        const point = f[arrayField];
        if (Array.isArray(point) && point.length >= 2 && point.slice(0, 2).every((value) => typeof value === "number" && Number.isFinite(value))) {
          ["X", "Y"].forEach((axis, coordinate) => editableFields.push(`<label class="hint" style="display:inline-flex;align-items:center;gap:4px;margin:2px 8px 2px 0">${esc(arrayField)} ${axis}<input type="number" step="any" data-feature-ref="${featureRef}" data-field="${arrayField}.${coordinate}" data-default="${point[coordinate]}" value="${point[coordinate]}" style="width:90px" /></label>`));
        }
      });
      return `<tr data-fidx="${i}" data-feature-ref="${featureRef}">
        <td><b>${esc(f.type)}</b></td>
        <td>${esc(p1)}</td>
        <td>${esc(p2)}</td>
        <td>${esc(p3)}</td>
        <td>${esc(f.qty ?? 1)}</td>
        <td>${editableFields.join("") || "<span class=\"hint\">No editable dimensions detected</span>"}</td>
      </tr>`;
    }).join("");
    $$("#inspFeatureTbl input[data-feature-ref]").forEach((input) => {
      input.addEventListener("input", () => {
        const dirty = $$("#inspFeatureTbl input[data-feature-ref]").some((item) => item.value !== item.dataset.default);
        const save = $("#inspRebuildFeaturesBtn");
        if (save) {
          save.hidden = !dirty;
          save.textContent = dirty ? "✓ Rebuild 3D with edits" : "✓ Rebuild 3D";
        }
      });
    });
    const save = $("#inspRebuildFeaturesBtn");
    if (save) { save.hidden = true; save.textContent = "✓ Rebuild 3D"; }
  }

  const urls = data.urls || {};
  const setDlLink = (sel, href, ok) => {
    const el = $(sel);
    if (!el) return;
    el.href = ok && href ? href : "#";
    el.classList.toggle("disabled", !ok || !href);
    el.style.pointerEvents = ok && href ? "" : "none";
    el.style.opacity = ok && href ? "" : "0.45";
  };
  setDlLink("#dlInsp3dStep", urls.step, Boolean(b3d.step_path));
  setDlLink("#dlInsp3dStl", urls.stl, Boolean(b3d.stl_path));
  setDlLink("#dlInsp3dSource", urls.cad_source, Boolean(data.cad_program?.program_path));
  setDlLink("#dlInsp3dParams", urls.cad_params, Boolean(data.cad_program?.parameters_path));
  setDlLink("#dlInsp3dFeatures", urls.cad_features, Boolean(data.cad_program?.feature_spec_path));
  setDlLink("#dlInsp3dXlsx", urls.xlsx, true);
  setDlLink("#dlInsp3dPdf", urls.pdf, true);

  const rep = v3d.reprojection || {};
  if ($("#inspReprojWrap")) {
    const showOv = Boolean(rep.overlay_path && urls.reprojection);
    $("#inspReprojWrap").hidden = !showOv;
    if (showOv && $("#inspReprojImg")) $("#inspReprojImg").src = urls.reprojection;
    if ($("#inspReprojScoreBadge")) {
      $("#inspReprojScoreBadge").textContent = rep.match_score != null ? `Match: ${Math.round(rep.match_score * 100)}%` : "Overlay";
    }
  }
  if (typeof window.renderDrawTo3DPanel === "function") {
    window.renderDrawTo3DPanel(data);
  }
}

window.__onDrawTo3DRebuild = (data) => {
  if (!data) return;
  insp3dState.projectId = data.project_id || state.project?.id;
  renderInspection3dPanel(data);
  updateMeas3dBanner(data);
  if (data.validation3d?.glb_path && data.urls?.glb) {
    insp3dState.preferTableModel = true;
    syncModelInfoFromInspection3d(data);
    renderBelowViewMeasurements(state.currentView);
    loadGlbUrlIntoViewer(data.urls.glb, data);
  }
};
window.toast = toast;

const _build3dInFlight = new Map();

async function runInspectionBuild3d(refresh = false, loadViewer = true) {
  const p = state.project;
  if (!p) return null;
  if (!refresh && insp3dState.projectId === p.id && insp3dState.data?.build3d) {
    const cached = insp3dState.data;
    if (loadViewer && cached.validation3d?.glb_path && cached.urls?.glb) {
      insp3dState.preferTableModel = true;
      syncModelInfoFromInspection3d(cached);
      renderBelowViewMeasurements(state.currentView);
      loadGlbUrlIntoViewer(cached.urls.glb, cached);
    }
    return cached;
  }
  const key = p.id;
  if (!refresh && _build3dInFlight.has(key)) {
    return _build3dInFlight.get(key);
  }
  const promise = (async () => {
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/build3d${refresh ? "?refresh=true" : ""}`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      insp3dState.projectId = p.id;
      renderInspection3dPanel(data);
      updateMeas3dBanner(data);
      if (loadViewer && data.validation3d?.glb_path && data.urls?.glb) {
        insp3dState.preferTableModel = true;
        syncModelInfoFromInspection3d(data);
        renderBelowViewMeasurements(state.currentView);
        loadGlbUrlIntoViewer(data.urls.glb, data);
      }
      return data;
    } catch (e) {
      toast("DrawTo3D build failed: " + (e.message || e), true);
      return null;
    } finally {
      _build3dInFlight.delete(key);
    }
  })();
  if (!refresh) _build3dInFlight.set(key, promise);
  return promise;
}

if ($("#inspBuild3dBtn")) $("#inspBuild3dBtn").onclick = () => runInspectionBuild3d(true, true);
async function saveInspectionFeatureEdits() {
  const p = state.project;
  if (!p) return;
  const answers = [];
  let invalid = false;
  $$("#inspFeatureTbl tbody tr[data-feature-ref]").forEach((row) => {
    const inputs = [...row.querySelectorAll("input[data-field]")];
    const changed = inputs.filter((input) => input.value !== input.dataset.default);
    if (!changed.length) return;
    const values = {};
    const pointInputs = inputs.filter((input) => /^(position|center)\./.test(input.dataset.field));
    if (pointInputs.some((input) => input.value.trim() === "" || !Number.isFinite(Number(input.value)))) {
      toast("Enter valid X and Y coordinates for this feature.", true);
      invalid = true;
      return;
    }
    for (const fieldName of ["position", "center"]) {
      const coordinates = pointInputs.filter((input) => input.dataset.field.startsWith(`${fieldName}.`));
      if (coordinates.some((input) => changed.includes(input))) {
        values[fieldName] = coordinates
          .sort((a, b) => Number(a.dataset.field.split(".")[1]) - Number(b.dataset.field.split(".")[1]))
          .map((input) => Number(input.value));
      }
    }
    for (const input of changed) {
      if (/^(position|center)\./.test(input.dataset.field)) continue;
      if (input.value.trim() === "" || !Number.isFinite(Number(input.value))) {
        toast(`Enter a valid number for ${input.dataset.field}.`, true);
        input.focus();
        invalid = true;
        return;
      }
      values[input.dataset.field] = Number(input.value);
    }
    answers.push({ feature_ref: row.dataset.featureRef, values });
  });
  if (invalid || !answers.length) return;
  const button = $("#inspRebuildFeaturesBtn");
  const prevLabel = button ? button.textContent : "";
  if (button) { button.disabled = true; button.textContent = "Rebuilding…"; }
  let rebuildOk = false;
  try {
    const response = await fetch(`/api/inspection/projects/${p.id}/feature-tree/answers`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answers }),
    });
    if (!response.ok) throw new Error(await response.text());
    const data = await response.json();
    rebuildOk = true;
    insp3dState.projectId = p.id;
    renderInspection3dPanel(data);
    updateMeas3dBanner(data);
    if (data.validation3d?.glb_path && data.urls?.glb) {
      insp3dState.preferTableModel = true;
      syncModelInfoFromInspection3d(data);
      loadGlbUrlIntoViewer(data.urls.glb, data);
    }
    toast("Updated the CAD dimensions and rebuilt the model.");
  } catch (error) {
    toast("Could not rebuild the edited CAD model: " + (error.message || error), true);
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = prevLabel || "Rebuild CAD Model";
      if (rebuildOk) button.hidden = true;
    }
  }
}
if ($("#inspRebuildFeaturesBtn")) $("#inspRebuildFeaturesBtn").onclick = saveInspectionFeatureEdits;

function fmtIsoTable(isoTbl) {
  if (!isoTbl) return "";
  if (Array.isArray(isoTbl)) {
    return isoTbl.map((it) => (it && typeof it === "object" ? `${it.range || ""}: ${it.tolerance || ""}` : String(it))).filter(Boolean).join(" | ");
  }
  if (typeof isoTbl === "object") {
    return Object.entries(isoTbl).map(([k, v]) => `${k}: ${v}`).join(" | ");
  }
  return String(isoTbl);
}

function getViewMeasurementsData() {
  const notesInfo = inspState.data?.title_block || state.project?.analysis?.notes_info || {};
  if (inspState.projectId === state.project?.id && inspState.rows?.length) {
    const b3d = insp3dState.data?.build3d || {};
    const spec = insp3dState.data?.feature_spec || {};
    const bbox = extractBboxArrayMm(b3d, insp3dState.data?.validation3d) || [];
    const u = spec.unit || inspState.data?.title_block?.units || "mm";
    const holes = (spec.features || []).filter((f) => ["hole", "through_hole", "hole_pattern", "tapped_hole", "counterbore", "countersink", "slot", "keyway", "groove", "hex_socket", "cross_hole"].includes(f.type)).reduce((s, f) => s + Number(f.qty || f.hole_count || 1), 0);
    const vMode = $("#inspValueMode")?.value || spec.value_mode || inspState.data?.settings?.value_mode || "nominal";
    const rows = inspState.rows
      .filter((r) => r.category !== "datum" && r.category !== "note")
      .map((r) => {
        const mn = r.min, mx = r.max, nom = r.nominal;
        const rType = String(r.type || "dim").toLowerCase();
        const isGdt = rType.includes("gdt") || /^[⌖⊕⊥//▱↗◎⊙≡⌓⌒]/.test(String(r.characteristic || "").trim());
        const isSurf = rType.includes("surface") || rType.includes("roughness") || /\bRa\b/i.test(String(r.characteristic || ""));
        let used = nom;
        if (vMode === "min" && mn != null) used = mn;
        else if (vMode === "max" && mx != null) used = mx;
        else if (vMode === "mean" && mn != null && mx != null) used = +((mn + mx) / 2).toFixed(4);
        const numVal = (used != null && used !== "" && !Number.isNaN(Number(used))) ? Number(used) : null;
        let displayVal = `${used ?? "-"} ${r.unit || u}`;
        if (isGdt) {
          displayVal = (numVal != null && numVal > 0) ? `${numVal} ${r.unit || u}` : (r.characteristic || "-");
        } else if (isSurf && numVal != null && numVal > 0) {
          displayVal = `Ra ${numVal}`;
        }
        return {
          feature: r.characteristic || r.type || "-",
          category: `${r.type || "dim"} (${vMode})`,
          value: displayVal,
          point_value: (numVal != null && (!isGdt || numVal > 0)) ? numVal.toFixed(3) : "-",
          numeric_val: (isGdt || isSurf) ? null : numVal,
          is_gdt: isGdt,
          is_surface_finish: isSurf,
          location: r.view || "Sheet",
          notes: `Nom: ${nom ?? "-"} | Tol+: ${r.tol_plus ?? "-"} | Tol-: ${r.tol_minus ?? "-"} | Min: ${mn ?? "-"} | Max: ${mx ?? "-"}`,
        };
      });
    return {
      unit: u,
      notes_info: notesInfo,
      summary: {
        width_x: bbox[0] != null ? `${Number(bbox[0]).toFixed(2)} ${u}` : "-",
        depth_y: bbox[1] != null ? `${Number(bbox[1]).toFixed(2)} ${u}` : "-",
        height_z: bbox[2] != null ? `${Number(bbox[2]).toFixed(2)} ${u}` : "-",
        hole_count: holes,
      },
      views: { front: rows, top: rows, side: rows, back: rows, iso: rows },
      all_features: rows,
    };
  }
  // Minimal fallback from extracted drawing dimensions (never legacy autobuild pixel estimates)
  const u = notesInfo.units || state.project?.analysis?.unit_note || "mm";
  const rows = [];
  (state.project?.dimensions || []).forEach((d) => {
    if (d.value != null) {
      rows.push({
        feature: d.name,
        category: d.is_point_value ? "Precise Measurement Value" : d.inside_drawing ? "Internal Dimension" : "Dimension",
        value: `${d.value} ${d.unit !== "unspecified" ? d.unit : u}`,
        point_value: Number(d.value).toFixed(3),
        location: d.inside_drawing ? "Internal Dimension" : "Extension Callout",
        notes: d.original_text || "",
      });
    }
  });
  return {
    unit: u,
    notes_info: notesInfo,
    summary: { width_x: "-", depth_y: "-", height_z: "-", hole_count: 0 },
    views: { front: rows, top: rows, side: rows, back: rows, iso: rows },
    all_features: rows,
  };
}

function renderBelowViewMeasurements(viewKey = state.currentView || "iso") {
  const vm = getViewMeasurementsData();
  const meta = VIEW_LABELS[viewKey] || VIEW_LABELS.iso;
  $("#activeViewBadge").textContent = meta.badge;
  $("#belowViewTitle").innerHTML = `&#128208; ${esc(meta.title)}`;
  $("#belowViewSub").textContent = meta.sub;
  $("#belowViewUnitBadge").textContent = `Unit: ${vm.unit || "mm"}`;

  const sum = vm.summary || {};
  $("#viewSummaryBoxes").innerHTML = `
    <div class="vs-box"><span>Width / Length (X)</span><b>${esc(sum.width_x || "-")}</b><small>Horizontal Span</small></div>
    <div class="vs-box"><span>Depth / Width (Y)</span><b>${esc(sum.depth_y || "-")}</b><small>Front-to-Back Span</small></div>
    <div class="vs-box green"><span>Height / Thickness (Z)</span><b>${esc(sum.height_z || "-")}</b><small>Vertical Thickness</small></div>
    <div class="vs-box green"><span>Holes &amp; Cutouts</span><b>${esc(sum.hole_count ?? 0)}</b><small>Detected Features</small></div>
  `;

  const rows = (vm.views?.[viewKey] || vm.all_features || []);
  const fmtCat = (s) => String(s || "").replace(/Point Value \(Decimal\)|Point Value/gi, "Precise Value").replace(/Inside Drawing/gi, "Internal Dimension");
  const fmtLoc = (s) => String(s || "").replace(/Inside Drawing Geometry|Inside Drawing/gi, "Internal Dimension").replace(/point value/gi, "Precise Value");
  $("#viewMeasureTbl tbody").innerHTML = rows.map((r, i) => `
    <tr>
      <td><b>${i + 1}</b></td>
      <td><b>${esc(r.feature)}</b></td>
      <td><span class="badge pt">${esc(fmtCat(r.category))}</span></td>
      <td><b>${esc(r.value)}</b></td>
      <td class="pt-col">${esc(r.point_value)}</td>
      <td>${esc(fmtLoc(r.location))}</td>
      <td class="hint">${esc(r.notes)}</td>
    </tr>
  `).join("") || `<tr><td colspan="7" class="hint" style="padding:16px">Generate the 3D model to view all measurements.</td></tr>`;
}

async function renderPreview() {
  const p = state.project;
  if (!p) {
    initViewer();
    clearViewer();
    if ($("#modelInfo")) $("#modelInfo").innerHTML = "Upload a drawing first.";
    if ($("#checks")) $("#checks").innerHTML = "";
    renderBelowViewMeasurements(state.currentView);
    return;
  }
  let insp3d = insp3dState.projectId === p.id && insp3dState.data ? insp3dState.data : null;
  if (!insp3d || !insp3d.build3d) {
    insp3d = await runInspectionBuild3d(false, false);
  }
  // Do NOT block the 3D Model tab on the Ballooning/OCR pipeline; use DrawTo3D sheet image directly.
  const mini = $("#miniDrawImg");
  if (mini) {
    mini.onerror = () => {
      mini.onerror = null;
      mini.src = `${API}/projects/${p.id}/file/preview`;
    };
    mini.src = `/api/inspection/projects/${p.id}/drawto3d/sheet-image`;
  }
  insp3dState.preferTableModel = true;
  const canUseTableGlb = Boolean(insp3d?.build3d?.ok && insp3d?.validation3d?.glb_path && insp3d?.urls?.glb);
  if (canUseTableGlb) {
    initViewer();
    syncModelInfoFromInspection3d(insp3d);
    renderBelowViewMeasurements(state.currentView);
    loadGlbUrlIntoViewer(insp3d.urls.glb, insp3d);
    return;
  }
  initViewer();
  clearViewer();
  const spec = insp3d?.feature_spec || {};
  const b3d = insp3d?.build3d || {};
  const reason =
    (b3d.build_warnings || spec.build_warnings || [])[0] ||
    "Add or confirm Characteristic, Unit, Nominal, Tol+, Tol-, and Min values in Editable Characteristics & 3D Build Values Table.";
  if ($("#modelInfo")) {
    $("#modelInfo").innerHTML = `
      <div class="alert bad" style="border-left:4px solid #dc2626;background:#fef2f2;color:#991b1b;padding:12px 14px;border-radius:6px;margin-bottom:8px">
        <b>&#9888; 3D Model Not Built From Table Yet:</b><br/>${esc(reason)}
        <div class="hint" style="margin-top:6px;color:#7f1d1d">Edit <b>Editable Characteristics &amp; 3D Build Values Table</b> in Manufacturing Feasibility Study — the 3D solid builds automatically from those table values.</div>
        <div style="margin-top:8px"><button type="button" class="btn primary sm" data-go="3">&#128207; Edit Table Values &rarr;</button></div>
      </div>
    `;
  }
  if ($("#checks")) {
    const chks = insp3d?.validation3d?.checks || [];
    $("#checks").innerHTML = chks
      .map((c) => `<li><span class="${c.passed === false ? "f" : "p"}">${c.passed === false ? "&#10007;" : "&#10003;"}</span><span>${esc(c.check)}<div class="hint">${esc(c.message)}</div></span></li>`)
      .join("");
  }
  renderBelowViewMeasurements(state.currentView);
}

/* ---------- 5c. Downloadable Complete Inspection Report & Single-View Report ---------- */
function loadImg(src) {
  return new Promise((resolve) => {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = src;
  });
}

function captureViewportSnapshot(viewName) {
  initViewer();
  setView(viewName);
  V.renderer.render(V.scene, V.cam);
  drawTriad(V.cam);

  // Composite WebGL canvas + CAD gradient background + Triad onto a clean snapshot canvas
  const w = V.renderer.domElement.width || 800;
  const h = V.renderer.domElement.height || 540;
  const snap = document.createElement("canvas");
  snap.width = w;
  snap.height = h;
  const g = snap.getContext("2d");

  const grad = g.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#e2e8f0");
  grad.addColorStop(0.52, "#d5dde8");
  grad.addColorStop(1, "#c4cddb");
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);

  g.drawImage(V.renderer.domElement, 0, 0, w, h);
  const triad = $("#triadCanvas");
  if (triad) {
    g.drawImage(triad, w - 120, h - 120, 105, 105);
  }
  return snap.toDataURL("image/png");
}

async function downloadCurrentViewImage() {
  if (!state.project) return toast("Upload a drawing first.", true);
  const vKey = state.currentView || "front";
  const snapUrl = captureViewportSnapshot(vKey);
  const snapIm = await loadImg(snapUrl);
  const logoIm = await loadImg("/static/nanvi_logo.png");
  const vm = getViewMeasurementsData();
  const rows = vm.views?.[vKey] || vm.all_features || [];
  const meta = VIEW_LABELS[vKey] || VIEW_LABELS.front;

  const W = 1400;
  const rowH = 44;
  const H = 920 + Math.max(rows.length, 1) * rowH + 80;
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const g = cv.getContext("2d");

  g.fillStyle = "#f8fafc";
  g.fillRect(0, 0, W, H);

  // Top Header Bar
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, 96);
  g.fillStyle = "#0c6980";
  g.fillRect(0, 92, W, 4);
  if (logoIm) g.drawImage(logoIm, 32, 16, 165, 63);
  g.fillStyle = "#0c6980";
  g.font = "bold 26px Segoe UI, Arial, sans-serif";
  g.fillText(`NANVI 3D VIEW REPORT — ${meta.badge}`, 230, 44);
  g.fillStyle = "#475569";
  g.font = "16px Segoe UI, Arial, sans-serif";
  g.fillText(`Drawing: ${state.project.drawing_name}   |   Unit: ${vm.unit}   |   Width: ${vm.summary.width_x}   |   Depth: ${vm.summary.depth_y}   |   Height: ${vm.summary.height_z}`, 230, 74);

  // 3D Image Frame
  if (snapIm) {
    g.fillStyle = "#ffffff";
    g.strokeStyle = "#cbd5e1";
    g.lineWidth = 2;
    g.fillRect(32, 116, W - 64, 660);
    g.strokeRect(32, 116, W - 64, 660);
    g.drawImage(snapIm, 44, 128, W - 88, 636);
  }

  // Table Title Below Image
  let y = 810;
  g.fillStyle = "#0c6980";
  g.font = "bold 22px Segoe UI, Arial, sans-serif";
  g.fillText(`${meta.badge} MEASUREMENTS TABLE (DIMENSIONS, HOLES & PRECISE MEASUREMENT VALUES)`, 32, y);
  y += 18;

  // Table Header
  const cols = [
    [32, 55, "#"],
    [87, 340, "Feature / Dimension"],
    [427, 170, "Category"],
    [597, 230, "Measurement Value"],
    [827, 200, "Precise Value"],
    [1027, 340, "Location / Notes"],
  ];
  g.fillStyle = "#0c6980";
  g.fillRect(32, y, W - 64, 42);
  g.fillStyle = "#ffffff";
  g.font = "bold 15px Segoe UI, Arial, sans-serif";
  cols.forEach(([cx, , title]) => g.fillText(title, cx + 10, y + 27));
  y += 42;

  rows.forEach((r, idx) => {
    g.fillStyle = idx % 2 === 0 ? "#ffffff" : "#f1f5f9";
    g.fillRect(32, y, W - 64, rowH);
    g.strokeStyle = "#e2e8f0";
    g.strokeRect(32, y, W - 64, rowH);
    g.fillStyle = "#0f172a";
    g.font = "bold 15px Segoe UI, Arial, sans-serif";
    g.fillText(String(idx + 1), 42, y + 28);
    g.fillText(String(r.feature || "").slice(0, 38), 97, y + 28);
    g.font = "14px Segoe UI, Arial, sans-serif";
    g.fillStyle = "#0369a1";
    g.fillText(String(r.category || "").slice(0, 22), 437, y + 28);
    g.fillStyle = "#15803d";
    g.font = "bold 16px Segoe UI, Arial, sans-serif";
    g.fillText(String(r.value || "").slice(0, 26), 607, y + 28);
    g.fillStyle = "#0c6980";
    g.font = "bold 15px Consolas, monospace";
    g.fillText(String(r.point_value || "").slice(0, 22), 837, y + 28);
    g.fillStyle = "#475569";
    g.font = "14px Segoe UI, Arial, sans-serif";
    g.fillText(`${r.location || ""} ${r.notes ? "— " + r.notes : ""}`.slice(0, 44), 1037, y + 28);
    y += rowH;
  });

  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png");
  a.download = `${(state.project.drawing_name || "drawing").replace(/\.[^.]+$/, "")}_${vKey.toUpperCase()}_3D_Report.png`;
  a.click();
  toast(`Downloaded ${meta.badge} 3D Image & Measurement Table!`);
}

async function downloadAllSidesReportImage() {
  if (!state.project) return toast("Upload a drawing first.", true);
  if (state.step !== 4) go(4);
  await new Promise((r) => setTimeout(r, 250));

  const prevView = state.currentView || "iso";
  const viewOrder = [
    ["front", "FRONT VIEW (Width X & Height Z)"],
    ["top", "TOP VIEW (Length X, Width Y & Holes)"],
    ["side", "SIDE VIEW (Depth Y & Height Z)"],
    ["iso", "3D ISOMETRIC VIEW (All Features & PMI)"],
  ];
  const snaps = {};
  for (const [vk] of viewOrder) {
    snaps[vk] = await loadImg(captureViewportSnapshot(vk));
  }
  setView(prevView);

  const logoIm = await loadImg("/static/nanvi_logo.png");
  const vm = getViewMeasurementsData();
  const ni = vm.notes_info || state.project?.analysis?.notes_info || {};
  const allRows = vm.all_features || [];

  const W = 2000;
  const rowH = 52;
  const H = 1360 + Math.max(allRows.length, 1) * rowH + 100;
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const g = cv.getContext("2d");

  g.fillStyle = "#f1f5f9";
  g.fillRect(0, 0, W, H);

  // Header Banner
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, 110);
  g.fillStyle = "#0c6980";
  g.fillRect(0, 104, W, 6);
  if (logoIm) g.drawImage(logoIm, 36, 18, 185, 70);

  g.fillStyle = "#0c6980";
  g.font = "bold 30px Segoe UI, Arial, sans-serif";
  g.fillText("NANVI AI — COMPLETE INSPECTION REPORT & 3D MODEL DATA", 250, 48);
  g.fillStyle = "#334155";
  g.font = "bold 18px Segoe UI, Arial, sans-serif";
  g.fillText(
    `Drawing: ${state.project.drawing_name}${ni.drawing_no ? " (DWG NO: " + ni.drawing_no + ")" : ""}   |   Unit: ${vm.unit}   |   Overall (X × Y × Z): ${vm.summary.width_x} × ${vm.summary.depth_y} × ${vm.summary.height_z}   |   Holes/Bores: ${vm.summary.hole_count}`,
    250,
    84
  );

  // Engineering Notes, Material & General Tolerances Strip
  const matText = ni.material || (allRows.find((r) => /material/i.test(r.feature))?.value) || "Per Drawing Specification";
  const mechText = (ni.mechanical_properties || []).join(" | ");
  const rawTol = ni.tolerance_standard || (allRows.find((r) => /tolerance/i.test(r.feature))?.point_value) || "ISO 2768-mK";
  const tolText = String(rawTol).split("(")[0].trim() || "ISO 2768-mK";
  const isoRanges = fmtIsoTable(ni.iso_tolerance_table) || "0.5–6: ±0.1 mm | 6–30: ±0.2 mm | 30–120: ±0.3 mm | Angles: ±1.0°";

  g.fillStyle = "#ffffff";
  g.strokeStyle = "#0c6980";
  g.lineWidth = 2;
  g.fillRect(36, 122, W - 72, 66);
  g.strokeRect(36, 122, W - 72, 66);
  g.fillStyle = "#0f172a";
  g.font = "bold 16px Segoe UI, Arial, sans-serif";
  g.fillText(`Material (Note 1): ${matText}${mechText ? "   —   " + mechText : ""}`, 52, 148);
  g.fillStyle = "#0c6980";
  g.font = "bold 15px Segoe UI, Arial, sans-serif";
  g.fillText(`Primary General Tolerances (Note 2): ${tolText}   (${isoRanges})`, 52, 174);

  // 2x2 Grid of All 4 Sides (Front, Top, Side, Isometric) with their View Measurements underneath each image
  const cards = [
    { vk: "front", title: "1. FRONT VIEW 3D IMAGE", sub: `Width (X): ${vm.summary.width_x}   |   Height (Z): ${vm.summary.height_z}`, x: 36, y: 204 },
    { vk: "top", title: "2. TOP VIEW 3D IMAGE", sub: `Length (X): ${vm.summary.width_x}   |   Width (Y): ${vm.summary.depth_y}   |   Holes: ${vm.summary.hole_count}`, x: 1012, y: 204 },
    { vk: "side", title: "3. SIDE VIEW 3D IMAGE", sub: `Depth (Y): ${vm.summary.depth_y}   |   Height (Z): ${vm.summary.height_z}`, x: 36, y: 734 },
    { vk: "iso", title: "4. 3D ISOMETRIC PMI VIEW", sub: `Full 3D Solid (${vm.summary.width_x} × ${vm.summary.depth_y} × ${vm.summary.height_z})`, x: 1012, y: 734 },
  ];
  const cw = 952, ch = 508;
  cards.forEach((c) => {
    g.fillStyle = "#ffffff";
    g.strokeStyle = "#0c6980";
    g.lineWidth = 2;
    g.fillRect(c.x, c.y, cw, ch);
    g.strokeRect(c.x, c.y, cw, ch);

    // Card header bar
    g.fillStyle = "#0c6980";
    g.fillRect(c.x, c.y, cw, 40);
    g.fillStyle = "#ffffff";
    g.font = "bold 18px Segoe UI, Arial, sans-serif";
    g.fillText(c.title, c.x + 16, c.y + 27);

    // 3D Image
    if (snaps[c.vk]) {
      g.drawImage(snaps[c.vk], c.x + 10, c.y + 46, cw - 20, ch - 96);
    }

    // Below-image summary strip
    g.fillStyle = "#ecfccb";
    g.fillRect(c.x + 2, c.y + ch - 44, cw - 4, 42);
    g.fillStyle = "#1e293b";
    g.font = "bold 16px Segoe UI, Arial, sans-serif";
    g.fillText(c.sub, c.x + 16, c.y + ch - 17);
  });

  // Complete Measurement Table Below All Views
  let ty = 1285;
  g.fillStyle = "#0c6980";
  g.font = "bold 24px Segoe UI, Arial, sans-serif";
  g.fillText("COMPLETE MEASUREMENTS TABLE (DIMENSIONS, HOLES, RADII, MATERIAL & GENERAL TOLERANCES)", 36, ty);
  ty += 18;

  const cols = [
    [36, 55, "#"],
    [91, 380, "Feature / Part Dimension"],
    [471, 175, "Category"],
    [646, 480, "Measurement Value"],
    [1126, 250, "Precise Value"],
    [1376, 220, "Position / Location"],
    [1596, 368, "Details / Drawing Verification"],
  ];
  g.fillStyle = "#0c6980";
  g.fillRect(36, ty, W - 72, 46);
  g.fillStyle = "#ffffff";
  g.font = "bold 16px Segoe UI, Arial, sans-serif";
  cols.forEach(([cx, , title]) => g.fillText(title, cx + 10, ty + 29));
  ty += 46;

  allRows.forEach((r, idx) => {
    g.fillStyle = idx % 2 === 0 ? "#ffffff" : "#f8fafc";
    g.fillRect(36, ty, W - 72, rowH);
    g.strokeStyle = "#cbd5e1";
    g.lineWidth = 1;
    g.strokeRect(36, ty, W - 72, rowH);

    g.fillStyle = "#0f172a";
    g.font = "bold 15px Segoe UI, Arial, sans-serif";
    g.fillText(String(idx + 1), 46, ty + 32);
    g.fillText(String(r.feature || "").slice(0, 44), 101, ty + 32);

    g.fillStyle = "#0369a1";
    g.font = "bold 14px Segoe UI, Arial, sans-serif";
    g.fillText(String(r.category || "").slice(0, 22), 481, ty + 32);

    g.fillStyle = "#15803d";
    g.font = "bold 15px Segoe UI, Arial, sans-serif";
    g.fillText(String(r.value || "").slice(0, 56), 656, ty + 32);

    g.fillStyle = "#0c6980";
    g.font = "bold 14px Consolas, monospace";
    g.fillText(String(r.point_value || "").slice(0, 28), 1136, ty + 32);

    g.fillStyle = "#334155";
    g.font = "14px Segoe UI, Arial, sans-serif";
    g.fillText(String(r.location || "").slice(0, 26), 1386, ty + 32);
    g.fillText(String(r.notes || "").slice(0, 46), 1606, ty + 32);
    ty += rowH;
  });

  const a = document.createElement("a");
  a.href = cv.toDataURL("image/png");
  a.download = `${(state.project.drawing_name || "drawing").replace(/\.[^.]+$/, "")}_Complete_Inspection_Report.png`;
  a.click();
  toast("Downloaded Complete Inspection Report!");
}

async function printInspectionReport() {
  if (!state.project) return toast("Upload a drawing first.", true);
  if (state.step !== 4) go(4);
  await new Promise((r) => setTimeout(r, 200));
  const prevView = state.currentView || "iso";
  const snaps = {
    front: captureViewportSnapshot("front"),
    top: captureViewportSnapshot("top"),
    side: captureViewportSnapshot("side"),
    iso: captureViewportSnapshot("iso"),
  };
  setView(prevView);
  const vm = getViewMeasurementsData();
  const ni = vm.notes_info || state.project?.analysis?.notes_info || {};
  const allRows = vm.all_features || [];

  const matRow = allRows.find((r) => /material/i.test(r.feature));
  const tolRow = allRows.find((r) => /tolerance/i.test(r.feature));
  const finRow = allRows.find((r) => /finish|weight|projection/i.test(r.feature));

  const matSpec = ni.material || (matRow ? matRow.value : "Per Original Engineering Drawing");
  const mechProps = (ni.mechanical_properties && ni.mechanical_properties.length)
    ? ni.mechanical_properties.join(" | ")
    : (matRow ? matRow.notes : "Verified per Note 1");
  const rawTolStd = ni.tolerance_standard || (tolRow ? tolRow.point_value : "ISO 2768-mK");
  const tolStd = String(rawTolStd).split("(")[0].trim() || "ISO 2768-mK";
  const isoRanges = fmtIsoTable(ni.iso_tolerance_table)
    || (tolRow ? tolRow.value : "0.5–6: ±0.1 mm | 6–30: ±0.2 mm | 30–120: ±0.3 mm | Angles: ±1.0°");
  const finishNotes = (ni.edge_finish_notes && ni.edge_finish_notes.length)
    ? ni.edge_finish_notes.join(" | ")
    : (finRow ? finRow.value : "Third Angle Projection | Scale 1:1");

  const rowsHtml = allRows.map((r, i) => `
    <tr>
      <td style="text-align:center;font-weight:700">${i + 1}</td>
      <td><b>${esc(r.feature)}</b></td>
      <td><span class="cat-pill">${esc(r.category)}</span></td>
      <td><b>${esc(r.value)}</b></td>
      <td style="font-family:Consolas,monospace;font-weight:700;color:#0c6980">${esc(r.point_value)}</td>
      <td>${esc(r.location)}</td>
      <td>${esc(r.notes)}</td>
    </tr>
  `).join("");

  const win = window.open("", "_blank");
  if (!win) return toast("Allow pop-ups to print/save PDF report, or use Download Complete Inspection Report.", true);
  win.document.write(`<!doctype html><html><head><title>Nanvi Complete Inspection Report - ${esc(state.project.drawing_name)}</title>
    <style>
      @page { size: A4 portrait; margin: 10mm 11mm; }
      * { box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
      body { font: 11.5px/1.38 "Segoe UI", Arial, sans-serif; color: #0f172a; margin: 0; padding: 0; background: #ffffff; }
      .hdr { display: flex; align-items: center; justify-content: space-between; border-bottom: 3px solid #0c6980; padding-bottom: 8px; margin-bottom: 10px; }
      .hdr img { height: 44px; }
      .hdr-right { text-align: right; }
      .hdr-right h2 { margin: 0 0 3px 0; color: #0c6980; font-size: 16px; letter-spacing: 0.2px; }
      .hdr-meta { font-size: 11.5px; color: #1e293b; }
      .specs-box { width: 100%; border-collapse: collapse; margin-bottom: 10px; page-break-inside: avoid; break-inside: avoid; }
      .specs-box th { background: #0c6980; color: #ffffff; font-size: 11px; padding: 5px 8px; text-align: left; border: 1px solid #0c6980; }
      .specs-box td { background: #f8fafc; font-size: 11px; padding: 5px 8px; border: 1px solid #cbd5e1; vertical-align: top; }
      .views-tbl { width: 100%; border-collapse: separate; border-spacing: 8px; table-layout: fixed; margin: 0 0 10px 0; page-break-inside: avoid; break-inside: avoid; }
      .views-tbl td { width: 50%; vertical-align: top; padding: 0; }
      .vbox { border: 1.5px solid #0c6980; border-radius: 6px; overflow: hidden; background: #ffffff; page-break-inside: avoid; break-inside: avoid; }
      .vbox h4 { margin: 0; background: #0c6980; color: #fff; padding: 5px 10px; font-size: 12px; }
      .vbox img { width: 100%; height: 155px; object-fit: contain; background: #d5dde8; display: block; }
      .vbox .sub { background: #ecfccb; padding: 4px 10px; font-weight: 700; font-size: 11px; color: #1e293b; }
      .sec-title { color: #0c6980; margin: 8px 0 5px 0; font-size: 13.5px; font-weight: 700; border-bottom: 1.5px solid #0c6980; padding-bottom: 3px; page-break-after: avoid; break-after: avoid; }
      table.meas-tbl { width: 100%; border-collapse: collapse; page-break-inside: auto; }
      table.meas-tbl thead { display: table-header-group; }
      table.meas-tbl tbody { display: table-row-group; }
      table.meas-tbl tr { page-break-inside: avoid; break-inside: avoid; }
      table.meas-tbl th { background: #0c6980; color: #fff; padding: 5px 6px; text-align: left; font-size: 11px; border: 1px solid #0c6980; }
      table.meas-tbl td { border: 1px solid #cbd5e1; padding: 4.5px 6px; font-size: 11px; vertical-align: top; word-break: break-word; }
      table.meas-tbl tr:nth-child(even) { background: #f8fafc; }
      .cat-pill { display: inline-block; background: #e0f2fe; color: #0369a1; font-weight: 700; font-size: 10px; padding: 1px 5px; border-radius: 4px; }
      .footer-note { margin-top: 8px; padding-top: 6px; border-top: 1px solid #cbd5e1; font-size: 10.5px; color: #475569; display: flex; justify-content: space-between; page-break-inside: avoid; break-inside: avoid; }
    </style></head><body>
    <div class="hdr">
      <img src="${location.origin}/static/nanvi_logo.png"/>
      <div class="hdr-right">
        <h2>COMPLETE INSPECTION REPORT &amp; 3D MODEL DATA</h2>
        <div class="hdr-meta">
          <b>Drawing:</b> ${esc(state.project.drawing_name)} ${ni.drawing_no ? `(<b>DWG NO:</b> ${esc(ni.drawing_no)})` : ""} &nbsp;|&nbsp;
          <b>Unit:</b> ${esc(vm.unit)} &nbsp;|&nbsp;
          <b>Overall Size (X × Y × Z):</b> ${esc(vm.summary.width_x)} × ${esc(vm.summary.depth_y)} × ${esc(vm.summary.height_z)}
        </div>
      </div>
    </div>

    <table class="specs-box">
      <thead>
        <tr>
          <th style="width:28%">Material Specification (Note 1)</th>
          <th style="width:26%">Mechanical Properties</th>
          <th style="width:28%">General Tolerances (Primary: ${esc(tolStd)})</th>
          <th style="width:18%">Projection / Weight / Scale</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>${esc(matSpec)}</b></td>
          <td>${esc(mechProps)}</td>
          <td><b>${esc(tolStd)}</b><br/><span>${esc(isoRanges)}</span></td>
          <td>${esc(finishNotes)}</td>
        </tr>
      </tbody>
    </table>

    <table class="views-tbl">
      <tr>
        <td>
          <div class="vbox">
            <h4>1. FRONT VIEW 3D IMAGE</h4>
            <img src="${snaps.front}"/>
            <div class="sub">Width (X): ${esc(vm.summary.width_x)} | Height (Z): ${esc(vm.summary.height_z)}</div>
          </div>
        </td>
        <td>
          <div class="vbox">
            <h4>2. TOP VIEW 3D IMAGE</h4>
            <img src="${snaps.top}"/>
            <div class="sub">Length (X): ${esc(vm.summary.width_x)} | Width (Y): ${esc(vm.summary.depth_y)} | Holes/Bores: ${esc(vm.summary.hole_count)}</div>
          </div>
        </td>
      </tr>
      <tr>
        <td>
          <div class="vbox">
            <h4>3. SIDE VIEW 3D IMAGE</h4>
            <img src="${snaps.side}"/>
            <div class="sub">Depth (Y): ${esc(vm.summary.depth_y)} | Height (Z): ${esc(vm.summary.height_z)}</div>
          </div>
        </td>
        <td>
          <div class="vbox">
            <h4>4. 3D ISOMETRIC VIEW</h4>
            <img src="${snaps.iso}"/>
            <div class="sub">Complete 3D Solid (${esc(vm.summary.width_x)} × ${esc(vm.summary.depth_y)} × ${esc(vm.summary.height_z)})</div>
          </div>
        </td>
      </tr>
    </table>

    <div class="sec-title">COMPLETE MEASUREMENTS TABLE (DIMENSIONS, HOLES, TOLERANCES, MATERIAL &amp; PRECISE VALUES)</div>
    <table class="meas-tbl">
      <thead>
        <tr>
          <th style="width:4%">#</th>
          <th style="width:20%">Feature / Dimension</th>
          <th style="width:11%">Category</th>
          <th style="width:23%">Measurement Value</th>
          <th style="width:14%">Precise Value</th>
          <th style="width:12%">Location</th>
          <th style="width:16%">Verification / Details</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
    <div class="footer-note">
      <span><b>Extraction Status:</b> Extracted from Engineering Drawing (${esc(state.project.drawing_name)}) &mdash; verify flagged Needs Review items before release</span>
      <span><b>Total Features:</b> ${allRows.length} items</span>
    </div>
    <script>
      Promise.all(Array.from(document.images).map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; })))
        .then(() => setTimeout(() => window.print(), 250));
    </script>
  </body></html>`);
  win.document.close();
}

$("#dlReportImgBtn").onclick = downloadAllSidesReportImage;
$("#dlReportImgBtn2").onclick = downloadAllSidesReportImage;
$("#printReportBtn").onclick = printInspectionReport;
$("#printReportBtn2").onclick = printInspectionReport;
$("#snapCurrentViewBtn").onclick = downloadCurrentViewImage;

/* ---------- 6. Exports & Inspection BoC Review ---------- */
const inspState = {
  projectId: null,
  data: null,
  rows: [],
  deletedIds: [],
  imgMode: "overlay",
  canvasTool: "select",
  selectedRowId: null,
  popupRowId: null,
  pendingJumpRowId: null,
  pendingJumpBalloon: null,
  drag: null,
  dirty: false,
  _rebuildTimer: null,
};

async function loadInspectionReview(forceRefresh = false) {
  const p = state.project;
  if (!p) return;
  try {
    await fetchInspectionProjectCached(p.id, forceRefresh);
    renderInspectionReview();
  } catch (e) {
    toast("Inspection BoC review load failed: " + (e.message || e), true);
  }
}

function getInspCanvasScales() {
  const img = $("#inspReviewImg");
  const cv = $("#inspImgCanvas");
  if (!img || !cv) return { sx: 1, sy: 1 };
  const ds = inspState.data?.drawing_size || [];
  const natW = img.naturalWidth || ds[0] || cv.width || 1;
  const natH = img.naturalHeight || ds[1] || cv.height || 1;
  return { sx: cv.width / natW, sy: cv.height / natH };
}

function syncInspCanvasSize() {
  const img = $("#inspReviewImg");
  const cv = $("#inspImgCanvas");
  if (!img || !cv) return;
  const rect = img.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    cv.width = Math.round(rect.width);
    cv.height = Math.round(rect.height);
    drawInspCanvas();
  }
}

function drawInspCanvas() {
  const cv = $("#inspImgCanvas");
  if (!cv || !cv.width || !cv.height) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const { sx, sy } = getInspCanvasScales();
  const st = (inspState.data && inspState.data.settings) || {};
  const cDim = st.dim_color || "#1d4ed8";
  const cGdt = st.gdt_color || "#0f766e";
  const cRef = st.ref_color || "#475569";
  const cRev = st.review_color || "#dc2626";
  const bStyle = st.balloon_style || "outline_glow";

  for (const r of inspState.rows) {
    const isSel = Boolean(inspState.selectedRowId && r.id === inspState.selectedRowId);
    const rType = String(r.type || "").toLowerCase();
    const isRefOrNote = r.category !== "inspectable" || rType === "reference" || rType === "note" || rType === "datum";
    const isGdtOrSf = rType.startsWith("gdt") || rType === "surface_finish";
    const baseCol = r.needs_review ? cRev : (isRefOrNote ? cRef : (isGdtOrSf ? cGdt : cDim));
    const col = r.balloon_color || baseCol;
    for (const key of ["bbox", "balloon_bbox"]) {
      if (!isSel && inspState.imgMode !== "original") continue;
      const b = r[key];
      if (!Array.isArray(b) || b.length < 4) continue;
      const x = b[0] * sx, y = b[1] * sy, w = b[2] * sx, h = b[3] * sy;
      ctx.save();
      const strokePill = (rx, ry, rw, rh) => {
        const rad = Math.max(3, Math.min(rw, rh) / 2);
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
          ctx.roundRect(rx, ry, rw, rh, rad);
        } else {
          ctx.rect(rx, ry, rw, rh);
        }
      };
      if (isSel) {
        ctx.fillStyle = "rgba(37, 99, 235, 0.16)";
        ctx.strokeStyle = col;
        ctx.lineWidth = 3;
        if (key === "balloon_bbox") {
          strokePill(x - 3, y - 3, w + 6, h + 6);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.fillRect(x - 3, y - 3, w + 6, h + 6);
          ctx.strokeRect(x - 3, y - 3, w + 6, h + 6);
        }
      } else {
        ctx.strokeStyle = col;
        if (key === "balloon_bbox" && bStyle !== "solid") {
          ctx.globalAlpha = 0.35;
          ctx.lineWidth = 4;
          strokePill(x - 3, y - 3, w + 6, h + 6);
          ctx.stroke();
          ctx.globalAlpha = 0.92;
          ctx.lineWidth = 1.8;
          strokePill(x - 1, y - 1, w + 2, h + 2);
          ctx.stroke();
        } else {
          ctx.lineWidth = key === "balloon_bbox" ? 1.5 : 1;
          ctx.setLineDash(key === "balloon_bbox" ? [] : [4, 3]);
          ctx.globalAlpha = 0.72;
          if (key === "balloon_bbox") {
            strokePill(x, y, w, h);
            ctx.stroke();
          } else {
            ctx.strokeRect(x, y, w, h);
          }
        }
      }
      ctx.restore();
    }
  }

  const pendingList = Array.isArray(inspState.pendingBalloons) ? inspState.pendingBalloons : [];
  if (pendingList.length > 0) {
    ctx.save();
    pendingList.forEach((pend, idx) => {
      if (!Array.isArray(pend.bbox) || pend.bbox.length < 4) return;
      const pb = pend.bbox;
      const x = pb[0] * sx, y = pb[1] * sy, w = pb[2] * sx, h = pb[3] * sy;
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "#16a34a";
      ctx.fillStyle = "rgba(22, 163, 74, 0.16)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      const tag = pend.balloon ? `+${idx + 1} #${pend.balloon}` : `+${idx + 1}`;
      ctx.font = "bold 12px sans-serif";
      const tw = Math.max(22, ctx.measureText(tag).width + 8);
      ctx.fillStyle = "#16a34a";
      ctx.fillRect(x, Math.max(0, y - 18), tw, 18);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, x + (tw - ctx.measureText(tag).width) / 2, Math.max(13, y - 5));
    });
    ctx.restore();
  }

  if (Array.isArray(inspState.rescanQueue) && inspState.rescanQueue.length > 0) {
    ctx.save();
    inspState.rescanQueue.forEach((qb, idx) => {
      const x = qb[0] * sx, y = qb[1] * sy, w = qb[2] * sx, h = qb[3] * sy;
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "#7e22ce";
      ctx.fillStyle = "rgba(126, 34, 206, 0.14)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      const tag = String(idx + 1);
      ctx.font = "bold 12px sans-serif";
      const tw = Math.max(18, ctx.measureText(tag).width + 8);
      ctx.fillStyle = "#7e22ce";
      ctx.fillRect(x, Math.max(0, y - 18), tw, 18);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tag, x + (tw - ctx.measureText(tag).width) / 2, Math.max(13, y - 5));
    });
    ctx.restore();
  }

  if (inspState.drag) {
    const { x0, y0, x1, y1 } = inspState.drag;
    const rx = Math.min(x0, x1), ry = Math.min(y0, y1), rw = Math.abs(x1 - x0), rh = Math.abs(y1 - y0);
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = inspState.canvasTool === "move" ? "#2563eb" : "#9333ea";
    ctx.fillStyle = inspState.canvasTool === "move" ? "rgba(37, 99, 235, 0.16)" : "rgba(147, 51, 234, 0.16)";
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.restore();
  }
}

function getInspPopupAnchorBox(row) {
  if (!row) return null;
  const boxes = [row.bbox, row.balloon_bbox].filter((b) => Array.isArray(b) && b.length >= 4 && b[2] > 0 && b[3] > 0);
  if (!boxes.length) return null;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const b of boxes) {
    minX = Math.min(minX, b[0]);
    minY = Math.min(minY, b[1]);
    maxX = Math.max(maxX, b[0] + b[2]);
    maxY = Math.max(maxY, b[1] + b[3]);
  }
  return [minX, minY, maxX - minX, maxY - minY];
}

function getInspRowDisplayColor(r) {
  const st = (inspState.data && inspState.data.settings) || {};
  const rType = String(r.type || "").toLowerCase();
  const isRefOrNote = r.category !== "inspectable" || rType === "reference" || rType === "note" || rType === "datum";
  const isGdtOrSf = rType.startsWith("gdt") || rType === "surface_finish";
  const baseCol = r.needs_review
    ? (st.review_color || "#dc2626")
    : (isRefOrNote ? (st.ref_color || "#475569") : (isGdtOrSf ? (st.gdt_color || "#0f766e") : (st.dim_color || "#1d4ed8")));
  return r.balloon_color || baseCol;
}

function hideInspValuePopup() {
  inspState.popupRowId = null;
  const pop = $("#inspValuePopup");
  if (pop) pop.hidden = true;
}

function positionInspValuePopup() {
  const pop = $("#inspValuePopup");
  const pane = $("#inspImgPane");
  const stage = $("#inspCanvasStage");
  if (!pop || pop.hidden || !pane || !stage || !inspState.popupRowId) return;
  const row = inspState.rows.find((x) => x.id === inspState.popupRowId);
  const anchor = getInspPopupAnchorBox(row);
  if (!anchor) {
    hideInspValuePopup();
    return;
  }
  const { sx, sy } = getInspCanvasScales();
  const pRect = pane.getBoundingClientRect();
  const sRect = stage.getBoundingClientRect();
  const relLeft = (sRect.left - pRect.left) + pane.scrollLeft - pane.clientLeft;
  const relTop = (sRect.top - pRect.top) + pane.scrollTop - pane.clientTop;
  const ax = relLeft + anchor[0] * sx;
  const ay = relTop + anchor[1] * sy;
  const aw = anchor[2] * sx;
  const ah = anchor[3] * sy;

  const popW = pop.offsetWidth || 180;
  const popH = pop.offsetHeight || 64;
  const pad = 10;
  const gap = 10;

  const visLeft = pane.scrollLeft + pad;
  const visTop = pane.scrollTop + pad;
  const visRight = pane.scrollLeft + pane.clientWidth - pad;
  const visBottom = pane.scrollTop + pane.clientHeight - pad;

  let left = ax + (aw - popW) / 2;
  left = Math.max(visLeft, Math.min(left, Math.max(visLeft, visRight - popW)));

  let top = ay + ah + gap;
  let placement = "below";
  if (top + popH > visBottom) {
    const aboveTop = ay - popH - gap;
    if (aboveTop >= visTop) {
      top = aboveTop;
      placement = "above";
    } else {
      top = Math.max(visTop, Math.min(top, Math.max(visTop, visBottom - popH)));
    }
  }
  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(top)}px`;
  pop.dataset.placement = placement;
}

function showInspValuePopup(rowId) {
  const pop = $("#inspValuePopup");
  if (!pop) return;
  const r = rowId ? inspState.rows.find((x) => x.id === rowId) : null;
  if (!r) {
    hideInspValuePopup();
    return;
  }
  inspState.popupRowId = r.id;

  const balEl = $("#ivpBalloon");
  const revEl = $("#ivpReview");
  const valEl = $("#ivpValue");
  const metaEl = $("#ivpMeta");

  const balLabel = (r.balloon !== null && r.balloon !== undefined && String(r.balloon).trim() !== "")
    ? String(r.balloon).trim()
    : "-";
  if (balEl) {
    balEl.textContent = `Balloon #${balLabel}`;
    balEl.style.background = getInspRowDisplayColor(r);
  }
  if (revEl) revEl.hidden = !r.needs_review;

  const rawSpec = (r.specification != null && String(r.specification).trim() !== "")
    ? String(r.specification).trim()
    : (r.characteristic != null && String(r.characteristic).trim() !== "" ? String(r.characteristic).trim() : "");
  const fallbackVal = r.nominal != null
    ? `${r.nominal}${r.unit ? " " + r.unit : ""}`
    : "-";
  if (valEl) valEl.textContent = rawSpec || fallbackVal;

  if (metaEl) {
    const metaParts = [];
    if (r.min != null) metaParts.push(`Min: ${r.min}`);
    if (r.max != null) metaParts.push(`Max: ${r.max}`);
    if (metaParts.length) {
      metaEl.textContent = metaParts.join(" · ");
      metaEl.hidden = false;
    } else {
      metaEl.textContent = "";
      metaEl.hidden = true;
    }
  }

  pop.hidden = false;
  // Reset animation slightly on switch to a new balloon so feedback feels crisp
  pop.style.animation = "none";
  void pop.offsetWidth;
  pop.style.animation = "";
  positionInspValuePopup();
}

function updateSelectedCalloutBar(rowId) {
  const bar = $("#inspSelectedCalloutBar");
  const txt = $("#inspSelectedCalloutText");
  if (!bar || !txt) return;
  const r = rowId ? inspState.rows.find((x) => x.id === rowId) : null;
  if (!r) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  const parts = [
    `<b>Balloon #${esc(r.balloon ?? "-")}</b>`,
    r.type ? `<span>(${esc(r.type)})</span>` : "",
    `<span>Characteristic: <b>${esc(r.characteristic || "-")}</b></span>`,
    `<span>Unit: <b>${esc(r.unit || "-")}</b></span>`,
    r.nominal != null ? `<span>Nom: <b>${r.nominal}</b></span>` : "",
    r.tol_plus != null ? `<span>Tol+: <b>${r.tol_plus}</b></span>` : "",
    r.tol_minus != null ? `<span>Tol-: <b>${r.tol_minus}</b></span>` : "",
    r.min != null ? `<span>Min: <b>${r.min}</b></span>` : "",
    r.max != null ? `<span>Max: <b>${r.max}</b></span>` : "",
  ].filter(Boolean);
  txt.innerHTML = parts.join(" &middot; ");
  if ($("#inspSelBadgeShape")) $("#inspSelBadgeShape").value = r.badge_shape || "";
  if ($("#inspSelColor")) $("#inspSelColor").value = r.balloon_color || (inspState.data?.settings?.dim_color || "#1d4ed8");
}

async function applySelectedItemStyle(patch, okMsg) {
  const p = state.project;
  const r = inspState.selectedRowId ? inspState.rows.find((x) => x.id === inspState.selectedRowId) : null;
  if (!p || !r) return;
  try {
    const res = await fetch(`/api/inspection/projects/${p.id}/items/${encodeURIComponent(r.id)}/style`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    inspState.projectId = p.id;
    inspState.data = data;
    inspState.rows = (data.rows || []).map((row) => ({ ...row }));
    inspState.imgBust = Date.now();
    renderInspectionReview();
    if (okMsg) toast(okMsg);
  } catch (err) {
    toast("Failed to update selected balloon: " + (err.message || err), true);
  }
}
if ($("#inspSelBadgeShape")) {
  $("#inspSelBadgeShape").onchange = (e) => {
    const val = e.target.value || "";
    applySelectedItemStyle({ badge_shape: val }, val ? `Updated selected balloon shape to ${val}.` : "Reset selected balloon shape to default.");
  };
}
if ($("#inspSelColor")) {
  $("#inspSelColor").oninput = (e) => {
    const r = inspState.selectedRowId ? inspState.rows.find((x) => x.id === inspState.selectedRowId) : null;
    if (r) {
      r.balloon_color = e.target.value;
      drawInspCanvas();
    }
  };
  $("#inspSelColor").onchange = (e) => {
    applySelectedItemStyle({ balloon_color: e.target.value }, "Updated selected balloon color.");
  };
}
if ($("#inspSelColorReset")) {
  $("#inspSelColorReset").onclick = () => {
    applySelectedItemStyle({ balloon_color: "" }, "Reset selected balloon color to default.");
  };
}

function selectInspRow(rowId, scrollToRow = false) {
  inspState.selectedRowId = rowId;
  $$("#inspReviewTbl tbody tr[data-idx]").forEach((tr) => {
    const r = inspState.rows[+tr.dataset.idx];
    const match = Boolean(rowId && r && r.id === rowId);
    tr.classList.toggle("row-selected", match);
    if (match && scrollToRow) tr.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  updateSelectedCalloutBar(rowId);
  if (typeof syncCustomizePanelScope === "function") syncCustomizePanelScope(Boolean(rowId));
  drawInspCanvas();
}

function updateMeas3dBanner(stage3d) {
  const el = $("#meas3dStatusBanner");
  if (!el) return;
  const vMode = $("#inspValueMode")?.value || stage3d?.feature_spec?.value_mode || inspState.data?.settings?.value_mode || "nominal";
  const labelMap = { nominal: "Nominal", min: "Min", max: "Max", mean: "Mid-Tolerance Mean" };
  const label = labelMap[vMode] || vMode;
  if (!stage3d || !stage3d.build3d) {
    el.innerHTML = `3D Build Basis: <b>${esc(label)}</b> &mdash; edit <b>Characteristic</b>, <b>Unit</b>, <b>Nominal</b>, <b>Tol+</b>, <b>Tol-</b>, or <b>Min</b> above and click <b>Save Edits, Build 3D &amp; Update Reports</b>.`;
    return;
  }
  const b3d = stage3d.build3d;
  const spec = stage3d.feature_spec || {};
  if (b3d.ok) {
    const bboxArr = extractBboxArrayMm(b3d, stage3d.validation3d);
    const bbox = Array.isArray(bboxArr) ? bboxArr.map((v) => Number(v).toFixed(2)).join(" × ") : "-";
    el.innerHTML = `&#10004; <b>3D Model Built From Table [${esc(label)}]</b> (${esc(spec.part_class || "PART")}) &mdash; Bounding Box: <b>${esc(bbox)} mm</b> | Volume: <b>${b3d.volume_mm3 != null ? Number(b3d.volume_mm3).toFixed(2) : "-"}</b> mm&sup3;`;
  } else {
    const reason = (b3d.build_warnings || spec.build_warnings || [])[0] || "Check missing length/width/thickness/diameter values in the table.";
    el.innerHTML = `&#9888; <b>Table Saved</b> (Basis: <b>${esc(label)}</b>), but CAD reconstruction reported: ${esc(reason)}`;
  }
}

const _ADD_BALLOON_TYPES = [
  ["linear", "linear"],
  ["diameter", "diameter"],
  ["radius", "radius"],
  ["angle", "angle"],
  ["chamfer", "chamfer"],
  ["gdt:frame", "gdt"],
  ["surface_finish", "surface_finish"],
  ["reference", "reference"],
  ["note", "note"],
];

function _syncPendingBalloonsFromDom() {
  const listEl = $("#inspAddBalloonList");
  const arr = Array.isArray(inspState.pendingBalloons) ? inspState.pendingBalloons : [];
  if (!listEl || !arr.length) return;
  listEl.querySelectorAll("[data-pend-idx]").forEach((rowEl) => {
    const i = parseInt(rowEl.dataset.pendIdx || "-1", 10);
    if (i < 0 || i >= arr.length) return;
    const bInp = rowEl.querySelector(".pend-bal-num");
    const vInp = rowEl.querySelector(".pend-bal-val");
    const tSel = rowEl.querySelector(".pend-bal-type");
    if (bInp) arr[i].balloon = bInp.value.trim();
    if (vInp) arr[i].value = vInp.value.trim();
    if (tSel) arr[i].type = tSel.value;
  });
}

function _nextQueuedBalloonNumber() {
  let maxNum = inspState.rows.reduce((mx, r) => {
    const n = parseInt(String(r.balloon || ""), 10);
    return Number.isFinite(n) && n > mx ? n : mx;
  }, 0);
  for (const p of (inspState.pendingBalloons || [])) {
    const n = parseInt(String(p.balloon || ""), 10);
    if (Number.isFinite(n) && n > maxNum) maxNum = n;
  }
  return maxNum + 1;
}

function updateInspAddBalloonBar() {
  const bar = $("#inspAddBalloonBar");
  const title = $("#inspAddBalloonTitle");
  const hint = $("#inspAddBalloonHint");
  const listEl = $("#inspAddBalloonList");
  const confirmBtn = $("#inspConfirmAddBalloonBtn");
  const undoBtn = $("#inspUndoAddBalloonBtn");
  const cancelBtn = $("#inspCancelAddBalloonBtn");
  const arr = Array.isArray(inspState.pendingBalloons) ? inspState.pendingBalloons : [];
  const hasPending = arr.length > 0;
  const inMode = inspState.canvasTool === "add_balloon";
  if (bar) bar.hidden = !inMode && !hasPending;
  if (title) title.textContent = hasPending ? `+ Add Balloons (${arr.length}):` : "+ Add Balloons:";
  if (hint) hint.hidden = hasPending;
  if (confirmBtn) {
    confirmBtn.hidden = !hasPending;
    confirmBtn.textContent = arr.length > 1 ? `Confirm & Add All (${arr.length})` : "Confirm & Add";
  }
  if (undoBtn) undoBtn.hidden = !hasPending;
  if (cancelBtn) cancelBtn.hidden = !hasPending;
  if (listEl) {
    listEl.hidden = !hasPending;
    listEl.innerHTML = "";
    arr.forEach((p, idx) => {
      const rowDiv = document.createElement("div");
      rowDiv.className = "row";
      rowDiv.dataset.pendIdx = String(idx);
      rowDiv.style.cssText = "gap:6px;align-items:center;flex-wrap:wrap;padding:3px 6px;border-radius:6px;background:rgba(255,255,255,0.75);border:1px solid #bbf7d0";
      const badge = document.createElement("span");
      badge.textContent = `+${idx + 1}`;
      badge.style.cssText = "font-size:11px;font-weight:700;color:#fff;background:#16a34a;border-radius:4px;padding:2px 6px;min-width:24px;text-align:center";
      rowDiv.appendChild(badge);

      const numLbl = document.createElement("label");
      numLbl.className = "row";
      numLbl.style.cssText = "gap:3px;align-items:center;font-size:12px";
      numLbl.innerHTML = `<span>#</span>`;
      const numInp = document.createElement("input");
      numInp.type = "text";
      numInp.className = "inp sm pend-bal-num";
      numInp.style.width = "54px";
      numInp.value = String(p.balloon ?? "");
      numInp.oninput = () => { p.balloon = numInp.value.trim(); drawInspCanvas(); };
      numLbl.appendChild(numInp);
      rowDiv.appendChild(numLbl);

      const valLbl = document.createElement("label");
      valLbl.className = "row";
      valLbl.style.cssText = "gap:3px;align-items:center;font-size:12px";
      valLbl.innerHTML = `<span>Value</span>`;
      const valInp = document.createElement("input");
      valInp.type = "text";
      valInp.className = "inp sm pend-bal-val";
      valInp.style.width = "160px";
      valInp.value = String(p.value ?? "");
      valInp.oninput = () => { p.value = valInp.value.trim(); };
      valLbl.appendChild(valInp);
      rowDiv.appendChild(valLbl);

      const typeLbl = document.createElement("label");
      typeLbl.className = "row";
      typeLbl.style.cssText = "gap:3px;align-items:center;font-size:12px";
      typeLbl.innerHTML = `<span>Type</span>`;
      const typeSel = document.createElement("select");
      typeSel.className = "inp sm pend-bal-type";
      const curType = String(p.type || "linear");
      const opts = _ADD_BALLOON_TYPES.slice();
      if (!opts.some(([v]) => v === curType)) opts.push([curType, curType]);
      for (const [val, lbl] of opts) {
        const o = document.createElement("option");
        o.value = val;
        o.textContent = lbl;
        if (val === curType) o.selected = true;
        typeSel.appendChild(o);
      }
      typeSel.onchange = () => { p.type = typeSel.value; };
      typeLbl.appendChild(typeSel);
      rowDiv.appendChild(typeLbl);

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn sm";
      rmBtn.title = "Remove this selection";
      rmBtn.textContent = "×";
      rmBtn.style.cssText = "padding:1px 7px;margin-left:auto";
      rmBtn.onclick = () => {
        _syncPendingBalloonsFromDom();
        inspState.pendingBalloons.splice(idx, 1);
        updateInspAddBalloonBar();
        drawInspCanvas();
      };
      rowDiv.appendChild(rmBtn);
      listEl.appendChild(rowDiv);
    });
  }
}

function setInspCanvasTool(tool) {
  inspState.canvasTool = tool;
  $$("#inspCanvasModeSeg button").forEach((b) => b.classList.toggle("on", b.dataset.tool === tool));
  const stage = $("#inspCanvasStage");
  if (stage) {
    stage.classList.toggle("tool-draw", tool === "draw" || tool === "add_balloon" || tool === "rescan_region");
    stage.classList.toggle("tool-move", tool === "move");
  }
  const focusedMode = tool === "add_balloon" || tool === "rescan_region";
  const mainToolbar = $("#inspMainToolbar");
  if (mainToolbar) mainToolbar.hidden = focusedMode;
  updateInspAddBalloonBar();
  updateInspRescanQueueBar();
  if (typeof setInspToolPanMode === "function") setInspToolPanMode(false);
  if (tool !== "select") hideInspValuePopup();
  if (tool === "add_balloon") {
    if (!Array.isArray(inspState.pendingBalloons)) inspState.pendingBalloons = [];
    updateInspAddBalloonBar();
    toast("Drag boxes around one or more values, review them in the bar, then click Confirm & Add All.");
  } else if (tool === "rescan_region") {
    if (!Array.isArray(inspState.rescanQueue)) inspState.rescanQueue = [];
    updateInspRescanQueueBar();
    const hasPre = !!(inspState.data && inspState.data.has_existing_balloons);
    toast(hasPre
      ? "Rescan Queue active: draw boxes around values + pre-printed balloons, click Scan All, review/edit, then Apply Changes."
      : "Rescan Queue active: draw boxes around wrong/missed areas, click Scan All, review/edit, then Apply Changes.");
  }
}

function renderInspectionReview() {
  const data = inspState.data;
  if (!data) return;
  const existingInspCount = (inspState.rows || []).filter((r) => r.source === "existing" && r.category === "inspectable").length;
  const isPreBallooned =
    Boolean(data.has_existing_balloons) &&
    existingInspCount >= 2 &&
    ((data.settings && data.settings.balloon_mode) !== "fresh");
  const hasUserAdded = (inspState.rows || []).some((r) => r.source === "added" || r.source === "user");
  const rawImgUrl =
    inspState.imgMode === "original" || (inspState.imgMode === "printable" && isPreBallooned && !hasUserAdded)
      ? data.urls.original
      : (inspState.imgMode === "printable" && data.urls.printable ? data.urls.printable : data.urls.overlay);
  const imgUrl = rawImgUrl && inspState.imgBust && inspState.imgMode !== "original"
    ? `${rawImgUrl}${rawImgUrl.includes("?") ? "&" : "?"}v=${inspState.imgBust}`
    : rawImgUrl;
  const imgEl = $("#inspReviewImg");
  if (imgEl) {
    imgEl.onload = () => {
      if (inspZoomState.mode === "fit") applyInspZoom("fit");
      else applyInspZoom(inspZoomState.scale);
    };
    imgEl.src = imgUrl;
    if (imgEl.complete && imgEl.naturalWidth > 0) {
      if (inspZoomState.mode === "fit") applyInspZoom("fit");
      else applyInspZoom(inspZoomState.scale);
    }
  }
  if ($("#dlInspXlsxBtn")) $("#dlInspXlsxBtn").href = data.urls.xlsx;
  if ($("#dlInspAs9102Btn") && data.urls.as9102_xlsx) $("#dlInspAs9102Btn").href = data.urls.as9102_xlsx;
  if ($("#dlInspAs9102Step2Btn") && data.urls.as9102_xlsx) $("#dlInspAs9102Step2Btn").href = data.urls.as9102_xlsx;
  if ($("#dlInspVectorPdfBtn") && data.urls.ballooned_pdf) $("#dlInspVectorPdfBtn").href = data.urls.ballooned_pdf;
  if ($("#dlInspVectorPdfStep2Btn") && data.urls.ballooned_pdf) $("#dlInspVectorPdfStep2Btn").href = data.urls.ballooned_pdf;
  if ($("#dlInspPdfBtn")) $("#dlInspPdfBtn").href = data.urls.pdf;
  if ($("#dlInspJsonBtn")) $("#dlInspJsonBtn").href = data.urls.json;
  if ($("#dlInspPrintableBtn") && data.urls.printable) $("#dlInspPrintableBtn").href = data.urls.printable;
  if ($("#dlInspPrintablePdfBtn") && data.urls.printable_pdf) $("#dlInspPrintablePdfBtn").href = data.urls.printable_pdf;
  if ($("#dlInspPrintablePdfStep2Btn") && data.urls.printable_pdf) $("#dlInspPrintablePdfStep2Btn").href = data.urls.printable_pdf;

  const gateObj = data.export_gate || {};
  const gateBadge = $("#inspGateBadge");
  if (gateBadge) {
    const canRel = Boolean(gateObj.can_release);
    const unres = Number(gateObj.unresolved_count || 0);
    gateBadge.textContent = canRel ? "RELEASED" : `DRAFT: ${unres} unreviewed`;
    gateBadge.classList.toggle("ok", canRel);
    gateBadge.classList.toggle("warn", !canRel);
    if (data.applied_profile && data.applied_profile.name) {
      gateBadge.title = `Profile: ${data.applied_profile.name}`;
    }
  }
  const sheetBadge = $("#inspSheetCountBadge");
  if (sheetBadge) {
    const pCnt = Math.max(1, Number(data.page_count || 1));
    sheetBadge.textContent = pCnt > 1 ? `Sheet 1 of ${pCnt}` : "Sheet 1 of 1";
  }
  if (typeof refreshInspProfilesDropdown === "function") refreshInspProfilesDropdown();

  const tb = data.title_block || {};
  const recalc = data.recalculation || {};
  const seqWarns = data.balloon_sequence_warnings || [];
  const revHybridMsg = data.hybrid_banner || (data.drawing_info && data.drawing_info.hybrid_banner) || "";
  const revHbEl = $("#inspReviewHybridBanner");
  if (revHbEl) {
    revHbEl.textContent = revHybridMsg;
    revHbEl.hidden = !revHybridMsg;
  }
  const hbMain = $("#inspHybridBanner");
  if (hbMain) {
    hbMain.textContent = revHybridMsg;
    hbMain.hidden = !revHybridMsg;
  }
  if ($("#inspMetaSummary")) {
    const warnTxt = seqWarns.length ? ` | ⚠ ${seqWarns.join("; ")}` : "";
    const compObj = data.completeness || {};
    const compStatus = compObj.status ? ` | Completeness: ${compObj.status}` : "";
    $("#inspMetaSummary").textContent =
      `Units: ${tb.units || "mm"} | Scale: ${tb.scale || "-"} | Material: ${tb.material || "Not parsed"} | ` +
      `Gen Tol: ${tb.general_tolerance_text || "Not parsed"}${compStatus} | ${recalc.message || ""}${warnTxt}`;
  }

  const lowCount = inspState.rows.filter((r) => r.needs_review || (r.confidence != null && r.confidence < 0.7)).length;
  if ($("#inspReviewBadge")) $("#inspReviewBadge").textContent = `Needs Review: ${lowCount}`;
  if ($("#inspExportStatusBadge")) {
    $("#inspExportStatusBadge").textContent = `${inspState.rows.length} rows | Needs Review: ${lowCount}`;
  }
  if ($("#inspNumberingOrder")) {
    $("#inspNumberingOrder").value = (data.settings && data.settings.numbering_order) || "reading";
  }
  if ($("#inspBalloonMode")) {
    $("#inspBalloonMode").value = (data.settings && data.settings.balloon_mode) || "preserve_existing";
  }
  if ($("#inspValueMode")) {
    $("#inspValueMode").value = (data.settings && data.settings.value_mode) || "nominal";
  }
  if ($("#inspBalloonStyle")) {
    $("#inspBalloonStyle").value = (data.settings && data.settings.balloon_style) || "outline_glow";
  }
  if ($("#inspBadgeShape")) {
    $("#inspBadgeShape").value = (data.settings && data.settings.badge_shape) || "auto_cls";
  }
  if ($("#inspColorAll") && data.settings && data.settings.dim_color) $("#inspColorAll").value = data.settings.dim_color;
  if ($("#inspColorDim") && data.settings && data.settings.dim_color) $("#inspColorDim").value = data.settings.dim_color;
  if ($("#inspColorGdt") && data.settings && data.settings.gdt_color) $("#inspColorGdt").value = data.settings.gdt_color;
  if ($("#inspColorRef") && data.settings && data.settings.ref_color) $("#inspColorRef").value = data.settings.ref_color;
  if ($("#inspColorReview") && data.settings && data.settings.review_color) $("#inspColorReview").value = data.settings.review_color;
  if ($("#inspFeedbackBadge") && data.feedback_saved != null) {
    $("#inspFeedbackBadge").textContent = `YOLO Feedback Saved: ${data.feedback_saved}`;
  }
  if (data.stage3d) {
    insp3dState.projectId = data.project_id;
    renderInspection3dPanel(data.stage3d);
  }
  updateMeas3dBanner(data.stage3d || (insp3dState.projectId === data.project_id ? insp3dState.data : null));
  updateSelectedCalloutBar(inspState.selectedRowId);
  if (inspState.popupRowId) {
    if (inspState.rows.some((x) => x.id === inspState.popupRowId)) {
      showInspValuePopup(inspState.popupRowId);
    } else {
      hideInspValuePopup();
    }
  }

  const typeOpts = [
    "linear",
    "diameter",
    "thread",
    "radius",
    "angle",
    "chamfer",
    "surface_finish",
    "gdt:position",
    "gdt:flatness",
    "gdt:straightness",
    "gdt:circularity",
    "gdt:cylindricity",
    "gdt:parallelism",
    "gdt:perpendicularity",
    "gdt:angularity",
    "gdt:concentricity",
    "gdt:symmetry",
    "gdt:profile_line",
    "gdt:profile_surface",
    "gdt:circular_runout",
    "gdt:total_runout",
    "reference",
    "datum",
    "note",
  ];
  const clsOpts = ["none", "KEY", "SC", "CC"];
  const tbody = $("#inspReviewTbl tbody");
  if (!tbody) return;

  tbody.innerHTML = inspState.rows.map((r, idx) => {
    const isLow = Boolean(r.needs_review) || (r.confidence != null && r.confidence < 0.7 && r.category === "inspectable");
    const isGrey = r.category !== "inspectable" || r.source === "not_ballooned" || r.balloon_source === "not_ballooned";
    const isSel = Boolean(inspState.selectedRowId && r.id === inspState.selectedRowId);
    const rowCls = [isLow ? "row-low-conf" : isGrey ? "row-ref-grey" : "", isSel ? "row-selected" : ""].filter(Boolean).join(" ");
    const curType = r.type || "linear";
    const optsHtml = (typeOpts.includes(curType) ? typeOpts : [curType, ...typeOpts])
      .map((t) => `<option value="${esc(t)}" ${t === curType ? "selected" : ""}>${esc(t)}</option>`)
      .join("");
    const curCls = r.classification || "none";
    const clsOptsHtml = clsOpts
      .map((c) => `<option value="${esc(c)}" ${c === curCls ? "selected" : ""}>${esc(c)}</option>`)
      .join("");
    const confPct = r.confidence != null ? Math.round(r.confidence * 100) + "%" : "-";
    const flagTip = (r.validation_flags || []).join(", ");
    const serialVal = r.balloon !== null && r.balloon !== undefined && r.balloon !== "" ? r.balloon : (idx + 1);
    const partDescVal = r.part_description ?? "";
    const specVal = r.specification != null ? r.specification : (r.characteristic ?? "");
    const descVal = r.description != null ? r.description : (r.notes ?? "");
    const rowTip = [
      flagTip ? `Review: ${flagTip}` : "",
      r.view ? `View: ${r.view}` : "",
      r.confidence != null ? `Conf: ${confPct}` : "",
      r.source ? `Source: ${r.source}` : "",
    ].filter(Boolean).join(" | ");
    return `<tr class="${rowCls}" data-idx="${idx}" data-id="${esc(r.id || "")}" title="${esc(rowTip)}">
      <td><input class="ir-balloon" data-f="balloon" value="${esc(serialVal)}" style="max-width:74px" placeholder="${idx + 1}"/></td>
      <td><input class="ir-part-desc" data-f="part_description" value="${esc(partDescVal)}" style="min-width:145px" placeholder="Name"/></td>
      <td><select class="ir-type" data-f="type" style="min-width:104px">${optsHtml}</select></td>
      <td><input class="ir-char" data-f="characteristic" value="${esc(specVal)}" style="min-width:135px" placeholder="Specification"/></td>
      <td><input class="ir-desc ir-notes" data-f="description" value="${esc(descVal)}" style="min-width:150px" placeholder="Additional details"/></td>
      <td><select class="ir-class" data-f="classification" style="min-width:78px">${clsOptsHtml}</select></td>
      <td><input class="ir-unit" data-f="unit" list="inspUnitOpts" value="${esc(r.unit || "")}" style="min-width:56px;max-width:66px"/></td>
      <td><input type="number" step="any" class="ir-nom" data-f="nominal" value="${r.nominal ?? ""}" style="max-width:78px"/></td>
      <td><input type="number" step="any" class="ir-tp" data-f="tol_plus" value="${r.tol_plus ?? ""}" style="max-width:66px"/></td>
      <td><input type="number" step="any" class="ir-tm" data-f="tol_minus" value="${r.tol_minus ?? ""}" style="max-width:66px"/></td>
      <td><input type="number" step="any" class="ir-min" data-f="min" value="${r.min ?? ""}" style="max-width:76px"/></td>
      <td><input type="number" step="any" class="ir-max" data-f="max" value="${r.max ?? ""}" style="max-width:76px"/></td>
      <td><button type="button" class="btn sm ir-del" title="Delete row">&times;</button></td>
    </tr>`;
  }).join("") || `<tr><td colspan="13" class="hint" style="padding:14px">No characteristics extracted yet.</td></tr>`;
  if (!$("#inspUnitOpts")) {
    const dl = document.createElement("datalist");
    dl.id = "inspUnitOpts";
    dl.innerHTML = `<option value="mm"></option><option value="in"></option><option value="cm"></option><option value="deg"></option><option value="um"></option>`;
    document.body.appendChild(dl);
  }
  syncInspCanvasSize();
  if (inspState.pendingJumpRowId) {
    const jId = inspState.pendingJumpRowId;
    const jBal = inspState.pendingJumpBalloon;
    inspState.pendingJumpRowId = null;
    inspState.pendingJumpBalloon = null;
    requestAnimationFrame(() => focusInspTableRow(jId, jBal));
  }
}

function collectInspectionRowsFromDom() {
  return $$("#inspReviewTbl tbody tr[data-idx]").map((tr) => {
    const idx = +tr.dataset.idx;
    const base = inspState.rows[idx] || {};
    const numOrNull = (val) => (val === "" || val == null ? null : +val);
    const typ = $(".ir-type", tr).value;
    const cat = typ === "reference" ? "reference" : typ === "datum" ? "datum" : typ === "note" ? "note" : "inspectable";
    const specVal = $(".ir-char", tr).value.trim();
    const descVal = ($(".ir-desc", tr) || $(".ir-notes", tr))?.value.trim() ?? "";
    const partDescEl = $(".ir-part-desc", tr);
    return {
      id: base.id || null,
      balloon: $(".ir-balloon", tr).value.trim(),
      parameter: base.parameter ?? base.original_value ?? specVal,
      part_description: partDescEl ? partDescEl.value.trim() : (base.part_description ?? ""),
      source: base.source || "existing",
      classification: $(".ir-class", tr).value,
      view: base.view ?? "",
      type: typ,
      characteristic: specVal,
      specification: specVal,
      unit: $(".ir-unit", tr).value.trim(),
      nominal: numOrNull($(".ir-nom", tr).value),
      tol_plus: numOrNull($(".ir-tp", tr).value),
      tol_minus: numOrNull($(".ir-tm", tr).value),
      min: numOrNull($(".ir-min", tr).value),
      max: numOrNull($(".ir-max", tr).value),
      measured: base.measured ?? null,
      description: descVal,
      notes: descVal,
      category: cat,
      confidence: base.confidence ?? 1.0,
      needs_review: Boolean(base.needs_review),
      bbox: base.bbox || null,
      balloon_bbox: base.balloon_bbox || null,
      action: base.action || null,
    };
  });
}

function parseCharacteristicQuick(rawText, fallbackUnit = "mm") {
  const s = String(rawText || "").trim();
  if (!s) return null;
  let unit = fallbackUnit || "mm";
  if (/(?:\binch(?:es)?\b|\bin\b|["”])/.test(s.toLowerCase())) unit = "in";
  else if (/\bcm\b/i.test(s)) unit = "cm";
  else if (/°|\bdeg\b/i.test(s)) unit = "deg";
  else if (/\bmm\b/i.test(s)) unit = "mm";

  const pmMatch = s.match(/([+-]?\d+(?:\.\d+)?|\.\d+)\s*±\s*(\d+(?:\.\d+)?|\.\d+)/);
  if (pmMatch) {
    const nom = parseFloat(pmMatch[1]);
    const tol = parseFloat(pmMatch[2]);
    return { unit, nominal: nom, tol_plus: tol, tol_minus: tol, min: +(nom - tol).toFixed(6), max: +(nom + tol).toFixed(6) };
  }
  const asymMatch = s.match(/(\d+(?:\.\d+)?|\.\d+)\s*\+\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:\/\s*|,\s*)?-\s*(\d+(?:\.\d+)?|\.\d+)/);
  if (asymMatch) {
    const nom = parseFloat(asymMatch[1]);
    const tp = parseFloat(asymMatch[2]);
    const tm = parseFloat(asymMatch[3]);
    return { unit, nominal: nom, tol_plus: tp, tol_minus: tm, min: +(nom - tm).toFixed(6), max: +(nom + tp).toFixed(6) };
  }
  const minOnly = s.match(/(\d+(?:\.\d+)?|\.\d+)\s*MIN\b/i);
  if (minOnly) {
    const val = parseFloat(minOnly[1]);
    return { unit, nominal: val, tol_plus: null, tol_minus: 0, min: val, max: null };
  }
  const maxOnly = s.match(/(\d+(?:\.\d+)?|\.\d+)\s*MAX\b/i);
  if (maxOnly) {
    const val = parseFloat(maxOnly[1]);
    return { unit, nominal: val, tol_plus: 0, tol_minus: null, min: 0, max: val };
  }
  const cleaned = s.replace(/^\d+\s*[xX×]\s*/, "").replace(/^[Ø⌀ø∅R]\s*/, "");
  const numMatch = cleaned.match(/(\d+(?:\.\d+)?|\.\d+)/);
  if (numMatch) {
    const val = parseFloat(numMatch[1]);
    return { unit, nominal: val, tol_plus: undefined, tol_minus: undefined, min: undefined, max: undefined };
  }
  return null;
}

function scheduleAutoTableBuild3d() {
  inspState.dirty = true;
  if (inspState._rebuildTimer) clearTimeout(inspState._rebuildTimer);
  inspState._rebuildTimer = setTimeout(async () => {
    inspState._rebuildTimer = null;
    const p = state.project;
    if (!p || !$("#inspReviewTbl tbody tr[data-idx]")) return;
    await saveAndRegenerateInspection({ keepFocus: true, silentToast: true });
  }, 450);
}

async function saveAndRegenerateInspection({ keepFocus = false, silentToast = false } = {}) {
  const p = state.project;
  if (!p) return null;
  if (inspState._rebuildTimer) {
    clearTimeout(inspState._rebuildTimer);
    inspState._rebuildTimer = null;
  }
  try {
    const rows = collectInspectionRowsFromDom();
    const valueMode = $("#inspValueMode")?.value || inspState.data?.settings?.value_mode || "nominal";
    const res = await fetch(`/api/inspection/projects/${p.id}/report`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rows,
        deleted_ids: inspState.deletedIds,
        save_feedback: true,
        rebuild_3d: true,
        value_mode: valueMode,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    inspState.projectId = p.id;
    inspState.data = data;
    inspState.rows = (data.rows || []).map((r) => ({ ...r }));
    inspState.deletedIds = [];
    inspState.dirty = false;
    if (data.stage3d) {
      insp3dState.projectId = p.id;
      insp3dState.preferTableModel = Boolean(data.stage3d.build3d?.ok);
      renderInspection3dPanel(data.stage3d);
      updateMeas3dBanner(data.stage3d);
      if (state.step === 4 && data.stage3d.build3d?.ok && data.stage3d.urls?.glb) {
        syncModelInfoFromInspection3d(data.stage3d);
        renderBelowViewMeasurements(state.currentView);
        loadGlbUrlIntoViewer(data.stage3d.urls.glb, data.stage3d);
      }
    }
    const editingInTable = Boolean(keepFocus && document.activeElement?.closest("#inspReviewTbl"));
    if (!editingInTable) {
      renderInspectionReview();
    } else {
      if ($("#dlInspXlsxBtn") && data.urls?.xlsx) $("#dlInspXlsxBtn").href = data.urls.xlsx;
      if ($("#dlInspPdfBtn") && data.urls?.pdf) $("#dlInspPdfBtn").href = data.urls.pdf;
      if ($("#dlInspJsonBtn") && data.urls?.json) $("#dlInspJsonBtn").href = data.urls.json;
      updateMeas3dBanner(data.stage3d);
    }
    // Universally refresh Unified Feasibility table, Measurement table & downstream state after Review table edit
    renderManufacturingFeasibility({ skipReloadInspection: true, keepFocus: true }).catch(() => { });
    renderDims().catch(() => { });
    if (state.step === 5) renderGdtModule().catch(() => { });
    refresh().catch(() => { });
    if (!silentToast) {
      const builtMsg = data.stage3d?.build3d?.ok ? " & rebuilt 3D model from table" : "";
      toast(`Saved edits${builtMsg}, synced universally across app & stored ${data.feedback_saved || 0} YOLO feedback sample(s)!`);
    }
    return data;
  } catch (e) {
    toast("Save & rebuild failed: " + (e.message || e), true);
    return null;
  }
}

if ($("#inspReviewTbl")) {
  $("#inspReviewTbl").addEventListener("input", (e) => {
    const tr = e.target.closest("tr[data-idx]");
    if (!tr) return;
    inspState.dirty = true;
    if (e.target.classList.contains("ir-part-desc") || e.target.classList.contains("ir-char")) {
      const idx = +tr.dataset.idx;
      const rowId = tr.dataset.id || inspState.rows[idx]?.id || "";
      const val = e.target.value;
      const mfTr = rowId
        ? ($(`#mfgFeasTbl tbody tr[data-insp-id="${CSS.escape(rowId)}"]`) || $(`#mfgFeasTbl tbody tr[data-pkey="${CSS.escape("boc_" + rowId)}"]`))
        : null;
      const fp = rowId
        ? (feasState.parameters || []).find((x) => x.inspection_row_id === rowId || x.parameter_key === `boc_${rowId}`)
        : null;
      if (e.target.classList.contains("ir-part-desc")) {
        if (inspState.rows[idx]) inspState.rows[idx].part_description = val;
        const mfInp = mfTr ? $(".mf-pdesc", mfTr) : null;
        if (mfInp && mfInp.value !== val) mfInp.value = val;
        if (fp) fp.parameter_description = val;
      } else if (e.target.classList.contains("ir-char")) {
        if (inspState.rows[idx]) {
          inspState.rows[idx].characteristic = val;
          inspState.rows[idx].specification = val;
        }
        const mfSpec = mfTr ? $(".spec-immutable", mfTr) : null;
        if (mfSpec && mfSpec.textContent !== val) mfSpec.textContent = val;
        if (fp) {
          fp.original_value = val;
          fp.specification = val;
        }
      }
    }
    const nomEl = $(".ir-nom", tr), tpEl = $(".ir-tp", tr), tmEl = $(".ir-tm", tr), mnEl = $(".ir-min", tr), mxEl = $(".ir-max", tr);
    const nom = nomEl && nomEl.value !== "" ? +nomEl.value : null;
    const tp = tpEl && tpEl.value !== "" ? +tpEl.value : null;
    const tm = tmEl && tmEl.value !== "" ? +tmEl.value : null;
    if (e.target === nomEl || e.target === tpEl || e.target === tmEl) {
      if (nom != null) {
        if (tm != null && mnEl) mnEl.value = +(nom - tm).toFixed(6);
        if (tp != null && mxEl) mxEl.value = +(nom + tp).toFixed(6);
      }
    } else if (e.target === mnEl && mnEl.value !== "" && nom != null && tmEl) {
      tmEl.value = +(nom - (+mnEl.value)).toFixed(6);
    } else if (e.target === mxEl && mxEl.value !== "" && nom != null && tpEl) {
      tpEl.value = +((+mxEl.value) - nom).toFixed(6);
    }
  });
  $("#inspReviewTbl").addEventListener("change", (e) => {
    const tr = e.target.closest("tr[data-idx]");
    if (!tr) return;
    if (e.target.classList.contains("ir-char")) {
      const parsed = parseCharacteristicQuick(e.target.value, $(".ir-unit", tr)?.value || "mm");
      if (parsed) {
        if (parsed.unit && $(".ir-unit", tr)) $(".ir-unit", tr).value = parsed.unit;
        if (parsed.nominal != null && $(".ir-nom", tr)) $(".ir-nom", tr).value = parsed.nominal;
        if (parsed.tol_plus !== undefined && $(".ir-tp", tr)) $(".ir-tp", tr).value = parsed.tol_plus ?? "";
        if (parsed.tol_minus !== undefined && $(".ir-tm", tr)) $(".ir-tm", tr).value = parsed.tol_minus ?? "";
        const curTp = $(".ir-tp", tr)?.value !== "" ? +$(".ir-tp", tr).value : null;
        const curTm = $(".ir-tm", tr)?.value !== "" ? +$(".ir-tm", tr).value : null;
        if (parsed.min !== undefined && $(".ir-min", tr)) {
          $(".ir-min", tr).value = parsed.min ?? "";
        } else if (parsed.nominal != null && curTm != null && $(".ir-min", tr)) {
          $(".ir-min", tr).value = +(parsed.nominal - curTm).toFixed(6);
        }
        if (parsed.max !== undefined && $(".ir-max", tr)) {
          $(".ir-max", tr).value = parsed.max ?? "";
        } else if (parsed.nominal != null && curTp != null && $(".ir-max", tr)) {
          $(".ir-max", tr).value = +(parsed.nominal + curTp).toFixed(6);
        }
      }
    }
    scheduleAutoTableBuild3d();
  });
  $("#inspReviewTbl").addEventListener("click", async (e) => {
    const delBtn = e.target.closest(".ir-del");
    const tr = e.target.closest("tr[data-idx]");
    if (!tr) return;
    if (delBtn) {
      const idx = +tr.dataset.idx;
      const previewRow = inspState.rows[idx] || {};
      const balLabel = $(".ir-balloon", tr)?.value?.trim() || previewRow.balloon || (idx + 1);
      const specLabel = $(".ir-char", tr)?.value?.trim() || previewRow.specification || previewRow.characteristic || "";
      const detail = specLabel ? `Balloon #${balLabel} ("${specLabel}")` : `Balloon #${balLabel}`;
      const ok = await nanviConfirm({
        title: "Delete Balloon Value?",
        message: `Are you sure? This will delete ${detail} from the table.`,
        confirmText: "OK, Delete",
        danger: true,
      });
      if (!ok) return;
      inspState.rows = collectInspectionRowsFromDom();
      const removed = inspState.rows.splice(idx, 1)[0];
      if (removed?.id) inspState.deletedIds.push(removed.id);
      if (inspState.selectedRowId === removed?.id) inspState.selectedRowId = null;
      await saveAndRegenerateInspection();
      return;
    }
    const row = inspState.rows[+tr.dataset.idx];
    if (row?.id) selectInspRow(row.id, false);
  });
}

if ($("#inspImgCanvas")) {
  const hitTestInspRow = (sxCoord, syCoord) => {
    let best = null;
    let bestArea = Infinity;
    for (const r of inspState.rows) {
      for (const key of ["balloon_bbox", "bbox"]) {
        const b = r[key];
        if (!Array.isArray(b) || b.length < 4) continue;
        const pad = 10;
        if (sxCoord >= b[0] - pad && sxCoord <= b[0] + b[2] + pad && syCoord >= b[1] - pad && syCoord <= b[1] + b[3] + pad) {
          const area = b[2] * b[3];
          if (area < bestArea) {
            bestArea = area;
            best = r;
          }
        }
      }
    }
    return best;
  };
  const canvasPt = (e) => {
    const cv = $("#inspImgCanvas");
    const rect = cv.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  $("#inspImgCanvas").addEventListener("mousedown", (e) => {
    if (e.button !== 0) return; // Ignore right/middle click (used to move/pan the drawing)
    if (inspZoomState.toolPanMode) return;
    const pt = canvasPt(e);
    if (inspState.canvasTool === "select") {
      return; // Selection & quick value popup happen on clean click so drag-pans don't misfire
    }
    if (inspState.canvasTool === "move" && !inspState.selectedRowId) {
      const { sx, sy } = getInspCanvasScales();
      const hit = hitTestInspRow(pt.x / sx, pt.y / sy);
      if (hit?.id) {
        selectInspRow(hit.id, true);
        toast("Box selected — now drag the new box location on the drawing.");
      } else {
        toast("Click a balloon/row first, or click directly on a box to move.", true);
      }
      return;
    }
    inspState.drag = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
    drawInspCanvas();
  });

  $("#inspImgCanvas").addEventListener("click", (e) => {
    if (e.button !== 0 || inspZoomState.toolPanMode) return;
    if (inspState.canvasTool !== "select") return;
    const pt = canvasPt(e);
    const { sx, sy } = getInspCanvasScales();
    const hit = hitTestInspRow(pt.x / sx, pt.y / sy);
    if (hit?.id) {
      selectInspRow(hit.id, true);
      showInspValuePopup(hit.id);
    } else {
      hideInspValuePopup();
    }
  });

  $("#inspImgCanvas").addEventListener("mousemove", (e) => {
    const pt = canvasPt(e);
    if (!inspState.drag) {
      if (inspState.canvasTool === "select") {
        const { sx, sy } = getInspCanvasScales();
        const hit = hitTestInspRow(pt.x / sx, pt.y / sy);
        $("#inspImgCanvas").style.cursor = hit ? "pointer" : "default";
      } else {
        $("#inspImgCanvas").style.cursor = "";
      }
      return;
    }
    inspState.drag.x1 = pt.x;
    inspState.drag.y1 = pt.y;
    drawInspCanvas();
  });

  window.addEventListener("mouseup", async () => {
    if (!inspState.drag) return;
    const d = inspState.drag;
    inspState.drag = null;
    drawInspCanvas();
    const rx = Math.min(d.x0, d.x1), ry = Math.min(d.y0, d.y1);
    const rw = Math.abs(d.x1 - d.x0), rh = Math.abs(d.y1 - d.y0);
    if (rw < 8 || rh < 8 || !state.project) return;

    const { sx, sy } = getInspCanvasScales();
    const sheetBbox = [Math.round(rx / sx), Math.round(ry / sy), Math.round(rw / sx), Math.round(rh / sy)];

    if (inspState.canvasTool === "add_balloon") {
      try {
        const res = await fetch(`/api/inspection/projects/${state.project.id}/crop-ocr`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ bbox: sheetBbox }),
        });
        if (!res.ok) throw new Error(await res.text());
        const cropRes = await res.json();
        _syncPendingBalloonsFromDom();
        if (!Array.isArray(inspState.pendingBalloons)) inspState.pendingBalloons = [];
        const rawBal = String(cropRes.row?.balloon ?? "").trim();
        const isRefBal = !rawBal || rawBal.toUpperCase() === "REF";
        const autoBal = isRefBal ? String(_nextQueuedBalloonNumber()) : rawBal;
        let tVal = String(cropRes.row?.type || "linear");
        if (tVal === "reference") {
          tVal = (cropRes.row?.unit === "deg" || /°/.test(String(cropRes.text || ""))) ? "angle" : "linear";
        }
        inspState.pendingBalloons.push({
          row: cropRes.row,
          bbox: sheetBbox,
          balloon: autoBal,
          value: String(cropRes.row?.characteristic || cropRes.text || ""),
          type: tVal,
        });
        updateInspAddBalloonBar();
        drawInspCanvas();
        toast(`Queued Balloon #${autoBal} (${inspState.pendingBalloons.length} selected). Drag more or click Confirm & Add All.`);
      } catch (err) {
        toast("OCR box failed: " + (err.message || err), true);
      }
    } else if (inspState.canvasTool === "rescan_region") {
      if (!Array.isArray(inspState.rescanQueue)) inspState.rescanQueue = [];
      inspState.rescanQueue.push(sheetBbox);
      updateInspRescanQueueBar();
      drawInspCanvas();
      toast(`Queued rescan box #${inspState.rescanQueue.length}. Draw more boxes or click Run All.`);
    } else if (inspState.canvasTool === "draw") {
      try {
        const res = await fetch(`/api/inspection/projects/${state.project.id}/crop-ocr`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ bbox: sheetBbox }),
        });
        if (!res.ok) throw new Error(await res.text());
        const cropRes = await res.json();
        inspState.rows = collectInspectionRowsFromDom();
        inspState.rows.push(cropRes.row);
        inspState.selectedRowId = cropRes.row.id;
        renderInspectionReview();
        await saveAndRegenerateInspection();
        toast(`Added #${cropRes.row.balloon} (source=added): ${cropRes.text || "Manual box"}`);
      } catch (err) {
        toast("Crop OCR add failed: " + (err.message || err), true);
      }
      setInspCanvasTool("select");
    } else if (String(inspState.canvasTool || "").startsWith("region:")) {
      const regionKey = String(inspState.canvasTool).slice("region:".length);
      try {
        const res = await fetch(`/api/inspection/projects/${state.project.id}/region-override`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ region: regionKey, bbox: sheetBbox }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        inspState.data = data;
        inspState.rows = (data.rows || []).map((r) => ({ ...r }));
        inspState.imgBust = Date.now();
        renderInspectionReview();
        toast(`Updated ${regionKey.replace("_", " ")} region & re-ran extraction. Click 'Save as Profile' to reuse on future drawings!`);
      } catch (err) {
        toast("Region override failed: " + (err.message || err), true);
      }
      setInspCanvasTool("select");
    } else if (inspState.canvasTool === "move" && inspState.selectedRowId) {
      const idx = inspState.rows.findIndex((r) => r.id === inspState.selectedRowId);
      if (idx >= 0) {
        inspState.rows[idx].bbox = sheetBbox;
        inspState.rows[idx].action = "move";
        await saveAndRegenerateInspection();
      }
      setInspCanvasTool("select");
    }
  });
}

if ($("#inspValuePopup")) {
  const popEl = $("#inspValuePopup");
  popEl.addEventListener("mousedown", (e) => e.stopPropagation());
  popEl.addEventListener("click", (e) => e.stopPropagation());
  popEl.addEventListener("dblclick", (e) => e.stopPropagation());
}
function focusInspTableRow(rowId, fallbackBalloon = null) {
  const tbody = $("#inspReviewTbl tbody");
  if (!tbody) return false;
  const trs = Array.from(tbody.querySelectorAll("tr[data-idx]"));
  let targetTr = null;
  if (rowId != null && String(rowId) !== "") {
    targetTr = trs.find((el) => el.dataset.id === String(rowId));
  }
  if (!targetTr && fallbackBalloon != null && String(fallbackBalloon).trim() !== "") {
    const want = String(fallbackBalloon).trim().toLowerCase();
    targetTr = trs.find((el) => {
      const val = ($(".ir-balloon", el)?.value || "").trim().toLowerCase();
      return val === want;
    });
  }
  if (!targetTr) return false;

  const actualId = targetTr.dataset.id || rowId;
  inspState.selectedRowId = actualId;
  trs.forEach((el) => el.classList.toggle("row-selected", el === targetTr));

  const tblWrap = targetTr.closest(".insp-tbl-wrap");
  if (tblWrap) {
    const wrapRect = tblWrap.getBoundingClientRect();
    const rowRect = targetTr.getBoundingClientRect();
    const targetTop = tblWrap.scrollTop + (rowRect.top - wrapRect.top) - (wrapRect.height / 2) + (rowRect.height / 2);
    tblWrap.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
  }
  targetTr.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });

  targetTr.classList.remove("row-jump-flash");
  void targetTr.offsetWidth;
  targetTr.classList.add("row-jump-flash");
  setTimeout(() => targetTr.classList.remove("row-jump-flash"), 2300);

  const editInp = $(".ir-char", targetTr) || $(".ir-balloon", targetTr);
  if (editInp && typeof editInp.focus === "function") {
    editInp.focus({ preventScroll: true });
    if (typeof editInp.select === "function") editInp.select();
  }
  return true;
}

async function jumpToInspTableRow(rowId) {
  const target = rowId ? inspState.rows.find((x) => x.id === rowId) : null;
  if (!target) return;
  if (typeof canAccessStep === "function" && !canAccessStep(3)) {
    toast("Your role does not have access to the Characteristics table.", true);
    return;
  }
  const balLabel = target.balloon !== null && target.balloon !== undefined && String(target.balloon).trim() !== ""
    ? String(target.balloon).trim()
    : "";
  inspState.selectedRowId = target.id;
  inspState.pendingJumpRowId = target.id;
  inspState.pendingJumpBalloon = balLabel || null;
  hideInspValuePopup();

  go(3);
  await switchMfgSubTab("characteristics", { skipFlush: true });
  requestAnimationFrame(() => {
    const found = focusInspTableRow(target.id, balLabel);
    if (found && balLabel) {
      toast(`Showing Balloon #${balLabel} in the table — ready to edit.`);
    }
  });
  setTimeout(() => {
    if (inspState.pendingJumpRowId === target.id) {
      const found = focusInspTableRow(target.id, balLabel);
      inspState.pendingJumpRowId = null;
      inspState.pendingJumpBalloon = null;
      if (!found) {
        toast(`Opened table, but could not locate Balloon #${balLabel || "-"}.`, true);
      }
    }
  }, 1500);
}

if ($("#inspValuePopupJump")) {
  $("#inspValuePopupJump").onclick = (e) => {
    e.stopPropagation();
    const id = inspState.popupRowId || inspState.selectedRowId;
    if (id) jumpToInspTableRow(id);
  };
}
if ($("#inspValuePopupClose")) {
  $("#inspValuePopupClose").onclick = (e) => {
    e.stopPropagation();
    hideInspValuePopup();
  };
}

function _countRescanPreviewItems() {
  const prev = Array.isArray(inspState.rescanPreview) ? inspState.rescanPreview : [];
  let n = 0;
  for (const bx of prev) {
    if (bx.skipped_too_large) continue;
    for (const it of (bx.suggested_items || [])) {
      if (String(it.value || "").trim()) n += 1;
    }
  }
  return n;
}

function _renderRescanPreviewList() {
  const listEl = $("#inspRescanPreviewList");
  const applyBtn = $("#inspRescanApplyBtn");
  const prev = Array.isArray(inspState.rescanPreview) ? inspState.rescanPreview : [];
  const totalItems = _countRescanPreviewItems();
  if (applyBtn) {
    applyBtn.hidden = prev.length === 0;
    applyBtn.disabled = totalItems === 0;
    applyBtn.textContent = totalItems ? `Apply Changes (${totalItems})` : "Apply Changes";
  }
  if (!listEl) return;
  if (!prev.length) {
    listEl.hidden = true;
    listEl.innerHTML = "";
    return;
  }
  listEl.hidden = false;
  listEl.innerHTML = "";

  // 1-click GD&T / CAD symbol toolbar (inserts into whichever Value input was last focused!)
  const symBar = document.createElement("div");
  symBar.className = "row";
  symBar.style.cssText = "gap:3px;flex-wrap:wrap;align-items:center;padding:4px 6px;border-radius:6px;background:#f3e8ff;border:1px solid #d8b4fe";
  const symLbl = document.createElement("span");
  symLbl.style.cssText = "font-size:11px;font-weight:700;color:#6b21a8;margin-right:4px";
  symLbl.textContent = "Insert symbol:";
  symBar.appendChild(symLbl);
  const _GDT_SYMS = ["Ø", "±", "°", "↗", "⌰", "⌒", "⌓", "⊥", "∥", "∠", "⌖", "○", "◎", "⌭", "▱", "⏤", "⌯", "↧", "⌴", "⌵", "Ⓜ", "Ⓛ", "®"];
  for (const sym of _GDT_SYMS) {
    const sb = document.createElement("button");
    sb.type = "button";
    sb.className = "btn sm";
    sb.textContent = sym;
    sb.title = `Insert ${sym}`;
    sb.style.cssText = "padding:1px 6px;font-size:13px;line-height:1.2;min-width:24px";
    sb.onmousedown = (ev) => {
      ev.preventDefault(); // Keep focus inside the active Value input!
      const tgt = inspState._lastRescanValInput;
      if (!tgt || !document.body.contains(tgt)) return;
      const start = typeof tgt.selectionStart === "number" ? tgt.selectionStart : tgt.value.length;
      const end = typeof tgt.selectionEnd === "number" ? tgt.selectionEnd : start;
      tgt.value = tgt.value.slice(0, start) + sym + tgt.value.slice(end);
      tgt.setSelectionRange(start + sym.length, start + sym.length);
      tgt.dispatchEvent(new Event("input", { bubbles: true }));
    };
    symBar.appendChild(sb);
  }
  listEl.appendChild(symBar);

  prev.forEach((bx, bxIdx) => {
    const card = document.createElement("div");
    card.style.cssText = "display:flex;gap:10px;align-items:flex-start;flex-wrap:wrap;padding:8px;border-radius:8px;background:#fff;border:1px solid #d8b4fe";

    // Left: cropped thumbnail of the exact drawn box so user can verify visually!
    const thumbWrap = document.createElement("div");
    thumbWrap.style.cssText = "display:flex;flex-direction:column;gap:4px;min-width:130px;max-width:210px";
    const hdr = document.createElement("div");
    hdr.style.cssText = "font-size:11px;font-weight:700;color:#6b21a8";
    const balList = (bx.in_box_balloons || []).map((b) => `#${b.balloon_number}`).join(", ");
    hdr.textContent = `Box #${bx.box_index || bxIdx + 1}` + (bx.mode ? ` · ${bx.mode}` : "") + (balList ? ` · ${balList}` : "");
    thumbWrap.appendChild(hdr);
    if (bx.crop_data_url) {
      const img = document.createElement("img");
      img.src = bx.crop_data_url;
      img.alt = `Box ${bxIdx + 1}`;
      img.style.cssText = "max-width:205px;max-height:110px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;object-fit:contain";
      thumbWrap.appendChild(img);
    }
    card.appendChild(thumbWrap);

    // Right: editable rows (never silently drops unmatched items!)
    const rowsWrap = document.createElement("div");
    rowsWrap.style.cssText = "flex:1;min-width:260px;display:flex;flex-direction:column;gap:5px";

    if (bx.skipped_too_large) {
      const warn = document.createElement("div");
      warn.style.cssText = "font-size:12px;color:#b91c1c;font-weight:600";
      warn.textContent = "Box too large (>45% of sheet) — draw tightly around one callout or note block.";
      rowsWrap.appendChild(warn);
      card.appendChild(rowsWrap);
      listEl.appendChild(card);
      return;
    }

    const items = Array.isArray(bx.suggested_items) ? bx.suggested_items : [];
    if (!items.length) {
      const emptyMsg = document.createElement("div");
      emptyMsg.style.cssText = "font-size:12px;color:#64748b";
      emptyMsg.textContent = "No text parsed automatically — click '+ Row' to type the value from the image on the left.";
      rowsWrap.appendChild(emptyMsg);
    }

    items.forEach((it, iIdx) => {
      const rDiv = document.createElement("div");
      rDiv.className = "row";
      rDiv.style.cssText = "gap:6px;align-items:center;flex-wrap:wrap;padding:3px 6px;border-radius:6px;background:" + (it.unmatched ? "#fffbeb" : "#f8fafc") + ";border:1px solid " + (it.unmatched ? "#fcd34d" : "#e2e8f0");

      const numInp = document.createElement("input");
      numInp.type = "text";
      numInp.className = "inp sm";
      numInp.placeholder = it.unmatched ? "pick #" : "#";
      numInp.title = it.unmatched ? "Enter the balloon number for this value" : "Balloon #";
      numInp.style.width = "58px";
      numInp.value = String(it.balloon_number ?? "");
      numInp.oninput = () => {
        it.balloon_number = numInp.value.trim();
        if (it.balloon_number) it.unmatched = false;
      };
      rDiv.appendChild(numInp);

      const valInp = document.createElement("input");
      valInp.type = "text";
      valInp.className = "inp sm";
      valInp.placeholder = "Value";
      valInp.style.cssText = "flex:1;min-width:140px";
      valInp.value = String(it.value ?? "");
      valInp.onfocus = () => { inspState._lastRescanValInput = valInp; };
      valInp.oninput = () => {
        it.value = valInp.value;
        const n = _countRescanPreviewItems();
        if (applyBtn) {
          applyBtn.disabled = n === 0;
          applyBtn.textContent = n ? `Apply Changes (${n})` : "Apply Changes";
        }
      };
      rDiv.appendChild(valInp);

      const typeSel = document.createElement("select");
      typeSel.className = "inp sm";
      const curType = String(it.type || "linear");
      const opts = _ADD_BALLOON_TYPES.slice();
      if (!opts.some(([v]) => v === curType)) opts.push([curType, curType]);
      for (const [val, lbl] of opts) {
        const o = document.createElement("option");
        o.value = val;
        o.textContent = lbl;
        if (val === curType) o.selected = true;
        typeSel.appendChild(o);
      }
      typeSel.onchange = () => { it.type = typeSel.value; };
      rDiv.appendChild(typeSel);

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn sm";
      rmBtn.title = "Remove row";
      rmBtn.textContent = "×";
      rmBtn.style.padding = "1px 7px";
      rmBtn.onclick = () => {
        bx.suggested_items.splice(iIdx, 1);
        _renderRescanPreviewList();
      };
      rDiv.appendChild(rmBtn);
      rowsWrap.appendChild(rDiv);
    });

    const addRowBtn = document.createElement("button");
    addRowBtn.type = "button";
    addRowBtn.className = "btn sm";
    addRowBtn.textContent = "+ Row";
    addRowBtn.style.cssText = "align-self:flex-start;padding:2px 8px;font-size:11px";
    addRowBtn.onclick = () => {
      if (!Array.isArray(bx.suggested_items)) bx.suggested_items = [];
      const firstBal = (bx.in_box_balloons || []).find((b) => !bx.suggested_items.some((s) => String(s.balloon_number) === String(b.balloon_number)));
      bx.suggested_items.push({
        id: `manual_${bxIdx}_${Date.now()}`,
        balloon_number: firstBal ? String(firstBal.balloon_number) : "",
        value: "",
        type: bx.mode === "notes" ? "note" : (bx.mode === "gdt_frame" ? "gdt:frame" : "linear"),
        bbox: bx.bbox,
        balloon_bbox: firstBal ? firstBal.bbox : null,
        unmatched: !firstBal,
      });
      _renderRescanPreviewList();
    };
    rowsWrap.appendChild(addRowBtn);
    card.appendChild(rowsWrap);
    listEl.appendChild(card);
  });
}

function updateInspRescanQueueBar() {
  const bar = $("#inspRescanQueueBar");
  const cnt = $("#inspRescanQueueCount");
  const runBtn = $("#inspRescanRunAllBtn");
  const q = Array.isArray(inspState.rescanQueue) ? inspState.rescanQueue : [];
  const hasPrev = Array.isArray(inspState.rescanPreview) && inspState.rescanPreview.length > 0;
  if (bar) bar.hidden = q.length === 0 && !hasPrev && inspState.canvasTool !== "rescan_region";
  if (cnt) cnt.textContent = hasPrev ? `Rescan Preview (${inspState.rescanPreview.length} box(es))` : `Rescan Queue (${q.length})`;
  if (runBtn) {
    runBtn.textContent = q.length ? `Scan All (${q.length})` : "Scan All";
    runBtn.disabled = q.length === 0;
  }
  _renderRescanPreviewList();
}

if ($("#inspRescanUndoBtn")) {
  $("#inspRescanUndoBtn").onclick = () => {
    if (Array.isArray(inspState.rescanQueue) && inspState.rescanQueue.length) {
      inspState.rescanQueue.pop();
      updateInspRescanQueueBar();
      drawInspCanvas();
    }
  };
}
if ($("#inspRescanClearBtn")) {
  $("#inspRescanClearBtn").onclick = () => {
    inspState.rescanQueue = [];
    inspState.rescanPreview = [];
    updateInspRescanQueueBar();
    drawInspCanvas();
  };
}
if ($("#inspRescanDoneBtn")) {
  $("#inspRescanDoneBtn").onclick = () => {
    inspState.rescanQueue = [];
    inspState.rescanPreview = [];
    updateInspRescanQueueBar();
    setInspCanvasTool("select");
    drawInspCanvas();
  };
}
if ($("#inspRescanRunAllBtn")) {
  $("#inspRescanRunAllBtn").onclick = async () => {
    const q = Array.isArray(inspState.rescanQueue) ? inspState.rescanQueue.slice() : [];
    if (!q.length || !state.project) return;
    const runBtn = $("#inspRescanRunAllBtn");
    const fastMode = $("#inspRescanFastChk") ? !!$("#inspRescanFastChk").checked : true;
    try {
      if (runBtn) {
        runBtn.disabled = true;
        runBtn.textContent = `Scanning (${q.length})...`;
      }
      toast(`Scanning ${q.length} box(es) offline for preview...`);
      const res = await fetch(`/api/inspection/projects/${state.project.id}/rescan-preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          bboxes: q,
          use_multi_angle: true,
          fast_mode: fastMode,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const preview = await res.json();
      inspState.rescanPreview = Array.isArray(preview.boxes) ? preview.boxes : [];
      updateInspRescanQueueBar();
      const found = _countRescanPreviewItems();
      toast(`Preview ready (${preview.elapsed_seconds ?? "?"}s): ${found} item(s) across ${inspState.rescanPreview.length} box(es). Review/edit below and click Apply Changes.`);
    } catch (err) {
      toast("Rescan preview failed: " + (err.message || err), true);
      updateInspRescanQueueBar();
    }
  };
}
if ($("#inspRescanApplyBtn")) {
  $("#inspRescanApplyBtn").onclick = async () => {
    const prev = Array.isArray(inspState.rescanPreview) ? inspState.rescanPreview : [];
    if (!prev.length || !state.project) return;
    const rebuildReports = $("#inspRescanRebuildReportsChk") ? !!$("#inspRescanRebuildReportsChk").checked : false;
    const applyBtn = $("#inspRescanApplyBtn");
    try {
      if (applyBtn) {
        applyBtn.disabled = true;
        applyBtn.textContent = "Applying...";
      }
      const payloadBoxes = prev
        .filter((bx) => !bx.skipped_too_large)
        .map((bx) => ({
          bbox: bx.bbox,
          discovered_balloons: bx.discovered_balloons || [],
          items: (bx.suggested_items || [])
            .filter((it) => String(it.value || "").trim())
            .map((it) => ({
              balloon_number: String(it.balloon_number || "").trim(),
              value: String(it.value || "").trim(),
              type: String(it.type || "linear"),
              bbox: it.bbox || bx.bbox,
              balloon_bbox: it.balloon_bbox || null,
            })),
        }));
      const res = await fetch(`/api/inspection/projects/${state.project.id}/rescan-apply`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ boxes: payloadBoxes, generate_reports: rebuildReports }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.data = data;
      inspState.rows = (data.rows || []).map((r) => ({ ...r }));
      inspState.imgBust = Date.now();
      inspState.rescanQueue = [];
      inspState.rescanPreview = [];
      updateInspRescanQueueBar();
      setInspCanvasTool("select");
      renderInspectionReview();
      const sm = data.rescan_apply_summary || {};
      const bLabel = (sm.assigned_balloons || []).length ? ` → #${sm.assigned_balloons.join(", #")}` : "";
      const repNote = sm.reports_rebuilt ? "" : " · overlay updated (click Save/Download for fresh PDF/Excel)";
      toast(`Applied ${sm.total_added ?? 0} item(s)${bLabel}${repNote}`);
    } catch (err) {
      toast("Apply failed: " + (err.message || err), true);
      updateInspRescanQueueBar();
    }
  };
}

if ($("#inspConfirmAddBalloonBtn")) {
  $("#inspConfirmAddBalloonBtn").onclick = async () => {
    _syncPendingBalloonsFromDom();
    const list = Array.isArray(inspState.pendingBalloons) ? inspState.pendingBalloons : [];
    if (!list.length) return;
    inspState.rows = collectInspectionRowsFromDom();
    const addedLabels = [];
    let maxExisting = inspState.rows.reduce((mx, r) => {
      const n = parseInt(String(r.balloon || ""), 10);
      return Number.isFinite(n) && n > mx ? n : mx;
    }, 0);
    let lastAddedId = null;
    for (const pend of list) {
      if (!pend || !pend.row) continue;
      const row = { ...pend.row };
      const bStr = String(pend.balloon ?? "").trim();
      const vStr = String(pend.value ?? "").trim();
      const tStr = String(pend.type || row.type || "linear").trim();
      let bVal = bStr;
      if (!bVal || bVal.toUpperCase() === "REF") {
        maxExisting += 1;
        bVal = String(maxExisting);
      } else {
        const bi = parseInt(bVal, 10);
        if (Number.isFinite(bi) && bi > maxExisting) maxExisting = bi;
      }
      row.balloon = /^\d+$/.test(bVal) ? parseInt(bVal, 10) : bVal;
      if (vStr) {
        row.characteristic = vStr;
        row.specification = vStr;
        if (!row.parameter) row.parameter = vStr;
      }
      row.type = tStr;
      row.category = tStr === "note" ? "note" : (tStr === "reference" && !bVal ? "reference" : "inspectable");
      row.source = "added";
      inspState.rows.push(row);
      lastAddedId = row.id;
      addedLabels.push(`#${row.balloon}`);
    }
    if (lastAddedId) inspState.selectedRowId = lastAddedId;
    inspState.pendingBalloons = [];
    setInspCanvasTool("select");
    renderInspectionReview();
    await saveAndRegenerateInspection();
    toast(`Confirmed & added ${addedLabels.length} balloon(s): ${addedLabels.join(", ")}`);
  };
}
if ($("#inspUndoAddBalloonBtn")) {
  $("#inspUndoAddBalloonBtn").onclick = () => {
    _syncPendingBalloonsFromDom();
    if (Array.isArray(inspState.pendingBalloons) && inspState.pendingBalloons.length) {
      inspState.pendingBalloons.pop();
      updateInspAddBalloonBar();
      drawInspCanvas();
    }
  };
}
if ($("#inspCancelAddBalloonBtn")) {
  $("#inspCancelAddBalloonBtn").onclick = () => {
    inspState.pendingBalloons = [];
    updateInspAddBalloonBar();
    drawInspCanvas();
  };
}
if ($("#inspAddBalloonExitBtn")) {
  $("#inspAddBalloonExitBtn").onclick = () => {
    inspState.pendingBalloons = [];
    setInspCanvasTool("select");
    drawInspCanvas();
  };
}

if ($("#inspCanvasModeSeg")) {
  $("#inspCanvasModeSeg").onclick = (e) => {
    const btn = e.target.closest("button[data-tool]");
    if (btn) setInspCanvasTool(btn.dataset.tool);
  };
}

let _inspProfilesLoaded = false;
async function refreshInspProfilesDropdown(force = false) {
  const sel = $("#inspProfileSelect");
  if (!sel || (_inspProfilesLoaded && !force)) return;
  try {
    const res = await fetch("/api/inspection/profiles");
    if (!res.ok) return;
    const payload = await res.json();
    const curVal = sel.value;
    sel.innerHTML = `<option value="">Auto-detect layout</option>`;
    for (const pr of (payload.profiles || [])) {
      const opt = document.createElement("option");
      opt.value = pr.id;
      opt.textContent = `${pr.name}${pr.units ? ` (${pr.units})` : ""}`;
      sel.appendChild(opt);
    }
    if (curVal && [...sel.options].some((o) => o.value === curVal)) sel.value = curVal;
    _inspProfilesLoaded = true;
  } catch { /* ignore profile fetch errors */ }
}

if ($("#inspProfileBar")) {
  $("#inspProfileBar").addEventListener("click", (e) => {
    const rb = e.target.closest("button[data-region-tool]");
    if (rb) {
      const rKey = rb.dataset.regionTool;
      setInspCanvasTool(`region:${rKey}`);
      toast(`Drag a rectangle around the ${rb.textContent.trim()} on the drawing.`);
    }
  });
}
if ($("#inspApplyProfileBtn")) {
  $("#inspApplyProfileBtn").onclick = async () => {
    const p = state.project;
    const profId = $("#inspProfileSelect")?.value || "";
    if (!p || !profId) {
      toast("Select a saved company profile first.", true);
      return;
    }
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/apply-profile/${encodeURIComponent(profId)}`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.data = data;
      inspState.rows = (data.rows || []).map((r) => ({ ...r }));
      inspState.imgBust = Date.now();
      renderInspectionReview();
      toast("Applied company layout profile and re-ran extraction.");
    } catch (err) {
      toast("Failed to apply profile: " + (err.message || err), true);
    }
  };
}
if ($("#inspSaveProfileBtn")) {
  $("#inspSaveProfileBtn").onclick = async () => {
    const p = state.project;
    if (!p) return;
    const name = window.prompt("Enter a reusable Company / Template Profile name (e.g., Gates A2 Pulley, Supplier X ISO):");
    if (!name || !name.trim()) return;
    try {
      const res = await fetch("/api/inspection/profiles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim(), project_id: p.id }),
      });
      if (!res.ok) throw new Error(await res.text());
      await refreshInspProfilesDropdown(true);
      toast(`Saved reusable profile '${name.trim()}' — ready for future drawings from this company!`);
    } catch (err) {
      toast("Failed to save profile: " + (err.message || err), true);
    }
  };
}
if ($("#inspSelVerifyBtn")) {
  $("#inspSelVerifyBtn").onclick = async () => {
    const p = state.project;
    const r = inspState.selectedRowId ? inspState.rows.find((x) => x.id === inspState.selectedRowId) : null;
    if (!p || !r) return;
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/items/${encodeURIComponent(r.id)}/verify`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.data = data;
      inspState.rows = (data.rows || []).map((row) => ({ ...row }));
      inspState.imgBust = Date.now();
      renderInspectionReview();
      toast(`Balloon #${r.balloon ?? "-"} marked Verified.`);
    } catch (err) {
      toast("Failed to verify balloon: " + (err.message || err), true);
    }
  };
}
if ($("#inspTargetedRecheckBtn")) {
  $("#inspTargetedRecheckBtn").onclick = async () => {
    const p = state.project;
    if (!p) return;
    const btn = $("#inspTargetedRecheckBtn");
    btn.disabled = true;
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/targeted-recheck`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.data = data;
      inspState.rows = (data.rows || []).map((row) => ({ ...row }));
      inspState.imgBust = Date.now();
      renderInspectionReview();
      const tr = data.targeted_recheck || {};
      toast(
        `Targeted recheck: ${tr.missing_recovered || 0} missing recovered, ` +
        `${tr.duplicates_disambiguated || 0} duplicate(s) disambiguated, ` +
        `${tr.missing_not_found || 0} not found.`
      );
    } catch (err) {
      toast("Targeted recheck failed: " + (err.message || err), true);
    } finally {
      btn.disabled = false;
    }
  };
}
window.addEventListener("resize", () => {
  if (inspZoomState.mode === "fit") applyInspZoom("fit");
  else {
    syncInspCanvasSize();
    positionInspValuePopup();
  }
});

// =========================================================================
// CAD DRAWING VIEWPORT — FIT TO SCREEN, ZOOM (BUTTONS / CTRL+WHEEL) & PAN
// Scales real pixel dimensions (not CSS transform) so balloon overlays and
// click/drag coordinates stay razor-sharp and 100% accurate at every zoom.
// =========================================================================
const INSP_ZOOM_STOPS = [0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 1, 1.25, 1.5, 2, 2.5, 3, 4];
const inspZoomState = {
  mode: "fit", // "fit" | "manual"
  scale: 1,
  spaceHeld: false,
  toolPanMode: false, // Simple Draw Box / Move toggle inside Add Balloon & Rescan bars
  armed: false,
  dragging: false,
  didDrag: false,
  suppressCtxMenu: false,
  startX: 0,
  startY: 0,
  scrollL: 0,
  scrollT: 0,
  wheelRaf: 0,
  pendingScale: null,
  pendingAnchor: null,
};

function setInspToolPanMode(on) {
  inspZoomState.toolPanMode = Boolean(on);
  $$("[data-insp-submode-bar] button[data-submode]").forEach((b) => {
    const isPan = b.dataset.submode === "pan";
    b.classList.toggle("on", inspZoomState.toolPanMode ? isPan : !isPan);
  });
  updateInspZoomUI();
}

document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-insp-submode-bar] button[data-submode]");
  if (!btn) return;
  setInspToolPanMode(btn.dataset.submode === "pan");
});

function updateInspZoomUI() {
  const pctEl = $("#inspZoomPctBtn");
  const fitBtn = $("#inspZoomFitBtn");
  const pane = $("#inspImgPane");
  const pct = `${Math.round(inspZoomState.scale * 100)}%`;
  if (pctEl) pctEl.textContent = pct;
  if (fitBtn) fitBtn.classList.toggle("active", inspZoomState.mode === "fit");
  if (pane) {
    pane.classList.toggle("pan-mode", inspZoomState.spaceHeld || inspZoomState.toolPanMode);
    const toolBusy =
      !inspZoomState.toolPanMode &&
      (inspState.canvasTool === "add_balloon" || inspState.canvasTool === "rescan_region" || inspState.canvasTool === "move" || inspState.canvasTool === "draw");
    pane.classList.toggle("tool-busy", toolBusy);
  }
}

function applyInspZoom(target, { anchorClientX = null, anchorClientY = null } = {}) {
  const pane = $("#inspImgPane");
  const stage = $("#inspCanvasStage");
  const img = $("#inspReviewImg");
  if (!pane || !stage || !img || !img.naturalWidth || !img.naturalHeight) return;
  const availW = Math.max(120, pane.clientWidth - 18);
  const availH = Math.max(120, pane.clientHeight - 18);
  const natW = img.naturalWidth;
  const natH = img.naturalHeight;

  const prevScale = inspZoomState.scale || 1;
  let nextScale;
  if (target === "fit") {
    inspZoomState.mode = "fit";
    nextScale = Math.min(availW / natW, availH / natH);
    // Avoid over-upscaling tiny drawings past 200% on initial fit
    nextScale = Math.max(0.15, Math.min(2.0, nextScale));
  } else {
    inspZoomState.mode = "manual";
    nextScale = Math.max(0.15, Math.min(4.0, Number(target) || 1));
  }

  // Keep cursor point anchored when zooming with Ctrl+Wheel
  let imgX = 0;
  let imgY = 0;
  let hasAnchor = anchorClientX !== null && anchorClientY !== null;
  if (hasAnchor) {
    const sRect = stage.getBoundingClientRect();
    imgX = (anchorClientX - sRect.left) / prevScale;
    imgY = (anchorClientY - sRect.top) / prevScale;
  }

  inspZoomState.scale = nextScale;
  const w = Math.max(1, Math.round(natW * nextScale));
  const h = Math.max(1, Math.round(natH * nextScale));
  stage.style.width = `${w}px`;
  stage.style.height = `${h}px`;
  img.style.width = `${w}px`;
  img.style.height = `${h}px`;
  const cvEl = $("#inspImgCanvas");
  if (cvEl) {
    cvEl.style.width = `${w}px`;
    cvEl.style.height = `${h}px`;
  }

  const overflows = w > pane.clientWidth - 4 || h > pane.clientHeight - 4;
  pane.classList.toggle("is-zoomed", overflows);

  if (target === "fit") {
    pane.scrollLeft = 0;
    pane.scrollTop = 0;
  } else if (hasAnchor && overflows) {
    const pRect = pane.getBoundingClientRect();
    const curX = anchorClientX - pRect.left;
    const curY = anchorClientY - pRect.top;
    pane.scrollLeft = Math.max(0, Math.round(imgX * nextScale - curX + 8));
    pane.scrollTop = Math.max(0, Math.round(imgY * nextScale - curY + 8));
  }

  updateInspZoomUI();
  syncInspCanvasSize();
  positionInspValuePopup();
}

function stepInspZoom(dir) {
  const cur = inspZoomState.scale || 1;
  // Gentle, predictable steps so zoom never feels jumpy
  const step = cur < 0.6 ? 0.05 : cur < 1.5 ? 0.1 : 0.2;
  const next = Math.round((cur + dir * step) * 100) / 100;
  applyInspZoom(Math.max(0.2, Math.min(4.0, next)));
}

$("#inspZoomInBtn")?.addEventListener("click", () => stepInspZoom(1));
$("#inspZoomOutBtn")?.addEventListener("click", () => stepInspZoom(-1));
$("#inspZoomFitBtn")?.addEventListener("click", () => applyInspZoom("fit"));

// Smooth, gentle mouse-wheel & trackpad zoom (60fps throttled, clamped delta)
$("#inspImgPane")?.addEventListener("wheel", (e) => {
  e.preventDefault();
  let dy = e.deltaY;
  if (e.deltaMode === 1) dy *= 16;       // line mode
  else if (e.deltaMode === 2) dy *= 400; // page mode
  // Clamp each event so rapid mouse/trackpad flicks never jump violently
  const clamped = Math.max(-55, Math.min(55, dy));
  const factor = Math.exp(-clamped * 0.0017);
  const base = inspZoomState.pendingScale !== null ? inspZoomState.pendingScale : inspZoomState.scale;
  inspZoomState.pendingScale = Math.max(0.2, Math.min(4.0, base * factor));
  inspZoomState.pendingAnchor = { anchorClientX: e.clientX, anchorClientY: e.clientY };
  if (!inspZoomState.wheelRaf) {
    inspZoomState.wheelRaf = requestAnimationFrame(() => {
      inspZoomState.wheelRaf = 0;
      if (inspZoomState.pendingScale !== null) {
        const s = inspZoomState.pendingScale;
        const anc = inspZoomState.pendingAnchor || {};
        inspZoomState.pendingScale = null;
        inspZoomState.pendingAnchor = null;
        applyInspZoom(s, anc);
      }
    });
  }
}, { passive: false });

// Double-click empty drawing area toggles gently between Full View <-> zoomed in
$("#inspImgPane")?.addEventListener("dblclick", (e) => {
  if (inspState.canvasTool === "add_balloon" || inspState.canvasTool === "rescan_region" || inspState.canvasTool === "move") return;
  if (inspZoomState.mode === "fit") {
    applyInspZoom(Math.min(2.0, Math.max(1.0, inspZoomState.scale * 1.45)), {
      anchorClientX: e.clientX,
      anchorClientY: e.clientY,
    });
  } else {
    applyInspZoom("fit");
  }
});

// Smart Auto-Grip Panning (NO button needed!)
// - Click/tap (<6px move) selects balloons normally
// - Click/tap & drag (>=6px move) automatically turns into hand-grip & pans smoothly
// - Releasing automatically turns off hand-grip
// - Touch screens: 1-finger drag pans, 2-finger pinch zooms smoothly!
(() => {
  const pane = $("#inspImgPane");
  if (!pane) return;
  const DRAG_THRESHOLD = 5;
  const canAutoPan = () => {
    if (inspZoomState.spaceHeld || inspZoomState.toolPanMode) return true;
    const isSelect = !inspState.canvasTool || inspState.canvasTool === "select";
    return isSelect && pane.classList.contains("is-zoomed");
  };

  // Mouse smart drag (Left-drag in view/Move mode, Right-drag or Middle-drag ANYTIME including Add Balloon & Rescan!)
  pane.addEventListener("mousedown", (e) => {
    const middlePan = e.button === 1;
    const rightPan = e.button === 2;
    const smartLeftPan = e.button === 0 && canAutoPan();
    if (!middlePan && !rightPan && !smartLeftPan) return;
    if (middlePan) e.preventDefault();
    inspZoomState.armed = true;
    inspZoomState.dragging = middlePan;
    inspZoomState.didDrag = false;
    inspZoomState.suppressCtxMenu = false;
    inspZoomState.dragButton = e.button;
    inspZoomState.startX = e.clientX;
    inspZoomState.startY = e.clientY;
    inspZoomState.scrollL = pane.scrollLeft;
    inspZoomState.scrollT = pane.scrollTop;
    if (middlePan) pane.classList.add("is-panning");
  });

  window.addEventListener("mousemove", (e) => {
    if (!inspZoomState.armed) return;
    const dx = e.clientX - inspZoomState.startX;
    const dy = e.clientY - inspZoomState.startY;
    if (!inspZoomState.dragging) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      inspZoomState.dragging = true;
      inspZoomState.didDrag = true;
      if (inspZoomState.dragButton === 2) inspZoomState.suppressCtxMenu = true;
      pane.classList.add("is-panning");
    }
    pane.scrollLeft = inspZoomState.scrollL - dx;
    pane.scrollTop = inspZoomState.scrollT - dy;
  });

  const endMousePan = () => {
    if (!inspZoomState.armed && !inspZoomState.dragging) return;
    inspZoomState.armed = false;
    inspZoomState.dragging = false;
    pane.classList.remove("is-panning");
  };
  window.addEventListener("mouseup", endMousePan);
  window.addEventListener("blur", endMousePan);

  // Suppress browser context menu only when user right-click dragged to pan
  pane.addEventListener("contextmenu", (e) => {
    if (inspZoomState.suppressCtxMenu) {
      e.preventDefault();
      inspZoomState.suppressCtxMenu = false;
    }
  });

  // Swallow accidental click event right after a drag-pan
  pane.addEventListener("click", (e) => {
    if (inspZoomState.didDrag) {
      e.stopPropagation();
      e.preventDefault();
      inspZoomState.didDrag = false;
    }
  }, true);

  // Touch support: 1-finger drag pans, 2-finger pinch zooms gently
  let touchPanActive = false;
  let pinchStartDist = 0;
  let pinchStartScale = 1;
  pane.addEventListener("touchstart", (e) => {
    if (e.touches.length === 2) {
      touchPanActive = false;
      const [a, b] = [e.touches[0], e.touches[1]];
      pinchStartDist = Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY);
      pinchStartScale = inspZoomState.scale;
    } else if (e.touches.length === 1 && canAutoPan()) {
      touchPanActive = true;
      inspZoomState.startX = e.touches[0].clientX;
      inspZoomState.startY = e.touches[0].clientY;
      inspZoomState.scrollL = pane.scrollLeft;
      inspZoomState.scrollT = pane.scrollTop;
      pane.classList.add("is-panning");
    }
  }, { passive: true });
  pane.addEventListener("touchmove", (e) => {
    if (e.touches.length === 2 && pinchStartDist > 10) {
      e.preventDefault();
      const [a, b] = [e.touches[0], e.touches[1]];
      const dist = Math.hypot(b.clientX - a.clientX, b.clientY - a.clientY);
      const midX = (a.clientX + b.clientX) / 2;
      const midY = (a.clientY + b.clientY) / 2;
      // Gentle damped pinch zoom
      const ratio = Math.pow(dist / pinchStartDist, 0.8);
      applyInspZoom(pinchStartScale * ratio, { anchorClientX: midX, anchorClientY: midY });
    } else if (touchPanActive && e.touches.length === 1) {
      e.preventDefault();
      pane.scrollLeft = inspZoomState.scrollL - (e.touches[0].clientX - inspZoomState.startX);
      pane.scrollTop = inspZoomState.scrollT - (e.touches[0].clientY - inspZoomState.startY);
    }
  }, { passive: false });
  const endTouch = () => {
    touchPanActive = false;
    pinchStartDist = 0;
    pane.classList.remove("is-panning");
  };
  pane.addEventListener("touchend", endTouch);
  pane.addEventListener("touchcancel", endTouch);

  // Re-fit automatically when tab becomes visible or sidebar toggles
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (inspZoomState.mode === "fit" && pane.clientWidth > 0 && pane.clientHeight > 0) {
        applyInspZoom("fit");
      }
    }).observe(pane);
  }
})();

// Keyboard shortcuts when viewing Drawing Ballooning (Screen 2)
document.addEventListener("keydown", (e) => {
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target?.isContentEditable) return;
  const sec2 = document.querySelector('section.screen[data-screen="2"]');
  if (!sec2 || sec2.hidden) return;
  if (e.code === "Space" && !inspZoomState.spaceHeld) {
    inspZoomState.spaceHeld = true;
    e.preventDefault();
    updateInspZoomUI();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Escape" && inspState.popupRowId) { hideInspValuePopup(); return; }
  if (e.key === "+" || e.key === "=") { e.preventDefault(); stepInspZoom(1); }
  else if (e.key === "-" || e.key === "_") { e.preventDefault(); stepInspZoom(-1); }
  else if (e.key === "0") { e.preventDefault(); applyInspZoom("fit"); }
  else if (e.key === "1") { e.preventDefault(); applyInspZoom(1); }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && inspZoomState.spaceHeld) {
    inspZoomState.spaceHeld = false;
    updateInspZoomUI();
  }
});
window.addEventListener("blur", () => {
  if (inspZoomState.spaceHeld) {
    inspZoomState.spaceHeld = false;
    updateInspZoomUI();
  }
});

function setBallooningFullDiagram(full) {
  const grid = $("#ballooningGrid");
  const toggleBtn = $("#toggleGeomPaneBtn");
  if (!grid) return;
  const isFull = Boolean(full);
  grid.classList.toggle("ballooning-full", isFull);
  if (toggleBtn) {
    toggleBtn.innerHTML = isFull
      ? `<span class="material-symbols-outlined" aria-hidden="true">close_fullscreen</span> Show Geometry Table`
      : `<span class="material-symbols-outlined" aria-hidden="true">open_in_full</span> Full Page Diagram`;
    toggleBtn.setAttribute("aria-pressed", String(isFull));
  }
  try {
    localStorage.setItem("nanvi_ballooning_full", isFull ? "1" : "0");
  } catch { /* ignore storage errors */ }
  requestAnimationFrame(() => {
    applyInspZoom("fit");
    if (isFull) {
      grid.closest(".card, section.screen")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    window.dispatchEvent(new Event("resize"));
  });
}

if ($("#minimizeGeomPaneBtn")) {
  $("#minimizeGeomPaneBtn").onclick = () => setBallooningFullDiagram(true);
}
if ($("#toggleGeomPaneBtn")) {
  $("#toggleGeomPaneBtn").onclick = () => {
    const isFull = $("#ballooningGrid")?.classList.contains("ballooning-full");
    setBallooningFullDiagram(!isFull);
  };
}
try {
  if (localStorage.getItem("nanvi_ballooning_full") === "1") {
    setBallooningFullDiagram(true);
  }
} catch { /* ignore */ }

if ($("#inspAddRowBtn")) {
  $("#inspAddRowBtn").onclick = async () => {
    inspState.rows = collectInspectionRowsFromDom();
    const typ = $("#inspAddType").value;
    const cat = typ === "reference" ? "reference" : typ === "datum" ? "datum" : typ === "note" ? "note" : "inspectable";
    const nomRaw = $("#inspAddNom").value;
    const tpRaw = $("#inspAddTolP").value;
    const tmRaw = $("#inspAddTolM").value;
    const nomV = nomRaw === "" ? null : +nomRaw;
    const tpV = tpRaw === "" ? null : +tpRaw;
    const tmV = tmRaw === "" ? null : +tmRaw;
    const rawBal = ($("#inspAddBalloon")?.value || "").trim();
    const nextBal = inspState.rows.reduce((mx, r) => {
      const n = parseInt(String(r.balloon || ""), 10);
      return Number.isFinite(n) && n > mx ? n : mx;
    }, 0) + 1;
    const specInput = ($("#inspAddChar")?.value || "").trim();
    const specVal = specInput || `${nomRaw || "0"}`;
    const partDescVal = ($("#inspAddPartDesc")?.value || "").trim();
    const descVal = ($("#inspAddDesc")?.value || "").trim();
    inspState.rows.push({
      id: null,
      balloon: rawBal || String(nextBal),
      parameter: specVal,
      part_description: partDescVal,
      source: "added",
      classification: $("#inspAddClass")?.value || "none",
      view: "",
      type: typ,
      characteristic: specVal,
      specification: specVal,
      unit: $("#inspAddUnit").value,
      nominal: nomV,
      tol_plus: tpV,
      tol_minus: tmV,
      min: nomV != null && tmV != null ? nomV - tmV : null,
      max: nomV != null && tpV != null ? nomV + tpV : null,
      description: descVal,
      notes: descVal,
      category: cat,
      confidence: 1.0,
      needs_review: false,
      action: "add",
    });
    if ($("#inspAddBalloon")) $("#inspAddBalloon").value = "";
    if ($("#inspAddPartDesc")) $("#inspAddPartDesc").value = "";
    if ($("#inspAddDesc")) $("#inspAddDesc").value = "";
    $("#inspAddChar").value = $("#inspAddNom").value = $("#inspAddTolP").value = $("#inspAddTolM").value = "";
    await saveAndRegenerateInspection();
  };
}

if ($("#inspSaveRegenBtn")) $("#inspSaveRegenBtn").onclick = saveAndRegenerateInspection;
if ($("#inspRefreshBtn")) $("#inspRefreshBtn").onclick = () => loadInspectionReview(true);
if ($("#inspValueMode")) {
  $("#inspValueMode").onchange = async (e) => {
    const p = state.project;
    if (!p) return;
    const valueMode = e.target.value || "nominal";
    try {
      if (inspState.dirty && $("#inspReviewTbl tbody tr[data-idx]")) {
        await saveAndRegenerateInspection({ keepFocus: false, silentToast: true });
      }
      const res = await fetch(`/api/inspection/projects/${p.id}/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value_mode: valueMode }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.projectId = p.id;
      inspState.data = data;
      inspState.rows = (data.rows || []).map((r) => ({ ...r }));
      if (data.stage3d) {
        insp3dState.projectId = p.id;
        insp3dState.preferTableModel = true;
        renderInspection3dPanel(data.stage3d);
      } else {
        await runInspectionBuild3d(true, false);
      }
      renderInspectionReview();
      toast(`3D build value basis set to ${valueMode} and model rebuilt!`);
    } catch (err) {
      toast("Failed to update 3D build basis: " + (err.message || err), true);
    }
  };
}
if ($("#measBuild3dGo5Btn")) {
  $("#measBuild3dGo5Btn").onclick = async () => {
    const saved = await saveAndRegenerateInspection();
    if (saved) {
      if (!saved.stage3d) await runInspectionBuild3d(true, false);
      insp3dState.preferTableModel = true;
      go(4);
    }
  };
}
if ($("#inspNumberingOrder")) {
  $("#inspNumberingOrder").onchange = async (e) => {
    const p = state.project;
    if (!p) return;
    const order = e.target.value || "reading";
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ numbering_order: order }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.projectId = p.id;
      inspState.data = data;
      inspState.rows = (data.rows || []).map((r) => ({ ...r }));
      inspState.deletedIds = [];
      renderInspectionReview();
      toast(`Auto-numbering order set to ${order}.`);
    } catch (err) {
      toast("Failed to update numbering order: " + (err.message || err), true);
    }
  };
}
if ($("#inspBalloonMode")) {
  $("#inspBalloonMode").onchange = async (e) => {
    const p = state.project;
    if (!p) return;
    const bmode = e.target.value || "preserve_existing";
    try {
      const res = await fetch(`/api/inspection/projects/${p.id}/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ balloon_mode: bmode }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      inspState.projectId = p.id;
      inspState.data = data;
      inspState.rows = (data.rows || []).map((r) => ({ ...r }));
      inspState.deletedIds = [];
      inspState.imgBust = Date.now();
      renderInspectionReview();
      toast(bmode === "fresh" ? "Fresh sequential ballooning (1..N) enabled across all items." : "Switched to preserving drawing balloons.");
    } catch (err) {
      toast("Failed to update balloon mode: " + (err.message || err), true);
    }
  };
}
async function applyInspVisualSettings(patch, okMsg) {
  const p = state.project;
  if (!p) return;
  try {
    const res = await fetch(`/api/inspection/projects/${p.id}/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    inspState.projectId = p.id;
    inspState.data = data;
    inspState.rows = (data.rows || []).map((r) => ({ ...r }));
    inspState.deletedIds = [];
    inspState.imgBust = Date.now();
    renderInspectionReview();
    if (okMsg) toast(okMsg);
  } catch (err) {
    toast("Failed to update visual settings: " + (err.message || err), true);
  }
}
function syncCustomizePanelScope(preferSelected = false) {
  const r = inspState.selectedRowId ? inspState.rows.find((x) => x.id === inspState.selectedRowId) : null;
  if (!r) {
    inspState.customizeScope = "all";
  } else if (preferSelected || !inspState.customizeScope) {
    inspState.customizeScope = "selected";
  }
  const scope = inspState.customizeScope === "selected" && r ? "selected" : "all";
  inspState.customizeScope = scope;
  const selBtn = $("#inspScopeSelectedBtn");
  const allBtn = $("#inspScopeAllBtn");
  const lbl = $("#inspCustomizeTargetLbl");
  const colLbl = $("#inspColorScopeLbl");
  if (selBtn) {
    selBtn.disabled = !r;
    selBtn.textContent = r ? `Selected (#${r.balloon ?? "-"})` : "Selected";
    selBtn.classList.toggle("on", scope === "selected");
  }
  if (allBtn) allBtn.classList.toggle("on", scope === "all");
  if (lbl) lbl.textContent = scope === "selected" && r ? `Apply to: Balloon #${r.balloon ?? "-"}` : "Apply to: All Balloons";
  if (colLbl) colLbl.textContent = scope === "selected" && r ? `Balloon #${r.balloon ?? "-"} Color` : "One Color (All)";
  if (scope === "selected" && r) {
    if ($("#inspBadgeShape")) $("#inspBadgeShape").value = r.badge_shape || "auto_cls";
    if ($("#inspColorAll")) $("#inspColorAll").value = r.balloon_color || (inspState.data?.settings?.dim_color || "#1d4ed8");
  } else {
    if ($("#inspBadgeShape")) $("#inspBadgeShape").value = (inspState.data?.settings?.badge_shape) || "auto_cls";
    if ($("#inspColorAll")) $("#inspColorAll").value = (inspState.data?.settings?.dim_color) || "#1d4ed8";
  }
}
if ($("#inspCustomizeScopeSeg")) {
  $("#inspCustomizeScopeSeg").onclick = (e) => {
    const btn = e.target.closest("button[data-scope]");
    if (!btn || btn.disabled) return;
    inspState.customizeScope = btn.dataset.scope === "selected" ? "selected" : "all";
    syncCustomizePanelScope(false);
  };
}
if ($("#inspCustomizeBtn") && $("#inspCustomizePanel")) {
  $("#inspCustomizeBtn").onclick = (e) => {
    e.stopPropagation();
    syncCustomizePanelScope(Boolean(inspState.selectedRowId));
    $("#inspCustomizePanel").hidden = !$("#inspCustomizePanel").hidden;
  };
  if ($("#inspCustomizeCloseBtn")) {
    $("#inspCustomizeCloseBtn").onclick = () => { $("#inspCustomizePanel").hidden = true; };
  }
  document.addEventListener("click", (ev) => {
    const p = $("#inspCustomizePanel");
    const b = $("#inspCustomizeBtn");
    if (p && !p.hidden && !p.contains(ev.target) && ev.target !== b && !b?.contains(ev.target)) {
      p.hidden = true;
    }
  });
}
if ($("#inspBadgeShape")) {
  $("#inspBadgeShape").onchange = (e) => {
    const shape = e.target.value || "auto_cls";
    if (inspState.customizeScope === "selected" && inspState.selectedRowId) {
      const ov = shape === "auto_cls" ? "" : shape;
      applySelectedItemStyle({ badge_shape: ov }, ov ? `Updated selected balloon shape to ${ov}.` : "Reset selected balloon shape to default.");
    } else {
      applyInspVisualSettings({ badge_shape: shape }, `All balloons badge shape set to ${shape.replace(/_/g, " ")}.`);
    }
  };
}
if ($("#inspBalloonStyle")) {
  $("#inspBalloonStyle").onchange = (e) => {
    const style = e.target.value || "outline_glow";
    applyInspVisualSettings({ balloon_style: style }, `Balloon display style set to ${style.replace(/_/g, " ")}.`);
  };
}
if ($("#inspColorAllBtn") && $("#inspColorAll")) {
  $("#inspColorAllBtn").onclick = () => {
    const c = $("#inspColorAll").value || "#1d4ed8";
    if (inspState.customizeScope === "selected" && inspState.selectedRowId) {
      applySelectedItemStyle({ balloon_color: c }, `Applied ${c} to selected balloon only.`);
    } else {
      applyInspVisualSettings(
        { dim_color: c, gdt_color: c, ref_color: c, review_color: c },
        `Applied ${c} to all balloons and regenerated sheets.`
      );
    }
  };
}
for (const [sel, key] of [
  ["#inspColorDim", "dim_color"],
  ["#inspColorGdt", "gdt_color"],
  ["#inspColorRef", "ref_color"],
  ["#inspColorReview", "review_color"],
]) {
  if ($(sel)) {
    $(sel).oninput = (e) => {
      if (inspState.data) {
        inspState.data.settings = { ...(inspState.data.settings || {}), [key]: e.target.value };
        drawInspCanvas();
      }
    };
    $(sel).onchange = (e) => applyInspVisualSettings({ [key]: e.target.value }, "Updated balloon highlight color and regenerated sheets.");
  }
}
if ($("#inspRenumberBtn")) {
  $("#inspRenumberBtn").onclick = () => {
    if (!inspState.rows || !inspState.rows.length) return;
    const raw = ($("#inspRenumberStart")?.value || "1").trim();
    const m = raw.match(/^([A-Za-z_-]*)(\d+)$/);
    if (!m) {
      toast("Enter a number like 1 or prefix+number like B1.", true);
      return;
    }
    const prefix = m[1] || "";
    let seq = parseInt(m[2], 10);
    for (const r of inspState.rows) {
      if (r.category === "inspectable") {
        r.balloon_number = prefix ? `${prefix}${seq}` : seq;
        seq += 1;
      }
    }
    renderInspectionReview();
    toast(`Renumbered inspectable balloons starting from ${prefix}${m[2]}. Click "Save Edits, Build 3D & Update Reports" to apply to PDF/Excel.`);
  };
}
if ($("#inspImgModeSeg")) {
  $("#inspImgModeSeg").onclick = (e) => {
    const btn = e.target.closest("button[data-mode]");
    if (!btn) return;
    inspState.imgMode = btn.dataset.mode;
    $$("#inspImgModeSeg button").forEach((b) => b.classList.toggle("on", b === btn));
    setStep2DiagramMode("diagram");
    renderInspectionReview();
  };
}
if ($("#inspPrintSheetBtn")) {
  $("#inspPrintSheetBtn").onclick = () => {
    const urls = inspState.data?.urls;
    const printSrc = urls?.printable || urls?.overlay;
    if (!printSrc) {
      toast("Load a drawing first to print the shop-floor sheet.", true);
      return;
    }
    const w = window.open("", "_blank");
    if (!w) {
      if (urls?.printable_pdf) window.open(urls.printable_pdf, "_blank");
      return;
    }
    const titleTxt = esc(inspState.data?.drawing_name || "Shop-Floor Inspection Sheet");
    w.document.write(
      `<!doctype html><html><head><title>${titleTxt}</title>` +
      `<style>@page{margin:8mm;size:landscape;}body{margin:0;background:#fff;display:flex;align-items:center;justify-content:center;min-height:100vh;}` +
      `img{max-width:100%;max-height:100vh;width:auto;height:auto;object-fit:contain;}</style></head>` +
      `<body><img src="${printSrc}" onload="setTimeout(()=>{window.focus();window.print();},150)"/></body></html>`
    );
    w.document.close();
  };
}

async function renderExports() {
  const p = state.project;
  if (!p) return;
  await loadInspectionReview();
  if (insp3dState.projectId !== p.id || !insp3dState.data?.build3d) {
    await runInspectionBuild3d(false, false);
  }
  const useInspUrls = Boolean(insp3dState.projectId === p.id && insp3dState.data?.build3d?.ok && insp3dState.data?.urls);
  const info = {
    step: ["STEP", "Editable 3D CAD solid — opens in SolidWorks, AutoCAD, Fusion 360, FreeCAD."],
    stl: ["STL", "3D Printable triangle mesh for slicers and CAM."],
    glb: ["GLB", "Web & AR 3D model format."],
  };
  $("#exports").innerHTML = Object.entries(info)
    .map(
      ([k, [n, d]]) => {
        const href = useInspUrls ? insp3dState.data.urls[k] : null;
        return `<div class="ex"><div class="fmt">${n}</div><p>${d}</p>${href
          ? `<a class="btn primary" href="${href}" download>Download .${k}</a>`
          : `<button class="btn" disabled>Build 3D from table first</button>`
          }</div>`;
      }
    )
    .join("");
}

/* ---------- 7. History ---------- */
async function loadHistory() {
  const rows = await api("/projects");
  $("#histTbl tbody").innerHTML =
    rows
      .map(
        (r) =>
          `<tr><td><b>${esc(r.drawing_name)}</b></td><td>${esc(r.file_type.toUpperCase())}</td><td><span class="badge ${r.processing_status === "model_generated" ? "ok" : r.processing_status === "failed" ? "bad" : "warn"
          }">${esc(r.processing_status.replace("_", " "))}</span></td><td>${r.model_count}</td><td class="hint" style="font-size:12px">${new Date(
            r.uploaded_at + "Z"
          ).toLocaleDateString()}</td><td><div class="hist-act-row"><button class="btn sm primary" data-open="${r.id}">Open 3D</button><button class="btn sm" data-del="${r.id
          }">Delete</button></div></td></tr>`
      )
      .join("") || `<tr><td colspan="6" class="hint" style="padding:16px">No drawings uploaded yet.</td></tr>`;
  if (state.project) showLog(state.project);
}

function showLog(p) {
  $("#histLog").innerHTML = p.history
    .map(
      (h) =>
        `<li><b>${esc(h.stage)}</b> ${esc(h.result)}<small>${new Date(h.created_at + "Z").toLocaleString()}${h.warnings ? " - " + esc(h.warnings) : ""
        }</small></li>`
    )
    .join("");
}

$("#histTbl").addEventListener("click", async (e) => {
  const o = e.target.closest("[data-open]"), d = e.target.closest("[data-del]");
  if (o) {
    const p = await api(`/projects/${o.dataset.open}`);
    state.lastGen = null;
    insp3dState.projectId = null;
    insp3dState.data = null;
    setProject(p);
    state.maxStep = 9;
    showLog(p);
    go(p.processing_status === "failed" ? 2 : 4);
  }
  if (d && await nanviConfirm({
    title: "Delete Drawing Project?",
    message: "This will permanently delete this drawing, extracted dimensions, and generated 3D models.",
    confirmText: "Delete Project",
    danger: true,
  })) {
    await api(`/projects/${d.dataset.del}`, { method: "DELETE" });
    if (state.project?.id === d.dataset.del) setProject(null);
    loadHistory();
  }
});
if ($("#refreshHistBtn")) $("#refreshHistBtn").onclick = loadHistory;

$("#uxQuickUploadTile")?.addEventListener("click", () => $("#file")?.click());
$("#uxQuickLastProjTile")?.addEventListener("click", async () => {
  const firstOpenBtn = $("#histTbl tbody button[data-open]") || $("#histTbl tbody [data-open]");
  if (firstOpenBtn) {
    firstOpenBtn.click();
  } else {
    await loadHistory();
    const btn = $("#histTbl tbody [data-open]");
    if (btn) btn.click();
    else toast("Upload a drawing first to open it.", true);
  }
});
$("#projHistSearch")?.addEventListener("input", (e) => {
  const q = (e.target.value || "").trim().toLowerCase();
  $$("#histTbl tbody tr").forEach((tr) => {
    tr.style.display = !q || tr.textContent.toLowerCase().includes(q) ? "" : "none";
  });
});

/* ---------- 3b, 5, 6, 7, 8, 9. Manufacturing Feasibility, GD&T, TFC, Quotation, Statistics & Work Standard ---------- */
let currentIntelData = null;

// Universal auto-save state so any column edit in Manufacturing Feasibility, Measurement Feasibility,
// Review table, or GD&T persists immediately across the total application and stays endlessly re-enterable.
const universalSyncState = {
  mfgDirty: false,
  mfgTimer: null,
  gdtDirty: false,
  gdtTimer: null,
  measDirty: false,
  measTimer: null,
};

function hasPendingUniversalSaves() {
  return Boolean(
    inspState.dirty ||
    inspState._rebuildTimer ||
    universalSyncState.mfgDirty ||
    universalSyncState.mfgTimer ||
    universalSyncState.gdtDirty ||
    universalSyncState.gdtTimer ||
    universalSyncState.measDirty ||
    universalSyncState.measTimer
  );
}

async function flushPendingUniversalSaves() {
  const tasks = [];
  if (inspState.dirty || inspState._rebuildTimer) {
    if (inspState._rebuildTimer) {
      clearTimeout(inspState._rebuildTimer);
      inspState._rebuildTimer = null;
    }
    if (state.project && $("#inspReviewTbl tbody tr[data-idx]")) {
      tasks.push(saveAndRegenerateInspection({ keepFocus: false, silentToast: true }).catch(() => null));
    } else {
      inspState.dirty = false;
    }
  }
  if (universalSyncState.mfgDirty || universalSyncState.mfgTimer) {
    if (universalSyncState.mfgTimer) {
      clearTimeout(universalSyncState.mfgTimer);
      universalSyncState.mfgTimer = null;
    }
    if (state.project && $("#mfgFeasTbl tbody tr[data-pid]")) {
      tasks.push(saveManufacturingFeasibility({ silentToast: true, keepFocus: false }).catch(() => null));
    } else {
      universalSyncState.mfgDirty = false;
    }
  }
  if (universalSyncState.gdtDirty || universalSyncState.gdtTimer) {
    if (universalSyncState.gdtTimer) {
      clearTimeout(universalSyncState.gdtTimer);
      universalSyncState.gdtTimer = null;
    }
    if (state.project && $("#gdtControlsTbl tbody tr[data-gid]")) {
      tasks.push(saveGdtFeasibility({ silentToast: true, keepFocus: false }).catch(() => null));
    } else {
      universalSyncState.gdtDirty = false;
    }
  }
  if (universalSyncState.measDirty || universalSyncState.measTimer) {
    if (universalSyncState.measTimer) {
      clearTimeout(universalSyncState.measTimer);
      universalSyncState.measTimer = null;
    }
    if (state.project && $("#dimTbl tbody tr[data-pid]")) {
      tasks.push(saveMeasurementFeasibility({ rebuild3d: false, silentToast: true, keepFocus: false }).catch(() => null));
    } else {
      universalSyncState.measDirty = false;
    }
  }
  if (tasks.length) {
    await Promise.all(tasks);
  }
}

function updateMfgFeasBadge(params) {
  const list = params || feasState.parameters || [];
  const yesM = list.filter((x) => x.manufacturing_feasibility === "Yes").length;
  const noM = list.filter((x) => x.manufacturing_feasibility === "No").length;
  const pendM = list.filter((x) => x.manufacturing_feasibility === "Pending Verification").length;
  const yesMeas = list.filter((x) => x.measurement_feasibility === "Yes").length;
  const noMeas = list.filter((x) => x.measurement_feasibility === "No").length;
  const pendMeas = list.filter((x) => x.measurement_feasibility === "Pending Verification").length;
  if ($("#mfgFeasCountBadge")) {
    $("#mfgFeasCountBadge").textContent = `Meas Yes: ${yesMeas} | Mfg Yes: ${yesM} / No: ${noM} / Pending: ${pendM}`;
  }
  if ($("#mfgEgfTabPill")) {
    const rowCount = (currentEgf01 && currentEgf01.project_id === state.project?.id)
      ? (currentEgf01.summary?.total_rows ?? list.length)
      : list.length;
    $("#mfgEgfTabPill").textContent = `${rowCount} Rows`;
  }
  if ($("#mfgEgfQuickStatus")) {
    $("#mfgEgfQuickStatus").textContent = `Mfg Y:${yesM} N:${noM} P:${pendM} · Meas Y:${yesMeas} N:${noMeas} P:${pendMeas}`;
    $("#mfgEgfQuickStatus").className = `badge ${noM > 0 || noMeas > 0 ? "bad" : (pendM === 0 && pendMeas === 0 && list.length > 0 ? "ok" : "warn")}`;
  }
}

let currentMfgSubTab = "characteristics";

async function switchMfgSubTab(tabName = "characteristics", { skipFlush = false } = {}) {
  const valid = ["characteristics", "feasibility", "egf01"];
  const target = valid.includes(tabName) ? tabName : "characteristics";
  if (!skipFlush && typeof hasPendingUniversalSaves === "function" && hasPendingUniversalSaves()) {
    await flushPendingUniversalSaves().catch(() => null);
  }
  currentMfgSubTab = target;
  $$("#mfgSubTabs [data-mfg-tab]").forEach((btn) => {
    const active = btn.dataset.mfgTab === target;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $$("[data-mfg-pane]").forEach((pane) => {
    pane.hidden = pane.dataset.mfgPane !== target;
  });
  if (target === "egf01") {
    await renderEgf01Report(false);
  } else if (target === "feasibility" && state.project) {
    await renderManufacturingFeasibility({ skipReloadInspection: true, keepFocus: false });
  } else if (target === "characteristics" && state.project) {
    if (!inspState.rows?.length) loadInspectionReview();
  }
}

$("#mfgSubTabs")?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mfg-tab]");
  if (btn) switchMfgSubTab(btn.dataset.mfgTab);
});

document.addEventListener("click", (e) => {
  const gotoBtn = e.target.closest("[data-mfg-goto]");
  if (gotoBtn) {
    switchMfgSubTab(gotoBtn.dataset.mfgGoto);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
});

$("#mfgEgfQuickEditBtn")?.addEventListener("click", () => switchMfgSubTab("egf01"));

$("#openEgfFromStatsBtn")?.addEventListener("click", () => {
  go(3);
  setTimeout(() => switchMfgSubTab("egf01"), 60);
});

async function openEgf01PreviewWithSync() {
  if (!state.project) return;
  if (typeof hasPendingUniversalSaves === "function" && hasPendingUniversalSaves()) {
    await flushPendingUniversalSaves().catch(() => null);
  }
  openPdfPreviewModal(
    `EG-F-01 Feasibility Report — ${state.project.drawing_name}`,
    `${API}/projects/${state.project.id}/feasibility-report/export/pdf?t=${Date.now()}`,
    `EG-F-01_${state.project.drawing_name || "Report"}.pdf`
  );
}

async function downloadEgf01WithSync(format) {
  if (!state.project) return;
  if (typeof hasPendingUniversalSaves === "function" && hasPendingUniversalSaves()) {
    await flushPendingUniversalSaves().catch(() => null);
  }
  window.open(`${API}/projects/${state.project.id}/feasibility-report/export/${format}`, "_blank");
}

$("#mfgEgfQuickPreviewBtn")?.addEventListener("click", openEgf01PreviewWithSync);
$("#mfgEgfQuickExcelBtn")?.addEventListener("click", () => downloadEgf01WithSync("excel"));
$("#mfgEgfQuickPdfBtn")?.addEventListener("click", () => downloadEgf01WithSync("pdf"));

async function renderManufacturingFeasibility({ skipReloadInspection = false, keepFocus = false } = {}) {
  if (!skipReloadInspection) loadInspectionReview();
  const p = state.project;
  if (!p) return;
  const [paramsRes, intelRes] = await Promise.all([
    api(`/projects/${p.id}/parameters`).catch(() => ({ parameters: [] })),
    api(`/projects/${p.id}/intelligence`).catch(() => null),
  ]);
  const params = paramsRes.parameters || [];
  feasState.parameters = params;
  if (intelRes) currentIntelData = intelRes;

  updateMfgFeasBadge(params);
  if (currentMfgSubTab === "egf01" && !keepFocus) {
    renderEgf01Report(false).catch(() => { });
  }

  const tbody = $("#mfgFeasTbl tbody");
  if (!tbody) return;
  if (keepFocus && document.activeElement?.closest("#mfgFeasTbl")) {
    return;
  }
  tbody.innerHTML = params.map((r) => {
    const inspId = r.inspection_row_id || (String(r.parameter_key || "").startsWith("boc_") ? String(r.parameter_key).slice(4) : "");
    return `
    <tr data-pid="${esc(r.id)}" data-pkey="${esc(r.parameter_key || r.parameter || "")}" data-insp-id="${esc(inspId)}">
      <td><b>${esc(r.balloon_number || r.serial_number)}</b></td>
      <td style="min-width:170px"><input type="text" class="feas-comment-inp mf-pdesc" value="${esc(r.parameter_description || "")}" placeholder="Name..." style="min-width:165px"/></td>
      <td><span class="spec-immutable" title="${esc(r.original_value || "")}">${esc(r.original_value || "")}</span></td>
      <td><input type="text" class="feas-comment-inp mf-msys" list="measSystemSuggestions" value="${esc(r.measurement_system || "")}" placeholder="Type to search or enter tool..." style="min-width:190px"/></td>
      <td>${renderFeasSelectHtml(r.measurement_feasibility, "mf-mstatus")}</td>
      <td><textarea rows="2" class="feas-comment-inp mf-mcmt" placeholder="Gauge / MSA notes...">${esc(r.measurement_comments || "")}</textarea></td>
      <td><input type="text" class="feas-comment-inp mf-proc" list="mfgProcessSuggestions" value="${esc(r.manufacturing_process || "")}" placeholder="Type to search or enter process..." style="min-width:190px"/></td>
      <td>${renderFeasSelectHtml(r.manufacturing_feasibility, "mf-status")}</td>
      <td><textarea rows="2" class="feas-comment-inp mf-cmt" placeholder="Tooling, fixture, machine limits...">${esc(r.manufacturing_comments || "")}</textarea></td>
    </tr>
  `;
  }).join("") || `<tr><td colspan="9" class="hint" style="padding:14px">Upload a drawing to review unified measurement &amp; manufacturing feasibility per parameter.</td></tr>`;
}

function collectMfgFeasItemsFromDom() {
  return $$("#mfgFeasTbl tbody tr[data-pid]").map((tr) => ({
    id: tr.dataset.pid,
    parameter_key: tr.dataset.pkey,
    parameter_description: ($(".mf-pdesc", tr)?.value || "").trim(),
    measurement_system: ($(".mf-msys", tr)?.value || "").trim(),
    measurement_feasibility: $(".mf-mstatus", tr)?.value || "Pending Verification",
    measurement_comments: $(".mf-mcmt", tr)?.value || "",
    manufacturing_process: ($(".mf-proc", tr)?.value || "").trim(),
    manufacturing_feasibility: $(".mf-status", tr)?.value || "Pending Verification",
    manufacturing_comments: $(".mf-cmt", tr)?.value || "",
  }));
}

async function saveManufacturingFeasibility({ silentToast = false, keepFocus = false } = {}) {
  const p = state.project;
  if (!p) return null;
  if (universalSyncState.mfgTimer) {
    clearTimeout(universalSyncState.mfgTimer);
    universalSyncState.mfgTimer = null;
  }
  const items = collectMfgFeasItemsFromDom();
  if (!items.length) {
    universalSyncState.mfgDirty = false;
    return null;
  }
  try {
    const res = await api(`/projects/${p.id}/parameters/feasibility`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    universalSyncState.mfgDirty = false;
    if (res?.parameters) {
      feasState.parameters = res.parameters;
      updateMfgFeasBadge(res.parameters);
    }
    if (res?.gdt_controls) {
      feasState.gdtControls = res.gdt_controls;
      if ($("#gdtControlsTbl tbody") && !document.activeElement?.closest("#gdtControlsTbl")) {
        renderGdtTableRows(res.gdt_controls);
      }
    }
    if (!keepFocus) {
      await renderManufacturingFeasibility({ skipReloadInspection: true, keepFocus: false });
    }
    renderDims().catch(() => { });
    if (!silentToast) {
      toast("Unified Measurement & Manufacturing feasibility decisions synced across entire application!");
    }
    return res;
  } catch (e) {
    if (!silentToast) toast("Save feasibility failed: " + (e.message || e), true);
    return null;
  }
}

function scheduleMfgFeasAutoSave(immediate = false) {
  universalSyncState.mfgDirty = true;
  if (universalSyncState.mfgTimer) {
    clearTimeout(universalSyncState.mfgTimer);
    universalSyncState.mfgTimer = null;
  }
  universalSyncState.mfgTimer = setTimeout(() => {
    universalSyncState.mfgTimer = null;
    saveManufacturingFeasibility({ silentToast: true, keepFocus: true });
  }, immediate ? 120 : 550);
}

$("#mfgFeasTbl")?.addEventListener("input", (e) => {
  const tr = e.target.closest("tr[data-pid]");
  if (!tr) return;
  if (e.target.classList.contains("mf-pdesc")) {
    const val = e.target.value;
    const inspId = tr.dataset.inspId || (String(tr.dataset.pkey || "").startsWith("boc_") ? String(tr.dataset.pkey).slice(4) : "");
    const fp = (feasState.parameters || []).find((x) => x.id === tr.dataset.pid);
    if (fp) fp.parameter_description = val;
    if (inspId) {
      const inspTr = $(`#inspReviewTbl tbody tr[data-id="${CSS.escape(inspId)}"]`);
      const inspInp = inspTr ? $(".ir-part-desc", inspTr) : null;
      if (inspInp && inspInp.value !== val) inspInp.value = val;
      const ir = (inspState.rows || []).find((x) => x.id === inspId);
      if (ir) ir.part_description = val;
    }
  }
  scheduleMfgFeasAutoSave(false);
});

$("#mfgFeasTbl")?.addEventListener("change", (e) => {
  const tr = e.target.closest("tr[data-pid]");
  if (!tr) return;
  scheduleMfgFeasAutoSave(true);
});

$("#dimTbl")?.addEventListener("input", (e) => {
  if (!e.target.closest("tr[data-pid]")) return;
  universalSyncState.measDirty = true;
  if (universalSyncState.measTimer) clearTimeout(universalSyncState.measTimer);
  universalSyncState.measTimer = setTimeout(() => {
    universalSyncState.measTimer = null;
    universalSyncState.measDirty = false;
    saveMeasurementFeasibility({ rebuild3d: false, silentToast: true, keepFocus: true });
  }, 600);
});

$("#dimTbl")?.addEventListener("change", (e) => {
  if (!e.target.closest("tr[data-pid]")) return;
  universalSyncState.measDirty = true;
  if (universalSyncState.measTimer) clearTimeout(universalSyncState.measTimer);
  universalSyncState.measTimer = setTimeout(() => {
    universalSyncState.measTimer = null;
    universalSyncState.measDirty = false;
    saveMeasurementFeasibility({ rebuild3d: false, silentToast: true, keepFocus: true });
  }, 150);
});

$("#mfgFeasSearch")?.addEventListener("input", (e) => {
  const q = (e.target.value || "").trim().toLowerCase();
  $$("#mfgFeasTbl tbody tr[data-pid]").forEach((tr) => {
    const txt = tr.textContent + " " + [...tr.querySelectorAll("input,textarea")].map((i) => i.value).join(" ");
    tr.style.display = !q || txt.toLowerCase().includes(q) ? "" : "none";
  });
});

if ($("#saveMfgFeasBtn")) {
  $("#saveMfgFeasBtn").onclick = () => saveManufacturingFeasibility({ silentToast: false, keepFocus: false });
}

// Strict ASME Y14.5 / ISO 1101 GD&T validation (ONLY the 14 geometric characteristics allowed)
const GDT_NON_ALLOWED_RE = /[↔↕↧↓√⌴⌵±]|\b(?:ra|rz|rp|rt)\s*[≤<=]?\s*\d/i;
const GDT_ALLOWED_SYMBOL_OR_KEYWORD_RE =
  /[⎯⏤⏥○◯⌭∥⫽⟂⊥∠⌖◎⌯⌒⌓↗⌰]|^\s*\[?\s*—\s*(?:\|\s*|\s+)(?:[Ø⌀@]\s*)?\d|\b(?:straightness|flatness|circularity|roundness|cylindricity|parallelism|parallel|perpendicularity|perpendicular|perp|angularity|true\s+position|position|pos|concentricity|coaxiality|coaxial|symmetry|profile\s+of\s+a\s+(?:line|surface)|(?:line|surface)\s+profile|(?:circular|total)\s+runout|runout)\b|(?:^|[\[\|\s])(?:\/\/|_\|_|\[_\]|\(\+\)|\(\(O\)\)|=\|=|\/O\/)/i;

function isStrictGdtCalloutText(raw) {
  const s = String(raw || "").trim();
  if (!s) return false;
  if (GDT_NON_ALLOWED_RE.test(s)) return false;
  if (s.includes("°") && !s.includes("|") && !/\bangularity\b/i.test(s)) return false;
  return GDT_ALLOWED_SYMBOL_OR_KEYWORD_RE.test(s);
}

function updateGdtSyncBadge(controls, statusLabel = "GD&T Only · Synced") {
  const list = controls || feasState.gdtControls || [];
  const yesG = list.filter((c) => c.engineer_achievable === "Yes").length;
  const noG = list.filter((c) => c.engineer_achievable === "No").length;
  const pendG = list.filter((c) => c.engineer_achievable !== "Yes" && c.engineer_achievable !== "No").length;
  if ($("#gdtFeasCountBadge")) {
    $("#gdtFeasCountBadge").textContent = `Yes: ${yesG} | No: ${noG} | Pending: ${pendG}`;
  }
  if ($("#gdtSyncBadge")) {
    $("#gdtSyncBadge").textContent = `${statusLabel} (${list.length} GD&T · Y:${yesG} N:${noG} P:${pendG})`;
  }
}

function renderGdtTableRows(controls, { keepFocus = false } = {}) {
  const gdtTbl = $("#gdtControlsTbl tbody");
  if (!gdtTbl) return;
  const validList = controls || [];
  feasState.gdtControls = validList;

  updateGdtSyncBadge(validList);
  if (keepFocus && document.activeElement?.closest("#gdtControlsTbl")) {
    return;
  }

  gdtTbl.innerHTML = validList.map((ctrl) => {
    const datums = Array.isArray(ctrl.datums) ? ctrl.datums : [];
    const specTxt = ctrl.original_value || ctrl.raw || `${ctrl.symbol || ""} ${ctrl.tolerance_zone || ""}`.trim();
    const tolZone = ctrl.tolerance_zone || (ctrl.tolerance != null ? `${Number(ctrl.tolerance).toFixed(3)} mm` : "Unspecified");
    const cid = ctrl.id || ctrl.characteristic_key || "";
    const ckey = ctrl.characteristic_key || "";
    const linkedPid = ctrl.linked_param_id || "";
    const instVal = ctrl.inspection_instrument || ctrl.inspection || "";
    return `
      <tr data-gid="${esc(cid)}" data-gkey="${esc(ckey)}" data-linked-pid="${esc(linkedPid)}">
        <td><span class="badge in-draw">${esc(ctrl.category || "Location")}</span></td>
        <td style="font-size:18px;font-weight:bold;color:var(--acc);">${esc(ctrl.symbol || "⌖")}</td>
        <td><b>${esc(ctrl.control_name || ctrl.name || "Position")}</b></td>
        <td><span class="spec-immutable" title="Original GD&T specification">${esc(specTxt)}</span></td>
        <td><code>${esc(tolZone)}</code></td>
        <td><span class="badge ${ctrl.modifier === "MMC" ? "ok" : "pt"}">${esc(ctrl.modifier || "RFS")}</span></td>
        <td>${datums.length ? datums.map((d) => `<b style="padding:2px 6px;background:var(--panel2);border:1px solid var(--line);border-radius:4px;margin-right:3px;">${esc(d)}</b>`).join("") : `<span class="mut">${ctrl.category === "Form" || ctrl.category === "Profile" ? "None (Form/Profile)" : "Missing Datum"}</span>`}</td>
        <td><input type="text" class="feas-comment-inp gdt-eng-inst" list="measSystemSuggestions" value="${esc(instVal)}" placeholder="Select or type instrument..." style="min-width:170px"/></td>
        <td>${renderSysAssessHtml(ctrl.system_achievable, ctrl.system_reason)}</td>
        <td>${renderFeasSelectHtml(ctrl.engineer_achievable, "gdt-eng-status")}</td>
        <td><textarea rows="2" class="feas-comment-inp gdt-eng-cmt" placeholder="Machining / fixture / metrology notes...">${esc(ctrl.engineer_comments || "")}</textarea></td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="11" class="hint" style="padding:18px">No GD&amp;T Feature Control Frames detected in this drawing. Only ASME Y14.5 / ISO 1101 GD&amp;T symbols (⎯ ⏥ ○ ⌭ ⌒ ⌓ ∠ ⊥ ∥ ⌖ ◎ ⌯ ↗ ⌰) are allowed here &mdash; use <b>+ Evaluate GD&amp;T Callout</b> above to add one.</td></tr>`;

  if ($("#gdtProcessConstraintsBody")) {
    $("#gdtProcessConstraintsBody").innerHTML = validList.length
      ? validList.map((c) => `
          <div style="padding:8px 0;border-bottom:1px solid var(--line)">
            <b>${esc(c.symbol || "⌖")} ${esc(c.control_name || c.name)}</b> (<code>${esc(c.original_value || "")}</code>)<br/>
            <span class="hint"><b>Process:</b> ${esc(c.recommended_process || "-")} | <b>Machine Capability:</b> ${esc(c.machine_capability || "-")}</span><br/>
            <span class="hint"><b>Workholding &amp; Tooling:</b> ${esc(c.tooling_fixture_notes || "-")}</span>
          </div>
        `).join("")
      : `<div class="hint">No GD&amp;T constraint details recorded for this sheet yet.</div>`;
  }
}

async function renderGdtModule() {
  if (!state.project) return;
  const pid = state.project.id;
  try {
    await fetchInspectionProjectCached(pid).catch(() => null);
    const [intel, gdtRes] = await Promise.all([
      api(`/projects/${pid}/intelligence`),
      api(`/projects/${pid}/gdt/feasibility`),
    ]);
    currentIntelData = intel;

    const proj = intel.projection || {};
    if ($("#projDetectedBadge")) $("#projDetectedBadge").textContent = `${proj.name || "1st Angle"} (${proj.standard || "ISO"})`;
    if ($("#projTitle")) $("#projTitle").textContent = `${proj.name || "1st Angle Projection"} (${proj.standard || "ISO Standard"})`;
    if ($("#projDesc")) $("#projDesc").textContent = `${proj.layout_relationship || "Object is positioned between Observer and Plane"}.`;

    const drf = intel.datum_reference_frame || {};
    const dof = drf.dof_status || { Tx: true, Ty: true, Tz: true, Rx: true, Ry: true, Rz: true };
    if ($("#dofConstrainedBadge")) {
      $("#dofConstrainedBadge").textContent = `${drf.constrained_count ?? 6} / 6 DOF Constrained`;
      $("#dofConstrainedBadge").className = `badge ${drf.is_fully_constrained ? "ok" : "warn"}`;
    }
    if ($("#dofMatrix")) {
      const axes = [["Tx", "Translation X", dof.Tx], ["Ty", "Translation Y", dof.Ty], ["Tz", "Translation Z", dof.Tz], ["Rx", "Rotation X", dof.Rx], ["Ry", "Rotation Y", dof.Ry], ["Rz", "Rotation Z", dof.Rz]];
      $("#dofMatrix").innerHTML = axes.map(([ax, dname, locked]) => `
        <div class="dof-cell ${locked ? "locked" : "free"}" title="${dname}">
          <span>${ax}</span><strong>${locked ? "Locked" : "Free"}</strong>
        </div>
      `).join("");
    }
    const chainTbl = $("#datumChainTbl tbody");
    if (chainTbl) {
      const chain = drf.datum_chain || [];
      chainTbl.innerHTML = chain.map((c) => `
        <tr>
          <td><b>Datum ${esc(c.datum)}</b></td>
          <td>${esc(c.role)}</td>
          <td>${esc(c.feature_type)}</td>
          <td><code>${esc(Array.isArray(c.constrained_axes) ? c.constrained_axes.join(", ") : c.constrained_axes)}</code></td>
        </tr>
      `).join("") || `<tr><td colspan="4" class="hint">No datum chain extracted.</td></tr>`;
    }

    renderGdtTableRows(gdtRes.gdt_controls || intel.gdt_controls || []);
  } catch (err) {
    toast(`Failed to load GD&T feasibility: ${err.message}`, true);
  }
}
const renderIntelligence = renderGdtModule;

async function saveGdtFeasibility({ silentToast = false, keepFocus = false } = {}) {
  const p = state.project;
  if (!p) return null;
  if (universalSyncState.gdtTimer) {
    clearTimeout(universalSyncState.gdtTimer);
    universalSyncState.gdtTimer = null;
  }
  const items = $$("#gdtControlsTbl tbody tr[data-gid]").map((tr) => ({
    id: tr.dataset.gid,
    characteristic_key: tr.dataset.gkey,
    engineer_achievable: $(".gdt-eng-status", tr)?.value || "Pending Verification",
    engineer_comments: $(".gdt-eng-cmt", tr)?.value || "",
    inspection_instrument: ($(".gdt-eng-inst", tr)?.value ?? "").trim(),
  }));
  if (!items.length) {
    universalSyncState.gdtDirty = false;
    return null;
  }
  try {
    const res = await api(`/projects/${p.id}/gdt/feasibility`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items }),
    });
    universalSyncState.gdtDirty = false;
    if (res?.parameters) {
      feasState.parameters = res.parameters;
      updateMfgFeasBadge(res.parameters);
    }
    renderGdtTableRows(res.gdt_controls || [], { keepFocus });
    if (!silentToast) {
      toast("GD&T decisions & comments synced across entire application!");
    }
    return res;
  } catch (err) {
    if (!silentToast) toast(`Failed to save GD&T feasibility: ${err.message}`, true);
    return null;
  }
}

function scheduleGdtAutoSave(immediate = false) {
  universalSyncState.gdtDirty = true;
  if ($("#gdtSyncBadge")) $("#gdtSyncBadge").textContent = "Syncing GD&T...";
  if (universalSyncState.gdtTimer) {
    clearTimeout(universalSyncState.gdtTimer);
    universalSyncState.gdtTimer = null;
  }
  universalSyncState.gdtTimer = setTimeout(() => {
    universalSyncState.gdtTimer = null;
    saveGdtFeasibility({ silentToast: true, keepFocus: true });
  }, immediate ? 120 : 550);
}

$("#gdtControlsTbl")?.addEventListener("input", (e) => {
  if (!e.target.closest("tr[data-gid]")) return;
  scheduleGdtAutoSave(false);
});

$("#gdtControlsTbl")?.addEventListener("change", (e) => {
  if (!e.target.closest("tr[data-gid]")) return;
  scheduleGdtAutoSave(true);
});

if ($("#saveGdtFeasBtn")) $("#saveGdtFeasBtn").onclick = () => saveGdtFeasibility({ silentToast: false, keepFocus: false });
if ($("#saveGdtFeasInlineBtn")) $("#saveGdtFeasInlineBtn").onclick = () => saveGdtFeasibility({ silentToast: false, keepFocus: false });

$("#gdtSymbolPicker")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-gdt-sym]");
  const inp = $("#addGdtInput");
  if (!btn || !inp) return;
  const sym = btn.dataset.gdtSym || "";
  const cur = inp.value || "";
  if (!cur.trim()) {
    inp.value = `[${sym}|0.05|A]`;
    inp.focus();
    try { inp.setSelectionRange(3, 7); } catch { }
  } else {
    const start = inp.selectionStart ?? cur.length;
    const end = inp.selectionEnd ?? cur.length;
    inp.value = cur.slice(0, start) + sym + cur.slice(end);
    inp.focus();
    const pos = start + sym.length;
    try { inp.setSelectionRange(pos, pos); } catch { }
  }
});

async function submitCustomGdtCallout() {
  const p = state.project;
  const raw = $("#addGdtInput")?.value.trim();
  if (!p || !raw) return toast("Enter a valid GD&T FCF (e.g. [⌖|Ø0.01|A|B] or [⊥|0.02|A]).", true);
  if (!isStrictGdtCalloutText(raw)) {
    return toast(
      "Only GD&T symbols are allowed here (⎯ ⏥ ○ ⌭ ⌒ ⌓ ∠ ⊥ ∥ ⌖ ◎ ⌯ ↗ ⌰). Linear, diameter/size, radius, chamfer, thread, and roughness symbols are not allowed in GD&T.",
      true
    );
  }
  try {
    const res = await api(`/projects/${p.id}/gdt/characteristics`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_text: raw }),
    });
    $("#addGdtInput").value = "";
    renderGdtTableRows(res.gdt_controls || []);
    toast("GD&T characteristic evaluated, added & synced universally.");
  } catch (err) {
    toast(`Rejected: ${err.message}`, true);
  }
}

if ($("#addGdtBtn")) {
  $("#addGdtBtn").onclick = submitCustomGdtCallout;
}
$("#addGdtInput")?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    submitCustomGdtCallout();
  }
});

async function renderTfcModule() {
  const p = state.project;
  if (!p) return;
  try {
    const tfc = await api(`/projects/${p.id}/tfc`);
    feasState.tfc = tfc;
    const s = tfc.summary || {};
    const m = s.measurement || {};
    const mf = s.manufacturing || {};
    const g = s.gdt || {};

    if ($("#tfcSignOffBadge")) {
      $("#tfcSignOffBadge").textContent = tfc.sign_off_status || "Pending Verification";
      $("#tfcSignOffBadge").className = `badge ${tfc.sign_off_status === "Feasible" ? "ok" : tfc.sign_off_status === "Not Feasible" ? "bad" : "warn"}`;
    }
    if ($("#tfcSignOffStatus")) $("#tfcSignOffStatus").value = tfc.sign_off_status || "Pending Verification";
    if ($("#tfcSignedBy") && !$("#tfcSignedBy").value) {
      $("#tfcSignedBy").value = tfc.signed_by || state.user?.full_name || state.user?.username || "";
    }
    if ($("#tfcSummaryStats")) {
      $("#tfcSummaryStats").innerHTML = [
        [`${m.yes || 0}/${m.no || 0}/${m.pending || 0}`, "Measurement (Yes/No/Pending)"],
        [`${mf.yes || 0}/${mf.no || 0}/${mf.pending || 0}`, "Manufacturing (Yes/No/Pending)"],
        [s.model_3d_ready ? "Ready" : "Pending", "3D CAD Solid"],
        [`${g.yes || 0}/${g.no || 0}/${g.pending || 0}`, "GD&T (Yes/No/Pending)"],
      ].map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
    }
    const tbody = $("#tfcTbl tbody");
    if (tbody) {
      tbody.innerHTML = (tfc.items || []).map((it) => `
        <tr data-tid="${esc(it.id)}" data-tkey="${esc(it.item_key)}">
          <td><b>${esc(it.item_title)}</b></td>
          <td class="hint">${esc(it.criteria)}</td>
          <td>${renderSysAssessHtml(it.system_status, it.system_reason)}</td>
          <td>${renderFeasSelectHtml(it.feasibility_status, "tfc-status")}</td>
          <td><textarea rows="2" class="feas-comment-inp tfc-cmt" placeholder="Actions / commitment remarks...">${esc(it.engineer_comments || "")}</textarea></td>
        </tr>
      `).join("");
    }
  } catch (err) {
    toast(`Failed to load TFC module: ${err.message}`, true);
  }
}

if ($("#saveTfcBtn")) {
  $("#saveTfcBtn").onclick = async () => {
    const p = state.project;
    if (!p) return;
    const items = $$("#tfcTbl tbody tr[data-tid]").map((tr) => ({
      id: tr.dataset.tid,
      item_key: tr.dataset.tkey,
      feasibility_status: $(".tfc-status", tr)?.value || "Pending Verification",
      engineer_comments: $(".tfc-cmt", tr)?.value || "",
    }));
    try {
      const updated = await api(`/projects/${p.id}/tfc`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items,
          sign_off_status: $("#tfcSignOffStatus")?.value || "Pending Verification",
          signed_by: $("#tfcSignedBy")?.value || "",
        }),
      });
      feasState.tfc = updated;
      await renderTfcModule();
      toast("TFC commitment decisions & sign-off saved!");
    } catch (err) {
      toast(`Failed to save TFC: ${err.message}`, true);
    }
  };
}

if ($("#saveTfcInlineBtn") && $("#saveTfcBtn")) {
  $("#saveTfcInlineBtn").onclick = () => $("#saveTfcBtn").click();
}

// Universal per-tab & per-sub-tab Excel / PDF section downloads
document.addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-export-section]");
  if (!btn) return;
  const section = btn.dataset.exportSection;
  const fmt = btn.dataset.exportFmt || "xlsx";
  const p = state.project;
  if (!p) {
    toast("Please upload or select a drawing first to export.", true);
    return;
  }
  if (typeof hasPendingUniversalSaves === "function" && hasPendingUniversalSaves()) {
    await flushPendingUniversalSaves().catch(() => null);
  }
  window.open(`${API}/projects/${encodeURIComponent(p.id)}/exports/${encodeURIComponent(section)}/${encodeURIComponent(fmt)}`, "_blank");
});

async function renderQuotationModule() {
  await initQuotationModule({
    getProject: () => state.project,
    toast,
    esc,
  });
}

async function renderInspectionStatisticsModule() {
  const p = state.project;
  if (!p) return;
  try {
    const st = await api(`/projects/${p.id}/inspection-statistics`);
    feasState.stats = st;
    const tot = st.totals || {};
    if ($("#inspStatsKpis")) {
      $("#inspStatsKpis").innerHTML = [
        [tot.total_parameters ?? 0, "Total Parameters"],
        [tot.inspection_rows ?? 0, "BoC Inspection Rows"],
        [tot.gdt_characteristics ?? 0, "GD&T Characteristics"],
        [tot.needs_review ?? 0, "Needs Review"],
        [`${tot.mean_confidence_pct ?? 0}%`, "Mean OCR Confidence"],
        [tot.reprojection_match_pct != null ? `${tot.reprojection_match_pct}%` : "-", "3D Re-projection Match"],
        [st.tfc_sign_off || "Pending Verification", "TFC Status"],
      ].map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
    }
    const fb = st.feasibility_breakdown || {};
    const rowsF = [
      ["Measurement Feasibility Study", fb.measurement || {}],
      ["Manufacturing Feasibility Study", fb.manufacturing || {}],
      ["GD&T Characteristics", fb.gdt || {}],
    ];
    if ($("#inspStatsFeasTbl tbody")) {
      $("#inspStatsFeasTbl tbody").innerHTML = rowsF.map(([label, c]) => `
        <tr><td><b>${esc(label)}</b></td><td><span class="badge ok">${c.yes ?? 0}</span></td><td><span class="badge bad">${c.no ?? 0}</span></td><td><span class="badge warn">${c.pending ?? 0}</span></td></tr>
      `).join("");
    }
    const mapRows = (obj, emptyMsg) =>
      Object.entries(obj || {}).map(([k, v]) => `<tr><td>${esc(k)}</td><td><b>${v}</b></td></tr>`).join("") ||
      `<tr><td colspan="2" class="hint">${emptyMsg}</td></tr>`;
    if ($("#inspStatsCategoryTbl tbody")) $("#inspStatsCategoryTbl tbody").innerHTML = mapRows(st.by_category, "No parameters captured.");
    if ($("#inspStatsInstrumentTbl tbody")) $("#inspStatsInstrumentTbl tbody").innerHTML = mapRows(st.by_instrument, "No instruments assigned.");
    if ($("#inspStatsSourceTbl tbody")) $("#inspStatsSourceTbl tbody").innerHTML = mapRows(st.by_source, "Run inspection review to view source counts.");
  } catch (err) {
    toast(`Failed to load Inspection Statistics: ${err.message}`, true);
  }
}
if ($("#refreshStatsBtn")) $("#refreshStatsBtn").onclick = renderInspectionStatisticsModule;

let currentEgf01 = null;
let egfBrandingAssets = [];

function updateEgfSummaryBadges(s = {}) {
  const total = s.total_rows || 0;
  const mY = s.mfg_yes || 0;
  const mN = s.mfg_no || 0;
  const mP = s.mfg_pending ?? Math.max(0, total - mY - mN);
  const msY = s.meas_yes || 0;
  const msN = s.meas_no || 0;
  const msP = s.meas_pending ?? Math.max(0, total - msY - msN);
  if ($("#egf01SummaryBadge")) {
    $("#egf01SummaryBadge").textContent = `${total} Rows | Mfg YES: ${mY} / NO: ${mN} / Pend: ${mP} | Meas Y: ${msY} / N: ${msN} / Pend: ${msP}`;
  }
  if ($("#mfgEgfTabPill")) {
    $("#mfgEgfTabPill").textContent = `${total} Rows`;
  }
  if ($("#mfgEgfQuickStatus")) {
    $("#mfgEgfQuickStatus").textContent = `Mfg Y:${mY} N:${mN} P:${mP} · Meas Y:${msY} N:${msN} P:${msP}`;
    $("#mfgEgfQuickStatus").className = `badge ${mN > 0 || msN > 0 ? "bad" : (mP === 0 && msP === 0 && total > 0 ? "ok" : "warn")}`;
  }
}

async function loadEgfBrandingAssets() {
  try {
    const res = await fetch("/api/quotations-v2/branding");
    if (res.ok) {
      const data = await res.json();
      egfBrandingAssets = data.assets || [];
    }
  } catch {
    egfBrandingAssets = [];
  }
}

async function renderEgf01Report(refresh = false) {
  const p = state.project;
  if (!p || !$("#egf01Table")) return;
  try {
    const [rep] = await Promise.all([
      api(`/projects/${p.id}/feasibility-report${refresh ? "?refresh=true" : ""}`),
      loadEgfBrandingAssets(),
    ]);
    currentEgf01 = rep;
    const sum = rep.summary || {};
    updateEgfSummaryBadges(sum);
    const logos = egfBrandingAssets.filter((a) => a.kind === "logo");
    const sigs = egfBrandingAssets.filter((a) => a.kind === "signature");
    const logoSel = $("#egf01LogoSel");
    if (logoSel) {
      logoSel.innerHTML =
        `<option value="">Auto (Default Logo)</option><option value="none">No Logo</option>` +
        logos.map((a) => `<option value="${esc(a.id)}">${esc(a.label)}${a.is_default ? " ★" : ""}</option>`).join("");
    }
    const hdr = rep.header || {};
    $$("[data-egf-hdr]").forEach((el) => {
      el.value = hdr[el.dataset.egfHdr] || "";
      const evt = el.tagName === "SELECT" ? "change" : "input";
      el.addEventListener(evt, () => {
        if (currentEgf01?.header) currentEgf01.header[el.dataset.egfHdr] = el.value;
      });
    });

    const tbody = $("#egf01Table tbody");
    const rows = rep.rows || [];
    tbody.innerHTML = rows.map((r, idx) => {
      const mfgVal = String(r.mfg_feasible || "").trim().toUpperCase();
      const mfgCls = mfgVal === "YES" ? "egf01-yn-ok" : (mfgVal === "NO" ? "egf01-yn-bad" : "egf01-yn-pend");
      const measVal = String(r.meas_feasible || "").trim().toUpperCase();
      const measCls = measVal === "Y" ? "egf01-yn-ok" : (measVal === "N" ? "egf01-yn-bad" : "egf01-yn-pend");
      return `
        <tr data-egf-idx="${idx}">
          <td><input class="egf01-inp" data-ef="op_no" value="${esc(r.op_no || "")}"/></td>
          <td class="ac"><b>${esc(r.sl_no)}</b></td>
          <td><input class="egf01-inp wide" data-ef="characteristic" value="${esc(r.characteristic || "")}"/></td>
          <td><input class="egf01-inp wide" data-ef="specification" value="${esc(r.specification || "")}"/></td>
          <td><input class="egf01-inp" data-ef="tol_lower" value="${esc(r.tol_lower ?? "-")}"/></td>
          <td><input class="egf01-inp" data-ef="tol_upper" value="${esc(r.tol_upper ?? "-")}"/></td>
          <td><input class="egf01-inp" data-ef="drawing_location" value="${esc(r.drawing_location || "")}"/></td>
          <td>
            <select class="egf01-inp" data-ef="classification">
              <option value="" ${!r.classification ? "selected" : ""}>-</option>
              <option value="K" ${r.classification === "K" ? "selected" : ""}>K</option>
              <option value="M" ${r.classification === "M" ? "selected" : ""}>M</option>
              <option value="CC" ${r.classification === "CC" ? "selected" : ""}>CC</option>
            </select>
          </td>
          <td><input class="egf01-inp" data-ef="cbf_touch_points" value="${esc(r.cbf_touch_points || "")}"/></td>
          <td><input class="egf01-inp" data-ef="capability" value="${esc(r.capability || "")}"/></td>
          <td><input class="egf01-inp" data-ef="mfg_process" list="mfgProcessSuggestions" value="${esc(r.mfg_process || "")}" placeholder="Select / enter process..."/></td>
          <td><input class="egf01-inp" data-ef="machine_name" value="${esc(r.machine_name || "")}"/></td>
          <td>
            <select class="egf01-inp ${mfgCls}" data-ef="mfg_feasible">
              <option value="" ${!mfgVal ? "selected" : ""}>Pending</option>
              <option value="YES" ${mfgVal === "YES" ? "selected" : ""}>YES</option>
              <option value="NO" ${mfgVal === "NO" ? "selected" : ""}>NO</option>
            </select>
          </td>
          <td><input class="egf01-inp wide" data-ef="mfg_reason" value="${esc(r.mfg_reason || "")}"/></td>
          <td><input class="egf01-inp" data-ef="cbf_npd_remarks" value="${esc(r.cbf_npd_remarks || "")}"/></td>
          <td><input class="egf01-inp wide" data-ef="instrument" list="measSystemSuggestions" value="${esc(r.instrument || "")}" placeholder="Select / enter instrument..."/></td>
          <td><input class="egf01-inp" data-ef="least_count" value="${esc(r.least_count ?? "")}"/></td>
          <td><input class="egf01-inp" data-ef="gauge_photo_no" value="${esc(r.gauge_photo_no || "")}"/></td>
          <td>
            <select class="egf01-inp ${measCls}" data-ef="meas_feasible">
              <option value="" ${!measVal ? "selected" : ""}>Pending</option>
              <option value="Y" ${measVal === "Y" ? "selected" : ""}>Y</option>
              <option value="N" ${measVal === "N" ? "selected" : ""}>N</option>
            </select>
          </td>
          <td><input class="egf01-inp wide" data-ef="meas_reason" value="${esc(r.meas_reason || "")}"/></td>
          <td><input class="egf01-inp" data-ef="cbf_quality_remarks" value="${esc(r.cbf_quality_remarks || "")}"/></td>
          <td><input class="egf01-inp" data-ef="cbf_eng_remarks" value="${esc(r.cbf_eng_remarks || "")}"/></td>
        </tr>`;
    }).join("") || `<tr><td colspan="22" class="hint" style="padding:14px">No characteristics found for this drawing.</td></tr>`;

    $$("[data-egf-idx]", tbody).forEach((tr) => {
      const idx = Number(tr.dataset.egfIdx);
      $$("[data-ef]", tr).forEach((inp) => {
        const evt = inp.tagName === "SELECT" ? "change" : "input";
        inp.addEventListener(evt, () => {
          if (!currentEgf01?.rows?.[idx]) return;
          currentEgf01.rows[idx][inp.dataset.ef] = inp.value;
          if (inp.dataset.ef === "mfg_feasible") {
            inp.className = `egf01-inp ${inp.value === "YES" ? "egf01-yn-ok" : (inp.value === "NO" ? "egf01-yn-bad" : "egf01-yn-pend")}`;
          }
          if (inp.dataset.ef === "meas_feasible") {
            inp.className = `egf01-inp ${inp.value === "Y" ? "egf01-yn-ok" : (inp.value === "N" ? "egf01-yn-bad" : "egf01-yn-pend")}`;
          }
        });
      });
    });

    const sign = rep.signoff || {};
    const signRoles = [
      ["prepared_by_vendor", "Prepared by vendor"],
      ["approved_by_vendor", "Approved by vendor"],
      ["reviewed_cbf_npd", "Reviewed by CBF NPD Engineer"],
      ["reviewed_cbf_sqa", "Reviewed by CBF SQA Engineer"],
      ["reviewed_cbf_quality", "Reviewed by CBF Quality"],
      ["reviewed_cbf_engineering", "Reviewed by CBF Engineering"],
    ];
    if ($("#egf01SignGrid")) {
      $("#egf01SignGrid").innerHTML = signRoles.map(([k, title]) => {
        const info = sign[k] || {};
        const curSig = sigs.find((s) => s.id === info.signature_id);
        return `
          <div class="egf01-sign-box" data-sign-key="${k}">
            <b>${esc(title)}</b>
            <input type="text" class="inp sm" data-sk="name" value="${esc(info.name || "")}" placeholder="Name"/>
            <select class="inp sm" data-sk="signature_id">
              <option value="">-- Signature Image --</option>
              ${sigs.map((s) => `<option value="${esc(s.id)}" ${s.id === info.signature_id ? "selected" : ""}>${esc(s.label)}</option>`).join("")}
            </select>
            <div class="egf01-sig-prev" style="min-height:28px;display:flex;align-items:center;justify-content:center;border:1px dashed var(--line);border-radius:4px;background:#fff;padding:2px">
              ${curSig ? `<img src="${esc(curSig.url)}" alt="Sign" style="max-height:28px;max-width:120px;object-fit:contain"/>` : `<span class="hint" style="font-size:10px">No sign image</span>`}
            </div>
            <input type="text" class="inp sm" data-sk="date" value="${esc(info.date || "")}" placeholder="Reviewed Date"/>
          </div>`;
      }).join("");
      $$("[data-sign-key]", $("#egf01SignGrid")).forEach((box) => {
        const k = box.dataset.signKey;
        $$("[data-sk]", box).forEach((inp) => {
          const evt = inp.tagName === "SELECT" ? "change" : "input";
          inp.addEventListener(evt, () => {
            if (!currentEgf01.signoff) currentEgf01.signoff = {};
            if (!currentEgf01.signoff[k]) currentEgf01.signoff[k] = {};
            currentEgf01.signoff[k][inp.dataset.sk] = inp.value;
            if (inp.dataset.sk === "signature_id") {
              const found = sigs.find((s) => s.id === inp.value);
              const prev = $(".egf01-sig-prev", box);
              if (prev) {
                prev.innerHTML = found
                  ? `<img src="${esc(found.url)}" alt="Sign" style="max-height:28px;max-width:120px;object-fit:contain"/>`
                  : `<span class="hint" style="font-size:10px">No sign image</span>`;
              }
            }
          });
        });
      });
    }
  } catch (err) {
    toast(`EG-F-01 load failed: ${err.message}`, true);
  }
}

$("#egf01RegenBtn")?.addEventListener("click", async () => {
  await renderEgf01Report(true);
  toast("Regenerated EG-F-01 report from drawing!");
});

$("#egf01SaveBtn")?.addEventListener("click", async () => {
  const p = state.project;
  if (!p || !currentEgf01) return;
  try {
    const saved = await api(`/projects/${p.id}/feasibility-report`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        header: currentEgf01.header || {},
        rows: currentEgf01.rows || [],
        signoff: currentEgf01.signoff || {},
      }),
    });
    currentEgf01 = saved;
    updateEgfSummaryBadges(saved.summary || {});
    await renderEgf01Report(false);
    toast("EG-F-01 Feasibility Report saved & synced!");
  } catch (err) {
    toast(`Save failed: ${err.message}`, true);
  }
});

$("#egf01ExcelBtn")?.addEventListener("click", () => downloadEgf01WithSync("excel"));

$("#egf01PdfBtn")?.addEventListener("click", () => downloadEgf01WithSync("pdf"));

$("#egf01PreviewPdfBtn")?.addEventListener("click", openEgf01PreviewWithSync);

document.addEventListener("input", (e) => {
  const ta = e.target.closest("textarea.feas-comment-inp");
  if (!ta) return;
  const xlShell = ta.closest(".xl-sheet-shell");
  if (xlShell && xlShell.dataset.xlWrap !== "1") {
    ta.style.height = "";
    return;
  }
  ta.style.height = "auto";
  ta.style.height = `${Math.max(xlShell ? 28 : 54, Math.min(180, ta.scrollHeight + 2))}px`;
});

initUxSuite({ go, toast, switchQuoteView, switchMfgSubTab });
initAllExcelGrids();

function installExcelGridNavigation(tableSelector) {
  const tbl = document.querySelector(tableSelector);
  if (!tbl || tbl.dataset.excelNavBound) return;
  tbl.dataset.excelNavBound = "1";

  const FIELD_SEL = "input:not([type='hidden']):not([disabled]), select:not([disabled]), textarea:not([disabled])";

  function visibleRows() {
    const tbody = tbl.querySelector("tbody");
    if (!tbody) return [];
    return [...tbody.querySelectorAll("tr")].filter(
      (tr) => tr.style.display !== "none" && tr.querySelector(FIELD_SEL)
    );
  }

  function rowControls(tr) {
    return [...tr.querySelectorAll(FIELD_SEL)].filter((el) => el.offsetParent !== null);
  }

  function ensureCellVisible(el) {
    const scroller = tbl.closest(".egf01-tbl-scroll, .tbl-wrap");
    const cell = el.closest("td") || el;
    if (!scroller) {
      el.scrollIntoView({ block: "nearest", inline: "nearest" });
      return;
    }
    const cRect = cell.getBoundingClientRect();
    const sRect = scroller.getBoundingClientRect();
    const theadH = tbl.querySelector("thead")?.getBoundingClientRect().height || 0;
    const minTop = sRect.top + theadH + 4;
    if (cRect.top < minTop) {
      scroller.scrollTop -= minTop - cRect.top;
    } else if (cRect.bottom > sRect.bottom - 4) {
      scroller.scrollTop += cRect.bottom - (sRect.bottom - 4);
    }
    if (cRect.left < sRect.left + 4) {
      scroller.scrollLeft -= (sRect.left + 4) - cRect.left;
    } else if (cRect.right > sRect.right - 4) {
      scroller.scrollLeft += cRect.right - (sRect.right - 4);
    }
  }

  function focusGridControl(el) {
    if (!el) return;
    el.focus({ preventScroll: true });
    if (el.tagName === "INPUT" && ["text", "search", "tel", "url"].includes((el.type || "text").toLowerCase())) {
      try {
        el.select();
      } catch { }
    }
    ensureCellVisible(el);
  }

  tbl.addEventListener("keydown", (e) => {
    const target = e.target.closest(FIELD_SEL);
    if (!target || !tbl.contains(target)) return;
    const tr = target.closest("tr");
    const td = target.closest("td");
    if (!tr || !td) return;

    const key = e.key;
    if (key === "F2" && target.tagName === "INPUT") {
      e.preventDefault();
      const len = (target.value || "").length;
      try {
        target.setSelectionRange(len, len);
      } catch { }
      return;
    }
    if (key === "Escape" && target.tagName === "INPUT") {
      try {
        target.select();
      } catch { }
      return;
    }

    const isVert = key === "ArrowUp" || key === "ArrowDown" || (key === "Enter" && target.tagName !== "TEXTAREA");
    const isHoriz = key === "ArrowLeft" || key === "ArrowRight";
    if (!isVert && !isHoriz) return;

    if (target.tagName === "SELECT" && e.altKey && key === "ArrowDown") {
      return; // Allow Alt+Down to open native select menu like Excel
    }

    if (isHoriz && !e.ctrlKey && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) {
      const tType = (target.type || "text").toLowerCase();
      if (!["checkbox", "radio"].includes(tType)) {
        const val = target.value || "";
        const sStart = target.selectionStart;
        const sEnd = target.selectionEnd;
        const allSelected = sStart === 0 && sEnd === val.length;
        if (val.length > 0 && !allSelected && sStart !== null && sEnd !== null) {
          if (key === "ArrowLeft" && (sStart > 0 || sStart !== sEnd)) return;
          if (key === "ArrowRight" && (sEnd < val.length || sStart !== sEnd)) return;
        }
      }
    }

    if (isVert) {
      e.preventDefault();
      const rows = visibleRows();
      const rIdx = rows.indexOf(tr);
      if (rIdx < 0) return;
      const goUp = key === "ArrowUp" || (key === "Enter" && e.shiftKey);
      const nextIdx = e.ctrlKey
        ? (goUp ? 0 : rows.length - 1)
        : rIdx + (goUp ? -1 : 1);
      if (nextIdx < 0 || nextIdx >= rows.length) return;
      const targetRow = rows[nextIdx];
      const cellIdx = td.cellIndex;
      const sameColEl =
        (target.dataset?.ef && targetRow.querySelector(`[data-ef="${target.dataset.ef}"]`)) ||
        (target.dataset?.f && targetRow.querySelector(`[data-f="${target.dataset.f}"]`)) ||
        targetRow.cells?.[cellIdx]?.querySelector(FIELD_SEL) ||
        rowControls(targetRow)[0];
      focusGridControl(sameColEl);
      return;
    }

    if (isHoriz) {
      e.preventDefault();
      const ctrls = rowControls(tr);
      const cIdx = ctrls.indexOf(target);
      if (cIdx < 0) return;
      const goLeft = key === "ArrowLeft";
      const nextCtrlIdx = e.ctrlKey
        ? (goLeft ? 0 : ctrls.length - 1)
        : cIdx + (goLeft ? -1 : 1);
      if (nextCtrlIdx >= 0 && nextCtrlIdx < ctrls.length) {
        focusGridControl(ctrls[nextCtrlIdx]);
      }
    }
  });
}

installExcelGridNavigation("#egf01Table");
installExcelGridNavigation("#inspReviewTbl");
installExcelGridNavigation("#mfgFeasTbl");
installExcelGridNavigation("#gdtControlsTbl");

$("#egf01AddRowBtn")?.addEventListener("click", async () => {
  if (!currentEgf01 || !state.project) return;
  const rows = currentEgf01.rows || [];
  rows.push({
    sl_no: rows.length + 1,
    op_no: "",
    characteristic: "DISTANCE",
    specification: "",
    tol_lower: "-",
    tol_upper: "-",
    drawing_location: "",
    classification: "",
    cbf_touch_points: "",
    capability: "",
    mfg_process: "",
    machine_name: "",
    mfg_feasible: "",
    mfg_reason: "",
    cbf_npd_remarks: "",
    instrument: "",
    least_count: "",
    gauge_photo_no: "",
    meas_feasible: "",
    meas_reason: "",
    cbf_quality_remarks: "",
    cbf_eng_remarks: "",
  });
  await api(`/projects/${state.project.id}/feasibility-report`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ header: currentEgf01.header || {}, rows, signoff: currentEgf01.signoff || {} }),
  });
  await renderEgf01Report(false);
  toast("Added new row to EG-F-01");
});

$("#egf01BulkOpBtn")?.addEventListener("click", async () => {
  if (!currentEgf01 || !state.project) return;
  const opVal = ($("#egf01BulkOpInp")?.value || "").trim();
  if (!opVal) { toast("Enter an Op No. first", true); return; }
  (currentEgf01.rows || []).forEach((r) => {
    if (!["NOTES", "MATERIAL", "SURFACE TREATMENT"].includes(r.characteristic)) r.op_no = opVal;
  });
  await api(`/projects/${state.project.id}/feasibility-report`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ header: currentEgf01.header || {}, rows: currentEgf01.rows, signoff: currentEgf01.signoff || {} }),
  });
  await renderEgf01Report(false);
  toast(`Applied Op No. "${opVal}" to dimensional rows`);
});

async function uploadEgfBranding(fileInput, kind) {
  const file = fileInput?.files?.[0];
  if (!file) return;
  const label = window.prompt(`Label for this ${kind}:`, file.name.replace(/\.[^.]+$/, "")) || file.name;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("kind", kind);
  fd.append("label", label);
  fd.append("is_default", "true");
  try {
    const res = await fetch("/api/quotations-v2/branding", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const created = await res.json();
    if (kind === "logo" && currentEgf01?.header) currentEgf01.header.logo_asset_id = created.id;
    await renderEgf01Report(false);
    toast(`Uploaded ${kind}: ${created.label}`);
  } catch (err) {
    toast(`Upload failed: ${err.message}`, true);
  } finally {
    fileInput.value = "";
  }
}

$("#egf01UploadLogoBtn")?.addEventListener("click", () => $("#egf01LogoFile")?.click());
$("#egf01LogoFile")?.addEventListener("change", (e) => uploadEgfBranding(e.target, "logo"));
$("#egf01UploadSignGlobalBtn")?.addEventListener("click", () => $("#egf01SignFile")?.click());
$("#egf01SignFile")?.addEventListener("change", (e) => uploadEgfBranding(e.target, "signature"));

function filterEgf01Rows() {
  const q = ($("#egf01SearchInp")?.value || "").trim().toLowerCase();
  const mode = $("#egf01StatusFilter")?.value || "all";
  $$("#egf01Table tbody tr[data-egf-idx]").forEach((tr) => {
    const idx = Number(tr.dataset.egfIdx);
    const r = currentEgf01?.rows?.[idx];
    if (!r) return;
    const textMatch = !q || `${r.characteristic} ${r.specification} ${r.instrument} ${r.mfg_process}`.toLowerCase().includes(q);
    let modeMatch = true;
    if (mode === "issues") {
      modeMatch = String(r.mfg_feasible || "").toUpperCase() === "NO" || String(r.meas_feasible || "").toUpperCase() === "N";
    } else if (mode === "pending") {
      modeMatch = !String(r.mfg_feasible || "").trim() || !String(r.meas_feasible || "").trim();
    } else if (mode === "notes") {
      modeMatch = ["NOTES", "MATERIAL", "SURFACE TREATMENT"].includes(String(r.characteristic).toUpperCase());
    }
    tr.style.display = textMatch && modeMatch ? "" : "none";
  });
}
$("#egf01SearchInp")?.addEventListener("input", filterEgf01Rows);
$("#egf01StatusFilter")?.addEventListener("change", filterEgf01Rows);

async function renderInspectionWorkStandardModule() {
  if (isStepHidden(9)) return;
  const p = state.project;
  if (!p) return;
  try {
    const iws = await api(`/projects/${p.id}/inspection-work-standard`);
    feasState.iws = iws;
    const rows = iws.rows || [];
    if ($("#iwsStatusBadge")) {
      const y = rows.filter((r) => r.feasibility_status === "Yes").length;
      const pend = rows.filter((r) => r.feasibility_status !== "Yes" && r.feasibility_status !== "No").length;
      $("#iwsStatusBadge").textContent = `${rows.length} Check(s) | Approved: ${y} | Pending: ${pend}`;
    }
    const tbody = $("#iwsTbl tbody");
    if (tbody) {
      tbody.innerHTML = rows.map((r) => `
        <tr data-iid="${esc(r.id)}">
          <td><b>${esc(r.balloon)}</b></td>
          <td><code>${esc(r.parameter)}</code></td>
          <td>${esc(r.parameter_description)}</td>
          <td><span class="spec-immutable">${esc(r.specification)}</span></td>
          <td><span class="badge pt">${esc(r.classification)}</span></td>
          <td>${esc(r.measurement_system)}</td>
          <td>${esc(r.sample_frequency)}</td>
          <td class="hint">${esc(r.reaction_plan)}</td>
          <td>${renderFeasSelectHtml(r.feasibility_status, "iws-status")}</td>
          <td><textarea rows="2" class="feas-comment-inp iws-cmt" placeholder="Shop-floor inspection note...">${esc(r.engineer_comments || "")}</textarea></td>
        </tr>
      `).join("") || `<tr><td colspan="10" class="hint" style="padding:16px">No characteristics available for Inspection Work Standard.</td></tr>`;
    }
  } catch (err) {
    toast(`Failed to load Inspection Work Standard: ${err.message}`, true);
  }
}

if ($("#saveIwsBtn")) {
  $("#saveIwsBtn").onclick = async () => {
    if (isStepHidden(9)) return;
    const p = state.project;
    if (!p) return;
    const items = $$("#iwsTbl tbody tr[data-iid]").map((tr) => ({
      id: tr.dataset.iid,
      work_standard_status: $(".iws-status", tr)?.value || "Pending Verification",
      work_standard_comments: $(".iws-cmt", tr)?.value || "",
    }));
    try {
      await api(`/projects/${p.id}/parameters/feasibility`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
      });
      await renderInspectionWorkStandardModule();
      toast("Inspection Work Standard approvals & comments saved!");
    } catch (err) {
      toast(`Failed to save Inspection Work Standard: ${err.message}`, true);
    }
  };
}
if ($("#printIwsBtn")) $("#printIwsBtn").onclick = () => { if (!isStepHidden(9)) window.print(); };

function renderQuoteUI(quote) {
  onExternalQuotationUpdated(quote);
}

// Live MMC / LMC Bonus Tolerance Calculator Handler
const calcBtn = $("#calcBonusBtn");
if (calcBtn) {
  calcBtn.onclick = async () => {
    try {
      const payload = {
        feature_type: $("#calcFeatureType").value,
        nominal_size: parseFloat($("#calcNominal").value) || 20.0,
        tol_plus: parseFloat($("#calcTolPlus").value) || 0.2,
        tol_minus: parseFloat($("#calcTolMinus").value) || 0.2,
        base_gdt_tolerance: parseFloat($("#calcBaseGdt").value) || 0.3,
        modifier: $("#calcModifier").value,
        actual_produced_size: parseFloat($("#calcActualSize").value) || 20.1,
      };
      const res = await api("/gdt/bonus-tolerance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("#kpiMmc").textContent = `Ø${res.mmc_size.toFixed(3)} mm`;
      $("#kpiLmc").textContent = `Ø${res.lmc_size.toFixed(3)} mm`;
      $("#kpiBonus").textContent = `+${res.bonus_tolerance.toFixed(3)} mm`;
      $("#kpiTotalTol").textContent = `Ø${res.total_allowable_tolerance.toFixed(3)} mm`;
      $("#calcFormulaDesc").innerHTML = `${esc(res.formula)}<br/><b>Summary:</b> ${esc(res.summary)}`;
      const badge = $("#bonusCalcStatusBadge");
      if (badge) {
        badge.textContent = res.in_size_tolerance ? "In Tolerance" : "Out of Tolerance";
        badge.className = `badge ${res.in_size_tolerance ? "ok" : "bad"}`;
      }
    } catch (err) {
      toast(`Calculation error: ${err.message}`, true);
    }
  };
}

// Update Quotation Batch Quantity & Material Price Handler
const updateQuoteBtn = $("#updateQuoteQtyBtn");
if (updateQuoteBtn) {
  updateQuoteBtn.onclick = async () => {
    if (!state.project) return;
    const qty = parseInt($("#quoteBatchQty").value, 10) || 10;
    const matName = $("#quoteMaterialName")?.value.trim() || undefined;
    const matCostVal = parseFloat($("#quoteMaterialCost")?.value);
    const rawCost = (!isNaN(matCostVal) && matCostVal >= 0) ? matCostVal : undefined;

    try {
      const q = await api(`/projects/${state.project.id}/quotation`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          quantity: qty,
          material_name: matName,
          raw_material_cost: rawCost,
          customer_name: "Engineering Client",
        }),
      });
      if (state.project.analysis && state.project.analysis.intelligence) {
        state.project.analysis.intelligence.quotation = q;
      }
      renderQuoteUI(q);
      toast(`Cost updated: ${matName || "Material"} @ ₹${rawCost ?? 120}/unit (Batch: ${qty})`);
    } catch (err) {
      toast(`Failed to update quotation: ${err.message}`, true);
    }
  };
}

$("#quoteMaterialName")?.addEventListener("input", (e) => { e.target.dataset.auto = "false"; });
$("#quoteMaterialCost")?.addEventListener("input", (e) => { e.target.dataset.auto = "false"; });

// Download PDF Quotation Handlers
function downloadQuotePdf() {
  if (!state.project) { toast("Select a project first", true); return; }
  window.open(`${API}/projects/${state.project.id}/quotation/pdf`, "_blank");
}
if ($("#dlQuotePdfBtn")) $("#dlQuotePdfBtn").onclick = downloadQuotePdf;
if ($("#dlQuotePdfBtn2")) $("#dlQuotePdfBtn2").onclick = downloadQuotePdf;

// Run Multi-Agent Orchestrator Handler
const runOrchBtn = $("#runOrchestratorBtn");
if (runOrchBtn) {
  runOrchBtn.onclick = async () => {
    if (!state.project) return;
    runOrchBtn.disabled = true;
    runOrchBtn.textContent = "Orchestrating Agents...";
    try {
      toast("Running Engineering Intelligence Evaluation...");
      await api(`/projects/${state.project.id}/intelligence/orchestrate`, { method: "POST" });
      toast("Intelligence & GD&T evaluation updated!");
      await renderGdtModule();
    } catch (err) {
      toast(`Orchestration failed: ${err.message}`, true);
    } finally {
      runOrchBtn.disabled = false;
      runOrchBtn.textContent = "⚡ Re-run Intelligence Evaluation";
    }
  };
}

/* ═══════════════════════════════════════════════════════════════
   9. NANVI AI ASSISTANT & LIVE 13-AGENT LANGGRAPH ORCHESTRATOR
═══════════════════════════════════════════════════════════════ */
const SPECIALIST_AGENTS = [
  ["extract", "Read drawing", "Dimensions, tolerances & notes"],
  ["features", "Find features", "Holes, bores, slots & threads"],
  ["feasible", "Can it be made?", "CNC machine & tolerance check"],
  ["process", "Choose process", "Manufacturing routing & steps"],
  ["material", "Material advice", "Alloy grade, mass & properties"],
  ["bom", "Parts list", "BOM & assembly components"],
  ["cost", "Estimate cost", "Material, machining & setup"],
  ["buy", "Find suppliers", "Approved suppliers & lead days"],
  ["quality", "Inspection plan", "Metrology instruments & CMM"],
  ["risk", "Check risks", "Fit, tolerance & quality risks"],
  ["readiness", "Quotation readiness", "Graph recommendations check"],
  ["quote", "Write quotation", "Commercial quotation draft"],
  ["copilot", "Nanvi AI Assistant", "Final answer synthesis"],
];

const SVG_NS = "http://www.w3.org/2000/svg";
let _chatReady = false;
let _chatProjectId = null;
let _orchInitialized = false;
let _orchPositions = {};
let _orchNodes = {};
let _latestAgentResults = {};
let _orchAnimChain = Promise.resolve();
const enqueueOrchAnim = (fn) => (_orchAnimChain = _orchAnimChain.then(fn).catch(() => { }));

function formatMarkdownToHtml(text) {
  const raw = String(text || "");
  if (!raw.trim()) return "";

  const codeBlocks = [];
  const withPlaceholders = raw.replace(/```([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre class="chat-code-block"><code>${esc(code.replace(/^\n+|\n+$/g, ""))}</code></pre>`);
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  const inlineFmt = (s) => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>");

  const isPipeRow = (s) => /^\|.*\|$/.test(s);
  const parseCells = (s) => s.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const isSepRow = (cells) => cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));

  const lines = withPlaceholders.split(/\r?\n/);
  const out = [];
  let listType = null;

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    const cbMatch = /^@@CODEBLOCK_(\d+)@@$/.exec(trimmed);
    if (cbMatch) {
      closeList();
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      continue;
    }
    if (!trimmed) {
      closeList();
      continue;
    }

    // Parse Markdown pipe tables (including LLMs that emit blank lines between rows)
    if (isPipeRow(trimmed)) {
      closeList();
      const rawRows = [parseCells(trimmed)];
      let j = i + 1;
      while (j < lines.length) {
        const nxt = lines[j].trim();
        if (!nxt) {
          // Look ahead past blank line(s) to see if table continues
          let k = j + 1;
          while (k < lines.length && !lines[k].trim()) k += 1;
          if (k < lines.length && isPipeRow(lines[k].trim())) {
            j = k;
            rawRows.push(parseCells(lines[k].trim()));
            j += 1;
            continue;
          }
          break;
        }
        if (isPipeRow(nxt)) {
          rawRows.push(parseCells(nxt));
          j += 1;
        } else {
          break;
        }
      }
      i = j - 1;

      const bodyRows = [];
      let headerRow = null;
      if (rawRows.length >= 2 && isSepRow(rawRows[1])) {
        headerRow = rawRows[0];
        for (let r = 2; r < rawRows.length; r += 1) {
          if (!isSepRow(rawRows[r])) bodyRows.push(rawRows[r]);
        }
      } else {
        for (const row of rawRows) {
          if (!isSepRow(row)) bodyRows.push(row);
        }
        if (bodyRows.length > 1) headerRow = bodyRows.shift();
      }

      let tbl = '<div class="chat-table-wrap"><table class="chat-md-table">';
      if (headerRow) {
        tbl += "<thead><tr>" + headerRow.map((c) => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead>";
      }
      if (bodyRows.length > 0) {
        tbl += "<tbody>" + bodyRows.map((row) =>
          "<tr>" + row.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>"
        ).join("") + "</tbody>";
      }
      tbl += "</table></div>";
      out.push(tbl);
      continue;
    }

    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      closeList();
      out.push('<hr class="chat-md-hr">');
      continue;
    }
    const bqMatch = /^>\s*(.+)$/.exec(trimmed);
    if (bqMatch) {
      closeList();
      out.push(`<blockquote class="chat-md-quote">${inlineFmt(bqMatch[1])}</blockquote>`);
      continue;
    }
    const hMatch = /^#{1,4}\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      closeList();
      out.push(`<h5 class="chat-md-h">${inlineFmt(hMatch[1])}</h5>`);
      continue;
    }
    const ulMatch = /^(?:[-*•])\s+(.+)$/.exec(trimmed);
    if (ulMatch) {
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        out.push('<ul class="chat-md-list">');
      }
      out.push(`<li>${inlineFmt(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = /^\d+[.)]\s+(.+)$/.exec(trimmed);
    if (olMatch) {
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        out.push('<ol class="chat-md-list">');
      }
      out.push(`<li>${inlineFmt(olMatch[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${inlineFmt(trimmed)}</p>`);
  }
  closeList();
  return out.join("");
}

function updateAssistantContextBanner() {
  const projBadge = $("#assistantProjectBadge");
  if (!projBadge) return;
  const p = state.project;
  if (!p) {
    projBadge.className = "badge info";
    projBadge.innerHTML = `<span class="pulse-dot"></span> General Chat Mode`;
    projBadge.title = "Normal conversational LLM & engineering Q&A active (no drawing attached)";
    return;
  }
  projBadge.className = "badge ok";
  projBadge.innerHTML = `<span class="pulse-dot"></span> ${esc(p.drawing_name)} (#${esc(p.id)})`;
  projBadge.title = `Connected to active drawing: ${p.drawing_name} (${(p.dimensions || []).length} dimensions)`;
}

function initOrchestratorGraph() {
  if (_orchInitialized) return;
  const svg = $("#orchSvg");
  const grid = $("#agentCardsGrid");
  if (!svg || !grid) return;
  _orchInitialized = true;

  svg.innerHTML = "";
  const mk = (tag, attrs, parent = svg) => {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    parent.appendChild(el);
    return el;
  };

  _orchPositions.core = [230, 42];
  SPECIALIST_AGENTS.forEach(([id], idx) => {
    if (id === "copilot") {
      _orchPositions[id] = [230, 474];
    } else {
      const col = idx % 3;
      const row = Math.floor(idx / 3);
      _orchPositions[id] = [80 + col * 150, 128 + row * 84];
    }
  });

  // Draw edges from LangGraph Core to all 13 specialist agents
  SPECIALIST_AGENTS.forEach(([id]) => {
    const [a, b] = [_orchPositions.core, _orchPositions[id]];
    mk("path", {
      class: "orch-edge",
      id: `orch-edge-${id}`,
      d: `M${a[0]},${a[1] + 26} C${a[0]},${(a[1] + b[1]) / 2} ${b[0]},${(a[1] + b[1]) / 2} ${b[0]},${b[1] - 20}`,
    });
  });

  // Draw LangGraph Master Orchestrator Core
  mk("circle", { id: "orchCore", cx: 230, cy: 42, r: 30 });
  mk("text", { x: 230, y: 39, "text-anchor": "middle", fill: "#ffffff", "font-size": "11.5", "font-weight": "700" }).textContent = "Orchestrator";
  mk("text", { x: 230, y: 52, "text-anchor": "middle", fill: "#e0f2fe", "font-size": "9.5" }).textContent = "LangGraph";

  // Draw 13 Specialist Agent Nodes in SVG
  SPECIALIST_AGENTS.forEach(([id, title]) => {
    const [x, y] = _orchPositions[id];
    const g = mk("g", { class: "orch-node", id: `orch-node-${id}` });
    mk("rect", { x: x - 64, y: y - 19, width: 128, height: 38, rx: 8 }, g);
    mk("text", { x, y: y - 1 }, g).textContent = title;
    const msTxt = mk("text", { x, y: y + 12, class: "ms", id: `orch-ms-${id}` }, g);
    msTxt.textContent = "IDLE";
    g.onclick = () => openAgentInspector(id, title);
    _orchNodes[id] = g;
  });

  // Signal pulse ball for live edge travel
  mk("circle", { id: "orchPulseBall", r: 6.5, fill: "#65a30d", cx: -20, cy: -20, opacity: 0 });

  // Build 13 Specialist Agent Activity Cards
  grid.innerHTML = SPECIALIST_AGENTS.map(([id, title, role], i) => `
    <div class="agent-card" id="agent-card-${id}" data-agent-id="${id}">
      <div class="agent-card-left">
        <span class="agent-card-name">${i + 1}. ${esc(title)}</span>
        <span class="agent-card-sub" id="agent-sub-${id}">${esc(role)}</span>
      </div>
      <span class="agent-card-state" id="agent-state-${id}">IDLE</span>
    </div>
  `).join("");

  $$("#agentCardsGrid .agent-card").forEach((card) => {
    card.onclick = () => {
      const aid = card.dataset.agentId;
      const meta = SPECIALIST_AGENTS.find((a) => a[0] === aid);
      openAgentInspector(aid, meta ? meta[1] : aid);
    };
  });
}

function resetOrchestratorStates() {
  initOrchestratorGraph();
  SPECIALIST_AGENTS.forEach(([id, , role]) => {
    const node = $(`#orch-node-${id}`);
    if (node) node.setAttribute("class", "orch-node");
    const edge = $(`#orch-edge-${id}`);
    if (edge) edge.setAttribute("class", "orch-edge");
    const ms = $(`#orch-ms-${id}`);
    if (ms) ms.textContent = "IDLE";
    const card = $(`#agent-card-${id}`);
    if (card) card.className = "agent-card";
    const st = $(`#agent-state-${id}`);
    if (st) st.textContent = "IDLE";
    const sub = $(`#agent-sub-${id}`);
    if (sub) sub.textContent = role;
  });
  const core = $("#orchCore");
  if (core) core.setAttribute("class", "");
  if ($("#orchWaveBadge")) {
    $("#orchWaveBadge").textContent = "IDLE";
    $("#orchWaveBadge").className = "badge";
  }
  if ($("#orchProgressBar")) $("#orchProgressBar").style.width = "0%";
  if ($("#orchProgressText")) $("#orchProgressText").textContent = "Ready — 13 Specialist Agents Standing By";
  if ($("#orchElapsedText")) $("#orchElapsedText").textContent = "0 ms";
}

function travelOrchEdge(agentId, reverse = false) {
  return new Promise((resolve) => {
    const path = $(`#orch-edge-${agentId}`);
    const ball = $("#orchPulseBall");
    if (!path || !ball || typeof path.getTotalLength !== "function") {
      resolve();
      return;
    }
    let L = 0;
    try { L = path.getTotalLength(); } catch { resolve(); return; }
    if (!L) { resolve(); return; }
    ball.setAttribute("opacity", "1");
    const duration = 110;
    const t0 = performance.now();
    function frame(now) {
      const k = Math.min(1, (now - t0) / duration);
      const pt = path.getPointAtLength((reverse ? 1 - k : k) * L);
      ball.setAttribute("cx", pt.x);
      ball.setAttribute("cy", pt.y);
      if (k < 1) requestAnimationFrame(frame);
      else {
        ball.setAttribute("opacity", "0");
        resolve();
      }
    }
    requestAnimationFrame(frame);
  });
}

function setAgentVisualState(agentId, visualState, ms = null, detailText = null) {
  initOrchestratorGraph();
  const node = $(`#orch-node-${agentId}`);
  const edge = $(`#orch-edge-${agentId}`);
  const msEl = $(`#orch-ms-${agentId}`);
  const card = $(`#agent-card-${agentId}`);
  const stEl = $(`#agent-state-${agentId}`);
  const subEl = $(`#agent-sub-${agentId}`);

  const cls = visualState.toLowerCase(); // waiting | running | completed | failed | skipped
  const svgState = cls === "skipped" ? "" : cls;
  if (node) node.setAttribute("class", `orch-node ${svgState}`.trim());
  if (edge) edge.setAttribute("class", `orch-edge ${svgState}`.trim());
  if (card) card.className = `agent-card ${cls}`;

  const labelMap = {
    waiting: "WAITING",
    running: "RUNNING",
    completed: ms != null ? `${ms} ms` : "COMPLETED",
    failed: "FAILED",
    skipped: "SKIPPED",
  };
  const disp = labelMap[cls] || visualState.toUpperCase();
  if (msEl) msEl.textContent = disp;
  if (stEl) stEl.textContent = cls === "completed" ? "COMPLETED" : disp;
  if (subEl && detailText) subEl.textContent = detailText;
}

function openAgentInspector(agentId, title) {
  const modal = $("#agentInspectorModal");
  const titleEl = $("#agentModalTitle");
  const bodyEl = $("#agentModalBody");
  if (!modal || !titleEl || !bodyEl) return;

  const res = _latestAgentResults[agentId];
  titleEl.textContent = `${title} (agent_id: ${agentId})`;
  if (!res) {
    bodyEl.innerHTML = `<p class="hint">This agent has not executed in the current turn yet. Ask a question in Nanvi AI Assistant or click <b>Run Full 13-Agent Report</b> to inspect its live output and evidence.</p>`;
  } else {
    const evList = res.evidence || [];
    const warns = res.warnings || [];
    const assumes = res.assumptions || [];
    bodyEl.innerHTML = `
      <div class="row" style="gap:8px;flex-wrap:wrap;margin-bottom:12px">
        <span class="badge ${res.status === "completed" ? "ok" : res.status === "failed" ? "bad" : "warn"}">Status: ${esc(res.status)}</span>
        <span class="badge info">Execution Time: ${res.execution_time_ms ?? 0} ms</span>
        ${res.model_used ? `<span class="badge pt">Model: ${esc(res.model_used)}</span>` : `<span class="badge pt">Engine: Deterministic CAD &amp; Graph Rules</span>`}
        ${res.requires_human_review ? `<span class="badge warn">Human Review Recommended</span>` : ""}
      </div>
      ${warns.length ? `<div class="alert">${warns.map((w) => `<div>&#9888; ${esc(w)}</div>`).join("")}</div>` : ""}
      ${assumes.length ? `<div class="hint" style="margin-bottom:8px"><b>Assumptions:</b> ${esc(assumes.join("; "))}</div>` : ""}
      <h4 style="margin:10px 0 6px">Structured Agent Output</h4>
      <pre>${esc(JSON.stringify(res.output || {}, null, 2))}</pre>
      ${evList.length ? `<h4 style="margin:12px 0 6px">Evidence &amp; Provenance (${evList.length})</h4><pre>${esc(JSON.stringify(evList, null, 2))}</pre>` : ""}
    `;
  }
  modal.hidden = false;
}

function appendChat(role, text) {
  const log = $("#chatLog");
  if (!log) return null;
  const div = document.createElement("div");
  const isUser = role === "user";
  div.className = `chat-msg ${isUser ? "chat-msg-user" : "chat-msg-bot"}`;

  const now = new Date();
  const timeStr = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const avatar = isUser ? "👤" : "🤖";
  const name = isUser ? "You" : "Nanvi AI Assistant";

  div.innerHTML = `
    <div class="chat-avatar">${avatar}</div>
    <div class="chat-bubble">
      <div class="chat-bubble-header">
        <span class="chat-sender">${name}</span>
        <span class="chat-time">${timeStr}</span>
      </div>
      <div class="chat-bubble-content">${formatMarkdownToHtml(text)}</div>
    </div>
  `;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function appendChatThinking(initialText = "Thinking...") {
  const log = $("#chatLog");
  if (!log) return { setStatus: () => { }, remove: () => { } };
  const div = document.createElement("div");
  div.className = "chat-msg chat-msg-bot";
  div.innerHTML = `
    <div class="chat-avatar">🤖</div>
    <div class="chat-bubble">
      <div class="chat-thinking-row">
        <span class="chat-thinking-dots"><i></i><i></i><i></i></span>
        <span class="chat-thinking-label">${esc(initialText)}</span>
      </div>
    </div>
  `;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return {
    setStatus: (msg) => {
      const lbl = div.querySelector(".chat-thinking-label");
      if (lbl && msg) lbl.textContent = msg;
    },
    remove: () => div.remove(),
  };
}

function appendAssistantResponse(finalEv) {
  const log = $("#chatLog");
  if (!log) return;
  const div = document.createElement("div");
  div.className = "chat-msg chat-msg-bot";

  const now = new Date();
  const timeStr = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const answerText = finalEv.answer || "Analysis complete.";
  const results = finalEv.results || {};
  const pendingMod = finalEv.pending_modification;
  const pid = state.project?.id;

  let extraHtml = "";

  // 1. Pending Commercial Modification Confirmation Card
  if (pendingMod && pendingMod.modification_id) {
    const diffRows = (pendingMod.diff_rows || []).map((r) => `
      <tr>
        <td><b>${esc(r.label)}</b></td>
        <td><code>${esc(r.previous_display)}</code></td>
        <td><strong style="color:var(--ok)">${esc(r.proposed_display)}</strong></td>
      </tr>
    `).join("");
    extraHtml += `
      <div class="mod-confirm-card" id="mod-card-${esc(pendingMod.modification_id)}">
        <div class="mod-confirm-title">&#9888; Confirmation Required — Proposed Commercial Modification</div>
        <div class="tbl-wrap" style="margin-bottom:10px">
          <table class="tbl">
            <thead><tr><th>Field</th><th>Current Value</th><th>Proposed New Value</th></tr></thead>
            <tbody>${diffRows}</tbody>
          </table>
        </div>
        <div class="row" style="gap:8px;flex-wrap:wrap">
          <button class="btn primary sm" data-confirm-mod="${esc(pendingMod.modification_id)}">&#10004; Confirm &amp; Update Quotation</button>
          <button class="btn sm" data-cancel-mod="${esc(pendingMod.modification_id)}">&times; Cancel</button>
        </div>
      </div>
    `;
  }

  // 2. Specialist Agents Executed Accordion
  const executedEntries = Object.entries(results).filter(([k]) => k !== "copilot");
  if (executedEntries.length > 0) {
    const rowsHtml = executedEntries.map(([aid, r]) => {
      const meta = SPECIALIST_AGENTS.find((a) => a[0] === aid) || [aid, aid, ""];
      const stCls = r.status === "completed" ? "ok" : r.status === "failed" ? "bad" : "warn";
      const note = (r.warnings || [])[0] || (r.assumptions || [])[0] || "Completed";
      return `
        <div class="chat-agent-row" data-inspect-agent="${esc(aid)}" data-inspect-title="${esc(meta[1])}">
          <b style="min-width:130px">${esc(meta[1])}</b>
          <span class="badge ${stCls}">${esc(r.status)}</span>
          <span class="hint" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(note)}</span>
          <span class="hint">${r.execution_time_ms ?? 0} ms</span>
        </div>
      `;
    }).join("");
    extraHtml += `
      <details class="chat-agent-acc">
        <summary>
          <span>&#9889; Specialist Agents Executed (${executedEntries.length} + Nanvi AI Assistant)</span>
          <span class="hint">Click to inspect</span>
        </summary>
        <div class="chat-agent-acc-list">${rowsHtml}</div>
      </details>
    `;
  }

  // 3. Targeted Report / Download Buttons ONLY when requested (or after quotation confirmation)
  const recActions = Array.isArray(finalEv.recommended_actions) ? finalEv.recommended_actions : [];
  if (pid && recActions.length > 0) {
    const actionBtns = [];
    if (recActions.includes("inspection_report_pdf")) {
      actionBtns.push(`<a class="btn sm" href="${API}/projects/${esc(pid)}/inspection-report/pdf" target="_blank" rel="noopener" style="text-decoration:none">&#128203; Download Inspection Report (PDF)</a>`);
    }
    if (recActions.includes("complete_report_png")) {
      actionBtns.push(`<button type="button" class="btn sm" data-chat-action="dl-png-report">&#128247; Download Complete Report (PNG)</button>`);
    }
    if (recActions.includes("quotation_pdf")) {
      actionBtns.push(`<a class="btn sm accent-green" href="${API}/projects/${esc(pid)}/quotation/pdf" target="_blank" rel="noopener" style="text-decoration:none">&#128196; Download Quotation (PDF)</a>`);
    }
    if (recActions.includes("open_3d_model")) {
      actionBtns.push(`<button type="button" class="btn sm" data-go="4">&#129482; Open 3D Model &amp; Exports</button>`);
    }
    if (actionBtns.length > 0) {
      extraHtml += `<div class="chat-action-row">${actionBtns.join("")}</div>`;
    }
  }

  div.innerHTML = `
    <div class="chat-avatar">🤖</div>
    <div class="chat-bubble">
      <div class="chat-bubble-header">
        <span class="chat-sender">Nanvi AI Assistant</span>
        <span class="chat-time">${timeStr}</span>
      </div>
      <div class="chat-bubble-content">${formatMarkdownToHtml(answerText)}</div>
      ${extraHtml}
    </div>
  `;

  // Bind interactive handlers inside the bubble
  $$("[data-inspect-agent]", div).forEach((row) => {
    row.onclick = () => openAgentInspector(row.dataset.inspectAgent, row.dataset.inspectTitle);
  });
  $$("[data-confirm-mod]", div).forEach((btn) => {
    btn.onclick = () => handleModificationDecision(btn.dataset.confirmMod, true, btn);
  });
  $$("[data-cancel-mod]", div).forEach((btn) => {
    btn.onclick = () => handleModificationDecision(btn.dataset.cancelMod, false, btn);
  });
  $$('[data-chat-action="dl-png-report"]', div).forEach((btn) => {
    btn.onclick = () => downloadAllSidesReportImage();
  });

  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function handleModificationDecision(modId, isConfirm, btnEl) {
  if (!state.project) return;
  const card = $(`#mod-card-${modId}`);
  if (card) $$("button", card).forEach((b) => (b.disabled = true));
  try {
    const endpoint = `/projects/${state.project.id}/assistant/modifications/${modId}/${isConfirm ? "confirm" : "cancel"}`;
    const res = await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmed_by: state.user?.username || "engineer" }),
    });
    if (isConfirm && res.quotation) {
      await refresh();
      renderQuoteUI(res.quotation);
      updateAssistantContextBanner();
      toast(`Quotation updated (${res.quotation.quote_id})!`);
    } else {
      toast("Modification cancelled.");
    }
    appendAssistantResponse({
      answer: res.message,
      results: {},
      quotation: res.quotation,
      recommended_actions: isConfirm ? ["quotation_pdf"] : [],
    });
  } catch (err) {
    toast(err.message, true);
    if (card) $$("button", card).forEach((b) => (b.disabled = false));
  }
}

async function sendChat(overrideQuery = null) {
  const inp = $("#chatInput");
  const q = (typeof overrideQuery === "string" ? overrideQuery : (inp?.value || "")).trim();
  if (!q) return;

  if (inp && typeof overrideQuery !== "string") inp.value = "";
  appendChat("user", q);

  const sendBtn = $("#chatSendBtn");
  if (sendBtn) {
    sendBtn.disabled = true;
    sendBtn.textContent = "⏳ Thinking...";
  }

  const hasProject = Boolean(state.project?.id);
  const streamUrl = hasProject
    ? `${API}/projects/${state.project.id}/assistant/stream`
    : "/api/assistant/stream";
  const sessId = hasProject ? `proj_${state.project.id}` : "general";

  resetOrchestratorStates();
  _orchAnimChain = Promise.resolve();
  const tStart = performance.now();
  let plannedAgents = [];
  let completedCount = 0;

  const core = $("#orchCore");
  if (core) core.setAttribute("class", "running");
  if ($("#orchWaveBadge")) {
    $("#orchWaveBadge").textContent = hasProject ? "PLANNING" : "CONVERSATION";
    $("#orchWaveBadge").className = "badge info";
  }

  const thinking = appendChatThinking(hasProject ? "Running Nanvi AI Assistant..." : "Thinking...");

  try {
    const resp = await fetch(streamUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q,
        session_id: sessId,
      }),
    });

    if (!resp.ok || !resp.body) {
      throw new Error(`Assistant request failed (${resp.status})`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalEvent = null;
    let streamError = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, sepIdx).replace(/^data:\s*/, "").trim();
        buffer = buffer.slice(sepIdx + 2);
        if (!frame) continue;
        let ev;
        try { ev = JSON.parse(frame); } catch { continue; }

        if (ev.type === "plan") {
          plannedAgents = ev.agents || [];
          completedCount = 0;
          plannedAgents.forEach((aid) => setAgentVisualState(aid, "waiting", null, "Waiting in wave queue"));
          const isGeneralMode = ev.mode === "general" || ev.mode === "conversational";
          if ($("#orchWaveBadge")) {
            $("#orchWaveBadge").textContent = isGeneralMode ? "GENERAL CHAT" : `PLANNED (${plannedAgents.length} AGENTS)`;
            $("#orchWaveBadge").className = "badge info";
          }
          if ($("#orchProgressText")) {
            $("#orchProgressText").textContent = isGeneralMode
              ? "Conversational LLM Active"
              : `0 / ${plannedAgents.length} Selected Agents Completed`;
          }
        } else if (ev.type === "agent_start") {
          setAgentVisualState(ev.id, "running", null, "Executing now...");
          thinking.setStatus(`Running ${ev.title || ev.id}...`);
          if ($("#orchWaveBadge")) {
            $("#orchWaveBadge").textContent = `RUNNING: ${(ev.title || ev.id).toUpperCase()}`;
            $("#orchWaveBadge").className = "badge ok";
          }
          enqueueOrchAnim(() => travelOrchEdge(ev.id, false));
        } else if (ev.type === "agent_done") {
          completedCount += 1;
          const total = Math.max(plannedAgents.length, completedCount, 1);
          const pct = Math.min(100, Math.round((completedCount / total) * 100));
          const isFailed = ev.status === "failed";
          const isSkipped = ev.status === "skipped" || ev.status === "not_applicable";
          const vState = isFailed ? "failed" : isSkipped ? "skipped" : "completed";
          const reasonTxt = ev.reason ? ` — ${ev.reason}` : "";
          setAgentVisualState(ev.id, vState, ev.ms ?? 0, `Status: ${ev.status} (${ev.ms ?? 0} ms)${reasonTxt}`);
          if ($("#orchProgressBar")) $("#orchProgressBar").style.width = `${pct}%`;
          if ($("#orchProgressText")) {
            $("#orchProgressText").textContent = `${completedCount} / ${total} Selected Agents Completed`;
          }
          if ($("#orchElapsedText")) {
            $("#orchElapsedText").textContent = `${Math.round(performance.now() - tStart)} ms`;
          }
          enqueueOrchAnim(() => travelOrchEdge(ev.id, true));
        } else if (ev.type === "final") {
          finalEvent = ev;
        } else if (ev.type === "error") {
          streamError = ev.message || "Agent execution failed";
        }
      }
    }

    if (streamError) {
      throw new Error(streamError);
    }

    thinking.remove();

    if (finalEvent) {
      _latestAgentResults = finalEvent.results || {};
      if (core) core.setAttribute("class", "completed");
      if ($("#orchWaveBadge")) {
        $("#orchWaveBadge").textContent = "COMPLETED";
        $("#orchWaveBadge").className = "badge ok";
      }
      if ($("#orchProgressBar")) $("#orchProgressBar").style.width = "100%";
      if ($("#orchElapsedText")) {
        $("#orchElapsedText").textContent = `${Math.round(performance.now() - tStart)} ms`;
      }
      if (finalEvent.modification_applied && finalEvent.quotation) {
        await refresh();
        renderQuoteUI(finalEvent.quotation);
      }
      updateAssistantContextBanner();
      appendAssistantResponse(finalEvent);
    }
  } catch (err) {
    thinking.remove();
    if (core) core.setAttribute("class", "");
    if ($("#orchWaveBadge")) {
      $("#orchWaveBadge").textContent = "FAILED";
      $("#orchWaveBadge").className = "badge bad";
    }
    appendChat("bot", `⚠️ Error: ${err.message}`);
  } finally {
    if (sendBtn) {
      sendBtn.disabled = false;
      sendBtn.innerHTML = "&#9889; Ask Assistant";
    }
  }
}

function setChatSuggestionsMinimized(minimized = true) {
  const section = $("#chatSuggestionsSection");
  const wrap = $("#chatSuggestions");
  const btn = $("#toggleChatSugBtn");
  if (section) section.classList.toggle("minimized", Boolean(minimized));
  if (wrap) wrap.hidden = Boolean(minimized);
  if (btn) {
    btn.setAttribute("aria-expanded", minimized ? "false" : "true");
    btn.title = minimized ? "Expand quick suggestion prompts" : "Minimize quick suggestion prompts";
    btn.textContent = minimized ? "▾ Expand" : "− Minimize";
  }
}

function setPipelineMinimized(minimized = false) {
  const grid = $("#assistantWorkspaceGrid");
  const panel = $("#agentPipelineCard");
  const minBtn = $("#minimizeOrchBtn");
  const expBtn = $("#expandOrchBtn");
  if (!panel) return;
  if (minimized) panel.classList.remove("expanded");
  panel.classList.toggle("minimized", Boolean(minimized));
  if (grid) grid.classList.toggle("pipeline-minimized", Boolean(minimized));
  if (minBtn) {
    minBtn.textContent = minimized ? "▴ Restore Pipeline" : "− Minimize";
    minBtn.title = minimized ? "Restore Live 13-Agent Pipeline panel" : "Minimize pipeline panel for full-width chat view";
  }
  if (expBtn) expBtn.textContent = panel.classList.contains("expanded") ? "✕ Collapse" : "⤢ Expand";
}

async function initChat() {
  setChatSuggestionsMinimized(true);
  initOrchestratorGraph();
  updateAssistantContextBanner();

  // Check assistant health badge
  try {
    const h = await fetch("/api/assistant/health").then((r) => r.json());
    if ($("#assistantEngineBadge") && h) {
      $("#assistantEngineBadge").textContent = `${h.orchestrator || "LangGraph"} · ${(h.database || "sqlite").toUpperCase()}`;
    }
  } catch { }

  const log = $("#chatLog");
  if (!log) return;

  const curPid = state.project?.id || null;
  if (!_chatReady || _chatProjectId !== curPid) {
    _chatReady = true;
    _chatProjectId = curPid;
    log.innerHTML = "";
    resetOrchestratorStates();

    const p = state.project;
    if (p) {
      const dimsCount = (p.dimensions || []).length;
      const mat = p.analysis?.notes_info?.material || p.analysis?.intelligence?.quotation?.material_spec || "Extracted from drawing";
      appendChat("bot",
        `Hello! I am **Nanvi AI Assistant**.\n\n` +
        `Active drawing connected: **${p.drawing_name}** (\`#${p.id}\` — **${dimsCount}** extracted measurements, material: **${mat}**).\n\n` +
        `Feel free to chat normally with me about anything in engineering or manufacturing, or ask specifically about this drawing's dimensions, holes, tolerances, inspection report PDF, or commercial quotation!`
      );

      // Restore persisted assistant conversations & any pending modifications for this project
      try {
        const ctxData = await api(`/projects/${p.id}/assistant/context`);
        const pendingList = ctxData.pending_modifications || [];
        const pendingById = Object.fromEntries(pendingList.map((m) => [m.id, m]));
        for (const turn of (ctxData.conversations || [])) {
          if (turn.role === "user") {
            appendChat("user", turn.content);
          } else {
            const pModId = turn.metadata?.pending_modification_id;
            const pendingRec = pModId ? pendingById[pModId] : null;
            const pendingPayload = pendingRec ? {
              modification_id: pendingRec.id,
              diff_rows: pendingRec.new_value?.diff_rows || [],
            } : null;
            appendAssistantResponse({
              answer: turn.content,
              results: {},
              pending_modification: pendingPayload,
              recommended_actions: turn.metadata?.recommended_actions || [],
            });
          }
        }
      } catch { }
    } else {
      appendChat("bot",
        "Hello! I am **Nanvi AI Assistant**.\n\n" +
        "We can have a normal conversation on any topic — engineering, CNC machining, GD&T, materials, quoting, or general help — even without uploading a drawing.\n\n" +
        "Whenever you want me to analyze specific drawing measurements, inspection reports, or quotations, simply upload a drawing in **Step 1** or open a saved project in **Step 7**."
      );
      try {
        const genHist = await fetch("/api/assistant/history?session_id=general").then((r) => r.json());
        for (const turn of (genHist.conversations || [])) {
          if (turn.role === "user") {
            appendChat("user", turn.content);
          } else {
            appendAssistantResponse({
              answer: turn.content,
              results: {},
              recommended_actions: turn.metadata?.recommended_actions || [],
            });
          }
        }
      } catch { }
    }
  }
}

{
  const chatSendBtn = $("#chatSendBtn");
  if (chatSendBtn) chatSendBtn.onclick = () => sendChat();
  const ci = $("#chatInput");
  if (ci) ci.addEventListener("keydown", (e) => { if (e.key === "Enter") sendChat(); });
  const clearBtn = $("#clearChatBtn");
  if (clearBtn) {
    clearBtn.onclick = async () => {
      if (state.project?.id) {
        try { await api(`/projects/${state.project.id}/assistant/history`, { method: "DELETE" }); } catch { }
      } else {
        try { await fetch("/api/assistant/history", { method: "DELETE" }); } catch { }
      }
      const log = $("#chatLog");
      if (log) {
        log.innerHTML = "";
        _chatReady = false;
        initChat();
      }
    };
  }
  if ($("#minimizeOrchBtn")) {
    $("#minimizeOrchBtn").onclick = () => {
      const panel = $("#agentPipelineCard");
      if (!panel) return;
      setPipelineMinimized(!panel.classList.contains("minimized"));
    };
  }
  if ($("#expandOrchBtn")) {
    $("#expandOrchBtn").onclick = () => {
      const panel = $("#agentPipelineCard");
      if (!panel) return;
      if (panel.classList.contains("minimized")) setPipelineMinimized(false);
      const isExp = panel.classList.toggle("expanded");
      $("#expandOrchBtn").textContent = isExp ? "✕ Collapse" : "⤢ Expand";
    };
  }
  if ($("#agentModalCloseBtn")) {
    $("#agentModalCloseBtn").onclick = () => {
      if ($("#agentInspectorModal")) $("#agentInspectorModal").hidden = true;
    };
  }
  if ($("#agentInspectorModal")) {
    $("#agentInspectorModal").onclick = (e) => {
      if (e.target === $("#agentInspectorModal")) $("#agentInspectorModal").hidden = true;
    };
  }
  if ($("#chatSugBar")) {
    $("#chatSugBar").onclick = () => {
      const section = $("#chatSuggestionsSection");
      const isMin = section ? section.classList.contains("minimized") : true;
      setChatSuggestionsMinimized(!isMin);
    };
  }
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".chat-sug");
    if (btn) {
      const promptText = btn.textContent.replace(/^[^\w\s]+\s*/, "").trim();
      setChatSuggestionsMinimized(true);
      sendChat(promptText);
    }
  });
}

/* ---------- 12. Enterprise Admin Panel & Excel Activity Log ---------- */
const adminState = {
  initialized: false,
  activeTab: "users",
  users: [],
  roles: [],
  logs: [],
  logDates: [],
  logActors: [],
  selectedLogDate: "all",
  lastLogDetailJson: "",
};

function generateTempPassword() {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789!@#$";
  let out = "";
  for (let i = 0; i < 12; i += 1) {
    out += chars.charAt(Math.floor(Math.random() * chars.length));
  }
  return out;
}

function switchAdminTab(tabName) {
  const isAdm = isAdminUser(state.user);
  const canCreate = canCreateUsers(state.user);
  const canLogs = canViewAuditLogs(state.user);

  const allowedTabs = [];
  if (isAdm) allowedTabs.push("users");
  if (canCreate) allowedTabs.push("create");
  if (canLogs) allowedTabs.push("logs");
  if (isAdm) allowedTabs.push("matrix");

  let target = tabName;
  if (!allowedTabs.includes(target)) {
    target = canLogs && !isAdm ? "logs" : (allowedTabs[0] || "create");
  }
  adminState.activeTab = target;

  $$("#admSubTabs .adm-tab").forEach((b) => {
    const t = b.dataset.admTab;
    const visible = allowedTabs.includes(t);
    b.hidden = !visible;
    b.classList.toggle("on", visible && t === target);
  });
  $$("[data-adm-pane]").forEach((p) => {
    p.hidden = p.dataset.admPane !== target;
  });

  if (target === "logs") {
    loadActivityLogs().catch((err) => toast(err.message || "Failed to load activity logs", true));
  }
}

const ROLE_STEP_META = [
  { step: 1, label: "S1 Upload" },
  { step: 2, label: "S2 Ballooning" },
  { step: 3, label: "S3 Meas & Mfg" },
  { step: 4, label: "S4 3D CAD" },
  { step: 5, label: "S5 GD&T" },
  { step: 6, label: "S6 TFC" },
  { step: 7, label: "S7 Quote" },
  { step: 8, label: "S8 Stats" },
  { step: 9, label: "S9 Work Std" },
  { step: 10, label: "S10 Meas Calc" },
  { step: "assistant", label: "AI Copilot" },
].filter((item) => !isStepHidden(item.step));

function getRoleDisplayName(roleKey) {
  const found = (adminState.roles || []).find((r) => r.role === roleKey);
  return found?.display_name || roleKey;
}

function syncRoleSelectOptions(roles = []) {
  if (!roles.length) return;
  const orderKeys = ["Tier 1", "Tier 2", "Tier 3", "Tier 4", "Admin"];
  const ordered = orderKeys.map((k) => roles.find((r) => r.role === k)).filter(Boolean);

  const syncSelect = (sel, includeAllLabel = "") => {
    if (!sel) return;
    const prev = sel.value;
    let html = includeAllLabel ? `<option value="">${esc(includeAllLabel)}</option>` : "";
    html += ordered.map((r) => {
      const disp = r.display_name || r.role;
      const sub = r.subtitle || "";
      const admId = sel.id === "admRole" && r.role === "Admin" ? ' id="admRoleAdminOpt"' : "";
      const hiddenAttr = sel.id === "admRole" && r.role === "Admin" && !isAdminUser(state.user) ? " hidden" : "";
      return `<option value="${esc(r.role)}"${admId}${hiddenAttr}>${esc(disp)}${sub ? " — " + esc(sub) : ""}</option>`;
    }).join("");
    sel.innerHTML = html;
    if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  };

  syncSelect($("#admRole"));
  syncSelect($("#admEditRole"));
  syncSelect($("#admRoleFilter"), "All Roles / Tiers");
  window.__syncLoginRoleDropdown?.(roles);
}

async function refreshDynamicRoles() {
  const res = await api("/auth/roles");
  if (Array.isArray(res?.roles) && res.roles.length) {
    adminState.roles = res.roles;
    syncRoleSelectOptions(res.roles);
    renderAdminRolesMatrix(res.roles);
    renderAdminUsersTable();
  }
  return adminState.roles;
}

function renderAdminRolesMatrix(roles = []) {
  const grid = $("#admRoleMatrixGrid");
  if (!grid) return;
  grid.innerHTML = (roles || [])
    .map((r) => {
      const isAdm = r.role === "Admin";
      const allowed = r.allowed_steps || [];
      const disp = r.display_name || r.role;
      const sub = r.subtitle || "";
      const canCreate = !!(r.can_create_users || isAdm);
      const canLogs = !!(r.can_view_audit_logs || isAdm);

      const stepPills = ROLE_STEP_META.map((m) => {
        const active = isAdm || allowed.some((s) => String(s) === String(m.step));
        return `<button type="button" class="adm-step-toggle ${active ? "on" : ""}" data-step-val="${esc(m.step)}" ${isAdm ? "disabled" : ""}>${esc(m.label)}</button>`;
      }).join("");

      return `
        <div class="adm-role-card adm-role-edit-card" data-role-card="${esc(r.role)}">
          <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
            <span class="badge ${isAdm ? "ok" : ""}">${esc(r.role)} Key &middot; Level ${esc(r.level)}</span>
            <button type="button" class="btn sm primary" data-role-save="${esc(r.role)}">Save Role</button>
          </div>
          <div style="margin-bottom:8px">
            <label class="mfq-lbl">Role Display Name (Shown on Login &amp; UI)</label>
            <input type="text" class="inp sm" data-role-name value="${esc(disp)}" maxlength="48" />
          </div>
          <div style="margin-bottom:10px">
            <label class="mfq-lbl">Role Subtitle / Description</label>
            <input type="text" class="inp sm" data-role-sub value="${esc(sub)}" maxlength="90" />
          </div>
          <div style="margin-bottom:8px">
            <label class="mfq-lbl">Allowed Steps &amp; Modules</label>
            <div class="adm-step-chips">${stepPills}</div>
          </div>
          <div class="adm-role-toggles">
            <label><input type="checkbox" data-role-create ${canCreate ? "checked" : ""} ${isAdm ? "disabled" : ""} /> User &amp; Password Creation</label>
            <label><input type="checkbox" data-role-logs ${canLogs ? "checked" : ""} ${isAdm ? "disabled" : ""} /> Activity Log (Excel View)</label>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderPasswordResetTable() {
  const tbody = $("#admPwResetTbl tbody");
  if (!tbody) return;
  const q = ($("#admPwResetSearch")?.value || "").trim().toLowerCase();
  const list = (adminState.users || []).filter((u) => {
    if (!q) return true;
    return `${u.full_name || ""} ${u.username || ""} ${u.email || ""} ${u.role || ""}`.toLowerCase().includes(q);
  });
  tbody.innerHTML = list.length
    ? list.map((u) => `
      <tr>
        <td>
          <b>${esc(u.username)}</b>
          <div class="hint" style="font-size:11.5px">${esc(u.email || "no email")}</div>
        </td>
        <td><span class="badge">${esc(u.role)}</span></td>
        <td><span class="badge ${u.is_active ? "ok" : "bad"}">${u.is_active ? "Active" : "Revoked"}</span></td>
        <td>
          <button type="button" class="btn sm" data-adm-reset-pw="${esc(u.id)}">Reset &amp; Email PW</button>
        </td>
      </tr>
    `).join("")
    : `<tr><td colspan="4" class="hint" style="padding:14px;text-align:center">No matching users.</td></tr>`;
}

function renderAdminUsersTable() {
  renderPasswordResetTable();
  const tbody = $("#admUsersTbl tbody");
  if (!tbody) return;
  const q = ($("#admUserSearch")?.value || "").trim().toLowerCase();
  const roleFilter = $("#admRoleFilter")?.value || "";
  const filtered = (adminState.users || []).filter((u) => {
    if (roleFilter && u.role !== roleFilter) return false;
    if (!q) return true;
    const hay = `${u.full_name || ""} ${u.username || ""} ${u.email || ""} ${u.company || ""} ${u.role || ""}`.toLowerCase();
    return hay.includes(q);
  });

  const meId = state.user?.id || "";
  tbody.innerHTML = filtered.length
    ? filtered
      .map((u) => {
        const isSelf = u.id === meId;
        const projCnt = Number(u.project_count ?? 0);
        const quoteCnt = Number(u.quotation_count ?? 0);
        const roleOpts = ["Tier 1", "Tier 2", "Tier 3", "Tier 4", "Admin"]
          .map((r) => `<option value="${r}" ${u.role === r ? "selected" : ""}>${esc(getRoleDisplayName(r))}</option>`)
          .join("");
        return `
            <tr data-uid="${esc(u.id)}">
              <td>
                <div class="adm-user-cell">
                  <span class="adm-avatar" style="background:${esc(u.avatar_color || "#0f766e")}">${esc((u.full_name || u.username || "U").slice(0, 2).toUpperCase())}</span>
                  <div>
                    <div><b>${esc(u.full_name || u.username)}</b> ${isSelf ? '<span class="badge">You</span>' : ""}</div>
                    <div class="hint" style="font-size:12px">@${esc(u.username)} &middot; ${esc(u.email || "no email")}</div>
                    <div class="hint" style="font-size:11px">${esc(u.company || "")}</div>
                  </div>
                </div>
              </td>
              <td>
                <div class="row" style="gap:6px;flex-wrap:nowrap">
                  <select class="inp sm adm-row-role" data-uid="${esc(u.id)}" style="min-width:104px">${roleOpts}</select>
                  <button type="button" class="btn sm" data-adm-role-save="${esc(u.id)}" title="Apply Role Upgrade / Downgrade">Apply</button>
                </div>
                <div class="hint" style="font-size:11px;margin-top:4px">${esc(u.access_summary || "")}</div>
              </td>
              <td>
                <span class="badge ${u.is_active ? "ok" : "bad"}">${u.is_active ? "Active" : "Revoked"}</span>
                ${!u.is_active && u.revoked_reason ? `<div class="hint" style="font-size:11px;margin-top:3px">${esc(u.revoked_reason)}</div>` : ""}
              </td>
              <td>
                <span class="hint" style="font-size:12px">${projCnt} drawings &middot; ${quoteCnt} quotes</span>
              </td>
              <td>
                <div class="adm-actions-row">
                  <button type="button" class="btn sm" data-adm-edit="${esc(u.id)}">Edit</button>
                  <button type="button" class="btn sm" data-adm-reset-pw="${esc(u.id)}" title="Generate new password and send to user email">Reset &amp; Email PW</button>
                  ${u.is_active
            ? `<button type="button" class="btn sm warn-btn" data-adm-revoke="${esc(u.id)}" ${isSelf ? "disabled" : ""}>Revoke</button>`
            : `<button type="button" class="btn sm accent-green" data-adm-reinstate="${esc(u.id)}">Reinstate</button>`
          }
                  <button type="button" class="btn sm danger-btn" data-adm-delete="${esc(u.id)}" ${isSelf ? "disabled" : ""}>Delete</button>
                </div>
              </td>
            </tr>
          `;
      })
      .join("")
    : `<tr><td colspan="5" class="hint" style="padding:18px;text-align:center">No matching users found.</td></tr>`;
}

function formatLogDetailsHtml(item) {
  const details = item.details || {};
  const detailRows = Object.entries(details).map(([k, v]) => {
    const valStr = typeof v === "object" && v !== null ? JSON.stringify(v, null, 2) : String(v ?? "");
    return `<tr><th>${esc(k)}</th><td><pre class="adm-log-val-pre">${esc(valStr)}</pre></td></tr>`;
  }).join("");

  return `
    <div class="adm-log-meta-grid">
      <div><span>Timestamp</span><b>${esc(item.created_at ? new Date(item.created_at + "Z").toLocaleString() : "-")}</b></div>
      <div><span>User ID / Name</span><b>@${esc(item.actor_username)} (${esc(item.actor_user_id)})</b></div>
      <div><span>Role</span><b>${esc(item.actor_role || "-")}</b></div>
      <div><span>Category</span><b>${esc(item.category || "-")}</b></div>
      <div><span>Action</span><b>${esc(item.action || "-")}</b></div>
      <div><span>Status</span><b class="badge ${item.status === "failed" ? "bad" : item.status === "warning" ? "warn" : "ok"}">${esc(item.status || "success")}</b></div>
      <div><span>File / Reference</span><b>${esc(item.file_name || "-")}</b></div>
      <div><span>Project ID</span><b>${esc(item.project_id || "-")}</b></div>
    </div>
    <div class="adm-log-summary-box">
      <div class="mfq-lbl">Result / Operation Summary</div>
      <div>${esc(item.summary || "-")}</div>
    </div>
    <div class="adm-log-kv-wrap">
      <div class="mfq-lbl" style="margin-bottom:6px">Full Recorded Data &amp; Output Payload</div>
      ${detailRows
      ? `<table class="adm-excel-detail-tbl"><tbody>${detailRows}</tbody></table>`
      : `<div class="hint">No additional payload details recorded.</div>`
    }
    </div>
  `;
}

function openActivityLogDetail(logId) {
  const item = (adminState.logs || []).find((l) => l.id === logId);
  if (!item) return;
  $$("#admLogExcelTbl tbody tr").forEach((tr) => {
    tr.classList.toggle("xl-selected", tr.dataset.logId === logId);
  });
  adminState.lastLogDetailJson = JSON.stringify(item, null, 2);
  if ($("#admLogDetailTitle")) {
    $("#admLogDetailTitle").textContent = `${item.action} — @${item.actor_username} (${item.log_date})`;
  }
  if ($("#admLogDetailBody")) {
    $("#admLogDetailBody").innerHTML = formatLogDetailsHtml(item);
  }
  if ($("#admLogDetailModal")) $("#admLogDetailModal").hidden = false;
}

function renderActivityLogTable() {
  const tbody = $("#admLogExcelTbl tbody");
  if (!tbody) return;
  const rows = adminState.logs || [];
  if ($("#admLogCountKpi")) $("#admLogCountKpi").textContent = rows.length;
  tbody.innerHTML = rows.length
    ? rows.map((r, i) => {
      const dtStr = r.created_at ? new Date(r.created_at + "Z").toLocaleString() : r.log_date;
      const stCls = r.status === "failed" ? "bad" : r.status === "warning" ? "warn" : "ok";
      return `
          <tr data-log-id="${esc(r.id)}" title="Click row to view complete data">
            <td class="xl-idx">${i + 1}</td>
            <td class="xl-mono">${esc(dtStr)}</td>
            <td><b>${esc(r.actor_username)}</b> <span class="hint">(${esc(r.actor_user_id)})</span></td>
            <td><span class="badge">${esc(r.actor_role || "-")}</span></td>
            <td>${esc(r.category || "-")}</td>
            <td class="xl-mono">${esc(r.action || "-")}</td>
            <td>${esc(r.file_name || r.project_id || "-")}</td>
            <td class="xl-summary">${esc(r.summary || "-")}</td>
            <td><span class="badge ${stCls}">${esc(r.status || "success")}</span></td>
          </tr>
        `;
    }).join("")
    : `<tr><td colspan="9" class="hint" style="padding:20px;text-align:center">No activity records match the selected date/filters yet.</td></tr>`;
}

async function loadActivityLogs(preserveSelectedDate = true) {
  if (!canViewAuditLogs(state.user)) return;
  const dateSel = $("#logDateSelect");
  const userSel = $("#logUserSelect");
  const curDate = preserveSelectedDate && dateSel ? (dateSel.value || "all") : "all";
  const curUser = userSel ? (userSel.value || "") : "";
  const curCat = $("#logCatSelect")?.value || "";
  const curQ = ($("#logSearchInput")?.value || "").trim();

  const qs = new URLSearchParams();
  if (curDate && curDate !== "all") qs.set("date", curDate);
  if (curUser) qs.set("user_id", curUser);
  if (curCat) qs.set("category", curCat);
  if (curQ) qs.set("search", curQ);

  const res = await api(`/auth/admin/logs?${qs.toString()}`);
  adminState.logs = res.logs || [];
  adminState.logDates = res.dates || [];
  adminState.logActors = res.actors || [];

  if (dateSel) {
    const prev = dateSel.value || "all";
    dateSel.innerHTML = `<option value="all">All Dates (Latest First)</option>` +
      adminState.logDates.map((d) => `<option value="${esc(d.date)}">${esc(d.date)} (${d.count} events)</option>`).join("");
    if (prev === "all" || adminState.logDates.some((d) => d.date === prev)) {
      dateSel.value = prev;
    } else {
      dateSel.value = "all";
    }
  }
  if (userSel) {
    const prevU = userSel.value || "";
    userSel.innerHTML = `<option value="">All Users</option>` +
      adminState.logActors.map((a) => `<option value="${esc(a.user_id)}">@${esc(a.username)} (${esc(a.role)})</option>`).join("");
    if (!prevU || adminState.logActors.some((a) => a.user_id === prevU)) {
      userSel.value = prevU;
    }
  }
  renderActivityLogTable();
}

async function loadAdminUsers() {
  const [res, rolesRes] = await Promise.all([
    api("/auth/admin/users"),
    adminState.roles.length ? Promise.resolve({ roles: adminState.roles }) : api("/auth/roles").catch(() => ({ roles: [] })),
  ]);
  adminState.users = res.users || [];
  if (rolesRes?.roles?.length) {
    adminState.roles = rolesRes.roles;
    syncRoleSelectOptions(rolesRes.roles);
    renderAdminRolesMatrix(rolesRes.roles);
  }
  const activeCount = adminState.users.filter((u) => u.is_active).length;
  const revokedCount = adminState.users.length - activeCount;
  if ($("#admTotalUsers")) $("#admTotalUsers").textContent = adminState.users.length;
  if ($("#admActiveUsers")) $("#admActiveUsers").textContent = activeCount;
  if ($("#admRevokedUsers")) $("#admRevokedUsers").textContent = revokedCount;
  renderAdminUsersTable();
}

function openAdmEditModal(uid) {
  const u = (adminState.users || []).find((x) => x.id === uid);
  if (!u) return;
  $("#admEditUid").value = u.id;
  $("#admEditFullName").value = u.full_name || "";
  $("#admEditEmail").value = u.email || "";
  $("#admEditCompany").value = u.company || "";
  $("#admEditRole").value = u.role || "Tier 1";
  $("#admEditUnit").value = u.preferred_unit || "mm";
  $("#admEditActive").value = u.is_active ? "true" : "false";
  $("#admEditRevokeReason").value = u.revoked_reason || "";
  $("#admEditMustChangePw").checked = !!u.must_change_password;
  if ($("#admEditModal")) $("#admEditModal").hidden = false;
}

function closeAdmEditModal() {
  if ($("#admEditModal")) $("#admEditModal").hidden = true;
}

function syncAdminChromeForRole() {
  const isAdm = isAdminUser(state.user);
  const canLogs = canViewAuditLogs(state.user);
  if ($("#admRoleAdminOpt")) $("#admRoleAdminOpt").hidden = !isAdm;
  $$("[data-adm-only]").forEach((el) => { el.hidden = !isAdm; });

  if ($("#admHeroEyebrow")) {
    $("#admHeroEyebrow").textContent = isAdm ? "ENTERPRISE GOVERNANCE" : (canLogs ? "TIER 1 AUDIT & PROVISIONING" : "TIER 2 USER PROVISIONING");
  }
  if ($("#admMainHeading")) {
    const titleTxt = isAdm
      ? "Admin Panel — Users, Credentials & Activity Log"
      : canLogs
        ? "User Provisioning & Excel Activity Log"
        : "Employee Account & Password Provisioning";
    $("#admMainHeading").innerHTML = `<span class="material-symbols-outlined h-ico" aria-hidden="true">admin_panel_settings</span> ${esc(titleTxt)}`;
  }
}

function initAdminPanel() {
  if (!canAccessStep("admin") && !canCreateUsers(state.user) && !canViewAuditLogs(state.user)) return;
  syncAdminChromeForRole();
  if (!adminState.initialized) {
    adminState.initialized = true;
    $$("#admSubTabs .adm-tab").forEach((b) => {
      b.addEventListener("click", () => switchAdminTab(b.dataset.admTab));
    });
    $("#admRefreshBtn")?.addEventListener("click", () => {
      const jobs = [loadAdminUsers()];
      if (canViewAuditLogs(state.user)) jobs.push(loadActivityLogs());
      Promise.all(jobs).catch(() => { });
    });
    $("#admUserSearch")?.addEventListener("input", renderAdminUsersTable);
    $("#admRoleFilter")?.addEventListener("change", renderAdminUsersTable);
    $("#admPwResetSearch")?.addEventListener("input", renderPasswordResetTable);
    $("#admGenPwBtn")?.addEventListener("click", () => {
      if ($("#admPassword")) $("#admPassword").value = generateTempPassword();
    });
    $("#admEditCloseBtn")?.addEventListener("click", closeAdmEditModal);
    $("#admEditCancelBtn")?.addEventListener("click", closeAdmEditModal);

    $("#logDateSelect")?.addEventListener("change", () => loadActivityLogs(true).catch(() => { }));
    $("#logUserSelect")?.addEventListener("change", () => loadActivityLogs(true).catch(() => { }));
    $("#logCatSelect")?.addEventListener("change", () => loadActivityLogs(true).catch(() => { }));
    $("#logSearchInput")?.addEventListener("input", () => loadActivityLogs(true).catch(() => { }));
    $("#logRefreshBtn")?.addEventListener("click", () => loadActivityLogs(true).catch(() => { }));
    $("#admLogExcelTbl")?.addEventListener("click", (e) => {
      const row = e.target.closest("tr[data-log-id]");
      if (row) openActivityLogDetail(row.dataset.logId);
    });
    $("#admLogDetailCloseBtn")?.addEventListener("click", () => {
      if ($("#admLogDetailModal")) $("#admLogDetailModal").hidden = true;
    });
    $("#admLogDetailModal")?.addEventListener("click", (e) => {
      if (e.target === $("#admLogDetailModal")) $("#admLogDetailModal").hidden = true;
    });
    $("#admLogCopyBtn")?.addEventListener("click", () => {
      if (adminState.lastLogDetailJson) {
        navigator.clipboard?.writeText(adminState.lastLogDetailJson).then(() => toast("Activity JSON copied!")).catch(() => { });
      }
    });

    $("#admCreateUserForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const box = $("#admCreateResult");
      if (box) box.hidden = true;
      const btn = $("#admCreateSubmitBtn");
      if (btn) btn.disabled = true;
      try {
        const typedPw = $("#admPassword")?.value || "";
        const res = await api("/auth/admin/users", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            full_name: ($("#admFullName")?.value || "").trim(),
            email: ($("#admEmail")?.value || "").trim(),
            username: ($("#admUsername")?.value || "").trim(),
            company: ($("#admCompany")?.value || "").trim() || "Nanvi Engineering",
            role: $("#admRole")?.value || "Tier 1",
            preferred_unit: $("#admUnit")?.value || "mm",
            password: typedPw,
            must_change_password: !!$("#admMustChangePw")?.checked,
            send_email: !!$("#admSendEmail")?.checked,
          }),
        });
        const deliv = res.email_delivery || {};
        const shownPw = res.generated_password || typedPw;
        if (box) {
          box.hidden = false;
          box.className = `adm-result-banner ${deliv.sent ? "ok" : "warn"}`;
          box.innerHTML = `<b>User created:</b> ${esc(res.user?.username)} (${esc(res.user?.role)}) &middot; Email: <code>${esc(res.user?.email)}</code> &middot; Temporary Password: <code>${esc(shownPw)}</code><br/><span>${deliv.sent ? "Credentials email delivered successfully." : `Email status: ${esc(deliv.error || "Not sent")}`}</span>`;
        }
        toast(`Created ${res.user?.username} (${res.user?.role}). ${deliv.sent ? "Credentials emailed!" : ""}`);
        $("#admCreateUserForm")?.reset();
        if ($("#admSendEmail")) $("#admSendEmail").checked = true;
        if ($("#admCompany")) $("#admCompany").value = "Nanvi Engineering";
        await loadAdminUsers();
      } catch (err) {
        if (box) {
          box.hidden = false;
          box.className = "adm-result-banner bad";
          box.textContent = err.message || "Failed to create user.";
        }
        toast(err.message || "Failed to create user", true);
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    $("#admEditForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const uid = $("#admEditUid")?.value;
      if (!uid) return;
      try {
        await api(`/auth/admin/users/${encodeURIComponent(uid)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            full_name: ($("#admEditFullName")?.value || "").trim(),
            email: ($("#admEditEmail")?.value || "").trim(),
            company: ($("#admEditCompany")?.value || "").trim(),
            role: $("#admEditRole")?.value || "Tier 1",
            preferred_unit: $("#admEditUnit")?.value || "mm",
            is_active: ($("#admEditActive")?.value || "true") === "true",
            revoked_reason: ($("#admEditRevokeReason")?.value || "").trim(),
            must_change_password: !!$("#admEditMustChangePw")?.checked,
          }),
        });
        closeAdmEditModal();
        toast("User updated cleanly.");
        await loadAdminUsers();
      } catch (err) {
        toast(err.message || "Update failed", true);
      }
    });

    const handleUserTableClick = async (e) => {
      const saveRoleBtn = e.target.closest("[data-adm-role-save]");
      const editBtn = e.target.closest("[data-adm-edit]");
      const resetPwBtn = e.target.closest("[data-adm-reset-pw]");
      const revokeBtn = e.target.closest("[data-adm-revoke]");
      const reinstateBtn = e.target.closest("[data-adm-reinstate]");
      const deleteBtn = e.target.closest("[data-adm-delete]");

      try {
        if (saveRoleBtn) {
          const uid = saveRoleBtn.dataset.admRoleSave;
          const row = saveRoleBtn.closest("tr");
          const newRole = row?.querySelector(".adm-row-role")?.value;
          if (newRole) {
            await api(`/auth/admin/users/${encodeURIComponent(uid)}`, {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ role: newRole }),
            });
            toast(`Updated role to ${newRole}.`);
            await loadAdminUsers();
          }
        } else if (editBtn) {
          openAdmEditModal(editBtn.dataset.admEdit);
        } else if (resetPwBtn) {
          const uid = resetPwBtn.dataset.admResetPw;
          if (!await nanviConfirm({
            title: "Reset & Email Password?",
            message: "This will generate a new temporary password for this user and send it to their registered email.",
            confirmText: "Reset & Email Password",
          })) return;
          const res = await api(`/auth/admin/users/${encodeURIComponent(uid)}/reset-password`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ send_email: true, must_change_password: false }),
          });
          const deliv = res.email_delivery || {};
          const pwShown = res.temporary_password || res.generated_password || "";
          toast(`Password reset (${pwShown}). ${deliv.sent ? "Email sent!" : (deliv.error || "Email not sent.")}`, !deliv.sent && !!deliv.error);
        } else if (revokeBtn) {
          const uid = revokeBtn.dataset.admRevoke;
          if (!await nanviConfirm({
            title: "Revoke User Access?",
            message: "Revoking this user immediately terminates their active sessions and blocks sign-in while preserving their workspace data.",
            confirmText: "Revoke Access",
            danger: true,
          })) return;
          await api(`/auth/admin/users/${encodeURIComponent(uid)}/revoke`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reason: "Revoked by Admin" }),
          });
          toast("User access revoked and active sessions closed.");
          await loadAdminUsers();
        } else if (reinstateBtn) {
          const uid = reinstateBtn.dataset.admReinstate;
          await api(`/auth/admin/users/${encodeURIComponent(uid)}/reinstate`, { method: "POST" });
          toast("User access reinstated.");
          await loadAdminUsers();
        } else if (deleteBtn) {
          const uid = deleteBtn.dataset.admDelete;
          if (!await nanviConfirm({
            title: "Permanently Delete User & Workspace?",
            message: "This will permanently delete the user account and all drawings/quotations inside their isolated workspace.",
            confirmText: "Delete User & Data",
            danger: true,
          })) return;
          await api(`/auth/admin/users/${encodeURIComponent(uid)}?purge_data=true`, { method: "DELETE" });
          toast("User and isolated workspace deleted.");
          await loadAdminUsers();
        }
      } catch (err) {
        toast(err.message || "Admin action failed", true);
      }
    };

    $("#admUsersTbl")?.addEventListener("click", handleUserTableClick);
    $("#admPwResetTbl")?.addEventListener("click", handleUserTableClick);

    $("#admRoleMatrixGrid")?.addEventListener("click", async (e) => {
      const toggleBtn = e.target.closest("[data-step-val]");
      if (toggleBtn && !toggleBtn.disabled) {
        toggleBtn.classList.toggle("on");
        return;
      }
      const saveBtn = e.target.closest("[data-role-save]");
      if (!saveBtn) return;
      const roleKey = saveBtn.dataset.roleSave;
      const card = saveBtn.closest("[data-role-card]");
      if (!card) return;
      const display_name = (card.querySelector("[data-role-name]")?.value || "").trim();
      const subtitle = (card.querySelector("[data-role-sub]")?.value || "").trim();
      const allowed_steps = $$(".adm-step-toggle.on", card).map((b) => {
        const sv = b.dataset.stepVal;
        return sv === "assistant" ? "assistant" : Number(sv);
      });
      const can_create_users = !!card.querySelector("[data-role-create]")?.checked;
      const can_view_audit_logs = !!card.querySelector("[data-role-logs]")?.checked;

      saveBtn.disabled = true;
      try {
        const res = await api(`/auth/admin/roles/${encodeURIComponent(roleKey)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name, subtitle, allowed_steps, can_create_users, can_view_audit_logs }),
        });
        if (res?.roles) {
          adminState.roles = res.roles;
          syncRoleSelectOptions(res.roles);
          renderAdminRolesMatrix(res.roles);
          renderAdminUsersTable();
        }
        const tok = getAuthToken();
        if (tok) {
          api(`/auth/verify-session?token=${encodeURIComponent(tok)}`).then((vr) => {
            if (vr?.valid && vr.user) setAuthenticatedUser(vr.user, tok, !!localStorage.getItem(AUTH_TOKEN_KEY));
          }).catch(() => { });
        }
        toast(`Saved '${display_name}' permissions and synced Login dropdown.`);
      } catch (err) {
        toast(err.message || "Failed to update role", true);
      } finally {
        saveBtn.disabled = false;
      }
    });

    $("#admRolesResetBtn")?.addEventListener("click", async () => {
      if (!await nanviConfirm({
        title: "Reset Roles & Tiers to Defaults?",
        message: "This restores default names (Tier 1–4 & Admin) and default module permissions.",
        confirmText: "Reset Defaults",
      })) return;
      try {
        const res = await api("/auth/admin/roles/reset", { method: "POST" });
        if (res?.roles) {
          adminState.roles = res.roles;
          syncRoleSelectOptions(res.roles);
          renderAdminRolesMatrix(res.roles);
          renderAdminUsersTable();
        }
        toast("Roles reset to defaults.");
      } catch (err) {
        toast(err.message || "Failed to reset roles", true);
      }
    });
  }

  switchAdminTab(isAdminUser(state.user) ? adminState.activeTab : (canViewAuditLogs(state.user) ? "logs" : "create"));
  loadAdminUsers().catch((err) => toast(err.message || "Failed to load users", true));
  if (canViewAuditLogs(state.user)) loadActivityLogs(true).catch(() => { });
}

buildStepper();
initAuthListeners();
refreshDynamicRoles().catch(() => { });
const activeUser = getAuthenticatedUser();
if (!activeUser) {
  setLockedUI();
  go("login");
} else {
  setUnlockedUI(activeUser);
  go(1);
  // Verify backend session validity & refresh latest Tier/Role from server
  const tok = getAuthToken();
  if (tok) {
    api(`/auth/verify-session?token=${encodeURIComponent(tok)}`)
      .then((res) => {
        if (!res || !res.valid) {
          logoutUser(true);
        } else if (res.user) {
          setAuthenticatedUser(res.user, tok, !!localStorage.getItem(AUTH_TOKEN_KEY));
        }
      })
      .catch(() => { });
  } else {
    logoutUser(true);
  }
}
window.setLockedUI = setLockedUI;
window.setUnlockedUI = setUnlockedUI;
window.logoutUser = logoutUser;
window.__nanvi = { state, go, canAccessStep, logoutUser, setAuthenticatedUser, getAuthenticatedUser, setLockedUI, setUnlockedUI };
