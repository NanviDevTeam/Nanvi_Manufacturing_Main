# Nanvi Manufacturing AI — Enterprise UI/UX Audit & Improvement Report

**Document Type:** Comprehensive Technical UI/UX, Accessibility, Design System, Performance & Frontend Quality Audit  
**Product:** Nanvi Manufacturing AI (`nanvi_drawing_to_3d`)  
**Audit Date:** 21 December 2026  
**Baseline Commit:** `a9a6baa` (`Switch Dockerfile base image to Python 3.11 for cadquery>=2.8`)  
**Target Standard:** WCAG 2.2 AA · ISO 9001 / IATF 16949 Quality-Grade UX · `DESIGN.md` v2.0.0 Compliance  
**Status:** Read-Only Audit Complete (No Application Code Modified)

> [!IMPORTANT]
> **Audit Scope & Verification Note:** Every finding in this report is verified directly against the current repository source files (all **29,768 lines** of authored HTML, CSS, and JS plus `app/main.py`, `DESIGN.md`, and `render.yaml`), automated static analysis, SHA-256 media hashing, and WCAG 2.2 mathematical contrast calculations. **Live browser visual inspection** against `http://127.0.0.1:8000` was attempted via Chrome DevTools but timed out waiting for the Chrome **"Allow remote debugging?"** confirmation dialog; therefore, screenshot-level visual defects (e.g., exact rendered kerning, sub-pixel video cropping, live WebGL lighting) are marked for follow-up in the QA Sign-Off Matrix (§12.3).

---

## 1. Executive Summary

Nanvi Manufacturing AI delivers an ambitious, domain-rich engineering platform spanning 2D drawing OCR, automated ballooning, 3D CAD reconstruction (`DrawTo3D`), measurement & manufacturing feasibility (`EG-F-01`), metrology calculations (uncertainty, CMM, SPC), GD&T, TFC, multi-format cost quotation (`GUIC` Formats 01–05), quality analytics, and a 13-agent AI assistant.

However, rapid feature iteration has introduced **critical usability, data-integrity, accessibility, theming, security, and performance debt** that prevents the interface from meeting enterprise production standards.

### 1.1 Audited Asset Footprint

| File | Lines | Disk Size | Role |
| :--- | ---: | ---: | :--- |
| `app/static/index.html` | 4,892 | 282.9 KB | Single HTML document containing Public Website, Auth Gateway, Workspace Shell, Steps 1–10, Assistant, Admin, and 12 Modals |
| `app/static/app.css` | 8,578 | 169.9 KB | Workspace, Auth, Quotation, EG-F-01, Admin & Metrology styles (multiple stacked override eras) |
| `app/static/website.css` | 2,485 | 55.9 KB | Public marketing portal styles (with Section 12 rewriting Sections 1–11 via 237 `!important` rules) |
| `app/static/app.js` | 7,555 | 326.5 KB | Core workspace, routing, auth, Upload, Ballooning, Feasibility, EG-F-01, 3D viewer, GD&T, TFC, Assistant, Admin |
| `app/static/quotations.js` | 2,683 | 124.7 KB | Multi-format Quotation Builder (Formats 01–05), Live Preview, History, Rate Master |
| `app/static/metrology.js` | 1,645 | 79.5 KB | Measurement Calculation Engine (Halved, Calc, CMM, SPC, Audit Log) |
| `app/static/drawto3d-ui.js` | 769 | 30.2 KB | DrawTo3D verdict panel, open-size tolerance chooser, `PartDialog` modal |
| `app/static/drawto3d-viewer.js` | 509 | 17.7 KB | Three.js studio environment map, PBR materials, wood/groove shaders, 3D annotations |
| `app/static/website.js` | 340 | 10.8 KB | Video backgrounds, sticky nav, marketing modals, contact form, routing bridge |
| `app/static/ux-suite.js` | 302 | 12.1 KB | Command Palette (`Ctrl+K`), `nanviConfirm`, PDF preview modal, sidebar collapse, breadcrumbs |
| `app/static/media-config.js` | 50 | 1.8 KB | Media source & poster mapping configuration |
| `app/main.py` | 157 | 5.9 KB | FastAPI static serving, SPA routes, cache headers, CORS |
| `DESIGN.md` | 282 | 12.5 KB | Architectural CAD & Metrology design system specification v2.0.0 |
| `app/static/vendor/*` | — | 1,444.3 KB | Three.js (`1.27 MB`), `GLTFLoader` (`108.5 KB`), `BufferGeometryUtils` (`31.9 KB`), `OrbitControls` (`29.9 KB`) |
| `app/static/` media assets | — | 51.34 MB | Videos (`.mp4`), posters (`.jpg`), showcase visuals (`.png`/`.webp`), logo |

> **Headline Payload Reality:** Every anonymous visitor opening the public landing page `/` downloads **~2.52 MB of raw HTML, CSS, and JS** (including Three.js, `quotations.js`, `metrology.js`, and the entire logged-in workspace DOM), while `app/static/` stores **30.34 MB of exact byte-for-byte duplicate media files** (**59.1%** of total media size).

### 1.2 Executive Readiness Scorecard

| Quality Pillar | Score | Status | Key Driver |
| :--- | :---: | :---: | :--- |
| **Workflow & Data Integrity** | **3.5 / 10** | Critical | Unconfirmed record deletes, silent `"Calibrated"` fallback, broken balloon renumbering, cross-user/project state leaks, silent contact form discard |
| **Accessibility (WCAG 2.2 AA)** | **2.5 / 10** | Critical | 159 unassociated `<label>`s, 11/12 modals missing `role="dialog"`, 0 `aria-live` regions, 26/26 tables missing `<caption>`/`scope`, 0 `prefers-reduced-motion`, 0 `:focus-visible` in `website.css` |
| **Dark / Light Theme Parity** | **4.0 / 10** | Poor | 1.18:1 KPI cards & 1.70:1 cyan buttons in dark mode, broken `#viewer3d` selector + `#101418` 3D `INK`, 378 inline HTML styles & 208 JS inline styles |
| **Visual Consistency & Branding** | **4.5 / 10** | Poor | 4 conflicting step-numbering schemes, `DESIGN.md` drift (`!important`: 536 total), leaked `Modensis`/`SRS`/customer names, emoji vs Material Symbols |
| **Security & DOM Hygiene** | **4.5 / 10** | Poor | XSS in `updateBreadcrumbs()` & templates, `document.write()` sinks, `Math.random()` temp passwords, auth header bypass on direct downloads, missing HTTP security headers |
| **Performance & Asset Efficiency** | **3.0 / 10** | Critical | 2.52 MB raw payload on `/`, 30.34 MB duplicate media, `preload="auto"` hidden video, `display=block` icon FOIT, WebGL memory leaks, permanent rAF loop, un-debounced searches |
| **Responsive & Mobile Usability** | **4.5 / 10** | Poor | `.adm-top-grid` & `.mfq-format-grid` overflow phones, fixed `64px` `.topbar` clips wrapped content, mouse-only balloon canvas, 11 fragmented breakpoints |
| **CSS & JS Maintainability** | **3.5 / 10** | Poor | 7,555-line `app.js`, 8,578-line `app.css`, 536 `!important` declarations, `website.css` overriding `app.css`, duplicated CSS layers, dead 5-view quotation code |

### 1.3 Finding Counts by Severity

| Severity | Meaning | Count (Consolidated Themes) | SLA Target |
| :---: | :--- | :---: | :--- |
| **P0 — Critical** | Data loss, compliance risk, security/XSS, broken core workflow, unreadable UI (`< 2:1`) | **14** | Immediate (Sprint 0) |
| **P1 — High** | Race conditions, memory leaks, missing error handling, major a11y/UX defects | **16** | Sprint 1 |
| **P2 — Medium** | Design system drift, responsive gaps, performance bottlenecks, inconsistent terminology | **16** | Sprint 2–3 |
| **P3 — Low** | Polish, dead code removal, micro-copy, formatting & long-term modularity | **10** | Sprint 3–4 |

---

## 2. Critical (P0) Findings — Fix Immediately

| # | Area | Location | Defect & Real-World Impact | Concrete Remediation |
| :-: | :--- | :--- | :--- | :--- |
| **P0-1** | **Lead Capture / Trust** | `app/static/website.js:194-223`, `app/main.py` | **Contact Inquiry form fakes submission.** `#enterpriseContactForm` uses `setTimeout` (800 ms), displays `"Request Sent Successfully"`, calls `contactForm.reset()`, and **discards the user's message** — no backend endpoint exists. | Add `POST /api/public/contact` (validated, rate-limited, persisted + emailed via `email_service.py`) or replace the modal form with a verified `mailto:`/booking link until backend delivery is live. |
| **P0-2** | **Metrology Compliance** | `app/static/metrology.js:379`, `index.html` | **Unregistered/manual instruments silently audited as `"Calibrated"`.** `calibration_status: inst?.calibration_status \|\| ($("#mcCalOverride")?.value \|\| "Calibrated")`, yet `#mcCalOverride` does **not** exist in `index.html`. High ISO 9001 / IATF 16949 audit failure risk. | Default unknown/manual instruments to `"Unverified"` (or `"Missing"`) and render a required explicit calibration-status selector with warning banner before saving traceable records. |
| **P0-3** | **Metrology Precision** | `app/static/metrology.js:293, 716, 1192, 1538` | **Sub-0.01 mm tolerances clamped UP to `±0.01 mm`.** `Math.max(0.01, Math.floor(... * 100) / 100)` can propose an **out-of-tolerance "Safe Target"** for precision bores/shafts (e.g., `±0.005 mm` or `H7` fits). | Use precision-aware decimal truncation scaled to the tolerance magnitude (e.g., 4 decimals for `< 0.05 mm`, never clamping above the computed half-tolerance). |
| **P0-4** | **Auth Form Bug** | `app/static/index.html:1200, 1260` | **`#gatewayRegisterSubmit` uses `type="button"` inside `<form id="gatewayRegisterForm">`.** Breaks Enter-key submission and bypasses native HTML5 `required` validation. | Change to `type="submit"` and bind registration handling to `#gatewayRegisterForm`'s `submit` event. |
| **P0-5** | **DOM XSS** | `app/static/ux-suite.js:78-86` (called by `app.js:995`), `app.js:4461, 4512, 5289`, `quotations.js:123`, `metrology.js:480-483` | **Unescaped `innerHTML` / `document.write()` / `<svg><text>` sinks.** `updateBreadcrumbs()` injects `drawing_name` raw into `innerHTML` on every navigation; `fmt2()` returns raw non-numeric input; `buildToleranceVisualSvg()` injects `lsl`/`usl`/`nominal` unescaped into SVG; `#inspPrintSheetBtn` uses unescaped `document.write()`. | Use `textContent` / DOM creation in `updateBreadcrumbs()` and `renderCmds()`, escape all interpolated values with `esc()` (including SVG text and `fmt2` fallback), sanitize image/logo URLs to an allowlist, and replace `document.write()` with a hidden print container + `@media print`. |
| **P0-6** | **Broken Core Action** | `app/static/app.js:4427-4435` | **Balloon renumbering is a visual no-op & wipes unsaved edits.** `#inspRenumberBtn` writes `r.balloon_number`, while `renderInspectionReview()` (`app.js:3633`) reads `r.balloon`; also re-renders without calling `collectInspectionRowsFromDom()` first. | Call `collectInspectionRowsFromDom()`, update `r.balloon` (and mirror to `r.balloon_number`), set `inspState.dirty = true`, and re-render. |
| **P0-7** | **Cross-User & Stale Data Leakage** | `app.js:168-181, 1037-1081`, `quotations.js:43-54`, `metrology.js` (missing listener) | **Incomplete cleanup on logout / user switch / project switch.** `clearWorkspaceData()` misses `inspState`, `feasState`, `currentEgf01`, `currentIntelData`, `roiState`, `adminState`, `_chatReady`, `_latestAgentResults`. `quotations.js` clears nonexistent `#mfqRecordsList`/`#mfqRecentList` instead of `#mfqHistoryTableWrap`/`#mfqLivePreviewSheet`/`#mfqCostStrip` and never clears `undoStack`/`branding`/`masterData`. **`metrology.js` has zero `nanvi:user-changed` listener.** | Centralize a `resetAllModulesForUserChange()` event contract; clear every module state object, DOM table/preview, branding cache, undo stack, and abort in-flight fetches on both user switch and project switch. |
| **P0-8** | **Cross-Balloon & Unsaved Data Loss** | `metrology.js:304-353, 1442, 1620`, `quotations.js:277-285, 334, 1646, 2504`, `app.js` (no `beforeunload`) | **High-risk silent overwrites & unconfirmed deletes.** Metrology leaves Balloon A's raw readings, lot #, notes & result when selecting Balloon B, and deletes traceable quality records (`[data-rec-del]`) with **zero confirmation**. Quotations switches formats with **zero confirmation** (wiping edits & poisoning undo stack), and uses **fail-open** `if (ok !== false)` / `if (ok === false) return;` confirm checks. Zero `beforeunload` warning across the entire app. | Clear all input/result fields when switching balloons or 0-char projects; require `nanviConfirm()` (fail-closed: `if (!ok) return;`) before record/master/packing deletes and dirty format switches; reset/scope undo stacks per `{formatId, editingId}`; add `beforeunload` guards for dirty states. |
| **P0-9** | **Dark Mode Unreadable UI** | `app/static/app.css:7381-7385, 273-275, 1504-1506, 3479-3480, 5020-5022, 6539-6541, 6650-6653, 6913-6915, 8278-8283` | **1.18:1 & 1.70:1 contrast in Dark Mode.** `#mfqRoot .mfq-kpi-row > div, .mfq-kpi-card` forces `#F1F5F9 !important` background while text flips to `#D3E4FE` (**1.18:1**). Eight selectors paint `#FFFFFF` on bright dark-mode cyan `--acc` (`#88D1EB`, **1.70:1**). | Add `--on-primary` (`#FFFFFF` light / `#003543` dark → **7.78:1**) and apply across all 8 selectors; add `body.dark-theme` surface tokens for quotation KPI cards, `#mfqRoot .mfq-tab-add`, and `#mfqRoot ::placeholder`. |
| **P0-10** | **3D Viewer Dark-Mode Triple Bug** | `index.html:2318`, `app.css:6286`, `drawto3d-viewer.js:12`, `app.js:1864, 2038, 2303, 2777` | **Wrong selector + inline light gradient + dark `INK`.** `index.html:2318` hardcodes light gradient inline on `#viewer`; `app.css:6286` targets nonexistent `#viewer3d`; `drawto3d-viewer.js:12` hardcodes `INK = "#101418"` (**1.00:1** on dark `#031427`!). | Remove inline background on `#viewer`; rename `#viewer3d` → `#viewer`; drive canvas gradient, triad labels, edges, and annotation `INK` (`#101418` light / `#E2E8F0` dark) from theme state. |
| **P0-11** | **Buried Toasts (`z-index`)** | `app/static/app.css:2131` | **`.toast` (`z-index: 99`) is hidden behind everything.** Renders behind sidebar handle (`950`), drawer (`998`/`999`), expanded AI graph (`1200`), agent modal (`2000`), UX modals (`10000`), top loader (`99999`), and `#authGateway` (`999999`). Login/modal error messages are invisible. | Introduce a centralized `--z-*` token scale and place `--z-toast: 1000010` above all modals and gateways (or render toasts in the Top Layer via `popover="manual"`). |
| **P0-12** | **Hidden-Popover Conflict** | `app/static/index.html:1562-1563` | **`#inspCustomizePanel` combines `hidden` with inline `style="...;display:flex;..."`.** Inline `display:flex` overrides the UA `[hidden] { display: none; }` rule unless blocked by CSS `!important`. | Move flex layout rules to a CSS class and keep `[hidden] { display: none !important; }` as a safe utility rule. |
| **P0-13** | **Cancel-Still-Uploads Bug** | `app/static/quotations.js:631`, `app.js:5718` | **`window.prompt(...) \|\| file.name` uploads even when the user clicks Cancel** (`null \|\| file.name` evaluates to truthy filename). | Replace both `window.prompt()` calls with a custom accessible modal (`nanviPrompt`) that aborts cleanly when cancelled (`if (label === null) return;`). |
| **P0-14** | **4-Way Step Numbering Conflict + Mobile Overflow + Modal A11y** | `index.html:78, 1310-1349, 4449, 4685-4834`, `app.css:5730, 7493`, `app.js:383-384, 913, 6891-6903` | Sidebar hub tags, marketing copy, `data-screen` IDs, `STEPPER_DISPLAY_ORDER`, `ROLE_STEP_META`, and Admin permission checks all contradict each other; 11/12 modals lack `role="dialog"`; `#admSubTabs` `role="tablist"` has 0 `role="tab"` children; `.topbar` clips when wrapped (`height: 64px`); `.adm-top-grid` (`minmax(380px, 1fr)`) overflows phones. | Implement the canonical `STEP_REGISTRY` (§4), fix `canAccessStep("admin")` parity, add dialog/tab ARIA semantics (§7), switch `.topbar` to `min-height: 64px`, and use `minmax(min(380px, 100%), 1fr)`. |

---

## 3. Code Fix Patterns for Highest-Risk P0 Bugs

```js
// P0-2: Never silently certify unregistered instruments as "Calibrated" (metrology.js:379)
const calibrationStatus =
  inst?.calibration_status ||
  ($("#mcCalOverride")?.value) ||
  "Unverified";
if (calibrationStatus === "Unverified") {
  // Surface inline warning + require explicit user acknowledgement before POST
}

// P0-3: Precision-aware half-tolerance rounding (never clamp sub-0.01 mm UP)
function truncateSafeHalfTol(halfTol) {
  const abs = Math.abs(Number(halfTol));
  if (!Number.isFinite(abs) || abs <= 0) return 0;
  const decimals = abs < 0.01 ? 4 : abs < 0.1 ? 3 : 2;
  const factor = 10 ** decimals;
  return Math.floor(abs * factor) / factor; // Strictly <= halfTol
}

// P0-5: Safe DOM breadcrumbs (ux-suite.js:78-86)
export function updateBreadcrumbs(crumbs = []) {
  const el = $("#nanviBreadcrumbs");
  if (!el) return;
  el.textContent = "";
  crumbs.forEach((c, idx) => {
    const isLast = idx === crumbs.length - 1;
    if (isLast) {
      const span = document.createElement("span");
      span.className = "bc-cur";
      span.textContent = String(c.label ?? "");
      el.appendChild(span);
    } else {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bc-link";
      btn.textContent = String(c.label ?? "");
      if (c.onClick) btn.addEventListener("click", c.onClick);
      el.appendChild(btn);
      const sep = document.createElement("span");
      sep.className = "bc-sep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "/";
      el.appendChild(sep);
    }
  });
}

// P0-6: Balloon renumbering that preserves edits and mutates the rendered field (app.js:4427)
collectInspectionRowsFromDom();
let seq = parseInt(m[2], 10);
for (const r of inspState.rows) {
  if (r.category === "inspectable") {
    const val = prefix ? `${prefix}${seq}` : seq;
    r.balloon = val;
    r.balloon_number = val;
    seq += 1;
  }
}
inspState.dirty = true;
renderInspectionReview();

// P0-8: Fail-closed confirmation (quotations.js:334, 1646, 2504)
const ok = typeof window._nanviConfirm === "function"
  ? await window._nanviConfirm({ title: "Delete Record", message: "...", danger: true })
  : window.confirm("Delete this record permanently?");
if (!ok) return;

// P0-13: Honor Cancel on branding label prompt (quotations.js:631, app.js:5718)
const raw = await nanviPrompt({ title: `Label for ${kind}`, defaultValue: baseName });
if (raw === null) return; // User cancelled — abort upload
const label = raw.trim() || file.name;
```

---

## 4. Canonical Step-Numbering & Information Architecture Reconciliation

The application currently exposes **five different numbering schemes** simultaneously, confusing engineers, admins, customers, and developers.

### 4.1 Current Conflict Matrix

| Screen / Feature | `data-screen` ID | `STEPPER_DISPLAY_ORDER` (`app.js:913`) & `ux-suite.js` | Sidebar Hub Tag (`index.html:1310-1349`) | `ROLE_STEP_META` (`app.js:6891`) | Module Headers / Comments / `DESIGN.md` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Upload & Saved Projects | `1` | **Step 1** | `1·2` (`cad`, `data-go="1"`) | `S1 Upload` | `app.js:6753` wrongly says Saved Projects are **"Step 7"** |
| 3D Model (`DrawTo3D`) | `4` | **Step 2** | *(grouped inside `1·2`)* | `S4 3D CAD` | `drawto3d-ui.js:2` says **"Step 4"** |
| Drawing Ballooning | `2` | **Step 3** | `3·6` (`meas`, `data-go="2"`) | `S2 Ballooning` | `index.html:2460, 2470` calls Ballooning **"Step 2"** |
| Measurement & Mfg Feasibility + `EG-F-01` | `3` | **Step 4** | `4·7` (`mfg`, `data-go="3"`) | `S3 Meas & Mfg` | `index.html:1790, 1796` calls Feasibility **"Step 3"** |
| Measurement Calculation | `10` | **Step 5** | *(grouped inside `5·9`)* | `S10 Meas Calc` | `metrology.js:2` & `index.html:3262` say **"Step 10"**; omitted from Marketing & Auth Role dropdown |
| GD&T Tolerance Feasibility | `5` | **Step 6** | *(grouped inside `3·6`)* | `S5 GD&T` | — |
| TFC Commitment | `6` | **Step 7** | *(grouped inside `4·7`)* | `S6 TFC` | — |
| Quotation (`GUIC` / Formats 01–05) | `7` | **Step 8** | `8` (`quote`, `data-go="7"`) | `S7 Quote` | `quotations.js:3`, `app.css:4529`, `DESIGN.md:282` all say **"Step 7"** |
| Inspection Statistics | `8` | **Step 9** | `5·9` (`quality`, `data-go="8"`) | `S8 Stats` | `app.js:4532` caps `state.maxStep = 9`, omitting `10` |
| Inspection Work Standard | `9` | *(hidden)* | *(hidden)* | *(filtered out)* | Still granted in `DEFAULT_TIER_STEPS` & Auth Role dropdown; triple-hidden in DOM (`index.html:3196`) |
| Nanvi AI Assistant | `"assistant"` | AI | `AI` (`data-step="assistant"`) | `AI Copilot` | Uses `data-step` while hubs use `data-go` |
| Admin Panel | `"admin"` | Admin | `ADM` (`data-step="admin"`) | **OMITTED** | `applyRoleUI` checks `canCreateUsers \|\| canViewAuditLogs` while `go("admin")` checks `canAccessStep("admin")` |

> **Additional Marketing Conflict:** The public landing page promotes **"9-Stage Pipeline"** (`index.html:78, 183, 490, 681`) while its Hero displays a **5-chip sequence** (`01` Drawing OCR & Ballooning → `02` Meas & Mfg Feasibility → `03` 3D STEP + GD&T → `04` GUIC Quotation → `05` EG-F-01 Quality, `index.html:157-167`), and Capabilities/Workflow badges overlap (`STAGES 01–02`, `STAGES 02–05`, `STAGES 03–04`, `STAGES 05–06`, `STAGES 06–07`, `STAGES 08–09`).

### 4.2 Recommended Canonical Fix: Single `STEP_REGISTRY`

Create one shared module (`app/static/steps.js`) as the **sole source of truth** consumed by the Stepper, Breadcrumbs, Sidebar Hubs, Command Palette, Role Permission Matrix, and AI Assistant hints. Keep internal route/API keys stable (e.g., `slug: "upload" | "model-3d" | "ballooning" | "feasibility" | "metrology" | "gdt" | "tfc" | "quotation" | "analytics"`), and render display numbers (`Stage 1`–`Stage 9`) exclusively from registry array index. Remove numeric tags from multi-module sidebar hubs (or align them 1:1 with the displayed stage numbers).

Also reconcile the **contradictory 3D Engine narrative**:
- Steps 2–3 (`index.html:1741, 1930, 2019-2021`) promise `"Edit Tolerances & Build 3D →"` and `"automatically rebuild the 3D CAD solid from this table"`.
- Step 4 (`index.html:2268, 2369`) states `"100% powered by DrawTo3D directly from your uploaded drawing file ... completely independent of ballooning or tables"` and leaks `"legacy 3D logic is disconnected"`.
- **Action:** Decide and state one honest product workflow clearly across all three screens (and delete internal refactor jargon).

---

## 5. Design System & CSS Audit (`DESIGN.md` vs. `app.css` & `website.css`)

### 5.1 Stylesheet Architecture Debt

- **Inverted Load Order (`index.html:23-24`):** `website.css?v=3.0.3` loads **after** `app.css?v=3.0.10` in the same document. Four unscoped selectors leak from `website.css` into the authenticated workspace:
  - `html` (`website.css:124`) injects `scroll-behavior: smooth` globally.
  - `*, *::before, *::after` (`website.css:129`) overrides `app.css`'s universal `box-sizing: border-box` with `inherit`.
  - `.material-symbols-outlined` (`website.css:1507`) drops `flex-shrink: 0` from `app.css:5325`.
  - `.precision-table th` (`website.css:2344`) forces light `#EFF4FF` / `#3F484C !important`, overriding dark mode in `app.css:6087`.
- **`!important` Explosion (536 total):**
  - `website.css`: **258** (`91.9%` — **237** — are inside Section 12, `L1492-L2485`, which rewrites Sections 1–11 by redeclaring **69 selectors**!).
  - `app.css`: **278** (hotspots: `L5501-L6000` = **74**, `L7001-L7500` = **71**).
- **Multi-Era Layering & Contradictory Philosophy:** `app.css:5289` literally comments *"Fuses Glassmorphism, Liquid Glass, Neumorphism, Minimalism, Dark/Neon, Gradient UI, Bento Grid, 3D Depth, Claymorphism & Brutalist Spec Typography"* — directly contradicting `DESIGN.md`'s flat architectural aesthetic.
- **Zero Token Sharing:** `website.css` maintains a parallel `--site-*` namespace (56 vars) with 70 lines of pre-v2 hexes (`#0F172A`, `#334155`, `#475569`, `#CBD5E1`, `#E2E8F0`, `#F8FAFC`, `#E0F2FE`, `#22D3EE`, `#0C6980`, `#0284C7`) and an outdated palette comment header (`website.css:1-15`).
- **Undefined CSS Variable:** `app.css:4173` (`.insp-selected-bar`) uses `var(--accent, #2563eb)` — `--accent` is undefined in both stylesheets.
- **Duplicate / Self-Defeating Blocks:**
  - `.mfq-builder-bar`, `.mfq-split`, and `@media (max-width: 1260px)` duplicated verbatim at `app.css:4603-4644` and `4666-4702`.
  - `body.auth-mode` duplicated at `app.css:2642-2651` (`overflow: hidden !important`) vs `2657-2670` (`overflow-x: hidden !important`).
  - `.form-row` flips from horizontal (`1077-1082`) to vertical (`2513-2517`), breaking any non-calculator form expecting a row.
  - `.stepper` declared **3×** (`422, 5819, 6352`) and `.stepper button` **4×** (`429, 5835, 6139, 6356`); `6139-6150` and `6352-6359` are dead behind `!important`.
  - `.sidebar-edge-toggle` pinned to `left: 244px !important` at `6106-6107`, silently overriding `left: 256px` written 786 lines later at `6893`.
  - Dead CSS: `website.css:1868-1963` (`.hero-hud-*` — removed from HTML), `website.css:1434-1490` (shadowed by Section 12 `!important`), `app.css:2359` (`.sidebar { display: none; }` defeated by `aside.sidebar`), `app.css:176` (`body.dark-theme .brand`).
- **Active `backdrop-filter` Violations (`DESIGN.md` ban):** `27` total declarations (`15` in `app.css`, `12` in `website.css`), with active blurs still running on `.bezel-hud-badge`, `.site-modal-overlay`, `#authGateway .auth-brand-badge`, `.auth-cap-pill`, `.toast`, `.sidebar-edge-toggle`, `.drawer-backdrop`, and `.ux-modal-backdrop`, while containers patch over earlier blurs with `none !important`.
- **Theme Token Naming Drift:** `DESIGN.md` specifies light/dark surface-container tokens; implementation uses `:root` + `body.dark-theme`, zero `[data-theme="dark"]`, zero `color-scheme: dark` (leaving native `<select>` popups & date pickers bright white in dark OS themes), and zero `scrollbar-color` / dark `::-webkit-scrollbar-thumb`.

### 5.2 Computed WCAG 2.2 Contrast Failures

| Theme | Ratio | Foreground | Background | Where Used | Status |
| :---: | :---: | :---: | :---: | :--- | :---: |
| **Dark** | **1.00:1** | `#101418` | `#031427` | `drawto3d-viewer.js:12` `INK` annotations on dark canvas | Fail (Invisible) |
| **Dark** | **1.18:1** | `#D3E4FE` | `#F1F5F9` | `app.css:7381-7385` `#mfqRoot .mfq-kpi-row > div, .mfq-kpi-card` | Fail (Invisible) |
| **Dark** | **1.55:1** | `#BFC8CC` | `#F1F5F9` | Same rule — secondary KPI label | Fail |
| **Light** | **1.62:1** | `#BFC8CC` | `#F8F9FF` | `DESIGN.md` `outline-variant` used for input/control borders | Fail 1.4.11 (3:1) |
| **Dark** | **1.70:1** | `#FFFFFF` | `#88D1EB` | 8 selectors missing `--on-primary` (`#003543`) on dark `--acc` | Fail |
| **Dark** | **1.83:1** | `#3F484C` | `#0B1C30` | `DESIGN.md` `outline-variant` on dark card border | Fail 1.4.11 (3:1) |
| **Dark** | **2.03:1** | `#005062` | `#071526` | `app.css:7241-7245` `#mfqRoot .mfq-tab-add` (stays harsh white box) | Fail |
| **Dark** | **2.42–3.42:1** | `#6d28d9`/`#0c6980`/`#0369a1`/`#b45309` | `#0B1C30` | `.role-dd-pill.*` (`7717`), `.role-dd-mini.*` (`7820`) | Fail |
| **Dark** | **2.72:1** | `#92400e` | `#000F21` | `app.css:5252` `.egf01-yn-pend` | Fail |
| **Dark** | **3.13:1** | `#047857` | `#0B1C30` | `app.css:5025` `.mfg-subtab-report.on` | Fail |
| **Light** | **3.19:1** | `#D97706` | `#FFFFFF` | `DESIGN.md` `amber-warn` token used for text | Fail AA Normal |
| **Light** | **3.30:1** | `#16A34A` | `#FFFFFF` | `DESIGN.md` `precision-emerald` token used for text | Fail AA Normal |
| **Dark** | **3.42–3.61:1** | `#b45309` / `#64748b` | `#0B1C30` | `drawto3d-ui.js:113, 129`, `.btn.warn-btn`/`.danger-btn` (`7612-7620`) | Fail AA Normal |
| **Light** | **4.09–4.29:1** | `#6F787D` | `#EFF4FF` / `#F8F9FF` | `--mut` / `--site-muted` (`outline` token misused as muted text!) | Fail AA Normal |
| **Light** | **4.10:1** | `#0284C7` | `#FFFFFF` | `DESIGN.md` `sky-azure` token used for text | Fail AA Normal |

> **Note on `DESIGN.md` itself:** Even the design spec requires a contrast update: introduce a dedicated `--text-muted` token (`#526066` light ≥ 6.0:1 on `#EFF4FF`), darken semantic text variants for light mode (`#15803D` emerald, `#B45309` amber, `#0369A1` azure), and raise interactive input border contrast (`--input-border` ≥ 3.0:1 against surface) to satisfy WCAG 1.4.11.

### 5.3 Typography, Spacing, Radius, Motion & Breakpoint Drift

- **Legacy fonts still in `app.css`:** `Consolas, "Courier New"` (`2000`), `Consolas, monospace` (`2176`), `ui-monospace` (`4394`), `Calibri` (`4836`, print sheet), and `"Segoe UI", Arial` in `drawto3d-viewer.js`.
- **Mandatory `tabular-nums` underused:** Only **5** occurrences in `website.css` and **2** in `app.css`.
- **Micro-type violations (`< 11px`):** **24** rules in `app.css` (down to `9.5px` at `L3767, L7812`) and **3** in `website.css` (`10px`, `10.5px`), plus **85** `< 12px` in `app.css` and **24** `< 12px` in `website.css`.
- **9-step stepper mismatch:** `DESIGN.md` mandates `repeat(9, minmax(0, 1fr))` on desktop; `app.css:5819-5833` uses `flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none;`, hiding overflow silently.
- **Border-radius drift:** 19 distinct pixel/percent values in `app.css` (e.g., `3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 22, 99, 999, 9999px`) vs the 6-token scale in `DESIGN.md` (`24px` unused).
- **Motion mismatch:** `DESIGN.md` mandates `120ms cubic-bezier(0.2, 0, 0, 1)`; matched **0/20** times in `website.css` and **3/53** in `app.css`. **Zero** `prefers-reduced-motion` queries exist in either CSS file or JS.
- **Fragmented Breakpoints:** `app.css` uses **11 distinct thresholds** (`1260, 1180, 1120, 1100, 980, 961/960, 900, 860, 780, 768, 720, 680, 560px`). `website.css` places `max-width: 560px` (`L2466`) **before** `max-width: 640px` (`L2477`), breaking cascade ordering!
- **Missing `.badge.info`:** Used across `metrology.js`, `drawto3d-ui.js`, and `index.html:3267`, **undefined in `app.css`**.
- **Inconsistent `z-index` scale (no tokens):** `app.css` jumps `0, 1, 2, 3, 4, 6, 60, 80, 99, 200, 950, 998, 999, 1200, 2000, 10000, 99999, 999999`; `.mfq-builder-bar` (`z-index: 80`) traps child `.mfq-menu` (`z-index: 200`) inside a lower stacking context; `website.css` `.site-modal-overlay` (`10000`) ties with `app.css` `.ux-modal-backdrop` (`10000`).

---

## 6. Module-by-Module Technical & UX Findings

### 6.1 Public Marketing Portal & Auth Gateway (`index.html`, `website.js`, `media-config.js`)
- **P0 — Fake contact form submission** (`website.js:194-223`; no backend route in `app/main.py`).
- **P0 — Broken signup form submit** (`#gatewayRegisterSubmit` is `type="button"`, `index.html:1260`).
- **P1 — Mobile menu `aria-expanded` never resets** to `"false"` when clicking a nav link (`website.js:121-125`).
- **P1 — Marketing modals (`#contactModal`, `#policyModal`, `#termsModal`)** lack `Escape` close, focus trap, `role="dialog"`, `aria-modal`, and `aria-labelledby`.
- **P1 — Video playback stutter & reduced motion ignored** (`website.js:23-39`): `ensureSeamlessLoop` jumps `currentTime = 0` at `duration - 0.12` even though `loop = true` is already enabled. Respect `prefers-reduced-motion: reduce` by showing poster frames instead of autoplaying.
- **P1 — `#authIndustrialVideo` (`index.html:894`)** sets `preload="auto"` with **no `poster`**, eagerly downloading video even when visiting `/` or `/dashboard`.
- **P1 — Auth boot race (`app.js:7533-7547`)**: Unlocks workspace & calls `loadHistory()` *before* `/auth/verify-session` completes; `.catch(() => {})` swallows offline/5xx failures.
- **P2 — `#gatewayRegEyeBtn` (`index.html:1248`)** has `tabindex="-1"` and is missing `.eye-icon-hide` SVG (inconsistent with `#gatewayEyeBtn` at `L1104`).
- **P2 — Auth `localStorage`/`sessionStorage` key mismatch** (`index.html:37-38`): checks `sessionStorage.getItem("nanvi_auth_user") || localStorage.getItem("nanvi_current_user")` (asymmetric key names).
- **P2 — No dark/light responsive toggle** or mobile padding reduction on `.site-section` (`72px 0` on phones) and `.site-modal-card` (`36px 32px`).
- **P2 — Hardcoded unverified hero metrics & sample data** (`99.4%` OCR accuracy, `12 FEASIBLE · 2 REVIEW`, `Zeiss Contura CMM`, `index.html:177, 274-309`) lack qualifier/source/illustrative badges.

### 6.2 Workspace Shell, Navigation & Global UX (`ux-suite.js`, `index.html`)
- **P0 — XSS in `updateBreadcrumbs()`** (`ux-suite.js:78-86`) & unescaped command palette HTML (`ux-suite.js:217-225`).
- **P0 — Buried `.toast` (`z-index: 99`)** + no `role="status"`/`aria-live`, single-slot overwrite (new info toast destroys unread error toast), no dismiss button, no pause-on-hover.
- **P1 — Mobile drawer does NOT close on `Escape`**; sidebar toggles (`#drawerBtn`, `#edgeBtn`) lack `aria-expanded` and `aria-label` updates (`ux-suite.js:139-151, 290-300`).
- **P1 — PDF preview modal (`ux-suite.js:40-62`)**: no loading spinner, no in-modal error state, doesn't revoke previous `blobUrl` if reopened before closing, and `<iframe id="nanviPdfFrame">` (`index.html:4716`) lacks `sandbox`.
- **P1 — Command Palette (`ux-suite.js:211-269`)**: missing `role="listbox"` / `role="option"` / `aria-activedescendant` and `scrollIntoView()` on arrow-key navigation.
- **P1 — `nanviConfirm` fallback (`ux-suite.js:15-31`)**: lacks focus trap, focus restoration, and dialog ARIA.
- **P2 — No skip-to-main-content link**; clickable non-button `<div>`s (`#userSideCard` `L1366`, `#chatSugBar` `L4319` wrapping nested button); 31 `<button>`s missing `type="button"`.

### 6.3 Core Engineering Workspace (`app.js` — 7,555 lines)
- **P0 — Broken balloon renumbering** (`app.js:4427-4435`) & incomplete `clearWorkspaceData()` / `setProject()` (`168-181, 1037-1081`).
- **P0 — Admin button vs `go("admin")` permission mismatch** (`app.js:383-384, 935, 6891-6903`).
- **P1 — `saveInspectionFeatureEdits()` hides button on error** (`app.js:2568-2572`): `finally { button.hidden = true; }` hides the retry CTA even after failure.
- **P1 — Falsy `0` fallback in bonus tolerance calculator** (`app.js:5835-5842`): `parseFloat(...) || 0.2` turns valid unilateral `0` into `0.2`, nominal `0` into `20.0`, and base GD&T `0` into `0.3`.
- **P1 — Unprotected EG-F-01 mutations** (`app.js:5663-5713`): `#egf01AddRowBtn` / `#egf01BulkOpBtn` mutate in-place with no `try/catch` and no disabled guard.
- **P1 — Duplicate event listeners** stacked on `[data-egf-hdr]` on every `renderEgf01Report()` call (`app.js:5350-5356`).
- **P1 — Zero `AbortController` usage** across 19 `fetch()` calls — `sendChat()` SSE (`6506-6663`), `loadGlbUrlIntoViewer()` (`2265`), `runInspectionBuild3d()` (`2461`), `loadActivityLogs()` (`7160`), and all step loaders race when switching projects/users.
- **P1 — Unsaved changes not tracked completely**: `hasPendingUniversalSaves()` (`4580+`) ignores `currentEgf01`, `#tfcTbl`, `#iwsTbl`, `#inspFeatureTbl`; switching projects via `#histTbl` (`4524-4535`) or `upload()` never flushes first; zero `beforeunload` warning.
- **P1 — Misleading empty states & missing `try/catch`**: `renderManufacturingFeasibility()` (`4743-4746`) turns HTTP 500 into `"Upload a drawing..."` empty state; `loadHistory()` (`4510-4520`) has no loading/error state; 13 empty `catch {}` blocks swallow errors silently.
- **P1 — Global `fetch` wrapper attaches `.is-loading`** to whichever button was clicked within 350 ms (`app.js:97-100`), even for unrelated background requests; skips `/auth/forgot-password` & `/auth/change-password` exclusions in the 401 guard (`app.js:107`).
- **P1 — Double-submit risks**: `upload()` (`1104+`) never disables `#pickBtn`/`#file`/`#drop`, nor do Save/Export/Add/Calc buttons across Steps 2–8.
- **P1 — Transient plaintext password & weak RNG**: `generateTempPassword()` (`6850-6856`) uses `Math.random()` instead of `crypto.getRandomValues()`; reset password displays only in an auto-dismissing toast (`7412`).
- **P2 — Balloon & ROI canvas UX limitations**: **zero zoom/pan/wheel/pinch**, **zero undo/redo**, **zero touch support** on `#inspImgCanvas` (`3940-3980`), **zero keyboard interaction** for balloons/ROIs.
- **P2 — Destructive inline actions without confirmation**: deleting a balloon row (`3896-3911`), clearing AI chat (`6780-6792`), and refreshing inspection review (`4200+`) discard data immediately.
- **P2 — Un-debounced search & full DOM thrashing**: `#logSearchInput` fires API calls on every keypress (`7282`); `#admUserSearch` (`7270`) rebuilds two tables on every keystroke; `#mfgFeasSearch` (`4895`) scans all inputs per keystroke; global click handler triggers `void target.offsetWidth` reflow (`55-63`); textarea resize mutates `scrollHeight` without `rAF` (`5514-5519`).
- **P2 — Upload progress & feedback**: no step-by-step/percentage progress or Cancel button for long OCR + ballooning + 3D build pipelines; toast-only validation without `aria-invalid` inline messages.
- **P3 — Minor precision & consistency**: `#inspAddRowBtn` (`4195`) omits `toFixed(6)` rounding; `CSS.escape()` missing at `5633`; hardcoded `₹`/default `120` (`5889`), `"Engineering Client"` (`5879`), and `"mm"` even when user prefers `"in"`; `state.maxStep = 9` (`4532`) omits `10`.

### 6.4 3D CAD Engine & Viewer (`drawto3d-ui.js`, `drawto3d-viewer.js`, `app.js` Three.js)
- **P0 — Dark-mode triple bug** (inline light gradient on `#viewer`, wrong CSS selector `#viewer3d`, hardcoded `INK = "#101418"`).
- **P1 — WebGL / GPU memory leaks**: `clearViewer()` (`app.js:1029-1035`) and `loadGlbUrlIntoViewer()` (`2270-2271`) call `.clear()` without `.dispose()` on geometries, materials, `EdgesGeometry`, `CanvasTexture`s (`makePMISprite`, `makeTextPlane`), or `d23Annos`.
- **P1 — Unbounded `requestAnimationFrame` loop (`app.js:1940-1959`)**: runs permanently even when Step 4 is hidden or tab is backgrounded, redrawing `drawTriad()` every frame.
- **P1 — No `webglcontextlost` handler** or software-fallback error UI.
- **P1 — `drawto3d-ui.js` dark mode, DPR & modal defects**: hardcoded `#64748b`, `#b45309`, `#dc2626`, `#2563eb`, `#16a34a`, `#15803d` inline styles; `drawPartPreview()` (`306`) hardcodes `#ffffff` canvas fill with no `devicePixelRatio` scaling (blurry on HiDPI); `#d23PartModal` lacks `Escape` close, backdrop click, `role="dialog"`, focus trap, and focus restoration; `inp.style.borderColor = "#2563eb"` (`224`) is never reset when invalid/cleared; `selectMaterial()` lacks abort/rollback on failure.
- **P2 — Disabled download links (`drawto3d-ui.js:145-150`)**: use `pointer-events: none; opacity: 0.45` without `aria-disabled="true"` or `tabindex="-1"`.
- **P2 — Raw error dumps**: `await res.text()` pasted verbatim into toasts; `console.log`/`console.error` left in `drawto3d-ui.js`.

### 6.5 Quotation Module (`quotations.js` — 2,683 lines)
- **P0 — `resetQuotationWorkspaceState()` (`43-54`)** targets nonexistent DOM IDs; leaks prior user's preview, history, branding, master data & undo stack.
- **P0 — Format switch (`277-285`)** silently discards active edits & allows cross-format Undo corruption; **fail-open** confirm checks (`334, 1646, 2504`); **zero confirmation** on Rate Master delete (`2559`) and Packing Item delete (`1436`); **`window.prompt()` Cancel-still-uploads** (`631`).
- **P1 — Auth bypass on History exports (`2475-2476`)**: `<a href="..." target="_blank">` omits Bearer token header.
- **P1 — Missing `try/catch` (unhandled rejections)**: `loadStarter`, `data-rec-dup` (`2488`), `data-rec-del` (`2496`), `data-md-del` (`2559`), `#mfqMasterSaveBtn` (`2568`).
- **P1 — No `AbortController` / sequence guard** on `recalculateNow()` (`1711`, 120 ms debounce) or `runHistorySearch()`; silent `catch {}` leaves stale totals with no staleness banner.
- **P1 — Synchronous `URL.revokeObjectURL()` (`2291`)**: can abort downloads in Firefox/Safari (use 4 s delay like `metrology.js:1416`).
- **P1 — Stale `#mfqSavedCountPill`** after `saveCurrentQuotation()` (`2217-2255`).
- **P1 — Formats 02–05 & Custom Sections parity gaps**: custom sections disabled for 02–05; `renderMultiFormatPreviewSheet()` (`2011`) omits Authorized Signature row; Formats 02–05 lack logo/signature/preset pickers; Format 05 lacks checkbox for `is_primary` even though preview highlights it (`2189`).
- **P2 — Validation & data-entry friction**: `[data-f1]` only flags `< 0`, never blocks Save/Export, doesn't check `max="100"` / `min="1"` / `min="0.1"`; Rate Master `mode` is free-text `<input>` instead of `<select>`; `packing_presets` lacks editor for `packing_items`; editing `machine`/`mode`/`calc_type` rebuilds DOM and steals focus; empty states missing for ops/packing/master tables; incomplete Undo coverage (add op, add packing, fuel calc, presets, booleans, edits, custom sections); `#mfqNewSecModal` lacks `Escape` & dialog ARIA; `#mfqMoreMenu` lacks `aria-expanded`/`aria-haspopup`/`Escape`; no `Ctrl+S` shortcut; `.tbl thead th` not sticky; `notes` is single-line `<input>`; History search lacks debounce & Clear Filters; `#mfqFormatFilter` hardcoded instead of dynamic.
- **P2 — Dead 5-view legacy code**: `#mfqDash*`, `renderDashCostChart()`, `renderTemplatesGrid()`, `#mfqLoadSampleBtn`, and History empty state referencing removed buttons (`2442`).
- **P3 — Numeric/formatting polish**: `fmt2` uses `en-IN` grouping while raw `.toFixed()` drops grouping; `Math.round()` hides fractional percentages (`1905, 1949`).

### 6.6 Measurement Calculation Engine (`metrology.js` — 1,645 lines)
- **P0 — Silent `"Calibrated"` fallback (`379`)**, **micron clamping hazard (`293, 716, 1192, 1538`)**, **missing `nanvi:user-changed` cleanup**, **cross-balloon/0-char project contamination (`304-353, 1442`)**, and **unconfirmed record deletion (`1620`)**.
- **P1 — Unreachable `loadWorkedExample()` (`585`)** despite `index.html:3655` telling users to click it.
- **P1 — `zero_error` silently ignored** for height, bore, comparator, depth, dial, and manual methods (only sent for `vernier_caliper` `405` and `micrometer` `412`).
- **P1 — Export field-key mismatch risk (`1273`)**: reads `recommended_safe_target`, `recommended_safe_tol`, `full_lsl`, `full_usl`, `exact_half_lsl`, `exact_half_usl`, `summary` while `renderHalvedAutoAudit` reads `safe_shop_target`, `full_limits`, `exact_half_centered` — verify backend contract to prevent `undefined` in exported spreadsheets/PDFs.
- **P1 — Auth bypass on direct downloads** (`#mcDlXlsx`, `#mcDlPdf`, `#mcDlCsv`, `#mcDlJson` + `window.open` for `metrology_log` `1379`).
- **P1 — Stale output on calculation error & unnecessary Halved re-POST (`1438`)**: refresh resets Halved inputs and triggers extra `/calculate/tool` POST even when deleting a record in Tab 5; failed calcs leave previous PASS/FAIL visible; `#mcSpcCharSel` leaves stale charts for `< 2` records; `#mcGdtQuickTbl` doesn't scroll to card or clear prior values.
- **P1 — Missing Instrument Edit/Delete UI** (`#mcInstTbl`, `995+`); form doesn't reset after save (`1067`).
- **P2 — UI/DOM bugs**: `colspan="8"` on 6-column `#mcHalfAutoTbl` (`1126`); `b.from.toFixed(2)` collapses micron SPC histogram labels (`911`); SVG label overlap/clipping (`472-484, 934-938`) and hardcoded `#ffffff` dot stroke; `statusBadge()` (`45`) renders `NO_LIMITS`/`NOT_EVALUATED` as `.badge.warn` raw enums; DOM pane order places Tab 2 (`calc`, `L3326`) before active Tab 1 (`halved`, `L3718`); dual conflicting export bars; missing `.badge.info` class; `#mcCharSearch` (`1496`) un-debounced & rebuilds unrelated tables; manual edits to `#mcHalfFullNom`/`Up`/`Lo` don't refresh presets; non-sticky table headers inside `max-height` scroll boxes.
- **P3 — Polish**: `um` vs `µm` unit mix, empty states for `#mcInstTbl`, auto-resize textareas (`#mcCmmCsvInput`, `#mcSpcReadings`), success toasts on sub-tab exports, Enter-key calculation trigger.

### 6.7 Backend UI-Delivery Layer (`app/main.py`)
- **P0 — Missing public contact endpoint** (`POST /api/public/contact`) backing `#enterpriseContactForm`.
- **P1 — Zero HTTP security headers set in `app/main.py`**: add middleware for `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` (or `frame-ancestors 'self'`), `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, `Strict-Transport-Security` (when HTTPS/cloud), and phased `Content-Security-Policy` (once inline scripts/`onclick=` are migrated).
- **P2 — Cache-control optimization**: `app/main.py:56` sets `public, max-age=86400` on `/static/media/` and `/static/vendor/`. With content-hashed filenames, bump to `public, max-age=31536000, immutable`, and enable Brotli/Gzip compression middleware (or verify reverse-proxy compression on Render).

---

## 7. Accessibility (WCAG 2.2 AA) Compliance Matrix

| Criterion | Description | Status | Measured Evidence & Required Fix |
| :--- | :--- | :---: | :--- |
| **1.3.1 Info & Relationships** | Programmatic structure, labels, tables, headings | **FAIL** | **159** unassociated `<label>`s (`181/208` inputs, `55/66` selects, `2/3` textareas unlabeled); **2** multi-control `<label>`s (`index.html:4872-4873`); **26/26** tables lack `<caption>` & **192** `<th>` lack `scope` (incl. 3-row merged `#egf01Table`); **3** `<h1>`s; heading skips (`h2→h4` at `L225, L760`; `h1→h3/h4` in workspace). |
| **1.4.3 Contrast (Minimum)** | 4.5:1 normal text, 3:1 large text | **FAIL** | **1.18:1** (`mfq-kpi-card` dark), **1.70:1** (8 selectors dark), **1.00:1** (3D `INK` dark), **2.72–3.61:1** (dark status/warn/danger pills), **4.09–4.29:1** (`--mut` light). |
| **1.4.11 Non-text Contrast** | 3:1 UI component boundaries & focus | **FAIL** | `outline-variant` borders measure **1.62:1** (light) and **1.83:1** (dark); check input/focus states across both themes. |
| **2.1.1 Keyboard** | All functionality operable by keyboard | **FAIL** | Non-button clickable `<div>`s (`#userSideCard`, `#chatSugBar`), `#gatewayRegEyeBtn` (`tabindex="-1"`), `#gatewayRegisterSubmit` (`type="button"`), clickable `<tr>` logs (`#admLogExcelTbl`), mouse-only balloon canvas, Escape missing on 8/12 modals & mobile drawer. |
| **2.1.2 No Keyboard Trap** | Focus moves cleanly out of modals | **PARTIAL** | No modal implements a proper **focus trap** or restores focus to the trigger element on close. |
| **2.3.3 Animation from Interactions** | Respect `prefers-reduced-motion` | **FAIL** | **0** `prefers-reduced-motion` rules in `app.css`, `website.css`, `app.js`, or `website.js`; continuous pulse/scan/spin/smooth-scroll/autoplay videos run unconditionally. |
| **2.4.1 Bypass Blocks** | Skip navigation link | **FAIL** | No skip-to-main-content link after `<body>` (`index.html:30`). |
| **2.4.6 Headings & Labels** | Clear descriptive labels | **PARTIAL** | Empty `<th></th>` in `d23*` tables; bare `&times;` / emoji-only buttons without `aria-label` (`#mfqCopyQuoteBtn`, `#nanviCmdCloseBtn`, `#nanviConfirmCloseBtn`, `#mfqNewSecCloseBtn`, `#admEditCloseBtn`, row delete buttons). |
| **2.4.7 Focus Visible** | Visible keyboard focus indicator | **FAIL** | **0** `:focus-visible` in `website.css`; only **3** in `app.css`; `.egf01-inp:focus` (`app.css:5266`) sets `outline: none; box-shadow: none;`. |
| **2.5.8 Target Size (Min)** | ≥ 24×24 CSS px (44×44 touch best practice) | **PARTIAL** | Tight controls: `.gdt-sym-btn` (`~25px`), `.mfq-chip-btn` (`~26px`), `.brand-portal-btn` (`28×28`), `.mfq-tab-link` (`~28px`), `.xbtn`/`.sidebar-icon-btn` (`30×30`), `.auth-eye-btn`/`.modal-close-btn` (`32×32`), `.sidebar-edge-toggle` (`24×54`). Raise to `36px` desktop / `44px` on `(pointer: coarse)`. |
| **3.3.1 / 3.3.2 Error Identification & Labels** | Inline error feedback & input instructions | **FAIL** | Forms rely on auto-dismissing toasts; no field-level `aria-invalid` / `aria-describedby` error slots outside `#authAlert`. |
| **4.1.2 Name, Role, Value** | Proper roles, states, properties | **FAIL** | **11/12 modals** missing `role="dialog" aria-modal="true" aria-labelledby`; **`#admSubTabs`** `role="tablist"` has 0 `role="tab"` children; **0/4 tablists** have `role="tabpanel"`/`aria-controls`; `#gatewayRoleMenu` missing `aria-selected`; seg button groups missing `aria-pressed`; sidebar/menu toggles missing `aria-expanded`; disabled `<a>` links missing `aria-disabled`. |
| **4.1.3 Status Messages** | Announce dynamic updates via live regions | **FAIL** | **0 `aria-live`**, **0 `role="status"`**, only **1 `role="alert"`** (`#authAlert`). `#toast`, `#nanviBusyPill`, `#nanviOfflineBadge`, `#d23ModalStatus`, `#admCreateResult`, and calc results are silent to screen readers. |

---

## 8. Performance, Payload & Media Optimization Audit

### 8.1 Initial Page-Load Payload Breakdown on `/`

Every anonymous visitor to the public marketing page `/` downloads the entire workspace bundle upfront (static ES imports in `app.js:1-7` + `<link>`/`<script>` in `index.html`):

| Asset Category | Uncompressed Size | Target After Split |
| :--- | ---: | ---: |
| `index.html` (marketing + auth + entire workspace DOM) | 282.9 KB | **~28 KB** (separate `/`, `/login`, `/dashboard` routes or lazy HTML templates) |
| `app.css` + `website.css` (both loaded globally) | 225.8 KB | **~25 KB** on `/`; modular route-scoped CSS in workspace |
| `app.js` + `quotations.js` + `metrology.js` + `ux-suite.js` + `drawto3d-*.js` + `website.js` + `media-config.js` | 603.1 KB | **~12 KB** on `/`; dynamic `import()` per step on `/dashboard` |
| `three.module.js` + `GLTFLoader` + `OrbitControls` (statically imported by `app.js`) | 1,411.4 KB | **0 KB** on `/` & `/login`; lazy `import()` only when opening 3D Model view |
| **Total Raw HTML/CSS/JS Before Media** | **2,523.3 KB (~2.52 MB)** | **~65 KB (~97% reduction on `/`)** |

### 8.2 Exact Duplicate & Unreferenced Media Inventory (`30.34 MB` / `59.1%` Waste)

Verified via SHA-256 hashing across `app/static/` (**51,335,675 bytes total**):

| SHA-256 (12-char) | File Size | Copies | Paths | Status / Action |
| :--- | ---: | :---: | :--- | :--- |
| `3E2219B0101F` | 9,075,495 B | **4** | `media/precision-machining.mp4`, `media/manufacturing-process.mp4`, `media/closing-industrial.mp4`, `media/hero-manufacturing.mp4` | **27.23 MB wasted.** Keep **1** compressed file (target ≤ 2.5 MB H.264/WebM per loop) & point `media-config.js` to distinct clips or shared canonical asset. `hero-manufacturing.mp4` is unreferenced. |
| `CDF8CE0BAA5C` | 2,648,850 B | **2** | `media/engineering-drawing.mp4`, `login-network-loop.mp4` | **2.65 MB wasted.** `login-network-loop.mp4` is unreferenced; delete. |
| `0F486E4A9422` | 215,835 B | **2** | `media/hero-poster.jpg`, `media/closing-poster.jpg` | **216 KB wasted.** Deduplicate; convert to WebP/AVIF. |
| `3358C5FAD019` | 250,154 B | **2** | `media/engineering-poster.jpg`, `login-network-poster.jpg` | **250 KB wasted.** `login-network-poster.jpg` is unreferenced; delete. |
| `83CB3FD0D64F` | 5,607,440 B | 1 | `media/nanvi-brand-intro.mp4` | Referenced by `#authIndustrialVideo` (`preload="auto"`, **no poster**!) — add poster, change to `preload="none"` on non-`/login` routes, compress. |
| Showcase PNGs | 3,166,002 B | 4 | `precision-3d-reprojection.png` (902 KB), `showcase-shaft-pin.png` (805 KB), `precision-ballooned-overlay.png` (733 KB), `precision-drawing-original.png` (726 KB) | Convert to WebP/AVIF (`~75–85%` smaller) + add explicit `width`/`height` & `loading="lazy"`. |

### 8.3 Render-Blocking, Font FOIT & Runtime Hotspots
- **Render-blocking scripts:** `media-config.js` (`index.html:26`) and `drawto3d-ui.js` (`L4888`) lack `defer`.
- **FOIT icons:** `Material+Symbols+Outlined` uses **`display=block`** (`index.html:21`), hiding icons up to 3 s or rendering raw ligature words (`view_in_ar`, `straighten`) on slow/offline networks. Switch to `display=swap` and **self-host WOFF2 fonts** (essential to honor the Privacy modal's air-gap claim!).
- **CLS & Eager Loading:** **0/12 `<img>` tags** specify `width`/`height` or `loading="lazy"`; 4 marketing `<video>` tags lack `preload="metadata"`/`"none"` and `aria-hidden="true"`.
- **Runtime bottlenecks:** Un-debounced `#logSearchInput` API calls (`app.js:7282`), un-debounced `#admUserSearch`/`#admPwResetSearch`/`#mfgFeasSearch`/`#egf01SearchInp`/`#mcCharSearch` full DOM rebuilds, permanent Three.js `requestAnimationFrame` loop (`app.js:1940`), missing WebGL `.dispose()`, global click `offsetWidth` reflow (`app.js:55`), un-throttled textarea `scrollHeight` (`app.js:5514`), duplicate `[data-egf-hdr]` listeners (`app.js:5350`).

### 8.4 Target Performance Budgets

| Metric | Target (4G / Laptop) | Primary Enabler |
| :--- | :---: | :--- |
| Public `/` initial JS+CSS+HTML (raw / gzip) | ≤ 100 KB / ≤ 30 KB | Split marketing, auth & workspace templates; lazy-load Three.js |
| LCP on `/` | ≤ 2.0 s | WebP hero poster + `preload="metadata"` video + self-hosted fonts |
| CLS on `/` & `/dashboard` | ≤ 0.05 | Explicit `width`/`height` on all `<img>`/`<video>` + font `size-adjust` |
| Static media folder footprint | ≤ 12 MB (from 51.34 MB) | Deduplicate 30.34 MB + re-encode video to WebM/H.264 + WebP images |
| Workspace step switch latency | ≤ 100 ms perceived | Abort stale fetches, skeleton states, debounce search ≥ 250 ms |

---

## 9. Copy, Terminology, Branding, Trust & Consistency Audit

| Category | Specific Issues Observed | Recommended Standardization |
| :--- | :--- | :--- |
| **Leaked Internal / Template Names** | `Modensis` (`index.html:61, 172, 1309 #modensisHubs, 1438 .modensis-status-pill`), `legacy 3D logic is disconnected` (`index.html:2369`), `per SRS T-10` (`L4034`), `(SRS T-07)` (`L4189`), `YOLO Feedback Saved` (`L1522`), raw enums (`gdt:profile_surface`, `PAIR_CONFLICT`, `UNILATERAL_SHIFT_RISK`, `NOT_EVALUATED`, `NO_LIMITS`, `FORMAT_01`) | Rename `#modensisHubs` → `#workspaceHubs`; remove SRS/migration/ML-internal labels; map every enum to clean human-readable labels via a shared formatter. |
| **Real Customer / Person Names in Placeholders** | `NSK AUTOMOTIVE` (`index.html:2837, 2842`), `I83806B4359-EXA` (`L2832`), `"Open NSK Format 01 Sample"` (`quotations.js:2442`), `Muthu (Lead Manufacturing Engineer)` (`index.html:2717`) | Replace with neutral synthetic placeholders (`Acme Automotive Components`, `PART-2026-001`, `Lead Manufacturing Engineer`). Scrub `"NSK"` fallback branding from Format 01. |
| **Air-Gap Claim vs. Reality** | Privacy modal (`index.html:859`) states `"completely air-gapped on-premises"`, while `<head>` loads fonts from `fonts.googleapis.com` / `fonts.gstatic.com` (`L19-L21`) | Self-host `Montserrat`, `Spline Sans`, `Geist Mono`, and `Material Symbols Outlined` WOFF2 files under `/static/fonts/`, OR update Privacy modal wording for SaaS deployments. |
| **Version Drift** | Header `v2.0` (`index.html:70`) vs sidebar `OCR ENGINE v2.4` (`L1358`) vs query strings (`app.css?v=3.0.10`, `app.js?v=3.8.0`, `drawto3d-ui.js?v=3.1.0`, `website.js?v=3.0.2`) | Expose a single build version from `app/main.py` / manifest for both UI badges and cache-busting query params. |
| **Currency & Units Drift** | Three INR notations: `Rs`, `Rs.` (`quotations.js:1736`), and `₹` / `&#8377;`; hardcoded `₹${rawCost ?? 120}` (`app.js:5889`); hardcoded `"mm"` even for inch users; mixed `um` vs `µm` (`index.html:3449, 3586, 3963`) | Use `Intl.NumberFormat("en-IN", { style: "currency", currency })` or consistent `₹` prefix; always read active unit (`mm` / `in` / `µm`). |
| **Spelling, Casing & Typos** | UK/US mix (`rigour`, `Millimetres`, `Centimetres` vs `Analyze`, `Customize`, `Color`, `Standardized`); `Sign In` vs `Sign in`; `MM` vs `mm`; typos in `quotations.js`: **`Milage`** (`L1947`), **`Maintanence cost`** (`L1953`), **`(C )`** (`L1954`), **`(E )`** (`L1993`), **`A.MATERIAL COST`** (`L1886`), **`BREAK DOWN`** (`L1966`), **`Volume/ANNUM`** (`L1880`), **`P/Mcg`** (`L1912`) | Standardize on US English (or UK globally), sentence/title case rules, and fix all 8 quotation worksheet typos. |
| **Emoji Icons (Violates `DESIGN.md`)** | `app.js`: **14 hits** (`⚠`, `✓`, `★`, `⚡`, `👤`, `🤖`, `⚠️`, `✕`); `quotations.js`: `★`, `👁`, `⤓`; `index.html`: `📋`, `🖨`, `👁`, `📑`, `🗑`, `📊`, `🗎` | Replace every emoji/pictograph with crisp `Material Symbols Outlined` (`aria-hidden="true"`). |
| **Unexplained Manufacturing Acronyms** | `GUIC`, `EG-F-01`, `TFC`, `CBF NPD`, `CBF Quality`, `Touch Pt`, `SOP`, `ICC`, `OH`, `MHR`, `CBD`, `VMM`, `DTI`, `TIR`, `DRF`, `RFS` | Add subtle `title`/info-popover glossary tooltips and expand abbreviations on first appearance per screen. |
| **SEO / Social Meta** | Relative `og:image` (`/static/nanvi_logo.png`); missing `og:url`, `og:site_name`, `twitter:card`, `canonical`, `theme-color`, `apple-touch-icon`, and `noindex` on `/login`/`/dashboard` | Add full OG/Twitter meta tags with absolute URLs from `APP_BASE_URL`, proper multi-size favicon/manifest, and `X-Robots-Tag: noindex, nofollow` on `/login` and `/dashboard`. |

---

## 10. Security & Browser-Hardening Issues Affecting UI

1. **XSS Vectors:** Unescaped `updateBreadcrumbs()`, `renderCmds()`, `fmt2()` NaN fallback, `buildToleranceVisualSvg()`, `document.write()` print popups (`app.js:4461`, `quotations.js:2298`), unescaped `data-open`/`data-del`/`<td><b>${v}</b></td>` (`app.js:4512, 5289`), raw `avatar_color` in inline CSS (`app.js:7044`), missing `CSS.escape()` (`app.js:5633`, `metrology.js:1602`), and unvalidated image/logo URL schemes.
2. **Auth Header Bypass on Direct Downloads:** `app.js:72-86` injects `Authorization: Bearer <token>` only into `window.fetch()`. All `<a href>` downloads and `window.open()` calls across `app.js` (`2420-2435, 3517-3526, 4732, 5243, 5902`), `quotations.js` (`2475-2476`), and `metrology.js` (`83+, 1379`) bypass Bearer injection — verify HttpOnly cookie fallback or migrate all downloads to authenticated `fetch()` → Blob URL.
3. **Insecure Temp Password Flow:** `Math.random()` in `generateTempPassword()` (`app.js:6850-6856`) → use `crypto.getRandomValues()`. Replace auto-dismissing reset-password toast (`app.js:7412`) with a persistent, copyable one-time modal banner.
4. **Missing Security Headers & CSP Blockers:** No `CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `HSTS`, or `Permissions-Policy` in `app/main.py`. Removing the 9 inline `onclick=` handlers and inline boot script unlocks strict CSP. Add `sandbox="allow-same-origin allow-downloads"` (or PDF-appropriate minimal sandbox) on `#nanviPdfFrame`.
5. **Missing `encodeURIComponent()`:** `app.js:4732, 5902` interpolate `project.id` and `format` directly into URLs.

---

## 11. Target UI/UX Improvement Specifications

### 11.1 Unified Design Tokens & CSS Architecture
- Split CSS into clean, scoped, zero-`!important` modules:
  - `tokens.css` — Single semantic token source (`--surface-canvas`, `--surface-card`, `--surface-recessed`, `--surface-hover`, `--text-primary`, `--text-secondary`, `--text-muted` ≥ 4.5:1, `--border-subtle`, `--border-control` ≥ 3.0:1, `--primary`, `--on-primary`, `--status-ok/warn/err/info` + `-bg`/`-fg` pairs for **both** light & dark, `--z-*` scale, `--radius-*` 6-step scale, `--ease-standard: 120ms cubic-bezier(0.2, 0, 0, 1)`).
  - `marketing.css` — Loaded **only** on public portal routes (scoped under `.site-root`).
  - `workspace-shell.css`, `components.css`, `auth.css`, `quotations.css`, `metrology.css`, `admin.css` — Loaded **only** on authenticated workspace routes.
- Add `color-scheme: light dark;` toggling (`color-scheme: dark;` under `body.dark-theme`), dark scrollbar styling, global `*:focus-visible` ring, and global `@media (prefers-reduced-motion: reduce)`.
- Use CSS `@layer reset, tokens, base, components, views, utilities;` to eliminate specificity wars and retire all 536 `!important` declarations.

### 11.2 Global Interaction Infrastructure (`ux-suite.js` v2)
- **Accessible Modal Manager:** Every modal gets `role="dialog"`, `aria-modal="true"`, `aria-labelledby`, focus trap, `Escape` close, backdrop click close, scroll lock, and focus restoration to its trigger.
- **Toast Queue v2:** Fixed top-layer (`z-index: var(--z-toast)` / `popover="manual"`), max 3 stacked toasts, `role="status" aria-live="polite"` (errors: `role="alert"`), dismiss `×` button, pause timer on hover/focus, duration scaled to message length (persistent for critical errors/temp passwords).
- **Fail-Closed `nanviConfirm` & `nanviPrompt`:** Promise-based, accessible, cancel-safe (`null` on Cancel), keyboard `Enter`/`Escape` wired.
- **Global Unsaved-Changes Coordinator:** Unified `dirtyRegistry` tracking every screen/tab (`inspState`, `feasState`, `egf01`, `tfc`, `iws`, `quotations`, `metrology`), triggering `beforeunload` and flush-or-confirm dialogs on navigation/project switch/format switch.

### 11.3 Key Screen Upgrades
- **Canonical 9-Stage Horizontal Stepper:** Desktop `grid-template-columns: repeat(9, minmax(0, 1fr))` matching `DESIGN.md`; on `< 1024px`, compact horizontal scroll with visible left/right fade masks and active-step auto-scroll.
- **Ballooning Canvas & ROI Tool:** Pointer Events (`pointerdown/move/up` for mouse + pen + touch), wheel/pinch zoom + Space-drag pan (`25%–400%`) with Fit/100% buttons, Undo/Redo stack (`Ctrl+Z`/`Ctrl+Y`), keyboard nudge for selected balloon (`Arrow` keys, `Shift+Arrow` ×10, `Delete` with confirm), and a single clean toolbar (move secondary controls into an overflow popover).
- **3D CAD Viewer & `DrawTo3D`:** Theme-aware canvas background + light/dark `INK` annotations, crisp HiDPI `PartDialog` 2D preview canvas, GPU disposal helper, visibility-paused rAF loop, `webglcontextlost` recovery card, and honest plain-English DrawTo3D vs. table workflow copy.
- **Data Tables (`#inspReviewTbl`, `#egf01Table`, `#mc*Tbl`, `#adm*Tbl`):** Sticky `<thead>` (`position: sticky; top: 0`), sticky left ID/balloon & right action columns, `<caption>` + `scope="col"`, `tabular-nums`, keyboard navigation + inline field validation (`aria-invalid` + tooltip), skeleton rows while loading, retryable error cards instead of fake empty states, and 250 ms debounced search with Clear button.
- **Quotation Builder:** Explicit `"Paper Preview (Light Print Layout)"` bezel frame in Dark Mode, `Ctrl+S` save shortcut, dynamic format filter dropdown, consistent `₹` + `en-IN` formatting, custom sections & signature parity across Formats 02–05 (or clear `"Format 01 only"` notice), inline Rate Master packing-items editor + `<select>` for `mode`, and clean top toolbar (max 4 primary buttons + `More ▾`).
- **Metrology Engine:** Mandatory explicit calibration verification state for manual/unregistered instruments, precision-safe half-tolerance truncation, inline tolerance visual SVGs that adapt to dark mode & prevent label overlap, instrument Edit/Delete controls, single consolidated export bar, and humanized status badges.
- **Public Marketing Landing Page:** Separate lightweight template (~65 KB raw instead of 2.52 MB!), real contact submission endpoint, deduplicated/compressed media (51.3 MB → ≤ 12 MB), qualified/labeled illustrative hero metrics, consistent 9-Stage narrative matching the live app, self-hosted fonts, and full dark/light polish.

### 11.4 Target Frontend Architecture

```mermaid
flowchart LR
  subgraph Routes["Route-Split Entry Points"]
    R1["/ (Marketing ~65 KB)"]
    R2["/login (Auth Gateway)"]
    R3["/dashboard (App Shell)"]
  end
  subgraph Core["Shared Foundation"]
    T["tokens.css + @layer CSS"]
    S["STEP_REGISTRY (Single Source)"]
    U["ux-suite v2 (Dialog/Toast/Dirty/API)"]
  end
  subgraph Lazy["Lazy ES Modules (import())"]
    M1["upload-projects.js"]
    M2["balloon-canvas.js"]
    M3["feasibility-egf01.js"]
    M4["viewer-3d.js + Three.js"]
    M5["metrology.js"]
    M6["quotations.js"]
    M7["assistant-admin.js"]
  end
  R1 --> T
  R2 --> T
  R3 --> T
  R3 --> S
  R3 --> U
  U --> Lazy
```

---

## 12. Phased Implementation Roadmap & QA Checklist

### 12.1 Execution Roadmap

| Phase | Timeline | Scope | Measurable Exit Criteria |
| :--- | :---: | :--- | :--- |
| **Phase 0: Emergency P0 Fixes** | 3–5 days | Real `/api/public/contact` (or `mailto:` fallback); metrology `"Unverified"` default + micron truncation fix; `#gatewayRegisterSubmit` `type="submit"`; XSS escaping (`updateBreadcrumbs`, `fmt2`, SVG, print); balloon renumbering fix; fail-closed confirms + delete confirms + `window.prompt` cancel fix; `.toast` z-index; `#inspCustomizePanel` `hidden` fix; dark mode `1.18:1` / `1.70:1` / 3D `#viewer` fixes; `topbar` `min-height` & mobile grid overflow fix | All 14 P0 issues resolved; zero `< 3:1` dark/light contrast on interactive surfaces; zero silent data loss paths |
| **Phase 1: State Safety, Auth & A11y Core** | 1–2 weeks | Unified `resetAllModulesForUserChange()`; `AbortController` + sequence guards on all fetches/SSE; global `dirtyRegistry` + `beforeunload`; `verify-session` gate before unlock; `crypto.getRandomValues()` + persistent temp password modal; `STEP_REGISTRY` & Admin permission alignment; fix `saveInspectionFeatureEdits`, bonus calc falsy-`0`, EG-F-01 duplicate listeners & `try/catch`; security headers in `app/main.py`; authenticated blob downloads; all modals `role="dialog"` + Escape + focus trap; `aria-live` toasts; `#admSubTabs` & 4 tablists ARIA; associate all 159 `<label>`s & 26 table `<caption>`/`scope`; global `:focus-visible` & `prefers-reduced-motion`; self-host fonts | Automated axe/Lighthouse Accessibility score ≥ 92; zero unhandled promise rejections; zero cross-user leakage in manual switch test |
| **Phase 2: Design System Consolidation** | 1–2 weeks | Unify `tokens.css` with WCAG AA-adjusted colors (`--on-primary`, `--text-muted`, `--border-control`); isolate `marketing.css` from workspace; collapse `website.css` Section 12 & remove 536 `!important` declarations; align 9-column desktop stepper, `.badge.info`, radii, `tabular-nums`, `120ms` motion; scrub `Modensis`, `SRS`, `NSK`/`Muthu`, emojis, typos, `Rs`/`Rs.` mix | `!important` count < 15 total; zero duplicate selector blocks; 100% `DESIGN.md` token parity verified in Light & Dark modes |
| **Phase 3: Performance & Code-Splitting** | 1–2 weeks | Split `/`, `/login`, and `/dashboard` templates; lazy-load Three.js & workspace step modules; delete **30.34 MB** duplicate media & re-encode videos/PNGs → WebM/WebP; `preload="none"` + posters + `defer` scripts + `width`/`height`; Three.js `.dispose()` & visibility-paused rAF; debounce all searches; remove dead 5-view quotation & hidden Step 9 DOM | `/` raw JS/CSS/HTML ≤ 100 KB; media folder ≤ 12 MB; LCP ≤ 2.0 s; CLS ≤ 0.05; zero WebGL leaks across 20 project switches |
| **Phase 4: Interactive Craft & Polish** | 2–3 weeks | Balloon canvas zoom/pan/pointer-events/undo/redo/keyboard nudge; skeleton loaders & upload stage progress bar + cancel; Quotation Format 02–05 parity, `Ctrl+S`, Rate Master packing editor; Metrology instrument Edit/Delete, dark-aware responsive SVGs, single export bar; inline field validation (`aria-invalid`); split `app.js` monolith into ES modules | Full keyboard completion of primary Upload → Quote → Export journey; Lighthouse Performance ≥ 90, Accessibility ≥ 95, Best Practices ≥ 95 |

### 12.2 Visual & Interactive QA Sign-Off Matrix (Run After Chrome Debugging Approval)

Because live browser inspection was blocked by the Chrome remote debugging timeout during this audit, execute this matrix in the next QA pass across **Light** and **Dark** themes:

- **Viewports:** `1440×900` (desktop), `1280×720` (laptop), `768×1024` (tablet), `390×844` (mobile) — confirm `document.documentElement.scrollWidth <= window.innerWidth` on every route and step.
- **Public Portal (`/`):** Sticky nav wrap/active state, hero headline contrast over video, video loop smoothness, showcase image crispness & aspect ratio, Contact/Privacy/Terms modals open/close/Escape/submit, mobile drawer open/close & `aria-expanded` reset.
- **Auth (`/login` & `/dashboard` redirect):** Unauthenticated `/dashboard` → `/login` cleanly with zero workspace flash; poster shown before video loads; Sign In, Forgot, Change PW, and Register (Enter-key submit + password eye toggle) layouts fit without clipping.
- **Authenticated Workspace (every stage):** Sidebar collapse/expand + mobile drawer, `Ctrl+K` Command Palette arrow scroll + Escape, Toast visibility above open modals & login screen, Dark Mode check on Quotation KPI cards (`#mfqRoot`), 3D `#viewer` annotations/triad/edges, EG-F-01 `Yes/No/Pending` cells, Role dropdown pills, and `DrawTo3D` `PartDialog` HiDPI canvas.
- **Network & Console:** Zero console errors, zero 4xx/5xx responses, zero font FOIT, zero external requests in air-gapped build, `document.fonts` confirms `Montserrat`, `Spline Sans`, `Geist Mono`, and `Material Symbols Outlined` loaded.

---

## 13. Appendix — Reproducible Static Audit Metrics

| Metric | `index.html` | `app.css` | `website.css` | `app.js` | `quotations.js` | `metrology.js` | `drawto3d-ui.js` | `ux-suite.js` | `website.js` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lines | 4,892 | 8,578 | 2,485 | 7,555 | 2,683 | 1,645 | 769 | 302 | 340 |
| `!important` declarations | — | 278 | 258 | — | — | — | — | — | — |
| Unique hex colors | — | 139 | 42 | 47 | 20 | 10 | 11 | 0 | 0 |
| `backdrop-filter` occurrences | — | 15 | 12 | — | — | — | — | — | — |
| `prefers-reduced-motion` rules | — | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `:focus-visible` rules | — | 3 | 0 | — | — | — | — | — | — |
| `outline: none` / `0` rules | — | 6 | 1 | — | — | — | — | — | — |
| `font-size < 11px` rules | — | 24 | 3 | — | — | — | — | — | — |
| Inline `style=` attributes / strings | 378 | — | — | 89 | 37 | 54 | 27 | 1 | 0 |
| `.style.*` mutations | — | — | — | 63 | 0 | 0 | 9 | 0 | 0 |
| Inline `on*=` handlers | 9 | — | — | — | — | — | — | — | — |
| `.innerHTML` assignments | — | — | — | 78 | 27 | 31 | 11 | 3 | 1 |
| `document.write()` calls | — | — | — | 2 | 1 | 0 | 0 | 0 | 0 |
| Native `alert` / `confirm` / `prompt` | — | — | — | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 0 | 1 / 0 / 0 |
| `fetch()` calls / `AbortController` | — | — | — | 19 / 0 | 3 / 0 | 2 / 0 | 7 / 0 | 1 / 0 | 0 / 0 |
| Empty `catch {}` blocks | — | — | — | 13 | 1 | 1 | 0 | 0 | 1 |
| `aria-*` / `role=` mentions | — | — | — | 9 / 1 | 1 / 0 | 4 / 1 | 0 / 0 | 0 / 0 | 1 / 0 |
| Emoji / pictograph lines | 0* | — | — | 14 | 2 | 0* | 0 | 0 | 0 |

*\*HTML entity emojis (e.g., `&#128203;`, `&#128424;`, `&#128202;`, `&#128065;`, `&#9888;`) appear in `index.html`, `quotations.js`, and `metrology.js` in addition to raw Unicode emoji lines counted above.*

- **HTML Forms & Tables:** `0` duplicate IDs · `0` orphan `for=` labels · `159` `<label>`s without `for`/control · `181/208` inputs, `55/66` selects, `2/3` textareas unlabeled · `31` `<button>`s missing `type` · `26/26` tables missing `<caption>` · `192` `<th>` missing `scope` · `24` dead `href="#"` links · `0` `aria-live` / `role="status"` · `1` `role="alert"` · `11/12` modals missing `role="dialog"`.
- **Media:** `51,335,675` B total across hashed media · `30,341,324` B (**59.1%**) exact duplicates · `3` unreferenced files (`login-network-loop.mp4`, `login-network-poster.jpg`, `media/hero-manufacturing.mp4`) · `0` missing `/static/` asset references.
