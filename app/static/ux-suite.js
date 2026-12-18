/**
 * Enterprise UX Component Suite:
 * - Command Palette (Ctrl+K / Cmd+K)
 * - Glassmorphic Confirmation Dialog (replaces native confirm())
 * - In-App PDF Live Preview Modal
 * - Responsive Mobile Sidebar Drawer
 * - Offline / Online Network Status Indicator
 * - Copy-to-Clipboard helper
 */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

let _confirmResolve = null;

export function nanviConfirm({
  title = "Confirm Action",
  message = "Are you sure you want to proceed?",
  confirmText = "Confirm",
  danger = false,
} = {}) {
  const backdrop = $("#nanviConfirmModal");
  if (!backdrop) return Promise.resolve(window.confirm(message));
  $("#nanviConfirmTitle").textContent = title;
  $("#nanviConfirmMsg").textContent = message;
  const okBtn = $("#nanviConfirmOkBtn");
  okBtn.textContent = confirmText;
  okBtn.className = `btn sm ${danger ? "danger-btn" : "primary"}`;
  backdrop.hidden = false;
  okBtn.focus();
  return new Promise((resolve) => {
    _confirmResolve = resolve;
  });
}

export function openPdfPreviewModal(title, fetchFnOrUrl, downloadFilename = "document.pdf") {
  const modal = $("#nanviPdfModal");
  const frame = $("#nanviPdfFrame");
  const dlLink = $("#nanviPdfDownloadLink");
  const titleEl = $("#nanviPdfModalTitle");
  if (!modal || !frame) return;
  titleEl.textContent = title || "PDF Document Preview";
  frame.src = "about:blank";
  modal.hidden = false;

  (async () => {
    try {
      let blobUrl = "";
      if (typeof fetchFnOrUrl === "function") {
        const blob = await fetchFnOrUrl();
        blobUrl = URL.createObjectURL(blob);
      } else {
        const res = await fetch(fetchFnOrUrl);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        blobUrl = URL.createObjectURL(blob);
      }
      frame.dataset.blobUrl = blobUrl;
      frame.src = blobUrl;
      if (dlLink) {
        dlLink.href = blobUrl;
        dlLink.download = downloadFilename;
      }
    } catch (err) {
      modal.hidden = true;
      window._nanviToast?.(`PDF preview failed: ${err.message}`, true);
    }
  })();
}

export function copyTextWithToast(text, label = "Value") {
  if (!text) return;
  navigator.clipboard?.writeText(String(text)).then(() => {
    window._nanviToast?.(`${label} copied: ${text}`);
  }).catch(() => { });
}

export function updateBreadcrumbs(crumbs = []) {
  const el = $("#nanviBreadcrumbs");
  if (!el) return;
  el.innerHTML = crumbs
    .map((c, idx) => {
      const isLast = idx === crumbs.length - 1;
      return isLast
        ? `<span class="bc-cur">${c.label}</span>`
        : `<button type="button" class="bc-link" data-bc-idx="${idx}">${c.label}</button><span class="bc-sep">/</span>`;
    })
    .join("");
  $$("[data-bc-idx]", el).forEach((btn) => {
    const item = crumbs[Number(btn.dataset.bcIdx)];
    if (item?.onClick) btn.addEventListener("click", item.onClick);
  });
}

export function initUxSuite({ go, toast, switchQuoteView, switchMfgSubTab }) {
  window._nanviToast = toast;
  window._nanviConfirm = nanviConfirm;
  window._nanviOpenPdf = openPdfPreviewModal;
  window._nanviCopy = copyTextWithToast;
  window._nanviBreadcrumbs = updateBreadcrumbs;

  // Confirmation modal wiring
  const cModal = $("#nanviConfirmModal");
  const closeConfirm = (val) => {
    if (cModal) cModal.hidden = true;
    if (_confirmResolve) {
      _confirmResolve(val);
      _confirmResolve = null;
    }
  };
  $("#nanviConfirmOkBtn")?.addEventListener("click", () => closeConfirm(true));
  $("#nanviConfirmCancelBtn")?.addEventListener("click", () => closeConfirm(false));
  $("#nanviConfirmCloseBtn")?.addEventListener("click", () => closeConfirm(false));
  cModal?.addEventListener("click", (e) => {
    if (e.target === cModal) closeConfirm(false);
  });

  // PDF Preview modal wiring
  const pModal = $("#nanviPdfModal");
  const closePdf = () => {
    if (!pModal) return;
    pModal.hidden = true;
    const frame = $("#nanviPdfFrame");
    if (frame?.dataset?.blobUrl) {
      URL.revokeObjectURL(frame.dataset.blobUrl);
      frame.dataset.blobUrl = "";
      frame.src = "about:blank";
    }
  };
  $("#nanviPdfCloseBtn")?.addEventListener("click", closePdf);
  pModal?.addEventListener("click", (e) => {
    if (e.target === pModal) closePdf();
  });

  // Responsive Sidebar Collapse (Desktop Full-Screen) + Mobile Drawer
  const sidebar = $("aside.sidebar");
  const drawerBtn = $("#mobileDrawerBtn");
  const edgeBtn = $("#sidebarEdgeToggle");
  const drawerBackdrop = $("#mobileDrawerBackdrop");
  const SIDEBAR_KEY = "nanvi_sidebar_collapsed";

  if (localStorage.getItem(SIDEBAR_KEY) === "1") {
    document.body.classList.add("sidebar-collapsed");
  }

  const syncSidebarBtnState = () => {
    const collapsed = document.body.classList.contains("sidebar-collapsed");
    if (drawerBtn) {
      drawerBtn.title = collapsed ? "Show Sidebar" : "Hide Sidebar (Full Screen)";
      drawerBtn.classList.toggle("primary", collapsed);
    }
    if (edgeBtn) {
      edgeBtn.innerHTML = collapsed ? "&rsaquo;" : "&lsaquo;";
      edgeBtn.title = collapsed ? "Expand Sidebar" : "Minimize Sidebar";
    }
  };
  syncSidebarBtnState();

  const closeDrawer = () => {
    sidebar?.classList.remove("drawer-open");
    if (drawerBackdrop) drawerBackdrop.hidden = true;
  };

  function toggleSidebar() {
    if (window.innerWidth <= 960) {
      const open = sidebar?.classList.toggle("drawer-open");
      if (drawerBackdrop) drawerBackdrop.hidden = !open;
    } else {
      const collapsed = document.body.classList.toggle("sidebar-collapsed");
      localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
      syncSidebarBtnState();
      // Trigger resize so Three.js 3D CAD canvas expands cleanly to full width
      setTimeout(() => window.dispatchEvent(new Event("resize")), 240);
    }
  }

  drawerBtn?.addEventListener("click", toggleSidebar);
  edgeBtn?.addEventListener("click", toggleSidebar);
  drawerBackdrop?.addEventListener("click", closeDrawer);
  $$("aside.sidebar [data-step]").forEach((b) => b.addEventListener("click", closeDrawer));

  // Online / Offline Network Indicator
  const netBadge = $("#nanviOfflineBadge");
  const syncNet = () => {
    if (netBadge) netBadge.hidden = navigator.onLine !== false;
  };
  window.addEventListener("online", syncNet);
  window.addEventListener("offline", syncNet);
  syncNet();

  // Command Palette (Ctrl+K / Cmd+K)
  const commands = [
    { id: "s1", step: 1, group: "Workspace", title: "Step 1: Upload Drawing & Saved Projects", hint: "CAD / PDF / DXF", run: () => go(1) },
    { id: "s4", step: 4, group: "Workspace", title: "Step 2: 3D CAD Model & Reprojection", hint: "STEP / STL", run: () => go(4) },
    { id: "s2", step: 2, group: "Workspace", title: "Step 3: Drawing Ballooning", hint: "Balloons & OCR Boxes", run: () => go(2) },
    { id: "s3", step: 3, group: "Workspace", title: "Step 4: Measurement & Manufacturing Feasibility Study", hint: "Characteristics, Gauges & Processes", run: () => { go(3); switchMfgSubTab?.("characteristics"); } },
    { id: "s3e", step: 3, group: "Workspace", title: "Step 4: EG-F-01 Feasibility Report Studio", hint: "Edit 22-Col Sheet, Preview & Export", run: () => { go(3); switchMfgSubTab?.("egf01"); } },
    { id: "s10", step: 10, group: "Workspace", title: "Step 5: Measurement Calculation Engine", hint: "Instruments, CMM, Uncertainty & SPC", run: () => go(10) },
    { id: "s5", step: 5, group: "Workspace", title: "Step 6: GD&T Tolerance Feasibility", hint: "ASME Y14.5 / ISO", run: () => go(5) },
    { id: "s6", step: 6, group: "Workspace", title: "Step 7: Technical Feasibility Commitment (TFC)", hint: "Sign-off", run: () => go(6) },
    { id: "s7", step: 7, group: "Quotation", title: "Step 8: Quotation Sheet (Cost Builder)", hint: "Live Preview + Excel/PDF", run: () => { go(7); switchQuoteView?.("builder"); } },
    { id: "s7h", step: 7, group: "Quotation", title: "Saved Quotations & Drafts", hint: "Search History", run: () => { go(7); switchQuoteView?.("history"); } },
    { id: "s7m", step: 7, group: "Quotation", title: "Rate Master (Materials, Machines, Overheads)", hint: "Rates & Presets", run: () => { go(7); switchQuoteView?.("master"); } },
    { id: "s8", step: 8, group: "Quality", title: "Step 9: Inspection Statistics & Quality Analytics", hint: "KPIs & Breakdown", run: () => go(8) },
    // Hidden for now: { id: "s9", step: 9, group: "Quality", title: "Shop-Floor Inspection Work Standard", hint: "Control Plan", run: () => go(9) },
    { id: "ai", step: "assistant", group: "AI", title: "Nanvi AI Assistant (13-Agent Copilot)", hint: "Ask anything", run: () => go("assistant") },
    { id: "adm", step: "admin", group: "Admin", title: "Admin Panel: Users, Tiers 1-4 & Email Settings", hint: "Admin Only", run: () => go("admin") },
    { id: "sb", group: "View", title: "Toggle Sidebar / Full-Screen Mode", hint: "Show or hide sidebar", run: toggleSidebar },
    { id: "th", group: "Preferences", title: "Toggle Light / Dark Theme", hint: "Switch appearance", run: () => $("#themeBtn")?.click() },
  ];

  const cmdModal = $("#nanviCmdModal");
  const cmdInput = $("#nanviCmdInput");
  const cmdList = $("#nanviCmdList");
  let activeIdx = 0;
  let filteredCmds = commands;

  function renderCmds() {
    if (!cmdList) return;
    const q = (cmdInput?.value || "").trim().toLowerCase();
    const canStep = window.__nanvi?.canAccessStep;
    filteredCmds = commands.filter((c) => {
      if (c.step !== undefined && typeof canStep === "function" && !canStep(c.step)) return false;
      return !q || `${c.group} ${c.title} ${c.hint}`.toLowerCase().includes(q);
    });
    activeIdx = Math.min(activeIdx, Math.max(0, filteredCmds.length - 1));
    cmdList.innerHTML = filteredCmds.length
      ? filteredCmds
        .map(
          (c, i) => `
          <button type="button" class="cmd-item ${i === activeIdx ? "active" : ""}" data-cmd-idx="${i}">
            <span class="cmd-grp">${c.group}</span>
            <span class="cmd-ttl">${c.title}</span>
            <span class="cmd-hint">${c.hint}</span>
          </button>`
        )
        .join("")
      : `<div class="hint" style="padding:14px;text-align:center">No matching commands.</div>`;
    $$("[data-cmd-idx]", cmdList).forEach((b) => {
      b.addEventListener("click", () => {
        const item = filteredCmds[Number(b.dataset.cmdIdx)];
        closeCmd();
        item?.run();
      });
    });
  }

  function openCmd() {
    if (!cmdModal) return;
    cmdModal.hidden = false;
    if (cmdInput) {
      cmdInput.value = "";
      cmdInput.focus();
    }
    activeIdx = 0;
    renderCmds();
  }

  function closeCmd() {
    if (cmdModal) cmdModal.hidden = true;
  }

  $("#openCmdPaletteBtn")?.addEventListener("click", openCmd);
  $("#nanviCmdCloseBtn")?.addEventListener("click", closeCmd);
  cmdModal?.addEventListener("click", (e) => {
    if (e.target === cmdModal) closeCmd();
  });
  cmdInput?.addEventListener("input", () => {
    activeIdx = 0;
    renderCmds();
  });
  cmdInput?.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      activeIdx = Math.min(filteredCmds.length - 1, activeIdx + 1);
      renderCmds();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      activeIdx = Math.max(0, activeIdx - 1);
      renderCmds();
    } else if (e.key === "Enter") {
      e.preventDefault();
      const item = filteredCmds[activeIdx];
      closeCmd();
      item?.run();
    } else if (e.key === "Escape") {
      closeCmd();
    }
  });

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (cmdModal?.hidden) openCmd();
      else closeCmd();
    } else if (e.key === "Escape") {
      if (cModal && !cModal.hidden) closeConfirm(false);
      if (pModal && !pModal.hidden) closePdf();
      if (cmdModal && !cmdModal.hidden) closeCmd();
    }
  });
}
