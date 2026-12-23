/**
 * NANVI EXCEL GRID ENGINE (v1.0)
 * Transforms engineering HTML tables into interactive Excel-style spreadsheets
 * without altering existing DOM semantics, IDs, cellIndex, or event pipelines.
 *
 * Features:
 *  - Name Box (type e.g. "D12" + Enter to jump) & two-way live Formula Bar (fx)
 *  - Column Letters (A, B, C...) with full-column selection & resize handles
 *  - Frozen Row Number Gutter (1, 2, 3...) synced on scroll & resize
 *  - Active cell Excel-green border, multi-cell range selection (Shift+Click/Drag)
 *  - Fill Handle drag & double-click fill-down (smart numeric series support!)
 *  - Copy (Ctrl+C) / Paste (Ctrl+V) TSV compatible with Microsoft Excel & Sheets
 *  - Undo (Ctrl+Z) / Redo (Ctrl+Y / Ctrl+Shift+Z) per sheet
 *  - Arrow keys, Enter, Tab, F2 edit mode, Esc, Delete, Ctrl+Home/End/Arrow
 *  - Live Status Bar with Excel Auto-Calc (Count, Sum, Avg, Min, Max)
 *  - Density toggle (Compact / Normal / Tall), Wrap toggle, Keyboard Help (?)
 *  - Auto conditional color formatting for feasibility status cells
 */

const FIELD_SEL =
  "input:not([type='hidden']):not([disabled]):not([type='checkbox']):not([type='radio']), select:not([disabled]), textarea:not([disabled])";

const EDITABLE_SHEET_CONFIGS = [
  { selector: "#inspReviewTbl", name: "Characteristics", density: "compact", symbolsBtn: "#inspSymbolsBtn" },
  { selector: "#mfgFeasTbl", name: "Feasibility Study", density: "compact" },
  { selector: "#egf01Table", name: "EG-F-01 Report", density: "compact" },
  { selector: "#dimTbl", name: "Measurement Details", density: "compact" },
  { selector: "#gdtControlsTbl", name: "GD&T Controls", density: "compact" },
  { selector: "#tfcTbl", name: "TFC Checklist", density: "compact" },
  { selector: "#iwsTbl", name: "Work Standard", density: "compact" },
];

const DENSITY_CYCLE = ["compact", "normal", "tall"];

let _miniToastEl = null;
let _miniToastTimer = null;
function showXlToast(msg) {
  if (!_miniToastEl) {
    _miniToastEl = document.createElement("div");
    _miniToastEl.className = "xl-mini-toast";
    document.body.appendChild(_miniToastEl);
  }
  _miniToastEl.textContent = msg;
  _miniToastEl.classList.add("show");
  clearTimeout(_miniToastTimer);
  _miniToastTimer = setTimeout(() => _miniToastEl.classList.remove("show"), 1600);
}

const XL_SYMBOL_GROUPS = [
  {
    label: "Diameter & Common",
    items: [
      { sym: "Ø", name: "Diameter (Ø)" },
      { sym: "⌀", name: "Diameter Unicode (⌀)" },
      { sym: "±", name: "Plus / Minus (±)" },
      { sym: "°", name: "Degree (°)" },
      { sym: "×", name: "Multiply / Qty (×)" },
      { sym: "≤", name: "Less or Equal (≤)" },
      { sym: "≥", name: "Greater or Equal (≥)" },
      { sym: "√", name: "Surface Finish (√)" },
      { sym: "↧", name: "Depth (↧)" },
      { sym: "⌴", name: "Counterbore (⌴)" },
      { sym: "⌵", name: "Countersink (⌵)" },
      { sym: "△", name: "Datum Triangle (△)" },
    ],
  },
  {
    label: "GD&T Characteristics",
    items: [
      { sym: "⏤", name: "Straightness (⏤)" },
      { sym: "⏥", name: "Flatness (⏥)" },
      { sym: "▱", name: "Flatness alt (▱)" },
      { sym: "○", name: "Circularity / Roundness (○)" },
      { sym: "⌭", name: "Cylindricity (⌭)" },
      { sym: "⌒", name: "Profile of a Line (⌒)" },
      { sym: "⌓", name: "Profile of a Surface (⌓)" },
      { sym: "∠", name: "Angularity (∠)" },
      { sym: "⊥", name: "Perpendicularity (⊥)" },
      { sym: "∥", name: "Parallelism (∥)" },
      { sym: "⌖", name: "Position (⌖)" },
      { sym: "◎", name: "Concentricity (◎)" },
      { sym: "⌯", name: "Symmetry (⌯)" },
      { sym: "↗", name: "Circular Runout (↗)" },
      { sym: "⌰", name: "Total Runout (⌰)" },
    ],
  },
  {
    label: "Modifiers",
    items: [
      { sym: "Ⓜ", name: "MMC — Max Material (Ⓜ)" },
      { sym: "Ⓛ", name: "LMC — Least Material (Ⓛ)" },
      { sym: "Ⓢ", name: "RFS (Ⓢ)" },
      { sym: "Ⓟ", name: "Projected Tol Zone (Ⓟ)" },
      { sym: "Ⓕ", name: "Free State (Ⓕ)" },
      { sym: "Ⓔ", name: "Envelope Principle (Ⓔ)" },
      { sym: "®", name: "Registered (®)" },
      { sym: "|", name: "FCF Separator (|)" },
    ],
  },
];

let _helpPopover = null;
let _symPopover = null;
let _symCleanup = null;

function closeHelpPopover() {
  if (_helpPopover) {
    _helpPopover.remove();
    _helpPopover = null;
  }
}

function closeSymbolPopover() {
  if (_symCleanup) {
    _symCleanup();
    _symCleanup = null;
  }
  if (_symPopover) {
    _symPopover.remove();
    _symPopover = null;
  }
}

function toggleSymbolPopover(anchorBtn, onInsert) {
  if (_symPopover && _symPopover._anchor === anchorBtn) {
    closeSymbolPopover();
    return;
  }
  closeHelpPopover();
  closeSymbolPopover();

  const pop = document.createElement("div");
  pop.className = "xl-sym-popover";
  pop.setAttribute("role", "dialog");
  pop.setAttribute("aria-label", "Insert GD&T and Diameter Symbols");
  pop._anchor = anchorBtn;

  const escAttr = (s) => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
  const groupsHtml = XL_SYMBOL_GROUPS.map((g) => `
    <div class="xl-sym-group">
      <div class="xl-sym-group-lbl">${escAttr(g.label)}</div>
      <div class="xl-sym-grid">
        ${g.items.map((it) => `<button type="button" class="xl-sym-btn" data-sym="${escAttr(it.sym)}" data-sym-name="${escAttr(it.name)}" title="${escAttr(it.name)}">${escAttr(it.sym)}</button>`).join("")}
      </div>
    </div>
  `).join("");

  pop.innerHTML = `
    <div class="xl-sym-hdr">
      <h5>GD&amp;T &amp; Diameter Symbols</h5>
      <button type="button" class="xl-sym-close" title="Close (Esc)" aria-label="Close symbols">&times;</button>
    </div>
    ${groupsHtml}
    <div class="xl-sym-hint">Click a symbol to insert at cursor</div>
  `;

  document.body.appendChild(pop);
  const r = anchorBtn.getBoundingClientRect();
  const popW = pop.offsetWidth || 308;
  const popH = pop.offsetHeight || 250;
  let top = r.bottom + 6;
  if (top + popH > window.innerHeight - 8) {
    top = Math.max(8, r.top - popH - 6);
  }
  const left = Math.min(window.innerWidth - popW - 8, Math.max(8, r.right - popW));
  pop.style.top = `${Math.round(top)}px`;
  pop.style.left = `${Math.round(left)}px`;

  anchorBtn.classList.add("active");
  _symPopover = pop;

  const hintEl = pop.querySelector(".xl-sym-hint");
  pop.addEventListener("mouseover", (ev) => {
    const sb = ev.target.closest(".xl-sym-btn");
    if (sb && hintEl) hintEl.textContent = sb.dataset.symName || sb.dataset.sym;
  });
  pop.addEventListener("mouseleave", () => {
    if (hintEl) hintEl.textContent = "Click a symbol to insert at cursor";
  });
  pop.addEventListener("mousedown", (ev) => {
    // Preserve focus and caret inside the active table cell or formula bar
    ev.preventDefault();
    const sb = ev.target.closest(".xl-sym-btn");
    if (sb) {
      onInsert(sb.dataset.sym);
      return;
    }
    if (ev.target.closest(".xl-sym-close")) {
      closeSymbolPopover();
    }
  });

  const onDocMouseDown = (ev) => {
    if (!pop.contains(ev.target) && !anchorBtn.contains(ev.target)) {
      closeSymbolPopover();
    }
  };
  const onDocKeyDown = (ev) => {
    if (ev.key === "Escape") closeSymbolPopover();
  };
  const onWinChange = () => closeSymbolPopover();

  setTimeout(() => {
    document.addEventListener("mousedown", onDocMouseDown, true);
    document.addEventListener("keydown", onDocKeyDown, true);
    window.addEventListener("resize", onWinChange);
  }, 0);

  _symCleanup = () => {
    anchorBtn.classList.remove("active");
    document.removeEventListener("mousedown", onDocMouseDown, true);
    document.removeEventListener("keydown", onDocKeyDown, true);
    window.removeEventListener("resize", onWinChange);
  };
}

function toggleHelpPopover(anchorBtn) {
  if (_helpPopover) {
    closeHelpPopover();
    return;
  }
  closeSymbolPopover();
  const pop = document.createElement("div");
  pop.className = "xl-help-popover";
  pop.innerHTML = `
    <h5>Excel Grid Keyboard Shortcuts</h5>
    <div class="xl-help-grid">
      <kbd>↑ ↓ ← →</kbd><span>Move active cell</span>
      <kbd>Enter / Shift+Enter</kbd><span>Move down / up</span>
      <kbd>Tab / Shift+Tab</kbd><span>Move right / left</span>
      <kbd>F2 / Double-click</kbd><span>Edit text inside cell</span>
      <kbd>Shift + Click / Drag</kbd><span>Select cell range</span>
      <kbd>Fill handle (■)</kbd><span>Drag or dbl-click to fill down</span>
      <kbd>Ctrl + C / V</kbd><span>Copy / Paste to &amp; from Excel</span>
      <kbd>Ctrl + Z / Y</kbd><span>Undo / Redo edits</span>
      <kbd>Delete</kbd><span>Clear selected cell(s)</span>
      <kbd>Ctrl + ↑ ↓ ← →</kbd><span>Jump to edge of sheet</span>
      <kbd>Click A, B / 1, 2</kbd><span>Select whole column / row</span>
      <kbd>Drag col edge</kbd><span>Resize (dbl-click to auto-fit)</span>
    </div>
  `;
  document.body.appendChild(pop);
  const r = anchorBtn.getBoundingClientRect();
  const top = Math.min(window.innerHeight - 280, Math.max(8, r.bottom + 6));
  const left = Math.min(window.innerWidth - 320, Math.max(8, r.right - 300));
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
  _helpPopover = pop;
  const onDocClick = (ev) => {
    if (!pop.contains(ev.target) && ev.target !== anchorBtn) {
      pop.remove();
      _helpPopover = null;
      document.removeEventListener("mousedown", onDocClick, true);
    }
  };
  setTimeout(() => document.addEventListener("mousedown", onDocClick, true), 0);
}

function colIndexToLetter(idx) {
  let n = idx + 1;
  let out = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    n = Math.floor((n - 1) / 26);
  }
  return out;
}

let _measureCanvas = null;
function measureTextPx(text, font) {
  if (!_measureCanvas) _measureCanvas = document.createElement("canvas");
  const ctx = _measureCanvas.getContext("2d");
  ctx.font = font || "12px 'Spline Sans', 'Segoe UI', system-ui, sans-serif";
  return Math.ceil(ctx.measureText(String(text ?? "")).width);
}

function parseCellRef(ref) {
  const m = String(ref || "").trim().toUpperCase().match(/^([A-Z]+)(\d+)$/);
  if (!m) return null;
  let col = 0;
  for (let i = 0; i < m[1].length; i++) {
    col = col * 26 + (m[1].charCodeAt(i) - 64);
  }
  return { col: col - 1, row: parseInt(m[2], 10) - 1 };
}

function computeLeafColCount(tbl) {
  const thead = tbl.querySelector("thead");
  if (!thead) {
    const firstRow = tbl.querySelector("tbody tr");
    if (!firstRow) return 0;
    return [...firstRow.cells].reduce((s, c) => s + (c.colSpan || 1), 0);
  }
  const rows = [...thead.querySelectorAll("tr")].filter(
    (tr) => !tr.classList.contains("xl-col-letters")
  );
  if (!rows.length) return 0;
  const grid = [];
  rows.forEach((tr, rIdx) => {
    if (!grid[rIdx]) grid[rIdx] = [];
    let cIdx = 0;
    [...tr.cells].forEach((cell) => {
      while (grid[rIdx][cIdx]) cIdx++;
      const rs = cell.rowSpan || 1;
      const cs = cell.colSpan || 1;
      for (let dr = 0; dr < rs; dr++) {
        for (let dc = 0; dc < cs; dc++) {
          if (!grid[rIdx + dr]) grid[rIdx + dr] = [];
          grid[rIdx + dr][cIdx + dc] = true;
        }
      }
      cIdx += cs;
    });
  });
  return grid.reduce((m, row) => Math.max(m, row.length), 0);
}

function getControl(td) {
  if (!td) return null;
  return td.querySelector(FIELD_SEL);
}

function getCellValue(td) {
  const ctl = getControl(td);
  if (ctl) return ctl.value ?? "";
  return (td?.textContent || "").trim();
}

function getCellDisplayValue(td) {
  const ctl = getControl(td);
  if (!ctl) return (td?.textContent || "").trim();
  if (ctl.tagName === "SELECT") {
    return ctl.selectedOptions?.[0]?.textContent?.trim() || ctl.value || "";
  }
  return ctl.value ?? "";
}

function setCellValue(td, rawVal, dispatch = true) {
  const ctl = getControl(td);
  if (!ctl || ctl.readOnly || ctl.disabled) return false;
  let val = rawVal == null ? "" : String(rawVal);

  if (ctl.tagName === "SELECT") {
    const exact = [...ctl.options].find((o) => o.value === val);
    const byText = !exact
      ? [...ctl.options].find(
          (o) =>
            o.value.toLowerCase() === val.toLowerCase() ||
            o.textContent.trim().toLowerCase() === val.toLowerCase()
        )
      : null;
    if (exact) val = exact.value;
    else if (byText) val = byText.value;
    else return false; // Avoid breaking select options
  }

  if (ctl.type === "number" && val !== "") {
    const num = Number(val.replace(/,/g, ""));
    if (!Number.isFinite(num)) return false;
    val = String(num);
  }

  if (ctl.value === val) return false;
  ctl.value = val;
  if (dispatch) {
    ctl.dispatchEvent(new Event("input", { bubbles: true }));
    ctl.dispatchEvent(new Event("change", { bubbles: true }));
  }
  applyCondFormatToCell(td);
  return true;
}

function applyCondFormatToCell(td) {
  if (!td) return;
  const sel = td.querySelector("select");
  if (!sel) return;
  const clsMatch =
    sel.classList.contains("mf-mstatus") ||
    sel.classList.contains("mf-status") ||
    sel.dataset.ef === "mfg_feasible" ||
    sel.dataset.ef === "meas_feasible" ||
    sel.classList.contains("feas-status-sel") ||
    sel.dataset.f === "feasibility_status" ||
    sel.classList.contains("gdt-ach-sel") ||
    sel.classList.contains("tfc-status-sel");
  const valLow = String(sel.value || "").trim().toLowerCase();
  const isFeasLook =
    clsMatch ||
    ["feasible", "not feasible", "pending verification", "yes", "no", "y", "n", "approved", "rejected"].includes(valLow);
  if (!isFeasLook) return;

  td.classList.remove("xl-cond-ok", "xl-cond-bad", "xl-cond-pend");
  if (["yes", "y", "feasible", "approved", "pass", "ok", "achievable"].includes(valLow) || (valLow.startsWith("feasible") && !valLow.includes("not"))) {
    td.classList.add("xl-cond-ok");
  } else if (["no", "n", "not feasible", "rejected", "fail", "not achievable"].includes(valLow) || valLow.startsWith("not ")) {
    td.classList.add("xl-cond-bad");
  } else if (valLow === "" || valLow.includes("pending") || valLow.includes("review") || valLow.includes("conditional")) {
    td.classList.add("xl-cond-pend");
  }
}

function applySpecAlign(el) {
  if (!el) return;
  const txt = (el.tagName === "INPUT" || el.tagName === "TEXTAREA" ? el.value : el.textContent) || "";
  const clean = txt.trim();
  const isLong = clean.length > 22;
  el.classList.toggle("xl-spec-long", isLong);
  el.classList.toggle("xl-spec-short", !isLong);
  if (clean && (!el.title || el.title !== clean)) {
    el.title = clean;
  }
}

function refreshAllCondFormatting(tbl) {
  tbl.querySelectorAll("tbody td").forEach((td) => {
    if (td.querySelector("select")) applyCondFormatToCell(td);
    else if (!td.querySelector(FIELD_SEL) && !td.querySelector("button")) {
      td.classList.add("xl-plain-cell");
    }
    const specChip = td.querySelector(".spec-immutable");
    if (specChip) applySpecAlign(specChip);
    const charInp = td.querySelector("input.ir-char");
    if (charInp) applySpecAlign(charInp);
  });
}

function parseNumericMaybe(str) {
  if (str == null) return null;
  const s = String(str).trim();
  if (!s) return null;
  const cleaned = s.replace(/,/g, "");
  if (!/^-?\d+(\.\d+)?$/.test(cleaned)) return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

function formatNumCompact(n) {
  if (!Number.isFinite(n)) return "0";
  const rounded = Math.round(n * 10000) / 10000;
  return Number.isInteger(rounded) ? rounded.toLocaleString() : rounded.toLocaleString(undefined, { maximumFractionDigits: 4 });
}

export function enhanceTableAsExcel(tbl, options = {}) {
  if (!tbl || tbl.dataset.xlEnhanced === "1") return null;
  const sheetName = options.name || tbl.id || "Sheet1";
  const defaultDensity = options.density || "compact";
  tbl.dataset.xlEnhanced = "1";
  tbl.dataset.excelNavBound = "1"; // Prevent legacy installExcelGridNavigation from double-binding
  tbl.classList.add("xl-sheet-tbl");

  // Locate existing scroll wrapper if present
  const existingWrap = tbl.closest(".insp-tbl-wrap, .egf01-tbl-scroll, .tbl-wrap");
  const parent = existingWrap ? existingWrap.parentNode : tbl.parentNode;
  if (!parent) return null;

  // Build Workbook Shell
  const shell = document.createElement("div");
  shell.className = "xl-sheet-shell";
  shell.dataset.xlDensity = localStorage.getItem(`xl_dens_v2_${tbl.id || sheetName}`) || defaultDensity;
  shell.dataset.xlWrap = "0";

  // Formula Bar
  const fxBar = document.createElement("div");
  fxBar.className = "xl-formula-bar";
  fxBar.innerHTML = `
    <input type="text" class="xl-name-box" value="A1" title="Cell Reference — type e.g. D12 and press Enter to jump" aria-label="Cell reference" />
    <span class="xl-fx-badge" title="Formula / Active Cell Value">fx</span>
    <input type="text" class="xl-fx-input" placeholder="Select a cell to view or edit value..." aria-label="Formula bar value" />
    <div class="xl-fx-tools">
      <button type="button" class="xl-tool-btn" data-xl-act="filldown" title="Fill Down active value into selected rows (Ctrl+D)">&#8681;<span class="xl-btn-lbl">Fill</span></button>
      <button type="button" class="xl-tool-btn" data-xl-act="undo" title="Undo (Ctrl+Z)" disabled>&#8630;</button>
      <button type="button" class="xl-tool-btn" data-xl-act="redo" title="Redo (Ctrl+Y)" disabled>&#8631;</button>
      <span class="xl-tool-sep"></span>
      <button type="button" class="xl-tool-btn" data-xl-act="wrap" title="Toggle Text Wrap">&#8617;<span class="xl-btn-lbl">Wrap</span></button>
      <button type="button" class="xl-tool-btn" data-xl-act="autofit" title="Auto-fit Column Widths">&#8596;<span class="xl-btn-lbl">Fit</span></button>
      <button type="button" class="xl-tool-btn" data-xl-act="density" title="Toggle Row Density (Compact / Normal / Tall)">&#9776;<span class="xl-btn-lbl">Size</span></button>
      <button type="button" class="xl-tool-btn" data-xl-act="help" title="Excel Keyboard Shortcuts">?</button>
    </div>
  `;

  // Body (frozen row-number gutter + scrollable viewport)
  const gridBody = document.createElement("div");
  gridBody.className = "xl-grid-body";

  const gutter = document.createElement("div");
  gutter.className = "xl-row-gutter";
  const gutterCorner = document.createElement("div");
  gutterCorner.className = "xl-gutter-corner";
  gutterCorner.title = "Select All Cells";
  const gutterScroll = document.createElement("div");
  gutterScroll.className = "xl-gutter-scroll";
  const gutterInner = document.createElement("div");
  gutterInner.className = "xl-gutter-inner";
  gutterScroll.appendChild(gutterInner);
  gutter.appendChild(gutterCorner);
  gutter.appendChild(gutterScroll);

  let viewport;
  let resolvedMaxH = "560px";
  if (existingWrap) {
    // Inherit margin/max-height from existing wrapper onto shell/gridBody
    if (existingWrap.style.marginTop) {
      shell.style.marginTop = existingWrap.style.marginTop;
      existingWrap.style.marginTop = "0";
    }
    if (existingWrap.style.marginBottom) {
      shell.style.marginBottom = existingWrap.style.marginBottom;
      existingWrap.style.marginBottom = "0";
    }
    if (existingWrap.style.maxHeight) {
      resolvedMaxH = existingWrap.style.maxHeight;
      existingWrap.style.maxHeight = "";
    } else if (existingWrap.classList.contains("insp-tbl-full")) {
      resolvedMaxH = "640px";
    } else if (existingWrap.classList.contains("egf01-tbl-scroll")) {
      resolvedMaxH = "580px";
    } else if (existingWrap.classList.contains("insp-tbl-wrap")) {
      resolvedMaxH = "580px";
    }
    existingWrap.classList.add("xl-grid-viewport");
    viewport = existingWrap;
    parent.insertBefore(shell, existingWrap);
  } else {
    viewport = document.createElement("div");
    viewport.className = "xl-grid-viewport";
    parent.insertBefore(shell, tbl);
    viewport.appendChild(tbl);
  }
  gridBody.style.maxHeight = resolvedMaxH;
  viewport.style.maxHeight = resolvedMaxH;

  // Overlays for fill handle & fill preview (zero clutter in table cells!)
  const fillHandle = document.createElement("div");
  fillHandle.className = "xl-fill-handle";
  fillHandle.title = "Drag to fill series/value • Double-click to fill down";
  const fillPreview = document.createElement("div");
  fillPreview.className = "xl-fill-preview-box";
  viewport.appendChild(fillPreview);
  viewport.appendChild(fillHandle);

  gridBody.appendChild(gutter);
  gridBody.appendChild(viewport);

  // Bottom Status Bar
  const statusBar = document.createElement("div");
  statusBar.className = "xl-status-bar";
  statusBar.innerHTML = `
    <div class="xl-status-left">
      <span class="xl-mode-pill" data-xl-mode>READY</span>
      <span class="xl-sheet-tab-pill">${sheetName}</span>
    </div>
    <div class="xl-status-right" data-xl-stats></div>
  `;

  shell.appendChild(fxBar);
  shell.appendChild(gridBody);
  shell.appendChild(statusBar);

  const nameBox = fxBar.querySelector(".xl-name-box");
  const fxInput = fxBar.querySelector(".xl-fx-input");
  const modePill = statusBar.querySelector("[data-xl-mode]");
  const statsEl = statusBar.querySelector("[data-xl-stats]");
  const undoBtn = fxBar.querySelector('[data-xl-act="undo"]');
  const redoBtn = fxBar.querySelector('[data-xl-act="redo"]');

  // State
  let active = null; // { r, c } (visible row index, col index)
  let anchor = null; // { r, c } range start
  let editing = false;
  let isSelecting = false;
  let isFilling = false;
  let fillEndRow = null;
  let colCount = 0;
  let undoStack = [];
  let redoStack = [];
  const MAX_UNDO = 40;
  let syncScheduled = false;
  const manualColWidths = new Set();
  const lastColWidths = [];

  function visibleRows() {
    const tbody = tbl.querySelector("tbody");
    if (!tbody) return [];
    return [...tbody.querySelectorAll("tr")].filter(
      (tr) => tr.style.display !== "none" && !tr.querySelector("td[colspan]")
    );
  }

  function getCell(r, c) {
    const rows = visibleRows();
    const tr = rows[r];
    if (!tr) return null;
    return tr.cells?.[c] || null;
  }

  function getRangeBounds() {
    if (!active) return null;
    const a = anchor || active;
    return {
      r1: Math.min(a.r, active.r),
      r2: Math.max(a.r, active.r),
      c1: Math.min(a.c, active.c),
      c2: Math.max(a.c, active.c),
    };
  }

  function setMode(m) {
    if (modePill) modePill.textContent = m;
  }

  function syncUndoBtns() {
    if (undoBtn) undoBtn.disabled = undoStack.length === 0;
    if (redoBtn) redoBtn.disabled = redoStack.length === 0;
  }

  function pushUndo(entries) {
    if (!entries || !entries.length) return;
    undoStack.push(entries);
    if (undoStack.length > MAX_UNDO) undoStack.shift();
    redoStack = [];
    syncUndoBtns();
  }

  function applyHistoryEntries(entries, useNew) {
    const rows = visibleRows();
    entries.forEach((item) => {
      const td = rows[item.r]?.cells?.[item.c];
      if (!td) return;
      setCellValue(td, useNew ? item.after : item.before, true);
    });
    updateFxFromActive();
    updateStats();
  }

  function doUndo() {
    if (!undoStack.length) return;
    const entries = undoStack.pop();
    applyHistoryEntries(entries, false);
    redoStack.push(entries);
    syncUndoBtns();
    showXlToast("Undid change");
  }

  function doRedo() {
    if (!redoStack.length) return;
    const entries = redoStack.pop();
    applyHistoryEntries(entries, true);
    undoStack.push(entries);
    syncUndoBtns();
    showXlToast("Redid change");
  }

  // Build Column Letter Header Row (A, B, C...) & Resize Grips
  function buildHeaderChrome() {
    const thead = tbl.querySelector("thead");
    if (!thead) return;
    colCount = computeLeafColCount(tbl);
    if (!colCount) return;

    let letterRow = thead.querySelector("tr.xl-col-letters");
    if (!letterRow) {
      letterRow = document.createElement("tr");
      letterRow.className = "xl-col-letters";
      thead.insertBefore(letterRow, thead.firstChild);
    }
    if (letterRow.cells.length !== colCount) {
      letterRow.innerHTML = Array.from({ length: colCount }, (_, i) => {
        return `<th data-xl-col="${i}" title="Click to select column ${colIndexToLetter(i)}">${colIndexToLetter(i)}<span class="xl-col-resizer" data-xl-resize="${i}" title="Drag to resize • Double-click to auto-fit"></span></th>`;
      }).join("");
    }

    // Add resize grips to bottom-most header cells if single header row
    const headerRows = [...thead.querySelectorAll("tr")].filter(
      (tr) => !tr.classList.contains("xl-col-letters")
    );
    if (headerRows.length === 1) {
      [...headerRows[0].cells].forEach((th, i) => {
        if (!th.querySelector(".xl-col-resizer")) {
          const grip = document.createElement("span");
          grip.className = "xl-col-resizer";
          grip.dataset.xlResize = String(i);
          grip.title = "Drag to resize • Double-click to auto-fit";
          th.appendChild(grip);
        }
      });
    }
    ensureColGroup();
  }

  function ensureColGroup() {
    if (!colCount) return null;
    let cg = tbl.querySelector(":scope > colgroup.xl-colgroup");
    if (!cg) {
      cg = document.createElement("colgroup");
      cg.className = "xl-colgroup";
      tbl.insertBefore(cg, tbl.firstChild);
    }
    while (cg.children.length < colCount) {
      cg.appendChild(document.createElement("col"));
    }
    while (cg.children.length > colCount) {
      cg.removeChild(cg.lastChild);
    }
    return cg;
  }

  // Build/Sync Frozen Left Row Number Gutter
  function syncGutter() {
    const thead = tbl.querySelector("thead");
    const theadH = thead ? Math.round(thead.getBoundingClientRect().height) : 0;
    if (theadH > 0) gutterCorner.style.height = `${theadH}px`;

    const rows = visibleRows();
    const frag = document.createDocumentFragment();
    rows.forEach((tr, idx) => {
      const h = Math.round(tr.getBoundingClientRect().height) || 26;
      const div = document.createElement("div");
      div.className = "xl-rn";
      div.dataset.xlRow = String(idx);
      div.style.height = `${h}px`;
      div.textContent = String(idx + 1);
      if (active) {
        const b = getRangeBounds();
        if (b && idx >= b.r1 && idx <= b.r2) div.classList.add("xl-rn-active");
      }
      frag.appendChild(div);
    });
    gutterInner.innerHTML = "";
    gutterInner.appendChild(frag);
    gutterInner.style.transform = `translateY(-${viewport.scrollTop}px)`;
    positionFillHandle();
  }

  function scheduleSync() {
    if (syncScheduled) return;
    syncScheduled = true;
    requestAnimationFrame(() => {
      syncScheduled = false;
      buildHeaderChrome();
      refreshAllCondFormatting(tbl);
      if (tbl.offsetParent !== null) {
        autoSizeAllColumns();
      }
      syncGutter();
      updateStats();
    });
  }

  function positionFillHandle() {
    const b = getRangeBounds();
    if (!b || editing || tbl.offsetParent === null) {
      fillHandle.style.display = "none";
      return;
    }
    const td = getCell(b.r2, b.c2);
    if (!td || !getControl(td)) {
      fillHandle.style.display = "none";
      return;
    }
    const vpRect = viewport.getBoundingClientRect();
    const tdRect = td.getBoundingClientRect();
    // Hide if scrolled out of view
    if (tdRect.width === 0 || tdRect.height === 0) {
      fillHandle.style.display = "none";
      return;
    }
    const top = tdRect.bottom - vpRect.top + viewport.scrollTop - 5;
    const left = tdRect.right - vpRect.left + viewport.scrollLeft - 5;
    fillHandle.style.top = `${top}px`;
    fillHandle.style.left = `${left}px`;
    fillHandle.style.display = "block";
  }

  function updateSelectionVisuals() {
    tbl.querySelectorAll(".xl-active-cell, .xl-in-range, .xl-editing").forEach((el) => {
      el.classList.remove("xl-active-cell", "xl-in-range", "xl-editing");
    });
    tbl.querySelectorAll("thead th.xl-col-active").forEach((th) => {
      th.classList.remove("xl-col-active");
    });
    gutterInner.querySelectorAll(".xl-rn-active").forEach((el) => {
      el.classList.remove("xl-rn-active");
    });

    const b = getRangeBounds();
    if (!b) {
      fillHandle.style.display = "none";
      return;
    }

    const rows = visibleRows();
    const isMulti = b.r1 !== b.r2 || b.c1 !== b.c2;
    for (let r = b.r1; r <= b.r2; r++) {
      const tr = rows[r];
      if (!tr) continue;
      for (let c = b.c1; c <= b.c2; c++) {
        const td = tr.cells?.[c];
        if (!td) continue;
        if (isMulti) td.classList.add("xl-in-range");
      }
      const rn = gutterInner.querySelector(`[data-xl-row="${r}"]`);
      if (rn) rn.classList.add("xl-rn-active");
    }

    const activeTd = getCell(active.r, active.c);
    if (activeTd) {
      activeTd.classList.add("xl-active-cell");
      if (editing) activeTd.classList.add("xl-editing");
    }

    // Highlight active column letters
    const letterRow = tbl.querySelector("thead tr.xl-col-letters");
    if (letterRow) {
      for (let c = b.c1; c <= b.c2; c++) {
        letterRow.cells?.[c]?.classList.add("xl-col-active");
      }
    }

    positionFillHandle();
    updateFxFromActive();
    updateStats();
  }

  function updateFxFromActive() {
    if (!active) {
      nameBox.value = "A1";
      fxInput.value = "";
      fxInput.disabled = true;
      return;
    }
    const b = getRangeBounds();
    const refStr = `${colIndexToLetter(active.c)}${active.r + 1}`;
    nameBox.value = b && (b.r1 !== b.r2 || b.c1 !== b.c2)
      ? `${colIndexToLetter(b.c1)}${b.r1 + 1}:${colIndexToLetter(b.c2)}${b.r2 + 1}`
      : refStr;

    const td = getCell(active.r, active.c);
    const ctl = getControl(td);
    if (document.activeElement !== fxInput) {
      fxInput.value = getCellValue(td);
    }
    fxInput.disabled = !ctl || ctl.readOnly || ctl.disabled;
    fxInput.placeholder = ctl
      ? `Editing ${refStr} — press Enter to commit`
      : `${refStr} (read-only)`;
  }

  function updateStats() {
    const rows = visibleRows();
    const parts = [`<span class="xl-stat-item"><b>Rows</b>${rows.length}</span>`];
    const b = getRangeBounds();
    if (b) {
      const rSpan = b.r2 - b.r1 + 1;
      const cSpan = b.c2 - b.c1 + 1;
      if (rSpan > 1 || cSpan > 1) {
        parts.push(`<span class="xl-stat-item"><b>Sel</b>${rSpan}R &times; ${cSpan}C</span>`);
        const nums = [];
        let nonEmpty = 0;
        for (let r = b.r1; r <= b.r2; r++) {
          for (let c = b.c1; c <= b.c2; c++) {
            const val = getCellValue(rows[r]?.cells?.[c]);
            if (val !== "") nonEmpty++;
            const n = parseNumericMaybe(val);
            if (n !== null) nums.push(n);
          }
        }
        if (nonEmpty > 0) parts.push(`<span class="xl-stat-item"><b>Count</b>${nonEmpty}</span>`);
        if (nums.length >= 2) {
          const sum = nums.reduce((a, x) => a + x, 0);
          const avg = sum / nums.length;
          const mn = Math.min(...nums);
          const mx = Math.max(...nums);
          parts.push(`<span class="xl-stat-item"><b>Sum</b>${formatNumCompact(sum)}</span>`);
          parts.push(`<span class="xl-stat-item"><b>Avg</b>${formatNumCompact(avg)}</span>`);
          parts.push(`<span class="xl-stat-item"><b>Min</b>${formatNumCompact(mn)}</span>`);
          parts.push(`<span class="xl-stat-item"><b>Max</b>${formatNumCompact(mx)}</span>`);
        }
      }
    }
    statsEl.innerHTML = parts.join("");
  }

  function ensureCellVisible(td) {
    if (!td) return;
    const cRect = td.getBoundingClientRect();
    const sRect = viewport.getBoundingClientRect();
    const theadH = tbl.querySelector("thead")?.getBoundingClientRect().height || 0;
    const minTop = sRect.top + theadH + 2;
    if (cRect.top < minTop) viewport.scrollTop -= minTop - cRect.top;
    else if (cRect.bottom > sRect.bottom - 4) viewport.scrollTop += cRect.bottom - (sRect.bottom - 4);
    if (cRect.left < sRect.left + 4) viewport.scrollLeft -= sRect.left + 4 - cRect.left;
    else if (cRect.right > sRect.right - 4) viewport.scrollLeft += cRect.right - (sRect.right - 4);
  }

  function selectCell(r, c, { extend = false, focusCtl = true, editMode = false } = {}) {
    const rows = visibleRows();
    if (!rows.length) return;
    const nr = Math.max(0, Math.min(rows.length - 1, r));
    const maxC = (rows[nr]?.cells?.length || 1) - 1;
    const nc = Math.max(0, Math.min(maxC, c));

    active = { r: nr, c: nc };
    if (!extend || !anchor) anchor = { r: nr, c: nc };
    editing = editMode;
    setMode(editMode ? "EDIT" : extend ? "SELECT" : "READY");

    const td = rows[nr]?.cells?.[nc];
    if (td && focusCtl) {
      const ctl = getControl(td);
      if (ctl) {
        ctl.focus({ preventScroll: true });
        if (!editMode && ctl.tagName === "INPUT" && ["text", "search", "tel", "url"].includes((ctl.type || "text").toLowerCase())) {
          try { ctl.select(); } catch {}
        }
      }
      ensureCellVisible(td);
    }
    updateSelectionVisuals();
  }

  // Fill Down / Smart Series Fill
  function performFill(targetR1, targetR2) {
    const b = getRangeBounds();
    if (!b) return;
    const rows = visibleRows();
    const srcCount = b.r2 - b.r1 + 1;
    const undoEntries = [];
    let changed = 0;

    for (let c = b.c1; c <= b.c2; c++) {
      // Detect linear numeric series if 2+ source rows are all numbers
      let step = null;
      let baseNums = null;
      if (srcCount >= 2) {
        const vals = [];
        for (let sr = b.r1; sr <= b.r2; sr++) {
          const n = parseNumericMaybe(getCellValue(rows[sr]?.cells?.[c]));
          if (n === null) { vals.length = 0; break; }
          vals.push(n);
        }
        if (vals.length === srcCount) {
          const diff = vals[1] - vals[0];
          const isLinear = vals.every((v, i) => i === 0 || Math.abs((v - vals[i - 1]) - diff) < 1e-9);
          if (isLinear) {
            step = diff;
            baseNums = vals;
          }
        }
      }

      for (let r = targetR1; r <= targetR2; r++) {
        if (r >= b.r1 && r <= b.r2) continue;
        const td = rows[r]?.cells?.[c];
        if (!td || !getControl(td)) continue;
        let nextVal;
        if (step !== null && baseNums) {
          if (r > b.r2) {
            nextVal = String(+(baseNums[baseNums.length - 1] + step * (r - b.r2)).toFixed(6));
          } else {
            nextVal = String(+(baseNums[0] - step * (b.r1 - r)).toFixed(6));
          }
        } else {
          const offset = ((r - b.r1) % srcCount + srcCount) % srcCount;
          nextVal = getCellValue(rows[b.r1 + offset]?.cells?.[c]);
        }
        const before = getCellValue(td);
        if (setCellValue(td, nextVal, true)) {
          undoEntries.push({ r, c, before, after: getCellValue(td) });
          changed++;
        }
      }
    }

    if (changed > 0) {
      pushUndo(undoEntries);
      anchor = { r: Math.min(b.r1, targetR1), c: b.c1 };
      active = { r: Math.max(b.r2, targetR2), c: b.c2 };
      updateSelectionVisuals();
      showXlToast(`Filled ${changed} cell${changed === 1 ? "" : "s"}`);
    }
  }

  function fillDownFromToolbar() {
    const b = getRangeBounds();
    if (!b) return;
    if (b.r2 > b.r1) {
      // Fill top row down through selection
      const saved = anchor;
      anchor = { r: b.r1, c: b.c1 };
      active = { r: b.r1, c: b.c2 };
      performFill(b.r1 + 1, b.r2);
      anchor = saved;
    } else {
      const rows = visibleRows();
      if (b.r1 < rows.length - 1) performFill(b.r1 + 1, rows.length - 1);
    }
  }

  // Dynamic Uniform Column Auto-Sizing (pixel-exact via Canvas measureText)
  function getColumnHeaderLabel(cIdx) {
    const thead = tbl.querySelector("thead");
    if (!thead) return "";
    const rows = [...thead.querySelectorAll("tr")].filter(
      (tr) => !tr.classList.contains("xl-col-letters")
    );
    if (!rows.length) return "";
    if (rows.length === 1) {
      return rows[0].cells?.[cIdx]?.textContent?.replace(/\s+/g, " ").trim() || "";
    }
    // Map multi-row thead (e.g. EG-F-01) to find the bottom-most leaf th for cIdx
    const grid = [];
    let label = "";
    rows.forEach((tr, rIdx) => {
      if (!grid[rIdx]) grid[rIdx] = [];
      let col = 0;
      [...tr.cells].forEach((cell) => {
        while (grid[rIdx][col]) col++;
        const rs = cell.rowSpan || 1;
        const cs = cell.colSpan || 1;
        for (let dr = 0; dr < rs; dr++) {
          for (let dc = 0; dc < cs; dc++) {
            if (!grid[rIdx + dr]) grid[rIdx + dr] = [];
            grid[rIdx + dr][col + dc] = true;
          }
        }
        if (cs === 1 && col === cIdx) {
          label = cell.textContent?.replace(/\s+/g, " ").trim() || label;
        }
        col += cs;
      });
    });
    return label;
  }

  function measureColumnIdealWidth(cIdx) {
    const rows = visibleRows();
    const hdrText = getColumnHeaderLabel(cIdx);
    const hdrFont = "700 11px 'Spline Sans', 'Segoe UI', system-ui, sans-serif";
    const hdrLow = hdrText.toLowerCase();
    // Allow "Serial / Balloon Number" first col to wrap cleanly onto 2 lines instead of bloating
    let hdrW = 0;
    if (tbl.id === "inspReviewTbl" && cIdx === 0) {
      hdrW = 86;
    } else if (hdrText) {
      hdrW = measureTextPx(hdrText, hdrFont) + 24;
    }

    let maxContentW = 0;
    let hasValue = false;
    let isActionCol = false;
    let isSelectCol = false;
    let isNumCol = false;
    let isUnitCol = false;
    let isSpecCol = false;
    let cachedFont = null;

    for (let r = 0; r < rows.length; r++) {
      const td = rows[r]?.cells?.[cIdx];
      if (!td) continue;
      if (td.querySelector(":scope > button")) {
        isActionCol = true;
        continue;
      }
      const ctl = getControl(td);
      if (ctl) {
        if (!cachedFont) {
          const cs = window.getComputedStyle(ctl);
          cachedFont = `${cs.fontWeight || 400} ${cs.fontSize || "12px"} ${cs.fontFamily || "'Spline Sans', sans-serif"}`;
        }
        let txt = "";
        let pad = 36; // td pad(10) + borders(4) + input pad(12) + crisp buffer(10)
        if (ctl.tagName === "SELECT") {
          isSelectCol = true;
          txt = ctl.selectedOptions?.[0]?.textContent?.trim() || ctl.value || "";
          pad = 50; // extra space for dropdown chevron + right padding
        } else {
          if (ctl.type === "number") {
            isNumCol = true;
            // Ensure monospace bold measurement is exact even while webfonts settle
            cachedFont = "600 12px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace";
            pad = 36;
          } else if (ctl.classList.contains("ir-unit")) {
            isUnitCol = true;
            cachedFont = "600 12px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace";
            pad = 36;
          } else if (ctl.classList.contains("ir-char")) {
            isSpecCol = true;
            cachedFont = "600 12px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace";
            pad = 36;
          } else if (ctl.classList.contains("ir-balloon")) {
            cachedFont = "700 12px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace";
            pad = 34;
          }
          txt = ctl.value || "";
          if (ctl.tagName === "TEXTAREA" && txt.includes("\n")) {
            txt = txt.split("\n").reduce((a, b) => (b.length > a.length ? b : a), "");
          }
        }
        if (txt.trim() !== "") {
          hasValue = true;
          if (!ctl.title) ctl.title = txt;
          const w = measureTextPx(txt, cachedFont) + pad;
          if (w > maxContentW) maxContentW = w;
        }
      } else {
        const specChip = td.querySelector(".spec-immutable");
        const txt = (specChip ? specChip.textContent : td.textContent)?.replace(/\s+/g, " ").trim() || "";
        if (txt !== "") {
          hasValue = true;
          if (specChip) isSpecCol = true;
          if (!cachedFont) {
            const target = specChip || td;
            const cs = window.getComputedStyle(target);
            cachedFont = specChip
              ? "700 11.5px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace"
              : `${cs.fontWeight || 700} ${cs.fontSize || "11.5px"} ${cs.fontFamily || "'Geist Mono', monospace"}`;
          }
          const pad = specChip ? 36 : 24;
          const w = measureTextPx(txt, cachedFont) + pad;
          if (w > maxContentW) maxContentW = w;
        }
      }
    }

    if (isActionCol) return { width: Math.max(48, Math.min(62, hdrW || 52)), flex: false };

    // Readable floors so values like "mm", "0.25", "74.75", "Pending Verification" never clip!
    let floor = 68;
    if (isUnitCol || hdrLow === "unit") floor = 62;
    else if (isNumCol && (hdrLow.includes("tol") || hdrLow === "+" || hdrLow === "-")) floor = 72;
    else if (isNumCol) floor = 82;
    else if (isSelectCol) floor = 92;
    else if (hdrLow === "sl #" || hdrLow.includes("sl /")) floor = 48;

    const maxCap = isSelectCol ? 220 : isSpecCol ? 210 : isNumCol ? 130 : isUnitCol ? 80 : 210;
    const raw = Math.max(hdrW, hasValue ? maxContentW : floor, floor);
    const width = Math.min(maxCap, Math.ceil(raw));
    const flex =
      !isActionCol &&
      !isUnitCol &&
      !isNumCol &&
      !isSelectCol &&
      !hdrLow.includes("sl #") &&
      !hdrLow.includes("serial");
    return { width, flex };
  }

  function autoFitColumn(cIdx, { force = false } = {}) {
    if (cIdx < 0 || cIdx >= colCount) return;
    if (!force && manualColWidths.has(cIdx)) return;
    if (force) manualColWidths.delete(cIdx);
    const { width } = measureColumnIdealWidth(cIdx);
    if (lastColWidths[cIdx] !== width) {
      applyColWidth(cIdx, width);
    }
  }

  function autoSizeAllColumns({ force = false } = {}) {
    if (!colCount) return;
    ensureColGroup();
    const specs = [];
    let totalW = 0;
    for (let c = 0; c < colCount; c++) {
      if (!force && manualColWidths.has(c) && lastColWidths[c]) {
        specs.push({ width: lastColWidths[c], flex: false });
        totalW += lastColWidths[c];
        continue;
      }
      if (force) manualColWidths.delete(c);
      const spec = measureColumnIdealWidth(c);
      specs.push(spec);
      totalW += spec.width;
    }

    // If table is narrower than its card viewport, distribute extra width evenly
    // across flexible text columns so there is NO dead empty white strip on the right!
    const vpW = Math.floor(viewport.clientWidth || 0);
    if (vpW > 0 && totalW < vpW - 2) {
      let extra = vpW - totalW - 1;
      const flexIdxs = specs.map((s, i) => (s.flex ? i : -1)).filter((i) => i >= 0);
      if (flexIdxs.length > 0) {
        const share = Math.floor(extra / flexIdxs.length);
        let rem = extra - share * flexIdxs.length;
        flexIdxs.forEach((i) => {
          const add = share + (rem > 0 ? 1 : 0);
          if (rem > 0) rem--;
          specs[i].width += add;
        });
        totalW = specs.reduce((s, x) => s + x.width, 0);
      }
    }

    let anyChanged = false;
    specs.forEach((spec, c) => {
      if (lastColWidths[c] !== spec.width) {
        applyColWidth(c, spec.width, { silent: true });
        anyChanged = true;
      }
    });
    // Set inline width with !important so colgroup is strictly obeyed
    tbl.style.setProperty("width", `${totalW}px`, "important");
    if (anyChanged) {
      positionFillHandle();
    }
  }

  function applyColWidth(cIdx, px, { silent = false } = {}) {
    const cg = ensureColGroup();
    if (!cg) return;
    const colEl = cg.children[cIdx];
    if (!colEl) return;
    colEl.style.width = `${px}px`;
    lastColWidths[cIdx] = px;
    if (!silent) {
      const total = lastColWidths.reduce((s, w) => s + (w || 0), 0);
      if (total > 0) tbl.style.setProperty("width", `${total}px`, "important");
      positionFillHandle();
    }
  }

  // ---- Events: Scroll, Click, Range Drag, Fill Handle, Keyboard, Clipboard ----
  viewport.addEventListener("scroll", () => {
    gutterInner.style.transform = `translateY(-${viewport.scrollTop}px)`;
    positionFillHandle();
  }, { passive: true });

  // Column letter click → select full column
  tbl.addEventListener("mousedown", (e) => {
    // Column resizer drag
    const resizer = e.target.closest(".xl-col-resizer");
    if (resizer) {
      e.preventDefault();
      e.stopPropagation();
      const cIdx = Number(resizer.dataset.xlResize);
      const startX = e.clientX;
      const th = resizer.closest("th");
      const startW = th ? th.getBoundingClientRect().width : 100;
      resizer.classList.add("dragging");
      setMode("RESIZE");

      const onMove = (ev) => {
        const nextW = Math.max(44, Math.round(startW + (ev.clientX - startX)));
        manualColWidths.add(cIdx);
        applyColWidth(cIdx, nextW);
      };
      const onUp = () => {
        resizer.classList.remove("dragging");
        setMode("READY");
        document.removeEventListener("mousemove", onMove);
        document.removeEventListener("mouseup", onUp);
      };
      document.addEventListener("mousemove", onMove);
      document.addEventListener("mouseup", onUp);
      return;
    }

    // Column letter click
    const colTh = e.target.closest("tr.xl-col-letters th[data-xl-col]");
    if (colTh) {
      e.preventDefault();
      const cIdx = Number(colTh.dataset.xlCol);
      const rows = visibleRows();
      if (!rows.length) return;
      anchor = { r: 0, c: cIdx };
      active = { r: rows.length - 1, c: cIdx };
      editing = false;
      updateSelectionVisuals();
      return;
    }

    // Cell mousedown
    const td = e.target.closest("tbody td");
    if (!td || td.hasAttribute("colspan")) return;
    if (e.target.closest("button")) return;
    const tr = td.closest("tr");
    const rows = visibleRows();
    const r = rows.indexOf(tr);
    if (r < 0) return;
    const c = td.cellIndex;

    if (e.shiftKey && anchor) {
      e.preventDefault();
      selectCell(r, c, { extend: true, focusCtl: false });
      return;
    }

    const sameCell = active && active.r === r && active.c === c;
    if (!sameCell) {
      selectCell(r, c, { extend: false, focusCtl: true, editMode: false });
    } else {
      updateSelectionVisuals();
    }

    // Allow drag-selecting range across cells (only starts when dragging into another cell)
    isSelecting = false;
    const startR = r;
    const startC = c;
    const onMove = (ev) => {
      const overTd = document.elementFromPoint(ev.clientX, ev.clientY)?.closest("tbody td");
      if (!overTd || !tbl.contains(overTd)) return;
      const overTr = overTd.closest("tr");
      const rr = rows.indexOf(overTr);
      if (rr < 0) return;
      const cc = overTd.cellIndex;
      if (rr !== startR || cc !== startC) {
        isSelecting = true;
        anchor = { r: startR, c: startC };
        active = { r: rr, c: cc };
        editing = false;
        setMode("SELECT");
        updateSelectionVisuals();
      }
    };
    const onUp = () => {
      isSelecting = false;
      if (!editing) setMode("READY");
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
    };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  });

  // Double-click resizer to auto-fit OR double-click cell to enter edit mode
  tbl.addEventListener("dblclick", (e) => {
    const resizer = e.target.closest(".xl-col-resizer");
    if (resizer) {
      e.preventDefault();
      autoFitColumn(Number(resizer.dataset.xlResize), { force: true });
      showXlToast("Column auto-fitted");
      return;
    }
    const td = e.target.closest("tbody td");
    if (!td) return;
    const ctl = getControl(td);
    if (ctl && (ctl.tagName === "INPUT" || ctl.tagName === "TEXTAREA")) {
      editing = true;
      setMode("EDIT");
      td.classList.add("xl-editing");
    }
  });

  // Row gutter click → select full row
  gutterInner.addEventListener("mousedown", (e) => {
    const rn = e.target.closest(".xl-rn[data-xl-row]");
    if (!rn) return;
    e.preventDefault();
    const r = Number(rn.dataset.xlRow);
    const rows = visibleRows();
    const maxC = (rows[r]?.cells?.length || 1) - 1;
    if (e.shiftKey && anchor) {
      active = { r, c: maxC };
    } else {
      anchor = { r, c: 0 };
      active = { r, c: maxC };
    }
    editing = false;
    updateSelectionVisuals();
  });

  // Corner triangle click → select all cells
  gutterCorner.addEventListener("click", () => {
    const rows = visibleRows();
    if (!rows.length) return;
    const maxC = (rows[0]?.cells?.length || 1) - 1;
    anchor = { r: 0, c: 0 };
    active = { r: rows.length - 1, c: maxC };
    editing = false;
    updateSelectionVisuals();
  });

  // Fill Handle drag & double-click fill-down
  fillHandle.addEventListener("mousedown", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const b = getRangeBounds();
    if (!b) return;
    isFilling = true;
    fillEndRow = b.r2;
    setMode("FILL");
    const rows = visibleRows();
    const vpRect = viewport.getBoundingClientRect();

    const onMove = (ev) => {
      const overTd = document.elementFromPoint(ev.clientX, ev.clientY)?.closest("tbody td");
      if (!overTd || !tbl.contains(overTd)) return;
      const rr = rows.indexOf(overTd.closest("tr"));
      if (rr < 0) return;
      fillEndRow = rr;
      const rStart = Math.min(b.r1, rr);
      const rEnd = Math.max(b.r2, rr);
      const tl = rows[rStart]?.cells?.[b.c1]?.getBoundingClientRect();
      const br = rows[rEnd]?.cells?.[b.c2]?.getBoundingClientRect();
      if (tl && br) {
        fillPreview.style.display = "block";
        fillPreview.style.top = `${tl.top - vpRect.top + viewport.scrollTop}px`;
        fillPreview.style.left = `${tl.left - vpRect.left + viewport.scrollLeft}px`;
        fillPreview.style.width = `${br.right - tl.left}px`;
        fillPreview.style.height = `${br.bottom - tl.top}px`;
      }
    };
    const onUp = () => {
      isFilling = false;
      fillPreview.style.display = "none";
      setMode("READY");
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
      if (fillEndRow !== null && (fillEndRow < b.r1 || fillEndRow > b.r2)) {
        const rStart = Math.min(b.r1, fillEndRow);
        const rEnd = Math.max(b.r2, fillEndRow);
        performFill(rStart, rEnd);
      }
    };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  });

  fillHandle.addEventListener("dblclick", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const b = getRangeBounds();
    const rows = visibleRows();
    if (!b || b.r2 >= rows.length - 1) return;
    performFill(b.r2 + 1, rows.length - 1);
  });

  // Track edits inside table to sync Formula Bar & Conditional Colors
  let focusValBefore = null;
  tbl.addEventListener("focusin", (e) => {
    const td = e.target.closest("tbody td");
    if (!td || !tbl.contains(td)) return;
    const rows = visibleRows();
    const r = rows.indexOf(td.closest("tr"));
    if (r >= 0) {
      focusValBefore = getCellValue(td);
      if (!active || active.r !== r || active.c !== td.cellIndex) {
        active = { r, c: td.cellIndex };
        anchor = { r, c: td.cellIndex };
        updateSelectionVisuals();
      }
    }
  });

  tbl.addEventListener("input", (e) => {
    const td = e.target.closest("tbody td");
    if (td) {
      if (active && td === getCell(active.r, active.c)) {
        fxInput.value = getCellValue(td);
      }
      if (e.target.classList?.contains("ir-char")) applySpecAlign(e.target);
      autoFitColumn(td.cellIndex);
    }
    updateStats();
  });

  tbl.addEventListener("change", (e) => {
    const td = e.target.closest("tbody td");
    if (td) {
      applyCondFormatToCell(td);
      const rows = visibleRows();
      const r = rows.indexOf(td.closest("tr"));
      if (r >= 0 && focusValBefore !== null) {
        const after = getCellValue(td);
        if (after !== focusValBefore) {
          pushUndo([{ r, c: td.cellIndex, before: focusValBefore, after }]);
          focusValBefore = after;
        }
      }
    }
    scheduleSync();
  });

  // Keyboard Navigation, Shortcuts, Undo/Redo
  tbl.addEventListener("keydown", (e) => {
    const target = e.target.closest(FIELD_SEL);
    const td = e.target.closest("tbody td");
    if (!td || !tbl.contains(td)) return;
    const rows = visibleRows();
    const r = rows.indexOf(td.closest("tr"));
    if (r < 0) return;
    const c = td.cellIndex;
    const key = e.key;

    // Ctrl shortcuts
    if (e.ctrlKey || e.metaKey) {
      const low = key.toLowerCase();
      if (low === "z" && !e.shiftKey) {
        e.preventDefault();
        doUndo();
        return;
      }
      if (low === "y" || (low === "z" && e.shiftKey)) {
        e.preventDefault();
        doRedo();
        return;
      }
      if (low === "d") {
        e.preventDefault();
        fillDownFromToolbar();
        return;
      }
      if (low === "home") {
        e.preventDefault();
        selectCell(0, 0, { extend: e.shiftKey });
        return;
      }
      if (low === "end") {
        e.preventDefault();
        selectCell(rows.length - 1, (rows[rows.length - 1]?.cells?.length || 1) - 1, { extend: e.shiftKey });
        return;
      }
    }

    if (key === "F2" && target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) {
      e.preventDefault();
      editing = true;
      setMode("EDIT");
      td.classList.add("xl-editing");
      const len = (target.value || "").length;
      try { target.setSelectionRange(len, len); } catch {}
      return;
    }

    if (key === "Escape") {
      if (editing && target) {
        if (focusValBefore !== null && target.value !== focusValBefore) {
          setCellValue(td, focusValBefore, true);
        }
        editing = false;
        setMode("READY");
        td.classList.remove("xl-editing");
        try { target.select?.(); } catch {}
        return;
      }
    }

    // Delete clears multi-cell selection cleanly
    if (key === "Delete" && !editing) {
      const b = getRangeBounds();
      if (b && (b.r1 !== b.r2 || b.c1 !== b.c2)) {
        e.preventDefault();
        const entries = [];
        for (let rr = b.r1; rr <= b.r2; rr++) {
          for (let cc = b.c1; cc <= b.c2; cc++) {
            const cell = rows[rr]?.cells?.[cc];
            const before = getCellValue(cell);
            if (setCellValue(cell, "", true)) {
              entries.push({ r: rr, c: cc, before, after: "" });
            }
          }
        }
        pushUndo(entries);
        showXlToast(`Cleared ${entries.length} cells`);
        return;
      }
    }

    if (target?.tagName === "SELECT" && e.altKey && key === "ArrowDown") return;

    const isVert = key === "ArrowUp" || key === "ArrowDown" || (key === "Enter" && target?.tagName !== "TEXTAREA");
    const isHoriz = key === "ArrowLeft" || key === "ArrowRight";
    if (!isVert && !isHoriz) {
      if (key === "Tab") {
        e.preventDefault();
        const maxC = (rows[r]?.cells?.length || 1) - 1;
        let nr = r;
        let nc = c + (e.shiftKey ? -1 : 1);
        if (nc > maxC) { nc = 0; nr = Math.min(rows.length - 1, r + 1); }
        if (nc < 0) { nc = maxC; nr = Math.max(0, r - 1); }
        selectCell(nr, nc);
      }
      return;
    }

    // Inside editing mode, let Left/Right move cursor inside text
    if (isHoriz && !e.ctrlKey && target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) {
      const tType = (target.type || "text").toLowerCase();
      if (!["checkbox", "radio", "number"].includes(tType)) {
        const val = target.value || "";
        const sStart = target.selectionStart;
        const sEnd = target.selectionEnd;
        const allSelected = sStart === 0 && sEnd === val.length;
        if ((editing || (val.length > 0 && !allSelected)) && sStart !== null && sEnd !== null) {
          if (key === "ArrowLeft" && (sStart > 0 || sStart !== sEnd)) return;
          if (key === "ArrowRight" && (sEnd < val.length || sStart !== sEnd)) return;
        }
      }
    }

    // For number inputs, ArrowUp/ArrowDown navigate rows instead of incrementing
    if (isVert) {
      e.preventDefault();
      const goUp = key === "ArrowUp" || (key === "Enter" && e.shiftKey);
      const nr = e.ctrlKey ? (goUp ? 0 : rows.length - 1) : r + (goUp ? -1 : 1);
      selectCell(nr, c, { extend: e.shiftKey && key !== "Enter" });
      return;
    }

    if (isHoriz) {
      e.preventDefault();
      const goLeft = key === "ArrowLeft";
      const maxC = (rows[r]?.cells?.length || 1) - 1;
      const nc = e.ctrlKey ? (goLeft ? 0 : maxC) : c + (goLeft ? -1 : 1);
      selectCell(r, nc, { extend: e.shiftKey });
    }
  });

  // Clipboard Copy (TSV → Excel/Sheets!)
  tbl.addEventListener("copy", (e) => {
    const b = getRangeBounds();
    if (!b) return;
    const isMulti = b.r1 !== b.r2 || b.c1 !== b.c2;
    const activeEl = document.activeElement;
    // Let normal single-input text copy work if user highlighted part of text
    if (!isMulti && activeEl && (activeEl.tagName === "INPUT" || activeEl.tagName === "TEXTAREA")) {
      const s = activeEl.selectionStart ?? 0;
      const en = activeEl.selectionEnd ?? 0;
      if (en > s && !(s === 0 && en === (activeEl.value || "").length)) return;
    }
    const rows = visibleRows();
    const tsv = [];
    for (let r = b.r1; r <= b.r2; r++) {
      const line = [];
      for (let c = b.c1; c <= b.c2; c++) {
        line.push(getCellValue(rows[r]?.cells?.[c]).replace(/[\r\n\t]+/g, " "));
      }
      tsv.push(line.join("\t"));
    }
    if (e.clipboardData) {
      e.preventDefault();
      e.clipboardData.setData("text/plain", tsv.join("\n"));
      const count = (b.r2 - b.r1 + 1) * (b.c2 - b.c1 + 1);
      showXlToast(`Copied ${count} cell${count === 1 ? "" : "s"} (Excel TSV)`);
    }
  });

  // Clipboard Paste (TSV from Excel/Sheets or single value across selection!)
  tbl.addEventListener("paste", (e) => {
    const b = getRangeBounds();
    if (!b) return;
    const raw = e.clipboardData?.getData("text/plain") ?? "";
    if (!raw) return;
    const isMultiPaste = raw.includes("\t") || raw.includes("\n");
    const isMultiSel = b.r1 !== b.r2 || b.c1 !== b.c2;
    if (!isMultiPaste && !isMultiSel) return; // normal single-input paste

    e.preventDefault();
    const rows = visibleRows();
    const matrix = raw
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n")
      .split("\n")
      .filter((line, i, arr) => !(i === arr.length - 1 && line === ""))
      .map((line) => line.split("\t"));

    const undoEntries = [];
    if (matrix.length === 1 && matrix[0].length === 1 && isMultiSel) {
      const val = matrix[0][0];
      for (let r = b.r1; r <= b.r2; r++) {
        for (let c = b.c1; c <= b.c2; c++) {
          const td = rows[r]?.cells?.[c];
          const before = getCellValue(td);
          if (setCellValue(td, val, true)) {
            undoEntries.push({ r, c, before, after: getCellValue(td) });
          }
        }
      }
    } else {
      matrix.forEach((line, dr) => {
        const rr = b.r1 + dr;
        if (rr >= rows.length) return;
        line.forEach((val, dc) => {
          const cc = b.c1 + dc;
          const td = rows[rr]?.cells?.[cc];
          if (!td) return;
          const before = getCellValue(td);
          if (setCellValue(td, val.trim(), true)) {
            undoEntries.push({ r: rr, c: cc, before, after: getCellValue(td) });
          }
        });
      });
    }
    pushUndo(undoEntries);
    updateFxFromActive();
    updateStats();
    showXlToast(`Pasted ${undoEntries.length} cell${undoEntries.length === 1 ? "" : "s"}`);
  });

  // Name Box jump (e.g. type "F12" + Enter)
  nameBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const parsed = parseCellRef(nameBox.value);
      if (parsed) selectCell(parsed.row, parsed.col);
      else updateFxFromActive();
    } else if (e.key === "Escape") {
      updateFxFromActive();
      nameBox.blur();
    }
  });

  // Formula Bar live two-way edit
  fxInput.addEventListener("input", () => {
    if (!active) return;
    const td = getCell(active.r, active.c);
    setCellValue(td, fxInput.value, true);
    autoFitColumn(active.c);
    updateStats();
  });
  fxInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && active) {
      e.preventDefault();
      selectCell(active.r + (e.shiftKey ? -1 : 1), active.c);
    } else if (e.key === "Escape") {
      updateFxFromActive();
      fxInput.blur();
    }
  });

  function isEditableTextControl(el) {
    if (!el || el.readOnly || el.disabled) return false;
    if (el.tagName === "TEXTAREA") return true;
    if (el.tagName === "INPUT") {
      const t = (el.type || "text").toLowerCase();
      return t === "text" || t === "search" || t === "";
    }
    return false;
  }

  function insertSymbolAtCursor(sym) {
    if (!sym) return;
    const ae = document.activeElement;
    let targetEl = null;
    let cellTd = active ? getCell(active.r, active.c) : null;
    let rowIdx = active ? active.r : null;
    let colIdx = active ? active.c : null;

    if (ae === fxInput && isEditableTextControl(fxInput) && cellTd && isEditableTextControl(getControl(cellTd))) {
      targetEl = fxInput;
    } else if (ae && tbl.contains(ae) && isEditableTextControl(ae)) {
      targetEl = ae;
      cellTd = ae.closest("td");
      if (cellTd) {
        const tr = cellTd.parentElement;
        const visRows = visibleRows();
        rowIdx = visRows.indexOf(tr);
        colIdx = cellTd.cellIndex;
      }
    } else if (cellTd) {
      const ctl = getControl(cellTd);
      if (isEditableTextControl(ctl)) {
        targetEl = ctl;
        targetEl.focus({ preventScroll: true });
      }
    }

    if (!targetEl || !cellTd) {
      showXlToast("Select a text cell (e.g. Specification) first");
      return;
    }

    const beforeCellVal = getCellValue(cellTd);
    const start = typeof targetEl.selectionStart === "number" ? targetEl.selectionStart : targetEl.value.length;
    const end = typeof targetEl.selectionEnd === "number" ? targetEl.selectionEnd : start;
    const nextVal = targetEl.value.slice(0, start) + sym + targetEl.value.slice(end);
    targetEl.value = nextVal;
    const nextCaret = start + sym.length;
    if (typeof targetEl.setSelectionRange === "function") {
      targetEl.setSelectionRange(nextCaret, nextCaret);
    }

    if (targetEl === fxInput) {
      setCellValue(cellTd, nextVal, true);
    } else {
      targetEl.dispatchEvent(new Event("input", { bubbles: true }));
      targetEl.dispatchEvent(new Event("change", { bubbles: true }));
      if (targetEl.classList.contains("ir-char")) applySpecAlign(targetEl);
      fxInput.value = nextVal;
    }

    const afterCellVal = getCellValue(cellTd);
    if (afterCellVal !== beforeCellVal && rowIdx !== null && rowIdx >= 0 && colIdx !== null) {
      pushUndo([{ r: rowIdx, c: colIdx, before: beforeCellVal, after: afterCellVal }]);
    }
    if (colIdx !== null && colIdx >= 0) autoFitColumn(colIdx);
    updateStats();
  }

  // Bind external clearly-labeled Symbols button (if configured for this table)
  if (options.symbolsBtn) {
    const extBtn = document.querySelector(options.symbolsBtn);
    if (extBtn && !extBtn.dataset.xlSymBound) {
      extBtn.dataset.xlSymBound = "1";
      extBtn.addEventListener("mousedown", (e) => e.preventDefault());
      extBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleSymbolPopover(extBtn, insertSymbolAtCursor);
      });
    }
  }

  // Toolbar Actions
  fxBar.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-xl-act]");
    if (!btn) return;
    const act = btn.dataset.xlAct;
    if (act === "filldown") fillDownFromToolbar();
    else if (act === "undo") doUndo();
    else if (act === "redo") doRedo();
    else if (act === "wrap") {
      const next = shell.dataset.xlWrap === "1" ? "0" : "1";
      shell.dataset.xlWrap = next;
      btn.classList.toggle("active", next === "1");
      if (next === "0") {
        tbl.querySelectorAll("tbody textarea").forEach((ta) => {
          ta.style.height = "";
        });
      }
      scheduleSync();
    } else if (act === "autofit") {
      autoSizeAllColumns({ force: true });
      showXlToast("Auto-fitted all columns");
    } else if (act === "density") {
      const cur = shell.dataset.xlDensity || "compact";
      const next = DENSITY_CYCLE[(DENSITY_CYCLE.indexOf(cur) + 1) % DENSITY_CYCLE.length];
      shell.dataset.xlDensity = next;
      localStorage.setItem(`xl_dens_v2_${tbl.id || sheetName}`, next);
      scheduleSync();
      showXlToast(`Row size: ${next}`);
    } else if (act === "help") {
      toggleHelpPopover(btn);
    }
  });

  // Observe dynamic row reloads, filtering, & visibility switches
  const tbody = tbl.querySelector("tbody") || tbl;
  const mo = new MutationObserver(() => scheduleSync());
  mo.observe(tbody, { childList: true, attributes: true, attributeFilter: ["style", "class"] });

  const ro = new ResizeObserver(() => scheduleSync());
  ro.observe(viewport);

  // Re-measure once webfonts finish loading so Geist Mono / Spline Sans widths are exact
  if (document.fonts?.ready) {
    document.fonts.ready.then(() => {
      if (tbl.offsetParent !== null) {
        autoSizeAllColumns();
        syncGutter();
      }
    });
  }

  // Initial pass
  buildHeaderChrome();
  refreshAllCondFormatting(tbl);
  if (tbl.offsetParent !== null) {
    autoSizeAllColumns();
  }
  syncGutter();
  updateStats();

  return { shell, sync: scheduleSync, selectCell };
}

export function initAllExcelGrids() {
  EDITABLE_SHEET_CONFIGS.forEach((cfg) => {
    const tbl = document.querySelector(cfg.selector);
    if (tbl) enhanceTableAsExcel(tbl, cfg);
  });

  // Auto-enhance dynamically rendered quotation sheets (.mfq-df-table)
  const scanDynamic = () => {
    document.querySelectorAll("table.mfq-df-table:not([data-xl-enhanced])").forEach((tbl, idx) => {
      enhanceTableAsExcel(tbl, { name: `Sheet ${idx + 1}`, density: "compact" });
    });
  };
  scanDynamic();

  const bodyMo = new MutationObserver(() => {
    if (document.querySelector("table.mfq-df-table:not([data-xl-enhanced])")) {
      scanDynamic();
    }
  });
  bodyMo.observe(document.body, { childList: true, subtree: true });

  // Expose globally for debugging or dynamic callers
  window.NanviExcelGrid = { enhance: enhanceTableAsExcel, initAll: initAllExcelGrids };
}
