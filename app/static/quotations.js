/**
 * Multi-Format Manufacturing Quotation Automation UI Module.
 * Replaces Step 7 Quotation inside Nanvi Manufacturing AI.
 */

const Q_API = "/api/quotations-v2";

const qState = {
  initialized: false,
  view: "builder",
  templates: [],
  masterData: {
    materials: [],
    machines: [],
    operations: [],
    overheads: [],
    transport_presets: [],
    packing_presets: [],
  },
  records: [],
  activeFormatId: "format_01",
  editingId: null,
  editingQuoteNumber: null,
  inputs: null,
  result: null,
  revisions: [],
  masterCategory: "materials",
  masterEditId: null,
  previewMode: "split", // "split" | "minimized" | "expanded"
  activeSecTab: "all",
  pendingSecPreset: "blank",
  lastPrefilledProjectId: null,
  branding: { logos: [], signatures: [] },
  undoStack: [],
  redoStack: [],
  ctx: {
    getProject: () => null,
    toast: (m) => console.log(m),
    esc: (s) => String(s ?? ""),
  },
};

function resetQuotationWorkspaceState() {
  qState.records = [];
  qState.editingId = null;
  qState.editingQuoteNumber = null;
  qState.inputs = null;
  qState.result = null;
  qState.revisions = [];
  qState.lastPrefilledProjectId = null;
  if ($("#mfqRecordsList")) $("#mfqRecordsList").innerHTML = "";
  if ($("#mfqRecentList")) $("#mfqRecentList").innerHTML = "";
}
window.addEventListener("nanvi:user-changed", resetQuotationWorkspaceState);

let calcTimer = null;

const CUSTOM_BASIS_OPTIONS = [
  ["fixed_pc", "Fixed Rs / pc"],
  ["rate_qty", "Rate x Qty"],
  ["lump_sum", "Lump Sum / Qty"],
  ["pct_rm", "% of Material (A)"],
  ["pct_proc", "% of Process (B)"],
  ["pct_rm_proc", "% of RM + Proc"],
];

const CUSTOM_SECTION_PRESETS = {
  tooling: {
    title: "Tooling & Fixtures",
    items: [
      { description: "CNC Turning / Milling Fixture", calc_type: "lump_sum", rate: 25000, qty: 5000, notes: "Amortized over batch/volume" },
      { description: "Go / No-Go Gauges", calc_type: "lump_sum", rate: 6000, qty: 5000, notes: "Inspection gauge amortization" },
    ],
  },
  surface: {
    title: "Surface Treatment / Coating",
    items: [
      { description: "Zinc Plating / Anodizing / Phosphating", calc_type: "fixed_pc", rate: 18, qty: 1, notes: "External / O/S" },
    ],
  },
  heat: {
    title: "Heat Treatment",
    items: [
      { description: "Induction Hardening / Stress Relieving", calc_type: "fixed_pc", rate: 22, qty: 1, notes: "Per piece charge" },
    ],
  },
  testing: {
    title: "Testing & Quality Inspection",
    items: [
      { description: "CMM / Dimensional Inspection", calc_type: "fixed_pc", rate: 8, qty: 1, notes: "" },
      { description: "Material Lab / Hardness Certification", calc_type: "lump_sum", rate: 1500, qty: 600, notes: "Batch test" },
    ],
  },
  boughtout: {
    title: "Bought-Out / Child Parts",
    items: [
      { description: "Bearing / Circlip / Fastener", calc_type: "rate_qty", rate: 45, qty: 1, notes: "Child component" },
    ],
  },
  blank: {
    title: "Additional Cost Section",
    items: [{ description: "Custom Cost Item", calc_type: "fixed_pc", rate: 0, qty: 1, notes: "" }],
  },
};

function sectionCodeAt(idx) {
  const code = 70 + idx; // 'F' = 70
  return code <= 90 ? String.fromCharCode(code) : `S${idx + 1}`;
}

function $(sel, root = document) {
  return root.querySelector(sel);
}

function $$(sel, root = document) {
  return [...root.querySelectorAll(sel)];
}

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmt2(v) {
  if (v === null || v === undefined || v === "-") return "-";
  const n = Number(v);
  if (Number.isNaN(n)) return String(v);
  return n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function fmtInt(v) {
  if (v === null || v === undefined || v === "-") return "-";
  const n = Number(v);
  if (Number.isNaN(n)) return String(v);
  return Math.round(n).toLocaleString("en-IN");
}

async function qApi(path, opts = {}) {
  const res = await fetch(Q_API + path, opts);
  if (!res.ok) {
    let msg = await res.text();
    try {
      const j = JSON.parse(msg);
      msg = j.detail || msg;
    } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return res.json();
}

function toast(msg, bad = false) {
  qState.ctx.toast(msg, bad);
}

function setPreviewMode(mode) {
  qState.previewMode = mode;
  const split = $("#mfqSplitLayout");
  const prevCol = $("#mfqPreviewCol");
  const formCol = $("#mfqFormPane");
  const barBtn = $("#mfqTogglePreviewBarBtn");
  const expBtn = $("#mfqExpandPreviewBtn");
  if (!split) return;

  split.classList.toggle("preview-minimized", mode === "minimized");
  split.classList.toggle("preview-expanded", mode === "expanded");
  if (prevCol) prevCol.hidden = mode === "minimized";
  if (formCol) formCol.hidden = mode === "expanded";
  if (barBtn) {
    barBtn.innerHTML = mode === "minimized" ? "&#128065; Show Preview" : "&#128065; Minimize Preview";
    barBtn.classList.toggle("primary", mode === "minimized");
  }
  if (expBtn) {
    expBtn.innerHTML = mode === "expanded" ? "&#8690; Split View" : "&#10530; Expand";
  }
}

// ── View Switching ────────────────────────────────────────────────────────────
export function switchQuoteView(viewName) {
  switchView(viewName);
}

function switchView(viewName) {
  const target = (viewName === "history" || viewName === "master") ? viewName : "builder";
  qState.view = target;
  const map = {
    builder: "#mfqViewBuilder",
    history: "#mfqViewHistory",
    master: "#mfqViewMaster",
  };
  Object.entries(map).forEach(([k, sel]) => {
    const el = $(sel);
    if (el) el.hidden = k !== target;
  });
  $$("#mfqSubnav [data-mfq-view]").forEach((btn) => {
    const active = btn.dataset.mfqView === target;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-selected", String(active));
  });
  if (target === "history") runHistorySearch();
  if (target === "master") renderMasterManager();
}

function populateFormatDropdown() {
  const sel = $("#mfqFormatSelect");
  if (!sel) return;
  const activeTemplates = (qState.templates || []).filter((t) => t.status === "active");
  const list = activeTemplates.length ? activeTemplates : (qState.templates || []);
  if (!list.length) return;
  sel.innerHTML = list
    .map((t) => `<option value="${esc(t.format_id)}">${esc(t.code)}: ${esc(t.short_name || t.name)}</option>`)
    .join("");
  if (qState.activeFormatId && list.some((t) => t.format_id === qState.activeFormatId)) {
    sel.value = qState.activeFormatId;
  }
}

// ── Bootstrap & Data Loading ──────────────────────────────────────────────────
export async function initQuotationModule(ctx = {}) {
  qState.ctx = { ...qState.ctx, ...ctx };
  const root = $("#mfqRoot");
  if (!root) return;

  if (!qState.initialized) {
    bindStaticEvents();
    qState.initialized = true;
  }

  // Show/hide drawing auto-fill button based on active project
  const activeProj = qState.ctx.getProject?.();
  if ($("#mfqPrefillDrawingBtn")) {
    $("#mfqPrefillDrawingBtn").hidden = !activeProj;
  }
  if ($("#mfqContextHint")) {
    $("#mfqContextHint").textContent = activeProj
      ? `Active Drawing: ${activeProj.drawing_name} — auto-fill enabled or create standalone multi-format quotations.`
      : "Create, calculate, preview, and export verified manufacturing quotations in Excel & PDF.";
  }

  try {
    const [tplRes, mdRes, brRes] = await Promise.all([
      qApi("/templates"),
      qApi("/master-data"),
      qApi("/branding").catch(() => ({ assets: [] })),
    ]);
    qState.templates = tplRes.templates || [];
    qState.masterData = mdRes.master_data || qState.masterData;
    updateBrandingState(brRes.assets || []);
    populatePresetDropdowns();
    populateFormatDropdown();

    if (activeProj && qState.lastPrefilledProjectId !== activeProj.id && !qState.editingId) {
      await prefillFromActiveDrawing(false);
    } else if (!qState.inputs) {
      await loadStarter(qState.activeFormatId || "format_01", "blank", false);
    }
    await loadRecordsAndDashboard();
    if ($("#mfqSavedCountPill")) {
      $("#mfqSavedCountPill").textContent = String((qState.records || []).length);
    }
    switchView(qState.view || "builder");
  } catch (err) {
    toast(`Quotation module load error: ${err.message}`, true);
  }
}

export function onExternalQuotationUpdated(quote) {
  // Keeps compatibility if assistant chat updates project quote
  if (qState.initialized && qState.view === "dashboard") {
    loadRecordsAndDashboard();
  }
}

function bindStaticEvents() {
  $$("#mfqSubnav [data-mfq-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.mfqView));
  });

  $("#mfqFormatSelect")?.addEventListener("change", async (e) => {
    const fmtId = e.target.value || "format_01";
    qState.activeFormatId = fmtId;
    const activeProj = qState.ctx.getProject?.();
    if (activeProj && !qState.editingId) {
      await prefillFromActiveDrawing(true);
    } else {
      await loadStarter(fmtId, "blank", true);
    }
  });

  $$("[data-mfq-action]").forEach((card) => {
    card.addEventListener("click", async () => {
      const act = card.dataset.mfqAction;
      if (act === "new") switchView("templates");
      else if (act === "previous") {
        if ($("#mfqStatusFilter")) $("#mfqStatusFilter").value = "final";
        switchView("history");
      } else if (act === "drafts") {
        if ($("#mfqStatusFilter")) $("#mfqStatusFilter").value = "draft";
        switchView("history");
      } else if (act === "templates") switchView("templates");
      else if (act === "master") switchView("master");
    });
  });

  $("#mfqExportMenuBtn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const m = $("#mfqExportMenu");
    if (m) m.hidden = !m.hidden;
    if ($("#mfqMoreMenu")) $("#mfqMoreMenu").hidden = true;
  });
  $("#mfqMoreMenuBtn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const m = $("#mfqMoreMenu");
    if (m) m.hidden = !m.hidden;
    if ($("#mfqExportMenu")) $("#mfqExportMenu").hidden = true;
  });
  document.addEventListener("click", () => {
    if ($("#mfqExportMenu")) $("#mfqExportMenu").hidden = true;
    if ($("#mfqMoreMenu")) $("#mfqMoreMenu").hidden = true;
  });

  $("#mfqDashSampleBtn")?.addEventListener("click", () => loadStarter("format_01", "sample", true));
  $("#mfqDashNewBtn")?.addEventListener("click", () => loadStarter("format_01", "blank", true));
  $("#mfqLoadSampleBtn")?.addEventListener("click", () => {
    pushUndoSnapshot();
    loadStarter(qState.activeFormatId || "format_01", "sample", true);
  });
  $("#mfqResetBlankBtn")?.addEventListener("click", async () => {
    const fmtMeta = qState.templates.find((t) => t.format_id === qState.activeFormatId);
    const fmtLabel = fmtMeta ? fmtMeta.code : "current";
    const ok = await window._nanviConfirm?.({
      title: "Clear Quotation Form?",
      message: `Reset all fields to a blank ${fmtLabel} template?`,
      confirmText: "Clear Form",
    });
    if (ok !== false) {
      pushUndoSnapshot();
      loadStarter(qState.activeFormatId || "format_01", "blank", true);
    }
  });
  $("#mfqPrefillDrawingBtn")?.addEventListener("click", () => prefillFromActiveDrawing(true));

  $("#mfqUndoBtn")?.addEventListener("click", doUndo);
  $("#mfqRedoBtn")?.addEventListener("click", doRedo);
  $("#mfqCopyQuoteBtn")?.addEventListener("click", () => {
    if (qState.editingQuoteNumber) window._nanviCopy?.(qState.editingQuoteNumber, "Quote Number");
  });
  $("#mfqPreviewPdfBtn")?.addEventListener("click", () => {
    if (!qState.inputs) return;
    const hdr = qState.inputs.header || {};
    const name = `GUIC_${(hdr.part_number || hdr.part_name || "Quotation").replace(/[^A-Za-z0-9._-]+/g, "_")}.pdf`;
    window._nanviOpenPdf?.(
      `PDF Preview — ${hdr.part_number || hdr.part_name || "GUIC Quotation"}`,
      async () => {
        const res = await fetch(Q_API + "/export/pdf", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ format_id: qState.activeFormatId, inputs: qState.inputs }),
        });
        if (!res.ok) throw new Error(await res.text());
        return res.blob();
      },
      name
    );
  });

  $("#mfqSaveDraftBtn")?.addEventListener("click", () => saveCurrentQuotation("draft"));
  $("#mfqSaveFinalBtn")?.addEventListener("click", () => saveCurrentQuotation("final"));
  $("#mfqDuplicateCurrentBtn")?.addEventListener("click", duplicateActiveRecord);
  $("#mfqExportExcelBtn")?.addEventListener("click", () => exportLive("excel"));
  $("#mfqExportPdfBtn")?.addEventListener("click", () => exportLive("pdf"));
  $("#mfqPrintPreviewBtn")?.addEventListener("click", printLivePreview);
  $("#mfqMinimizePreviewBtn")?.addEventListener("click", () => setPreviewMode("minimized"));
  $("#mfqTogglePreviewBarBtn")?.addEventListener("click", () =>
    setPreviewMode(qState.previewMode === "minimized" ? "split" : "minimized")
  );
  $("#mfqExpandPreviewBtn")?.addEventListener("click", () =>
    setPreviewMode(qState.previewMode === "expanded" ? "split" : "expanded")
  );

  $("#mfqAddOpBtn")?.addEventListener("click", () => {
    if (!qState.inputs) return;
    qState.inputs.operations.push({
      id: `op_${Date.now()}`,
      operation: `CNC #${(qState.inputs.operations.length + 1) * 10}`,
      machine: "CNC LATHE",
      mhr: 180,
      process_description: "MACHINING OPERATION",
      mode: "timed",
      nett_ct_secs: 300,
      et_ratio_pct: 50,
      manual_cost_pc: null,
    });
    renderOperationsForm();
    scheduleRecalc();
  });

  $("#mfqAddPackingItemBtn")?.addEventListener("click", () => {
    if (!qState.inputs) return;
    qState.inputs.packing.packing_items.push({
      id: `pk_${Date.now()}`,
      item_name: "Packing Item",
      price_pc: 0,
      qty: 1,
    });
    renderPackingItemsForm();
    scheduleRecalc();
  });

  $("#mfqCalcFuelBtn")?.addEventListener("click", () => {
    if (!qState.inputs) return;
    const tr = qState.inputs.transportation;
    const mil = Number(tr.mileage_km_per_ltr) || 1;
    tr.exp_per_trip = Number((((Number(tr.distance_km) || 0) / mil) * (Number(tr.fuel_cost_per_ltr) || 0)).toFixed(2));
    syncFormInputsFromState();
    scheduleRecalc();
    toast("Exp/trip computed from Distance, Mileage & Fuel cost.");
  });

  // Preset dropdown bindings
  $("#mfqMaterialPresetSel")?.addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id || !qState.inputs) return;
    const item = (qState.masterData.materials || []).find((m) => m.id === id);
    if (item) {
      const d = item.data || {};
      qState.inputs.material.rm_spec_grade = d.grade || item.name;
      qState.inputs.material.landed_price_per_kg = Number(d.landed_price_per_kg ?? 70);
      qState.inputs.material.scrap_rate_per_kg = Number(d.scrap_rate_per_kg ?? 24);
      qState.inputs.material.material_density_g_cm3 = Number(d.density_g_cm3 ?? 7.85);
      qState.inputs.material.scrap_ratio_pct = Number(d.scrap_ratio_pct ?? 80);
      syncFormInputsFromState();
      scheduleRecalc();
      toast(`Applied Material Master: ${item.name}`);
    }
    e.target.value = "";
  });

  $("#mfqOpPresetSel")?.addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id || !qState.inputs) return;
    const item = (qState.masterData.operations || []).find((o) => o.id === id);
    if (item) {
      const d = item.data || {};
      qState.inputs.operations.push({
        id: `op_${Date.now()}`,
        operation: d.operation || "CNC #10",
        machine: d.machine || "CNC LATHE",
        mhr: d.mhr ?? null,
        process_description: item.name,
        mode: d.mode || "timed",
        nett_ct_secs: d.nett_ct_secs ?? null,
        et_ratio_pct: d.et_ratio_pct ?? null,
        manual_cost_pc: d.manual_cost_pc ?? null,
      });
      renderOperationsForm();
      scheduleRecalc();
      toast(`Added operation: ${item.name}`);
    }
    e.target.value = "";
  });

  $("#mfqTransportPresetSel")?.addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id || !qState.inputs) return;
    const item = (qState.masterData.transport_presets || []).find((t) => t.id === id);
    if (item) {
      qState.inputs.transportation = { ...qState.inputs.transportation, ...(item.data || {}) };
      syncFormInputsFromState();
      scheduleRecalc();
      toast(`Applied Transport Preset: ${item.name}`);
    }
    e.target.value = "";
  });

  $("#mfqPackingPresetSel")?.addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id || !qState.inputs) return;
    const item = (qState.masterData.packing_presets || []).find((p) => p.id === id);
    if (item) {
      const d = item.data || {};
      qState.inputs.packing = {
        ...qState.inputs.packing,
        ...d,
        packing_items: structuredClone(d.packing_items || qState.inputs.packing.packing_items),
      };
      syncFormInputsFromState();
      renderPackingItemsForm();
      scheduleRecalc();
      toast(`Applied Packing Preset: ${item.name}`);
    }
    e.target.value = "";
  });

  $("#mfqOverheadPresetSel")?.addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id || !qState.inputs) return;
    const item = (qState.masterData.overheads || []).find((o) => o.id === id);
    if (item) {
      qState.inputs.other = { ...qState.inputs.other, ...(item.data || {}) };
      syncFormInputsFromState();
      scheduleRecalc();
      toast(`Applied Overhead Preset: ${item.name}`);
    }
    e.target.value = "";
  });

  $$("[data-f1]").forEach((el) => {
    const evt = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener("focus", () => pushUndoSnapshot());
    el.addEventListener(evt, () => {
      if (!qState.inputs) return;
      if (el.type === "number" && el.value !== "" && Number(el.value) < 0) el.classList.add("inp-invalid");
      else el.classList.remove("inp-invalid");
      setNestedValue(qState.inputs, el.dataset.f1, el.type === "number" ? (el.value === "" ? null : Number(el.value)) : el.value);
      scheduleRecalc();
    });
  });

  document.addEventListener("keydown", (e) => {
    if (qState.view !== "builder" || $("#mfqViewBuilder")?.hidden) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      doUndo();
    } else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z")) && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      doRedo();
    }
  });

  $("#mfqUploadLogoBtn")?.addEventListener("click", () => $("#mfqLogoFileInp")?.click());
  $("#mfqLogoFileInp")?.addEventListener("change", (e) => uploadBrandingFromInput(e.target, "logo", "header.logo_asset_id"));
  $("#mfqUploadSigBtn")?.addEventListener("click", () => $("#mfqSigFileInp")?.click());
  $("#mfqSigFileInp")?.addEventListener("change", (e) => uploadBrandingFromInput(e.target, "signature", "header.signature_asset_id"));

  $$("[data-f1-bool]").forEach((el) => {
    el.addEventListener("change", () => {
      if (!qState.inputs) return;
      setNestedValue(qState.inputs, el.dataset.f1Bool, Boolean(el.checked));
      scheduleRecalc();
    });
  });

  // History Search
  $("#mfqRunSearchBtn")?.addEventListener("click", runHistorySearch);
  $("#mfqSearchInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runHistorySearch();
  });

  $("#mfqFormSecTabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-sec-tab]");
    if (!btn) return;
    setActiveSecTab(btn.dataset.secTab);
  });

  // Add Custom Section Modal
  $("#mfqAddCustomSecBtn")?.addEventListener("click", openNewSectionModal);
  $("#mfqNewSecCloseBtn")?.addEventListener("click", closeNewSectionModal);
  $("#mfqNewSecCancelBtn")?.addEventListener("click", closeNewSectionModal);
  $("#mfqNewSecModal")?.addEventListener("click", (e) => {
    if (e.target.id === "mfqNewSecModal") closeNewSectionModal();
  });
  $$("#mfqNewSecModal [data-csec-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      qState.pendingSecPreset = chip.dataset.csecPreset || "blank";
      $$("#mfqNewSecModal [data-csec-preset]").forEach((c) => c.classList.toggle("active", c === chip));
      const inp = $("#mfqNewSecTitleInp");
      const preset = CUSTOM_SECTION_PRESETS[qState.pendingSecPreset];
      if (inp && preset) {
        inp.value = qState.pendingSecPreset === "blank" ? "" : preset.title;
        inp.focus();
      }
    });
  });
  $("#mfqNewSecTitleInp")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      createCustomSectionFromModal();
    }
  });
  $("#mfqNewSecCreateBtn")?.addEventListener("click", createCustomSectionFromModal);

  // Master Data Tabs
  $$("#mfqMasterTabs [data-mcat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      qState.masterCategory = btn.dataset.mcat;
      qState.masterEditId = null;
      $$("#mfqMasterTabs [data-mcat]").forEach((b) => b.classList.toggle("primary", b.dataset.mcat === qState.masterCategory));
      renderMasterManager();
    });
  });
}

function setNestedValue(obj, path, val) {
  const [sec, key] = path.split(".");
  if (!obj[sec]) obj[sec] = {};
  if (val === null && ["input_weight_override_kg", "part_no_of_pcs_override", "bin_capacity_pcs_or_wt_override"].includes(key)) {
    obj[sec][key] = null;
  } else if (val === null) {
    obj[sec][key] = 0;
  } else {
    obj[sec][key] = val;
  }
}

function getNestedValue(obj, path) {
  const [sec, key] = path.split(".");
  return obj?.[sec]?.[key];
}

function updateBrandingState(assets) {
  qState.branding.logos = assets.filter((a) => a.kind === "logo");
  qState.branding.signatures = assets.filter((a) => a.kind === "signature");
  const logoSel = $("#mfqLogoSelect");
  if (logoSel) {
    logoSel.innerHTML =
      `<option value="">Auto (Default Logo / Text)</option><option value="none">Text Only (No Image)</option>` +
      qState.branding.logos.map((a) => `<option value="${esc(a.id)}">${esc(a.label)}${a.is_default ? " ★" : ""}</option>`).join("");
    if (qState.inputs?.header?.logo_asset_id !== undefined) logoSel.value = qState.inputs.header.logo_asset_id || "";
  }
  const sigSel = $("#mfqSigSelect");
  if (sigSel) {
    sigSel.innerHTML =
      `<option value="">None</option>` +
      qState.branding.signatures.map((a) => `<option value="${esc(a.id)}">${esc(a.label)}${a.is_default ? " ★" : ""}</option>`).join("");
    if (qState.inputs?.header?.signature_asset_id !== undefined) sigSel.value = qState.inputs.header.signature_asset_id || "";
  }
}

async function uploadBrandingFromInput(fileInput, kind, targetField) {
  const file = fileInput?.files?.[0];
  if (!file) return;
  const label = window.prompt(`Label for this ${kind}:`, file.name.replace(/\.[^.]+$/, "")) || file.name;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("kind", kind);
  fd.append("label", label);
  fd.append("is_default", "true");
  try {
    const created = await qApi("/branding", { method: "POST", body: fd });
    const brRes = await qApi("/branding");
    updateBrandingState(brRes.assets || []);
    if (qState.inputs) {
      setNestedValue(qState.inputs, targetField, created.id);
      syncFormInputsFromState();
      scheduleRecalc();
    }
    toast(`Uploaded ${kind}: ${created.label}`);
  } catch (err) {
    toast(`Upload failed: ${err.message}`, true);
  } finally {
    fileInput.value = "";
  }
}

function populatePresetDropdowns() {
  const fill = (selId, items, label) => {
    const sel = $(selId);
    if (!sel) return;
    sel.innerHTML = `<option value="">${esc(label)}</option>` + items.map((i) => `<option value="${esc(i.id)}">${esc(i.name)}</option>`).join("");
  };
  fill("#mfqMaterialPresetSel", qState.masterData.materials || [], "-- Auto-fill Material Master --");
  fill("#mfqOpPresetSel", qState.masterData.operations || [], "+ Add from Operation Master");
  fill("#mfqTransportPresetSel", qState.masterData.transport_presets || [], "-- Transport Preset --");
  fill("#mfqPackingPresetSel", qState.masterData.packing_presets || [], "-- Packing Preset --");
  fill("#mfqOverheadPresetSel", qState.masterData.overheads || [], "-- Overhead Preset --");
}

// ── Load Starter / Prefill / Saved Record ─────────────────────────────────────
async function loadStarter(formatId = "format_01", preset = "blank", openBuilder = true) {
  const res = await qApi(`/templates/${encodeURIComponent(formatId)}/starter?preset=${encodeURIComponent(preset)}`);
  qState.activeFormatId = formatId;
  qState.editingId = null;
  qState.editingQuoteNumber = null;
  qState.revisions = [];
  qState.inputs = res.inputs;
  qState.result = res.result;
  renderBuilderAll();
  if (openBuilder) switchView("builder");
}

async function prefillFromActiveDrawing(openBuilder = true) {
  const proj = qState.ctx.getProject?.();
  if (!proj) {
    toast("No active drawing loaded.", true);
    return;
  }
  const fmtId = qState.activeFormatId || "format_01";
  try {
    const res = await qApi(`/project-prefill/${encodeURIComponent(proj.id)}?format_id=${encodeURIComponent(fmtId)}`);
    qState.lastPrefilledProjectId = proj.id;
    qState.activeFormatId = res.format_id || fmtId;
    qState.editingId = null;
    qState.editingQuoteNumber = null;
    qState.revisions = [];
    qState.inputs = res.inputs;
    qState.result = res.result;
    renderBuilderAll();
    const s = res.extracted_summary || {};
    const parts = [
      s.part_number ? `Part #: ${s.part_number}` : null,
      s.material ? `Material: ${s.material}` : null,
      s.max_diameter_mm ? `OD: Ø${s.max_diameter_mm} mm` : null,
      s.overall_length_mm ? `Len: ${s.overall_length_mm} mm` : null,
      s.finish_weight_kg ? `Wt: ${s.finish_weight_kg} kg` : null,
    ].filter(Boolean);
    if ($("#mfqContextHint") && parts.length) {
      $("#mfqContextHint").textContent = `Extracted from ${proj.drawing_name} — ${parts.join(" | ")}`;
    }
    if (openBuilder) {
      switchView("builder");
      toast(`Auto-filled from drawing "${proj.drawing_name}"`);
    }
  } catch (err) {
    toast(`Drawing prefill failed: ${err.message}`, true);
  }
}

async function openSavedQuotation(qid) {
  try {
    const rec = await qApi(`/records/${encodeURIComponent(qid)}`);
    qState.activeFormatId = rec.format_id;
    qState.editingId = rec.id;
    qState.editingQuoteNumber = rec.quote_number;
    qState.inputs = rec.inputs;
    qState.result = rec.result;
    qState.revisions = rec.revisions || [];
    renderBuilderAll();
    switchView("builder");
  } catch (err) {
    toast(`Could not load quotation: ${err.message}`, true);
  }
}

const DYNAMIC_FORMAT_SCHEMAS = {
  format_02: {
    title: "OEM Tier-1 Cost Breakdown Sheet (CBD)",
    sections: [
      {
        title: "1. Part & OEM Program Details",
        subtitle: "Tier-1 CBD Header",
        cols: 2,
        fields: [
          { path: "header.part_name", label: "Part Name", type: "text", placeholder: "e.g. Lower Control Arm Bracket" },
          { path: "header.part_number", label: "Part Number", type: "text", placeholder: "e.g. LCAB-4420-T1" },
          { path: "header.customer_name", label: "OEM / Customer", type: "text", placeholder: "e.g. Tata / Maruti OEM" },
          { path: "header.supplier_name", label: "Supplier Name", type: "text" },
          { path: "header.volume_annum", label: "Annual Volume (EAU)", type: "number", step: "1" },
          { path: "header.sop", label: "SOP / Milestone", type: "text" },
          { path: "header.quotation_date", label: "Quotation Date", type: "text" },
          { path: "header.notes", label: "CBD Notes", type: "text" },
        ],
      },
      {
        title: "A. Direct Raw Material & Scrap Recovery",
        subtitle: "Blank yield",
        cols: 3,
        fields: [
          { path: "material.rm_spec_grade", label: "RM Grade / Spec", type: "text" },
          { path: "material.gross_blank_weight_kg", label: "Gross Blank Wt (kg)", type: "number", step: "0.001" },
          { path: "material.net_part_weight_kg", label: "Net Finish Wt (kg)", type: "number", step: "0.001" },
          { path: "material.rm_rate_per_kg", label: "RM Rate / kg (Rs)", type: "number", step: "0.5" },
          { path: "material.scrap_recovery_rate_per_kg", label: "Scrap Credit / kg (Rs)", type: "number", step: "0.5" },
          { path: "material.scrap_realization_pct", label: "Scrap Realization (%)", type: "number", step: "1" },
        ],
      },
      {
        title: "B. Conversion / Press & Welding Operations",
        subtitle: "Cycle & Crew MHR",
        tableKey: "operations",
        addDefaults: { op_no: "OP50", description: "Secondary Operation", machine_tonnage: "Press / CNC", crew_size: 1, cycle_time_sec: 20, mhr: 500, operator_rate_hr: 140 },
        columns: [
          { key: "op_no", label: "Op #", type: "text", width: "68px" },
          { key: "description", label: "Description", type: "text" },
          { key: "machine_tonnage", label: "Machine / Cell", type: "text" },
          { key: "crew_size", label: "Crew", type: "number", step: "1", width: "58px" },
          { key: "cycle_time_sec", label: "C/T (s)", type: "number", step: "1", width: "68px" },
          { key: "mhr", label: "MHR (Rs)", type: "number", step: "10", width: "78px" },
        ],
      },
      {
        title: "C. Bought-Out Hardware & Child Parts (BIP)",
        subtitle: "Sub-tier items",
        tableKey: "bought_out",
        addDefaults: { item_name: "Fastener / Bush", supplier: "Tier-2", qty: 1, unit_price: 5.0 },
        columns: [
          { key: "item_name", label: "Component", type: "text" },
          { key: "supplier", label: "Supplier", type: "text" },
          { key: "qty", label: "Qty", type: "number", step: "1", width: "68px" },
          { key: "unit_price", label: "Unit Price (Rs)", type: "number", step: "0.1", width: "92px" },
        ],
      },
      {
        title: "D. Tooling & Fixture CapEx",
        subtitle: "Amortization",
        cols: 2,
        fields: [
          { path: "overheads.amortization_volume", label: "Amortization Life Volume", type: "number", step: "1000" },
          { path: "overheads.amortize_tooling", label: "Include Tooling Amortization in Piece Price", type: "checkbox" },
        ],
        tableKey: "tooling",
        addDefaults: { tool_name: "Checking Fixture / Die", cavities: "1-Out", tool_life_parts: 150000, owner: "OEM Customer", total_cost: 120000 },
        columns: [
          { key: "tool_name", label: "Tool / Fixture", type: "text" },
          { key: "cavities", label: "Cavities", type: "text", width: "74px" },
          { key: "tool_life_parts", label: "Life", type: "number", step: "10000", width: "90px" },
          { key: "owner", label: "Owner", type: "text", width: "105px" },
          { key: "total_cost", label: "CapEx (Rs)", type: "number", step: "1000", width: "105px" },
        ],
      },
      {
        title: "E. Overheads, SG&A, Margin & Freight",
        subtitle: "Commercial",
        cols: 3,
        fields: [
          { path: "overheads.rejection_pct", label: "Rejection (%)", type: "number", step: "0.1" },
          { path: "overheads.plant_oh_pct", label: "Plant OH (% on B)", type: "number", step: "0.5" },
          { path: "overheads.sga_pct", label: "SG&A (%)", type: "number", step: "0.5" },
          { path: "overheads.profit_pct", label: "Profit Margin (%)", type: "number", step: "0.5" },
          { path: "overheads.packaging_cost_pc", label: "Packaging / pc (Rs)", type: "number", step: "0.5" },
          { path: "overheads.freight_cost_pc", label: "Freight / pc (Rs)", type: "number", step: "0.5" },
        ],
      },
    ],
  },
  format_03: {
    title: "Sheet Metal Laser Cutting, Bending & Fabrication",
    sections: [
      {
        title: "1. Sheet Metal Part & Batch Details",
        subtitle: "Job-Shop Header",
        cols: 2,
        fields: [
          { path: "header.part_name", label: "Part Name", type: "text" },
          { path: "header.part_number", label: "Part Number", type: "text" },
          { path: "header.customer_name", label: "Customer", type: "text" },
          { path: "header.supplier_name", label: "Fabricator", type: "text" },
          { path: "header.batch_qty", label: "Order Batch Qty (pcs)", type: "number", step: "1" },
          { path: "header.volume_annum", label: "Annual Volume", type: "number", step: "100" },
          { path: "header.sop", label: "Lead Time", type: "text" },
          { path: "header.notes", label: "Notes / Spec", type: "text" },
        ],
      },
      {
        title: "A. Sheet Gauge & Nesting Yield",
        subtitle: "Blank & Scrap",
        cols: 3,
        fields: [
          { path: "sheet.material_grade", label: "Sheet Grade", type: "text" },
          { path: "sheet.thickness_mm", label: "Thickness (mm)", type: "number", step: "0.1" },
          { path: "sheet.density_g_cm3", label: "Density (g/cm3)", type: "number", step: "0.01" },
          { path: "sheet.blank_len_mm", label: "Blank Length (mm)", type: "number", step: "1" },
          { path: "sheet.blank_wid_mm", label: "Blank Width (mm)", type: "number", step: "1" },
          { path: "sheet.nesting_utilization_pct", label: "Nesting Util (%)", type: "number", step: "1" },
          { path: "sheet.sheet_rate_per_kg", label: "Sheet Rate / kg (Rs)", type: "number", step: "1" },
          { path: "sheet.scrap_rate_per_kg", label: "Scrap Credit / kg (Rs)", type: "number", step: "1" },
        ],
      },
      {
        title: "B. Fiber Laser Profiling & Assist Gas",
        subtitle: "Cut length & pierces",
        cols: 3,
        fields: [
          { path: "laser.laser_power_kw", label: "Laser Power", type: "text" },
          { path: "laser.cut_perimeter_m", label: "Cut Perimeter (m)", type: "number", step: "0.05" },
          { path: "laser.cut_speed_m_per_min", label: "Cut Speed (m/min)", type: "number", step: "0.2" },
          { path: "laser.pierce_count", label: "Pierce Holes", type: "number", step: "1" },
          { path: "laser.pierce_sec_each", label: "Pierce Time / hole (s)", type: "number", step: "0.1" },
          { path: "laser.laser_mhr", label: "Laser MHR (Rs/hr)", type: "number", step: "50" },
          { path: "laser.assist_gas_type", label: "Assist Gas", type: "text" },
          { path: "laser.gas_cost_per_hr", label: "Gas Cost / hr (Rs)", type: "number", step: "20" },
        ],
      },
      {
        title: "C. Bending, Welding, Finishing & Hardware",
        subtitle: "Secondary fab",
        cols: 3,
        fields: [
          { path: "fabrication.bend_count", label: "CNC Bends Count", type: "number", step: "1" },
          { path: "fabrication.cost_per_bend", label: "Cost / Bend (Rs)", type: "number", step: "0.5" },
          { path: "fabrication.weld_length_cm", label: "Weld Length (cm)", type: "number", step: "1" },
          { path: "fabrication.weld_cost_per_cm", label: "Weld Cost / cm (Rs)", type: "number", step: "0.5" },
          { path: "fabrication.surface_finish_name", label: "Coating / Finish", type: "text" },
          { path: "fabrication.surface_finish_cost_pc", label: "Finish Cost / pc (Rs)", type: "number", step: "1" },
        ],
        tableKey: "fabrication.hardware_items",
        addDefaults: { item_name: "PEM Clinch Nut", qty: 2, unit_price: 5.0 },
        columns: [
          { key: "item_name", label: "Hardware / PEM Item", type: "text" },
          { key: "qty", label: "Qty", type: "number", step: "1", width: "75px" },
          { key: "unit_price", label: "Unit Price (Rs)", type: "number", step: "0.5", width: "100px" },
        ],
      },
      {
        title: "D. Batch Setup, Packaging & Margin",
        subtitle: "Commercial",
        cols: 3,
        fields: [
          { path: "commercial.setup_programming_cost", label: "CAM Setup / Lot (Rs)", type: "number", step: "100" },
          { path: "commercial.packaging_pc", label: "Packaging / pc (Rs)", type: "number", step: "1" },
          { path: "commercial.freight_pc", label: "Freight / pc (Rs)", type: "number", step: "1" },
          { path: "commercial.rejection_pct", label: "Rejection (%)", type: "number", step: "0.1" },
          { path: "commercial.profit_pct", label: "Profit Margin (%)", type: "number", step: "0.5" },
        ],
      },
    ],
  },
  format_04: {
    title: "Die Casting (HPDC) / Forging + Finish CNC",
    sections: [
      {
        title: "1. Casting / Forging Program Details",
        subtitle: "Foundry Header",
        cols: 2,
        fields: [
          { path: "header.part_name", label: "Part Name", type: "text" },
          { path: "header.part_number", label: "Part Number", type: "text" },
          { path: "header.process_route", label: "Process Route", type: "text" },
          { path: "header.customer_name", label: "OEM / Customer", type: "text" },
          { path: "header.supplier_name", label: "Foundry / Supplier", type: "text" },
          { path: "header.volume_annum", label: "Annual Volume", type: "number", step: "500" },
        ],
      },
      {
        title: "A. Alloy / Billet Melt & Runner Yield",
        subtitle: "Shot weight",
        cols: 3,
        fields: [
          { path: "alloy.alloy_grade", label: "Alloy / Billet Grade", type: "text" },
          { path: "alloy.net_casting_weight_kg", label: "Net Part Wt (kg)", type: "number", step: "0.01" },
          { path: "alloy.runner_overflow_pct", label: "Runner / Flash (%)", type: "number", step: "1" },
          { path: "alloy.melt_loss_pct", label: "Melting Loss (%)", type: "number", step: "0.5" },
          { path: "alloy.alloy_rate_per_kg", label: "Alloy Rate / kg (Rs)", type: "number", step: "1" },
          { path: "alloy.runner_recovery_per_kg", label: "Remelt Credit / kg (Rs)", type: "number", step: "1" },
        ],
      },
      {
        title: "B. Casting / Forging Shot Cycle",
        subtitle: "Press tonnage & cavities",
        cols: 3,
        fields: [
          { path: "casting.machine_tonnage", label: "Press / HPDC Machine", type: "text" },
          { path: "casting.cavities", label: "Die Cavities", type: "number", step: "1" },
          { path: "casting.shot_cycle_sec", label: "Shot Cycle (sec)", type: "number", step: "1" },
          { path: "casting.machine_mhr", label: "Machine MHR (Rs/hr)", type: "number", step: "25" },
          { path: "casting.furnace_holding_cost_pc", label: "Melting Energy / pc (Rs)", type: "number", step: "0.5" },
          { path: "casting.casting_rejection_pct", label: "Foundry Scrap (%)", type: "number", step: "0.5" },
        ],
      },
      {
        title: "C. Trimming, Heat Treat & Finish CNC Stages",
        subtitle: "Post-casting",
        tableKey: "secondary_ops",
        addDefaults: { stage_name: "CNC Machining / Test", machine: "VMC", cost_pc: 25.0 },
        columns: [
          { key: "stage_name", label: "Stage Description", type: "text" },
          { key: "machine", label: "Equipment", type: "text" },
          { key: "cost_pc", label: "Cost / pc (Rs)", type: "number", step: "0.5", width: "105px" },
        ],
      },
      {
        title: "D. Die Tooling NRE & Commercial Margins",
        subtitle: "H13 Tooling",
        cols: 3,
        fields: [
          { path: "tooling_commercial.die_mold_cost", label: "Die / Mold NRE (Rs)", type: "number", step: "5000" },
          { path: "tooling_commercial.trim_die_cost", label: "Trim Die NRE (Rs)", type: "number", step: "1000" },
          { path: "tooling_commercial.cnc_fixture_cost", label: "CNC Fixture NRE (Rs)", type: "number", step: "1000" },
          { path: "tooling_commercial.amortization_qty", label: "Amortization Qty", type: "number", step: "5000" },
          { path: "tooling_commercial.overhead_pct", label: "Factory OH (%)", type: "number", step: "0.5" },
          { path: "tooling_commercial.profit_pct", label: "Profit Margin (%)", type: "number", step: "0.5" },
          { path: "tooling_commercial.packing_freight_pc", label: "Pack & Freight / pc (Rs)", type: "number", step: "1" },
          { path: "tooling_commercial.amortize_tooling", label: "Amortize Die NRE in Piece Price", type: "checkbox" },
        ],
      },
    ],
  },
  format_05: {
    title: "Commercial Multi-Tier Volume-Break RFQ (MOQ Matrix)",
    sections: [
      {
        title: "1. Commercial Terms & Part Reference",
        subtitle: "RFQ Header",
        cols: 2,
        fields: [
          { path: "header.part_name", label: "Part Name", type: "text" },
          { path: "header.part_number", label: "Part Number", type: "text" },
          { path: "header.material_spec", label: "Material Spec", type: "text" },
          { path: "header.customer_name", label: "Customer", type: "text" },
          { path: "header.incoterms", label: "Incoterms", type: "text" },
          { path: "header.payment_terms", label: "Payment Terms", type: "text" },
          { path: "header.lead_time_weeks", label: "Standard Lead Time", type: "text" },
          { path: "header.validity_days", label: "Quote Validity (Days)", type: "number", step: "5" },
        ],
      },
      {
        title: "A. 1-pc Recurring Cost Baseline",
        subtitle: "Base unit rates",
        cols: 3,
        fields: [
          { path: "baseline.material_cost_pc", label: "Material / pc (Rs)", type: "number", step: "1" },
          { path: "baseline.cnc_machining_pc", label: "CNC Machining / pc (Rs)", type: "number", step: "1" },
          { path: "baseline.surface_treatment_pc", label: "Surface Treat / pc (Rs)", type: "number", step: "1" },
          { path: "baseline.inspection_qa_pc", label: "Inspection & QA / pc (Rs)", type: "number", step: "0.5" },
          { path: "baseline.packaging_freight_pc", label: "Pack & Freight / pc (Rs)", type: "number", step: "0.5" },
          { path: "baseline.margin_pct", label: "Target Margin (%)", type: "number", step: "0.5" },
        ],
      },
      {
        title: "B. One-Time NRE & Setup Charges",
        subtitle: "Amortized or Upfront",
        cols: 2,
        fields: [
          { path: "nre.cam_programming_cost", label: "CAM Programming (Rs)", type: "number", step: "500" },
          { path: "nre.custom_fixture_cost", label: "Custom Fixturing (Rs)", type: "number", step: "500" },
          { path: "nre.fai_documentation_cost", label: "FAI / PPAP Package (Rs)", type: "number", step: "500" },
          { path: "nre.amortize_nre_into_tiers", label: "Amortize NRE Setup into Unit Tiers", type: "checkbox" },
        ],
      },
      {
        title: "C. Quantity Break Pricing Tiers (MOQ Matrix)",
        subtitle: "Multi-volume pricing",
        tableKey: "tiers",
        addDefaults: { tier_label: "Volume Tier", moq_qty: 2000, volume_discount_pct: 14, batch_efficiency_pct: 18, lead_time_weeks: "4 Weeks", is_primary: false },
        columns: [
          { key: "tier_label", label: "Tier Label", type: "text" },
          { key: "moq_qty", label: "MOQ Qty", type: "number", step: "10", width: "80px" },
          { key: "volume_discount_pct", label: "Disc %", type: "number", step: "1", width: "68px" },
          { key: "batch_efficiency_pct", label: "Batch Eff %", type: "number", step: "1", width: "76px" },
          { key: "lead_time_weeks", label: "Lead Time", type: "text", width: "92px" },
        ],
      },
    ],
  },
};

function getByPath(obj, path) {
  return String(path).split(".").reduce((acc, k) => (acc == null ? undefined : acc[k]), obj);
}

function setByPath(obj, path, val) {
  const parts = String(path).split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = val;
}

function renderDynamicFormatForm() {
  const dynPane = $("#mfqDynamicFormPane");
  const f1Pane = $("#mfqFormat01Pane");
  const secTabs = $("#mfqFormSecTabs");
  const fmtId = qState.activeFormatId || "format_01";
  const isF1 = fmtId === "format_01";

  if (f1Pane) f1Pane.hidden = !isF1;
  if (secTabs) secTabs.hidden = !isF1;
  if (!dynPane) return;
  if (isF1) {
    dynPane.hidden = true;
    dynPane.innerHTML = "";
    return;
  }

  dynPane.hidden = false;
  const schema = DYNAMIC_FORMAT_SCHEMAS[fmtId];
  if (!schema || !qState.inputs) return;

  dynPane.innerHTML = schema.sections
    .map((sec, sIdx) => {
      const gridCls = sec.cols === 2 ? "mfq-grid-2" : "mfq-grid-3";
      const fieldsHtml = (sec.fields || [])
        .map((f) => {
          const val = getByPath(qState.inputs, f.path);
          if (f.type === "checkbox") {
            return `
              <div style="grid-column:span 2;display:flex;align-items:center;padding-top:6px">
                <label style="display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:600;cursor:pointer">
                  <input type="checkbox" data-df-bool="${esc(f.path)}" ${val ? "checked" : ""}/>
                  ${esc(f.label)}
                </label>
              </div>`;
          }
          const numAttrs = f.type === "number" ? `min="0" step="${esc(f.step || "0.01")}"` : "";
          return `
            <div>
              <label class="mfq-lbl">${esc(f.label)}</label>
              <input type="${f.type}" class="inp sm" ${numAttrs} data-df-path="${esc(f.path)}" value="${esc(val ?? "")}" placeholder="${esc(f.placeholder || "")}"/>
            </div>`;
        })
        .join("");

      let tableHtml = "";
      if (sec.tableKey) {
        const rows = getByPath(qState.inputs, sec.tableKey) || [];
        const headers = sec.columns.map((c) => `<th>${esc(c.label)}</th>`).join("") + `<th style="width:34px"></th>`;
        const bodyRows = rows
          .map(
            (r, rIdx) => `
            <tr>
              ${sec.columns
                .map((c) => {
                  const style = c.width ? `style="width:${c.width};min-width:${c.width}"` : "";
                  const numAttrs = c.type === "number" ? `min="0" step="${esc(c.step || "0.01")}"` : "";
                  return `<td><input type="${c.type}" class="inp sm" ${numAttrs} ${style} data-df-tkey="${esc(sec.tableKey)}" data-df-ridx="${rIdx}" data-df-col="${esc(c.key)}" value="${esc(r[c.key] ?? "")}"/></td>`;
                })
                .join("")}
              <td><button type="button" class="btn sm mfq-del-btn" data-df-del="${esc(sec.tableKey)}:${rIdx}" title="Remove row">&times;</button></td>
            </tr>`
          )
          .join("");
        tableHtml = `
          <div style="margin-top:10px">
            <div class="row" style="justify-content:flex-end;margin-bottom:6px">
              <button type="button" class="btn sm primary" data-df-add="${sIdx}">+ Add Row</button>
            </div>
            <div class="tbl-wrap">
              <table class="tbl mfq-df-table">
                <thead><tr>${headers}</tr></thead>
                <tbody>${bodyRows || `<tr><td colspan="${sec.columns.length + 1}" class="hint" style="text-align:center">No rows — click + Add Row</td></tr>`}</tbody>
              </table>
            </div>
          </div>`;
      }

      return `
        <div class="card mfq-section-card">
          <div class="mfq-sec-head">
            <h4>${esc(sec.title)}</h4>
            <span class="hint">${esc(sec.subtitle || "")}</span>
          </div>
          ${fieldsHtml ? `<div class="${gridCls}">${fieldsHtml}</div>` : ""}
          ${tableHtml}
        </div>`;
    })
    .join("");

  $$("[data-df-path]", dynPane).forEach((inp) => {
    inp.addEventListener("focus", () => pushUndoSnapshot());
    inp.addEventListener("input", () => {
      const val = inp.type === "number" ? (inp.value === "" ? 0 : Number(inp.value)) : inp.value;
      setByPath(qState.inputs, inp.dataset.dfPath, val);
      scheduleRecalc();
    });
  });

  $$("[data-df-bool]", dynPane).forEach((chk) => {
    chk.addEventListener("change", () => {
      pushUndoSnapshot();
      setByPath(qState.inputs, chk.dataset.dfBool, Boolean(chk.checked));
      scheduleRecalc();
    });
  });

  $$("[data-df-col]", dynPane).forEach((inp) => {
    inp.addEventListener("focus", () => pushUndoSnapshot());
    inp.addEventListener("input", () => {
      const arr = getByPath(qState.inputs, inp.dataset.dfTkey);
      const rIdx = Number(inp.dataset.dfRidx);
      const col = inp.dataset.dfCol;
      if (!arr || !arr[rIdx]) return;
      arr[rIdx][col] = inp.type === "number" ? Number(inp.value || 0) : inp.value;
      scheduleRecalc();
    });
  });

  $$("[data-df-add]", dynPane).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sec = schema.sections[Number(btn.dataset.dfAdd)];
      if (!sec || !sec.tableKey) return;
      pushUndoSnapshot();
      let arr = getByPath(qState.inputs, sec.tableKey);
      if (!Array.isArray(arr)) {
        arr = [];
        setByPath(qState.inputs, sec.tableKey, arr);
      }
      arr.push({ id: `r_${Date.now()}`, ...structuredClone(sec.addDefaults || {}) });
      renderDynamicFormatForm();
      scheduleRecalc();
    });
  });

  $$("[data-df-del]", dynPane).forEach((btn) => {
    btn.addEventListener("click", () => {
      const [tkey, idxStr] = btn.dataset.dfDel.split(":");
      const arr = getByPath(qState.inputs, tkey);
      if (!Array.isArray(arr)) return;
      pushUndoSnapshot();
      arr.splice(Number(idxStr), 1);
      renderDynamicFormatForm();
      scheduleRecalc();
    });
  });
}

// ── Builder Form Rendering & Live Calculation ─────────────────────────────────
function renderBuilderAll() {
  if (!qState.inputs) return;
  const fmtId = qState.activeFormatId || "format_01";
  const fmtMeta = qState.templates.find((t) => t.format_id === fmtId);
  if ($("#mfqActiveFormatBadge")) {
    $("#mfqActiveFormatBadge").textContent = fmtMeta ? `${fmtMeta.code}: ${fmtMeta.short_name}` : "Format 01: GUIC";
  }
  if ($("#mfqFormatSelect") && fmtId) {
    $("#mfqFormatSelect").value = fmtId;
  }
  if ($("#mfqPreviewTitle")) {
    const code = fmtMeta ? fmtMeta.code.toUpperCase() : "FORMAT 01";
    $("#mfqPreviewTitle").textContent = `LIVE WORKSHEET PREVIEW — ${code}`;
  }
  if (fmtId === "format_01") {
    if (!Array.isArray(qState.inputs.custom_sections)) qState.inputs.custom_sections = [];
    renderDynamicFormatForm();
    syncFormInputsFromState();
    renderOperationsForm();
    renderPackingItemsForm();
    renderCustomSectionsTabs();
    renderCustomSectionsForm();
    setActiveSecTab(qState.activeSecTab);
  } else {
    renderDynamicFormatForm();
  }
  renderPreviewSheet();
  updateBuilderBadges();
}

function pushUndoSnapshot() {
  if (!qState.inputs) return;
  const snap = JSON.stringify(qState.inputs);
  if (qState.undoStack[qState.undoStack.length - 1] === snap) return;
  qState.undoStack.push(snap);
  if (qState.undoStack.length > 30) qState.undoStack.shift();
  qState.redoStack = [];
  syncUndoButtons();
}

function doUndo() {
  if (!qState.undoStack.length || !qState.inputs) return;
  qState.redoStack.push(JSON.stringify(qState.inputs));
  qState.inputs = JSON.parse(qState.undoStack.pop());
  syncUndoButtons();
  renderBuilderAll();
  scheduleRecalc();
}

function doRedo() {
  if (!qState.redoStack.length || !qState.inputs) return;
  qState.undoStack.push(JSON.stringify(qState.inputs));
  qState.inputs = JSON.parse(qState.redoStack.pop());
  syncUndoButtons();
  renderBuilderAll();
  scheduleRecalc();
}

function syncUndoButtons() {
  if ($("#mfqUndoBtn")) $("#mfqUndoBtn").disabled = qState.undoStack.length === 0;
  if ($("#mfqRedoBtn")) $("#mfqRedoBtn").disabled = qState.redoStack.length === 0;
}

function updateBuilderBadges() {
  const badge = $("#mfqEditingBadge");
  const dupBtn = $("#mfqDuplicateCurrentBtn");
  const copyBtn = $("#mfqCopyQuoteBtn");
  if (badge) {
    badge.textContent = qState.editingQuoteNumber ? `${qState.editingQuoteNumber} (Saved)` : "Unsaved New Quotation";
    badge.className = `badge ${qState.editingQuoteNumber ? "ok" : ""}`;
  }
  if (dupBtn) dupBtn.hidden = !qState.editingId;
  if (copyBtn) copyBtn.hidden = !qState.editingQuoteNumber;
  syncUndoButtons();

  const revWrap = $("#mfqRevisionTrail");
  if (revWrap) {
    if (qState.revisions && qState.revisions.length) {
      revWrap.hidden = false;
      revWrap.innerHTML =
        `<div style="font-size:11.5px;font-weight:700;margin-bottom:4px">Revision History (${qState.revisions.length})</div>` +
        qState.revisions
          .map(
            (r) =>
              `<div style="font-size:11px;color:var(--mut);padding:2px 0">v${r.version} &middot; ${esc(r.change_summary)} &middot; ${esc((r.created_at || "").slice(0, 16).replace("T", " "))}</div>`
          )
          .join("");
    } else {
      revWrap.hidden = true;
      revWrap.innerHTML = "";
    }
  }
}

function syncFormInputsFromState() {
  $$("[data-f1]").forEach((el) => {
    const val = getNestedValue(qState.inputs, el.dataset.f1);
    el.value = val === null || val === undefined ? "" : val;
  });
  $$("[data-f1-bool]").forEach((el) => {
    el.checked = Boolean(getNestedValue(qState.inputs, el.dataset.f1Bool));
  });
}

function renderOperationsForm() {
  const wrap = $("#mfqOpsList");
  if (!wrap || !qState.inputs) return;
  const machines = qState.masterData.machines || [];
  const ops = qState.inputs.operations || [];

  wrap.innerHTML = ops
    .map((op, idx) => {
      const isTimed = op.mode !== "fixed";
      const macOpts = machines
        .map((m) => `<option value="${esc(m.name)}" ${m.name === op.machine ? "selected" : ""}>${esc(m.name)}</option>`)
        .join("");
      const hasCurrentMac = machines.some((m) => m.name === op.machine);
      const extraOpt = !hasCurrentMac && op.machine ? `<option value="${esc(op.machine)}" selected>${esc(op.machine)}</option>` : "";
      return `
        <div class="mfq-op-row" data-op-idx="${idx}">
          <div class="mfq-op-top">
            <input type="text" class="inp sm" data-op-field="operation" value="${esc(op.operation)}" placeholder="Op #" title="Operation code"/>
            <select class="inp sm" data-op-field="machine" title="Machine (auto-fills MHR)">
              ${macOpts}${extraOpt}
            </select>
            <input type="number" class="inp sm" data-op-field="mhr" value="${op.mhr ?? ""}" placeholder="MHR" min="0" step="1" title="Machine Hour Rate (Rs/hr)"/>
            <select class="inp sm" data-op-field="mode" title="Calculation mode">
              <option value="timed" ${isTimed ? "selected" : ""}>Timed (C/T)</option>
              <option value="fixed" ${!isTimed ? "selected" : ""}>Fixed / O/S</option>
            </select>
            <div class="row" style="gap:3px">
              <button type="button" class="btn sm" data-op-up="${idx}" title="Move up" ${idx === 0 ? "disabled" : ""} style="padding:3px 6px">&#9650;</button>
              <button type="button" class="btn sm" data-op-dn="${idx}" title="Move down" ${idx === ops.length - 1 ? "disabled" : ""} style="padding:3px 6px">&#9660;</button>
              <button type="button" class="btn sm mfq-del-btn" data-op-del="${idx}" title="Remove operation">&times;</button>
            </div>
          </div>
          <div class="mfq-op-bot">
            <input type="text" class="inp sm" data-op-field="process_description" value="${esc(op.process_description)}" placeholder="Process description" style="flex:2"/>
            ${
              isTimed
                ? `<input type="number" class="inp sm" data-op-field="nett_ct_secs" value="${op.nett_ct_secs ?? 0}" placeholder="Nett C/T (s)" min="0" step="1" title="Nett Cycle Time (secs)"/>
                   <input type="number" class="inp sm" data-op-field="et_ratio_pct" value="${op.et_ratio_pct ?? 50}" placeholder="ET %" min="0" step="1" title="ET Ratio (%)"/>`
                : `<input type="number" class="inp sm" data-op-field="manual_cost_pc" value="${op.manual_cost_pc ?? 0}" placeholder="Cost/pc (Rs)" min="0" step="0.01" title="Fixed Cost/pc (Rs)"/>`
            }
          </div>
        </div>
      `;
    })
    .join("");

  $$("[data-op-idx]", wrap).forEach((row) => {
    const idx = Number(row.dataset.opIdx);
    $$("[data-op-field]", row).forEach((inp) => {
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => {
        const field = inp.dataset.opField;
        const target = qState.inputs.operations[idx];
        if (!target) return;
        if (field === "machine") {
          target.machine = inp.value;
          const mItem = machines.find((m) => m.name === inp.value);
          if (mItem) {
            target.mhr = mItem.data?.mhr ?? null;
            target.mode = mItem.data?.mode || target.mode;
            if (target.mode === "timed" && target.et_ratio_pct == null) {
              target.et_ratio_pct = mItem.data?.default_et_pct ?? 50;
            }
            renderOperationsForm();
          }
        } else if (field === "mode") {
          target.mode = inp.value;
          if (target.mode === "timed") {
            target.nett_ct_secs = target.nett_ct_secs ?? 300;
            target.et_ratio_pct = target.et_ratio_pct ?? 50;
          } else {
            target.manual_cost_pc = target.manual_cost_pc ?? 0;
          }
          renderOperationsForm();
        } else if (["mhr", "nett_ct_secs", "et_ratio_pct", "manual_cost_pc"].includes(field)) {
          target[field] = inp.value === "" ? null : Number(inp.value);
        } else {
          target[field] = inp.value;
        }
        scheduleRecalc();
      });
    });
    row.querySelector("[data-op-up]")?.addEventListener("click", () => {
      if (idx <= 0) return;
      pushUndoSnapshot();
      const arr = qState.inputs.operations;
      [arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]];
      renderOperationsForm();
      scheduleRecalc();
    });
    row.querySelector("[data-op-dn]")?.addEventListener("click", () => {
      const arr = qState.inputs.operations;
      if (idx >= arr.length - 1) return;
      pushUndoSnapshot();
      [arr[idx + 1], arr[idx]] = [arr[idx], arr[idx + 1]];
      renderOperationsForm();
      scheduleRecalc();
    });
    row.querySelector("[data-op-del]")?.addEventListener("click", () => {
      pushUndoSnapshot();
      qState.inputs.operations.splice(idx, 1);
      renderOperationsForm();
      scheduleRecalc();
    });
  });
}

function renderPackingItemsForm() {
  const wrap = $("#mfqPackingItemsList");
  if (!wrap || !qState.inputs) return;
  const items = qState.inputs.packing.packing_items || [];
  wrap.innerHTML = items
    .map(
      (it, idx) => `
      <div class="mfq-pack-row" data-pk-idx="${idx}">
        <input type="text" class="inp sm" data-pk-field="item_name" value="${esc(it.item_name)}" placeholder="Item name" style="flex:2"/>
        <input type="number" class="inp sm" data-pk-field="price_pc" value="${it.price_pc ?? 0}" min="0" step="0.01" placeholder="Price/pc" title="Price/pc (Rs)"/>
        <input type="number" class="inp sm" data-pk-field="qty" value="${it.qty ?? 1}" min="0" step="1" placeholder="Qty" title="Quantity"/>
        <button type="button" class="btn sm mfq-del-btn" data-pk-del="${idx}" title="Remove item">&times;</button>
      </div>
    `
    )
    .join("");

  $$("[data-pk-idx]", wrap).forEach((row) => {
    const idx = Number(row.dataset.pkIdx);
    $$("[data-pk-field]", row).forEach((inp) => {
      inp.addEventListener("input", () => {
        const f = inp.dataset.pkField;
        const item = qState.inputs.packing.packing_items[idx];
        if (!item) return;
        item[f] = f === "item_name" ? inp.value : Number(inp.value || 0);
        scheduleRecalc();
      });
    });
    row.querySelector("[data-pk-del]")?.addEventListener("click", () => {
      qState.inputs.packing.packing_items.splice(idx, 1);
      renderPackingItemsForm();
      scheduleRecalc();
    });
  });
}

function setActiveSecTab(target) {
  const buttons = $$("#mfqFormSecTabs [data-sec-tab]");
  const valid = target && buttons.some((b) => b.dataset.secTab === target) ? target : "all";
  qState.activeSecTab = valid;
  buttons.forEach((b) => b.classList.toggle("primary", b.dataset.secTab === valid));
  $$("#mfqFormPane [data-mfq-sec]").forEach((card) => {
    card.hidden = valid !== "all" && card.dataset.mfqSec !== valid;
  });
}

function openNewSectionModal() {
  if (!qState.inputs) return;
  const modal = $("#mfqNewSecModal");
  const inp = $("#mfqNewSecTitleInp");
  qState.pendingSecPreset = "blank";
  $$("#mfqNewSecModal [data-csec-preset]").forEach((c) => c.classList.toggle("active", c.dataset.csecPreset === "blank"));
  if (inp) inp.value = "";
  if (modal) modal.hidden = false;
  setTimeout(() => inp?.focus(), 20);
}

function closeNewSectionModal() {
  const modal = $("#mfqNewSecModal");
  if (modal) modal.hidden = true;
}

function createCustomSectionFromModal() {
  if (!qState.inputs) return;
  if (!Array.isArray(qState.inputs.custom_sections)) qState.inputs.custom_sections = [];
  const preset = CUSTOM_SECTION_PRESETS[qState.pendingSecPreset] || CUSTOM_SECTION_PRESETS.blank;
  const rawTitle = ($("#mfqNewSecTitleInp")?.value || "").trim();
  const title = rawTitle || preset.title || `Section ${sectionCodeAt(qState.inputs.custom_sections.length)}`;
  pushUndoSnapshot();
  const idx = qState.inputs.custom_sections.length;
  qState.inputs.custom_sections.push({
    id: `csec_${Date.now()}`,
    code: "",
    title,
    items: (preset.items || []).map((it, i) => ({
      id: `cs_${Date.now()}_${i}`,
      description: it.description || "",
      calc_type: it.calc_type || "fixed_pc",
      rate: Number(it.rate || 0),
      qty: Number(it.qty ?? 1),
      notes: it.notes || "",
    })),
  });
  closeNewSectionModal();
  renderCustomSectionsTabs();
  renderCustomSectionsForm();
  setActiveSecTab(`custom_${idx}`);
  recalculateNow();
  toast(`Added section "${sectionCodeAt(idx)}. ${title}"`);
}

function renderCustomSectionsTabs() {
  const mount = $("#mfqCustomSecTabsMount");
  if (!mount || !qState.inputs) return;
  const secs = qState.inputs.custom_sections || [];
  mount.innerHTML = secs
    .map((sec, idx) => {
      const code = (sec.code || "").trim().toUpperCase() || sectionCodeAt(idx);
      const shortTitle = (sec.title || `Section ${code}`).trim();
      const label = shortTitle.length > 20 ? `${shortTitle.slice(0, 19)}…` : shortTitle;
      return `<button type="button" class="mfq-tab-link" data-sec-tab="custom_${idx}" title="${esc(code + ". " + shortTitle)}">${esc(code)}. ${esc(label)}</button>`;
    })
    .join("");
}

function renderCustomSectionsForm() {
  const wrap = $("#mfqCustomSectionsList");
  if (!wrap || !qState.inputs) return;
  const secs = qState.inputs.custom_sections || [];
  const calcSecs = qState.result?.custom_sections || [];

  wrap.innerHTML = secs
    .map((sec, sIdx) => {
      const code = (sec.code || "").trim().toUpperCase() || sectionCodeAt(sIdx);
      const cSec = calcSecs[sIdx] || {};
      const items = sec.items || [];
      const rowsHtml = items
        .map((it, iIdx) => {
          const ctype = it.calc_type || "fixed_pc";
          const needsQty = ctype === "rate_qty" || ctype === "lump_sum";
          const isPct = ctype === "pct_rm" || ctype === "pct_proc" || ctype === "pct_rm_proc";
          const ratePlaceholder = isPct ? "Percentage (%)" : ctype === "lump_sum" ? "Total Amount (Rs)" : "Rate (Rs)";
          const qtyPlaceholder = ctype === "lump_sum" ? "Div by Qty / Vol" : "Qty";
          const calcCost = cSec.items?.[iIdx]?.cost_pc ?? 0;
          const basisOpts = CUSTOM_BASIS_OPTIONS.map(
            ([val, lbl]) => `<option value="${val}" ${val === ctype ? "selected" : ""}>${esc(lbl)}</option>`
          ).join("");
          return `
            <div class="mfq-citem-row" data-csec-idx="${sIdx}" data-citem-idx="${iIdx}">
              <div class="mfq-citem-top">
                <input type="text" class="inp sm" data-citem-field="description" value="${esc(it.description)}" placeholder="Item / Particular description"/>
                <select class="inp sm" data-citem-field="calc_type" title="How cost/pc is calculated">${basisOpts}</select>
                <button type="button" class="btn sm mfq-del-btn" data-citem-del="${sIdx}:${iIdx}" title="Remove item">&times;</button>
              </div>
              <div class="mfq-citem-bot">
                <input type="number" class="inp sm" data-citem-field="rate" value="${it.rate ?? 0}" min="0" step="0.01" placeholder="${ratePlaceholder}" title="${ratePlaceholder}"/>
                ${
                  needsQty
                    ? `<input type="number" class="inp sm" data-citem-field="qty" value="${it.qty ?? 1}" min="0" step="0.01" placeholder="${qtyPlaceholder}" title="${qtyPlaceholder}"/>`
                    : `<span class="hint" style="font-size:11px;text-align:center">&mdash;</span>`
                }
                <input type="text" class="inp sm" data-citem-field="notes" value="${esc(it.notes)}" placeholder="Optional note / spec"/>
                <span class="mfq-citem-cost" data-citem-cost="${sIdx}:${iIdx}">&#8377;${fmt2(calcCost)}</span>
              </div>
            </div>
          `;
        })
        .join("");

      return `
        <div class="card mfq-section-card mfq-csec-card" data-mfq-sec="custom_${sIdx}">
          <div class="mfq-sec-head">
            <div class="mfq-csec-head-left">
              <span class="mfq-csec-code">${esc(code)}</span>
              <input type="text" class="inp sm mfq-csec-title-inp" data-csec-title="${sIdx}" value="${esc(sec.title)}" placeholder="Section title (e.g. Tooling & Fixtures)"/>
            </div>
            <div class="row" style="gap:6px;align-items:center">
              <span class="badge ok" data-csec-total-idx="${sIdx}">&#8377;${fmt2(cSec.total_cost_pc || 0)}/pc</span>
              <button type="button" class="btn sm primary" data-csec-add-item="${sIdx}">+ Add Item</button>
              <button type="button" class="btn sm" data-csec-up="${sIdx}" ${sIdx === 0 ? "disabled" : ""} title="Move section up" style="padding:4px 7px">&#9650;</button>
              <button type="button" class="btn sm" data-csec-dn="${sIdx}" ${sIdx === secs.length - 1 ? "disabled" : ""} title="Move section down" style="padding:4px 7px">&#9660;</button>
              <button type="button" class="btn sm mfq-del-btn" data-csec-del="${sIdx}" title="Remove entire section">&times;</button>
            </div>
          </div>
          <div class="mfq-citem-list">
            ${rowsHtml || `<div class="hint" style="padding:8px 0">No items yet. Click <b>+ Add Item</b> to add cost rows to this section.</div>`}
          </div>
        </div>
      `;
    })
    .join("");

  $$("[data-csec-title]", wrap).forEach((inp) => {
    const sIdx = Number(inp.dataset.csecTitle);
    inp.addEventListener("input", () => {
      const sec = qState.inputs.custom_sections[sIdx];
      if (!sec) return;
      sec.title = inp.value;
      renderCustomSectionsTabs();
      setActiveSecTab(qState.activeSecTab);
      scheduleRecalc();
    });
  });

  $$("[data-csec-add-item]", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sIdx = Number(btn.dataset.csecAddItem);
      const sec = qState.inputs.custom_sections[sIdx];
      if (!sec) return;
      pushUndoSnapshot();
      sec.items.push({ id: `cs_${Date.now()}`, description: "", calc_type: "fixed_pc", rate: 0, qty: 1, notes: "" });
      renderCustomSectionsForm();
      setActiveSecTab(qState.activeSecTab);
      scheduleRecalc();
    });
  });

  $$("[data-csec-up]", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sIdx = Number(btn.dataset.csecUp);
      if (sIdx <= 0) return;
      pushUndoSnapshot();
      const arr = qState.inputs.custom_sections;
      [arr[sIdx - 1], arr[sIdx]] = [arr[sIdx], arr[sIdx - 1]];
      if (qState.activeSecTab === `custom_${sIdx}`) qState.activeSecTab = `custom_${sIdx - 1}`;
      else if (qState.activeSecTab === `custom_${sIdx - 1}`) qState.activeSecTab = `custom_${sIdx}`;
      renderCustomSectionsTabs();
      renderCustomSectionsForm();
      setActiveSecTab(qState.activeSecTab);
      scheduleRecalc();
    });
  });

  $$("[data-csec-dn]", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const sIdx = Number(btn.dataset.csecDn);
      const arr = qState.inputs.custom_sections;
      if (sIdx >= arr.length - 1) return;
      pushUndoSnapshot();
      [arr[sIdx + 1], arr[sIdx]] = [arr[sIdx], arr[sIdx + 1]];
      if (qState.activeSecTab === `custom_${sIdx}`) qState.activeSecTab = `custom_${sIdx + 1}`;
      else if (qState.activeSecTab === `custom_${sIdx + 1}`) qState.activeSecTab = `custom_${sIdx}`;
      renderCustomSectionsTabs();
      renderCustomSectionsForm();
      setActiveSecTab(qState.activeSecTab);
      scheduleRecalc();
    });
  });

  $$("[data-csec-del]", wrap).forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sIdx = Number(btn.dataset.csecDel);
      const sec = qState.inputs.custom_sections[sIdx];
      const ok = await window._nanviConfirm?.({
        title: "Remove Section?",
        message: `Remove "${sec?.title || "this section"}" and all its items from this quotation?`,
        confirmText: "Remove",
      });
      if (ok === false) return;
      pushUndoSnapshot();
      qState.inputs.custom_sections.splice(sIdx, 1);
      qState.activeSecTab = "all";
      renderCustomSectionsTabs();
      renderCustomSectionsForm();
      setActiveSecTab("all");
      recalculateNow();
    });
  });

  $$("[data-citem-idx]", wrap).forEach((row) => {
    const sIdx = Number(row.dataset.csecIdx);
    const iIdx = Number(row.dataset.citemIdx);
    $$("[data-citem-field]", row).forEach((inp) => {
      const evt = inp.tagName === "SELECT" ? "change" : "input";
      inp.addEventListener(evt, () => {
        const field = inp.dataset.citemField;
        const item = qState.inputs.custom_sections[sIdx]?.items?.[iIdx];
        if (!item) return;
        if (field === "rate" || field === "qty") {
          item[field] = Number(inp.value || 0);
        } else if (field === "calc_type") {
          item.calc_type = inp.value;
          renderCustomSectionsForm();
          setActiveSecTab(qState.activeSecTab);
        } else {
          item[field] = inp.value;
        }
        scheduleRecalc();
      });
    });
  });

  $$("[data-citem-del]", wrap).forEach((btn) => {
    btn.addEventListener("click", () => {
      const [sIdx, iIdx] = btn.dataset.citemDel.split(":").map(Number);
      const sec = qState.inputs.custom_sections[sIdx];
      if (!sec) return;
      pushUndoSnapshot();
      sec.items.splice(iIdx, 1);
      renderCustomSectionsForm();
      setActiveSecTab(qState.activeSecTab);
      scheduleRecalc();
    });
  });
}

function syncCustomSectionCalculatedBadges() {
  const calcSecs = qState.result?.custom_sections || [];
  calcSecs.forEach((csec, sIdx) => {
    const badge = $(`#mfqCustomSectionsList [data-csec-total-idx="${sIdx}"]`);
    if (badge) badge.textContent = `₹${fmt2(csec.total_cost_pc || 0)}/pc`;
    (csec.items || []).forEach((it, iIdx) => {
      const el = $(`#mfqCustomSectionsList [data-citem-cost="${sIdx}:${iIdx}"]`);
      if (el) el.textContent = `₹${fmt2(it.cost_pc || 0)}`;
    });
  });
}

function scheduleRecalc() {
  clearTimeout(calcTimer);
  calcTimer = setTimeout(recalculateNow, 120);
}

async function recalculateNow() {
  if (!qState.inputs) return;
  try {
    const res = await qApi("/calculate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format_id: qState.activeFormatId, inputs: qState.inputs }),
    });
    qState.result = res.result;
    renderPreviewSheet();
  } catch {
    // Wait until user finishes typing a valid value
  }
}

// ── Live GUIC Worksheet Preview Renderer (Matches Original Format 01) ─────────
function renderPreviewSheet() {
  const wrap = $("#mfqLivePreviewSheet");
  const r = qState.result;
  if (!wrap || !r) return;

  const fmtId = qState.activeFormatId || "format_01";
  const summ = r.summary || {};

  if ($("#mfqLiveTotalBadge")) {
    $("#mfqLiveTotalBadge").textContent = `Rs. ${fmt2(summ.total_cost_per_piece_rs)} / pc`;
  }
  if ($("#mfqCostStrip")) {
    if (fmtId !== "format_01" && Array.isArray(summ.breakdown_bars)) {
      $("#mfqCostStrip").innerHTML =
        summ.breakdown_bars.map((b) => `<span><b>${esc(b.label)}:</b> &#8377;${fmt2(b.cost_pc)}</span>`).join("") +
        `<span class="mfq-cs-tot"><b>Total/pc:</b> &#8377;${fmt2(summ.total_cost_per_piece_rs)}</span>`;
    } else {
      const customSecs = r.custom_sections || [];
      const customStrip = customSecs
        .map((c) => `<span><b>${esc(c.code)}. ${esc((c.title || "Custom").slice(0, 14))}:</b> &#8377;${fmt2(c.total_cost_pc)}</span>`)
        .join("");
      $("#mfqCostStrip").innerHTML = `
        <span><b>A. Mat:</b> &#8377;${fmt2(summ.a_material_cost_pc)}</span>
        <span><b>B. Proc:</b> &#8377;${fmt2(summ.b_process_cost_pc)}</span>
        <span><b>C. Trans:</b> &#8377;${fmt2(summ.c_transport_cost_pc)}</span>
        <span><b>D. Pack:</b> &#8377;${fmt2(summ.d_packing_cost_pc)}</span>
        <span><b>E. Other:</b> &#8377;${fmt2(summ.e_other_cost_pc)}</span>
        ${customStrip}
        <span class="mfq-cs-tot"><b>Total/pc:</b> &#8377;${fmt2(summ.total_cost_per_piece_rs)}</span>
      `;
    }
  }

  if (fmtId !== "format_01") {
    wrap.innerHTML = renderMultiFormatPreviewSheet(fmtId, r);
    return;
  }

  const hdr = r.header || {};
  const mat = r.material || {};
  const proc = r.process || {};
  const tr = r.transportation || {};
  const pk = r.packing || {};
  const oth = r.other || {};
  const customSecs = r.custom_sections || [];

  syncCustomSectionCalculatedBadges();

  const brand = esc((hdr.supplier_name || "NSK").split(/\s+/)[0].slice(0, 12));
  const selLogoId = hdr.logo_asset_id;
  const logoObj =
    selLogoId === "none"
      ? null
      : qState.branding.logos.find((a) => a.id === selLogoId) || qState.branding.logos.find((a) => a.is_default) || qState.branding.logos[0];
  const logoHtml = logoObj
    ? `<img src="${esc(logoObj.url)}" alt="${brand}" style="max-height:28px;max-width:110px;object-fit:contain;display:block"/>`
    : brand;
  const sigObj = hdr.signature_asset_id ? qState.branding.signatures.find((a) => a.id === hdr.signature_asset_id) : null;
  const sigRowHtml = sigObj
    ? `<tr><td colspan="7"></td><td colspan="2" class="ac b">Authorized Signatory</td><td class="ac"><img src="${esc(sigObj.url)}" alt="Sign" style="max-height:32px;max-width:95px;object-fit:contain"/></td></tr>`
    : "";
  const opsRows = (proc.operations || [])
    .map((op) => {
      const timed = op.mode === "timed";
      return `
        <tr>
          <td>${esc(op.operation)}</td>
          <td>${esc(op.machine)}</td>
          <td class="ar">${op.mhr !== null && op.mhr !== undefined ? fmt2(op.mhr) : "-"}</td>
          <td colspan="3">${esc(op.process_description)}</td>
          <td class="${timed ? "ar" : "ac"}">${timed ? fmt2(op.nett_ct_secs) : "-"}</td>
          <td class="${timed ? "ar" : "ac"}">${timed ? `${Math.round(op.et_ratio_pct || 0)}%` : "-"}</td>
          <td class="${timed ? "ar" : "ac"}">${timed ? fmtInt(op.gross_ct_secs) : "-"}</td>
          <td class="ar">${fmt2(op.cost_pc)}</td>
        </tr>`;
    })
    .join("");

  const pkItems = pk.packing_items || [];
  const pkRowCount = Math.max(4, pkItems.length + 1);
  let pkRowsHtml = "";
  for (let i = 0; i < pkRowCount; i++) {
    let left = `<td></td><td></td><td></td><td></td><td></td>`;
    if (i === 0) {
      left = `<td>Plastic bin</td><td class="ac">${fmtInt(pk.bin_l_mm)}</td><td class="ac">${fmtInt(pk.bin_w_mm)}</td><td class="ac">${fmtInt(pk.bin_h_mm)}</td><td class="ac">${fmt2(pk.bin_no_of_pcs)}</td>`;
    } else if (i === 1) {
      left = `<td>Part size</td><td class="ac">${fmt2(pk.part_l_mm)}</td><td class="ac">${fmt2(pk.part_w_mm)}</td><td class="ac">${fmt2(pk.part_h_mm)}</td><td class="ac">${esc(pk.part_no_of_pcs)}</td>`;
    } else if (i === 2) {
      left = `<th>Price/bin</th><th>Bins reqd</th><th>Ass.Bin life</th><th>Annual vol</th><th>Bin cost/pc</th>`;
    } else if (i === 3) {
      left = `<td class="ac">${fmtInt(pk.price_per_bin)}</td><td class="ac">${fmtInt(pk.bins_reqd)}</td><td class="ac">${fmtInt(pk.assumed_bin_life_years)} year</td><td class="ac">${fmtInt(pk.annual_vol)}</td><td class="ac">${fmt2(pk.bin_cost_pc)}</td>`;
    }

    let right = `<td colspan="2"></td><td></td><td></td><td></td>`;
    if (i < pkItems.length) {
      const it = pkItems[i];
      right = `<td colspan="2">${esc(it.item_name)}</td><td class="ar">${fmt2(it.price_pc)}</td><td class="ar">${esc(it.qty)}</td><td class="ar">${fmt2(it.total_cost)}</td>`;
    } else if (i === pkRowCount - 1) {
      right = `<td colspan="4" class="ac b">Total packing cost (D)</td><td class="ar b">${fmt2(pk.total_packing_cost_d)}</td>`;
    }
    pkRowsHtml += `<tr>${left}${right}</tr>`;
  }

  const customPreviewHtml = customSecs
    .map((csec) => {
      const itemsRows = (csec.items || [])
        .map((it) => {
          const ctype = it.calc_type || "fixed_pc";
          const desc = it.notes ? `${it.description || ""} (${it.notes})`.trim() : it.description || "";
          const qtyCell = ctype === "rate_qty" || ctype === "lump_sum" ? fmt2(it.qty) : "-";
          const rateCell = ctype === "pct_rm" || ctype === "pct_proc" || ctype === "pct_rm_proc" ? `${Number(it.rate || 0).toFixed(1)}%` : fmt2(it.rate);
          return `
            <tr>
              <td colspan="5">${esc(desc || "-")}</td>
              <td colspan="2" class="ac">${esc(it.basis_label || "Fixed / pc")}</td>
              <td class="${ctype === "rate_qty" || ctype === "lump_sum" ? "ar" : "ac"}">${qtyCell}</td>
              <td class="ar">${rateCell}</td>
              <td class="ar">${fmt2(it.cost_pc)}</td>
            </tr>`;
        })
        .join("");
      return `
        <tr class="guic-sec"><td colspan="10">${esc(csec.code)}. ${esc((csec.title || "ADDITIONAL SECTION").toUpperCase())}</td></tr>
        <tr class="guic-subhdr">
          <th colspan="5">Description</th><th colspan="2">Basis</th><th>Qty / Batch</th><th>Rate / %</th><th>Cost/pc (in Rs)</th>
        </tr>
        ${itemsRows}
        <tr>
          <td colspan="9" class="ar b">Total ${esc(csec.title || "Custom")} (${esc(csec.code)})</td>
          <td class="ar b">${fmt2(csec.total_cost_pc)}</td>
        </tr>
      `;
    })
    .join("");

  wrap.innerHTML = `
    <table class="guic-sheet">
      <tbody>
        <tr class="guic-title-row">
          <td colspan="2" class="guic-brand">${logoHtml}</td>
          <td colspan="8" class="guic-main-title">GUIC - MACHINING PART QUOTATION</td>
        </tr>
        <tr>
          <td colspan="2">Part name</td>
          <td colspan="2" class="b">${esc(hdr.part_name || "-")}</td>
          <td>SOP</td>
          <td class="ac">${esc(hdr.sop || "")}</td>
          <td colspan="2">Supplier Name</td>
          <td colspan="2" class="ac">${esc(hdr.supplier_name || "")}</td>
        </tr>
        <tr>
          <td colspan="2">Part number</td>
          <td colspan="2">${esc(hdr.part_number || "-")}</td>
          <td>Volume/ANNUM</td>
          <td class="ac">${fmtInt(hdr.volume_annum)}</td>
          <td colspan="2">Quotation date</td>
          <td colspan="2" class="ac">${esc(hdr.quotation_date || "")}</td>
        </tr>

        <tr class="guic-sec"><td colspan="10">A.MATERIAL COST</td></tr>
        <tr class="guic-subhdr">
          <th colspan="2">Contents</th><th>Price</th>
          <th colspan="2">Contents</th><th>Price</th>
          <th colspan="3">Contents</th><th>Price</th>
        </tr>
        <tr>
          <td colspan="2">RM spec / Grade</td><td class="ac">${esc(mat.rm_spec_grade)}</td>
          <td colspan="2">Input weight (in kgs)</td><td class="ar">${fmt2(mat.input_weight_kg)}</td>
          <td colspan="3">Finish Weight (in kgs)</td><td class="ar">${fmt2(mat.finish_weight_kg)}</td>
        </tr>
        <tr>
          <td colspan="2">Landed price/kg</td><td class="ar b">${fmt2(mat.landed_price_per_kg)}</td>
          <td colspan="2">Input RM cost/pc</td><td class="ar">${fmt2(mat.input_rm_cost_pc)}</td>
          <td colspan="3">Scrap weight/pc (in kgs)</td><td class="ar">${fmt2(mat.scrap_weight_pc_kg)}</td>
        </tr>
        <tr>
          <td colspan="2" class="guic-red">Scrap rate/kg</td><td class="ar guic-red">${fmt2(mat.scrap_rate_per_kg)}</td>
          <td colspan="2"></td><td></td>
          <td colspan="3">Scrap ratio (in %)</td><td class="ar">${Math.round(mat.scrap_ratio_pct || 0)}%</td>
        </tr>
        <tr>
          <td colspan="2">Input dia (in mm)</td><td class="ar">${fmt2(mat.input_dia_mm)}</td>
          <td colspan="2"></td><td></td>
          <td colspan="3">Scrap cost/pc</td><td class="ar guic-red">${fmt2(mat.scrap_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="2">Input Length (in mm)</td><td class="ar">${fmt2(mat.input_length_mm)}</td>
          <td colspan="2"></td><td></td>
          <td colspan="3" class="b">Total Material cost/pc (A)<br/>Including Forging, S/B &amp; P/Mcg</td><td class="ar b">${fmt2(mat.total_material_cost_pc)}</td>
        </tr>

        <tr class="guic-sec"><td colspan="10">B. PROCESS COST</td></tr>
        <tr class="guic-subhdr">
          <th>Operation</th><th>Machine</th><th>MHR</th><th colspan="3">Process description</th>
          <th>Nett C/T (in secs)</th><th>ET ratio (in %)</th><th>Gross C/T (in secs)</th><th>Cost/pc (in Rs)</th>
        </tr>
        ${opsRows}
        <tr>
          <td colspan="6"></td>
          <td colspan="3" class="ar b">Total Process cost/pc</td>
          <td class="ar b">${fmt2(proc.total_process_cost_pc)}</td>
        </tr>

        <tr class="guic-sec"><td colspan="10">C. TRANSPORTATION COST (INTERNAL)</td></tr>
        <tr class="guic-subhdr">
          <th colspan="2">Contents</th><th>Price</th>
          <th colspan="2">Contents</th><th>Price</th>
          <th colspan="3">Contents</th><th>Price</th>
        </tr>
        <tr>
          <td colspan="2">No. of pcs</td><td class="ar">${fmtInt(tr.no_of_pcs)}</td>
          <td colspan="2">Exp/trip</td><td class="ar">${fmt2(tr.exp_per_trip)}</td>
          <td colspan="3">Toll fee</td><td class="ar">${fmt2(tr.toll_fee)}</td>
        </tr>
        <tr>
          <td colspan="2">Distance</td><td class="ar">${fmt2(tr.distance_km)}</td>
          <td colspan="2">Driver wages</td><td class="ar">${fmt2(tr.driver_wages)}</td>
          <td colspan="3">Total cost / trip</td><td class="ar">${fmt2(tr.total_cost_per_trip)}</td>
        </tr>
        <tr>
          <td colspan="2">Milage</td><td class="ar">${fmt2(tr.mileage_km_per_ltr)}</td>
          <td colspan="2">Depreciation Cost</td><td class="ar">${fmt2(tr.depreciation_cost)}</td>
          <td colspan="2">Profit on total trip @</td><td class="ar">${Math.round(tr.profit_on_trip_pct || 0)}%</td><td class="ar">${Number(tr.profit_on_total_trip || 0).toFixed(1)}</td>
        </tr>
        <tr>
          <td colspan="2">Fuel cost/ltr</td><td class="ar">${fmt2(tr.fuel_cost_per_ltr)}</td>
          <td colspan="2">Maintanence cost</td><td class="ar">${fmt2(tr.maintenance_cost)}</td>
          <td colspan="3" class="b">Forwarding cost (C )</td><td class="ar b">${fmt2(tr.forwarding_cost_c)}</td>
        </tr>

        <tr class="guic-sec"><td colspan="10">D. PACKING COST (returnable bins used)</td></tr>
        <tr class="guic-subhdr">
          <th>Contents</th><th>L</th><th>W</th><th>H</th><th>No. of pcs</th>
          <th colspan="2">Reqd packing items</th><th>Price/pc</th><th>Qty</th><th>Total cost</th>
        </tr>
        ${pkRowsHtml}

        <tr class="guic-sec">
          <td colspan="5">E. OTHER COST</td>
          <td colspan="5">TOTAL PART COST BREAK DOWN/PC</td>
        </tr>
        <tr class="guic-subhdr">
          <th colspan="3">Contents</th><th>Percentage</th><th>Cost/pc</th>
          <th colspan="4">DETAILS</th><th>COST/PC</th>
        </tr>
        <tr>
          <td colspan="3">ICC on RM cost</td><td class="ar">${Number(oth.icc_pct || 0).toFixed(1)}%</td><td class="ar">${fmt2(oth.icc_cost_pc)}</td>
          <td colspan="4">A. Total material cost/pc (in Rs)</td><td class="ar">${fmt2(summ.a_material_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="3">Admin cost on RM+process cost</td><td class="ar">${Number(oth.admin_pct || 0).toFixed(1)}%</td><td class="ar">${fmt2(oth.admin_cost_pc)}</td>
          <td colspan="4">B. Total Process cost/pc (in Rs)</td><td class="ar">${fmt2(summ.b_process_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="3">OH cost on process cost</td><td class="ar">${Number(oth.oh_pct || 0).toFixed(1)}%</td><td class="ar">${fmt2(oth.oh_cost_pc)}</td>
          <td colspan="4">C. Internal Transportation cost/pc (in Rs)</td><td class="ar">${fmt2(summ.c_transport_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="3">Rejection on RM+Process cost</td><td class="ar">${Number(oth.rejection_pct || 0).toFixed(1)}%</td><td class="ar">${fmt2(oth.rejection_cost_pc)}</td>
          <td colspan="4">D. Total packing cost/pc (in Rs)</td><td class="ar">${fmt2(summ.d_packing_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="3" class="b">Profit on RM +Process cost</td><td class="ar b">${Number(oth.profit_pct || 0).toFixed(1)}%</td><td class="ar b">${fmt2(oth.profit_cost_pc)}</td>
          <td colspan="4">E. Other cost/pc (incl. profit) (in Rs)</td><td class="ar">${fmt2(summ.e_other_cost_pc)}</td>
        </tr>
        <tr>
          <td colspan="4" class="b">Total other cost (E )</td><td class="ar b">${fmt2(oth.total_other_cost_e)}</td>
          <td colspan="4" class="b">TOTAL PURCHASING PRICE/PC</td><td class="ar b">${fmt2(summ.total_purchasing_price_pc)}</td>
        </tr>
        <tr class="guic-bush-row">
          <td colspan="9" class="ac">${esc(summ.taper_lock_bush_label || "TAPER LOCK BUSH")}</td>
          <td class="ar">${fmt2(summ.taper_lock_bush_cost)}</td>
        </tr>
        ${customPreviewHtml}
        <tr class="guic-grand-row">
          <td colspan="9" class="ac b">TOTAL COST/PIECE RS.</td>
          <td class="ar b">${fmt2(summ.total_cost_per_piece_rs)}</td>
        </tr>
        ${sigRowHtml}
      </tbody>
    </table>
  `;
}

function renderMultiFormatPreviewSheet(fmtId, r) {
  const hdr = r.header || {};
  const summ = r.summary || {};
  const brand = esc((hdr.supplier_name || "NANVI").split(/\s+/)[0].slice(0, 12));
  const selLogoId = hdr.logo_asset_id;
  const logoObj =
    selLogoId === "none"
      ? null
      : qState.branding.logos.find((a) => a.id === selLogoId) || qState.branding.logos.find((a) => a.is_default) || qState.branding.logos[0];
  const logoHtml = logoObj
    ? `<img src="${esc(logoObj.url)}" alt="${brand}" style="max-height:28px;max-width:110px;object-fit:contain;display:block"/>`
    : brand;

  const blockTable = (title, cols, rowsHtml, totLabel, totVal) => `
    <tr class="guic-sec"><td colspan="6">${esc(title)}</td></tr>
    <tr class="guic-subhdr">${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
    ${rowsHtml}
    <tr><td colspan="5" class="ar b">${esc(totLabel)}</td><td class="ar b">${fmt2(totVal)}</td></tr>
  `;

  let mainTitle = "MANUFACTURING QUOTATION";
  let metaHtml = "";
  let bodyBlocks = "";
  let grandLbl = "TOTAL QUOTED UNIT PRICE (RS/PC)";

  if (fmtId === "format_02") {
    mainTitle = "OEM TIER-1 COST BREAKDOWN SHEET (CBD)";
    const mat = r.material || {};
    const oh = r.overheads || {};
    const tl = r.tooling || {};
    metaHtml = `
      <tr><td>Part Name</td><td colspan="2" class="b">${esc(hdr.part_name || "-")}</td><td>OEM / Customer</td><td colspan="2">${esc(hdr.customer_name || "-")}</td></tr>
      <tr><td>Part Number</td><td colspan="2">${esc(hdr.part_number || "-")}</td><td>Annual Vol (EAU)</td><td colspan="2">${fmtInt(hdr.volume_annum)} | Date: ${esc(hdr.quotation_date || "")}</td></tr>
    `;
    bodyBlocks =
      blockTable(
        "A. DIRECT RAW MATERIAL & SCRAP RECOVERY",
        ["RM Grade", "Gross Wt (kg)", "Net Wt (kg)", "Scrap Wt (kg)", "Rate / kg", "Net RM/pc (Rs)"],
        `<tr><td>${esc(mat.rm_spec_grade)}</td><td class="ar">${Number(mat.gross_blank_weight_kg || 0).toFixed(3)}</td><td class="ar">${Number(mat.net_part_weight_kg || 0).toFixed(3)}</td><td class="ar">${Number(mat.scrap_weight_kg || 0).toFixed(3)}</td><td class="ar">${fmt2(mat.rm_rate_per_kg)}</td><td class="ar b">${fmt2(mat.net_rm_cost_pc)}</td></tr>`,
        "Net Raw Material Cost (A)",
        mat.net_rm_cost_pc
      ) +
      blockTable(
        "B. CONVERSION & PROCESSING OPERATIONS",
        ["Op #", "Description", "Machine / Cell", "Crew", "Cycle (s)", "Cost/pc (Rs)"],
        (r.operations || [])
          .map((o) => `<tr><td>${esc(o.op_no)}</td><td>${esc(o.description)}</td><td>${esc(o.machine_tonnage)}</td><td class="ac">${o.crew_size ?? 0}</td><td class="ar">${fmt2(o.cycle_time_sec)}</td><td class="ar">${fmt2(o.cost_pc)}</td></tr>`)
          .join("") || `<tr><td colspan="6" class="ac">No operations</td></tr>`,
        "Total Conversion Cost (B)",
        summ.b_conversion_pc
      ) +
      blockTable(
        "C. BOUGHT-OUT HARDWARE & CHILD PARTS (BIP)",
        ["Component", "Supplier", "Usage Qty", "Unit Price (Rs)", "Basis", "Total Cost/pc"],
        (r.bought_out || [])
          .map((b) => `<tr><td>${esc(b.item_name)}</td><td>${esc(b.supplier)}</td><td class="ar">${fmt2(b.qty)}</td><td class="ar">${fmt2(b.unit_price)}</td><td class="ac">BOM</td><td class="ar">${fmt2(b.total_cost)}</td></tr>`)
          .join("") || `<tr><td colspan="6" class="ac">No bought-out items</td></tr>`,
        "Total Bought-Out Cost (C)",
        summ.c_bought_out_pc
      ) +
      blockTable(
        "D. TOOLING CAPEX & COMMERCIAL SUMMARY",
        ["Element", "Details", "Rate / %", "Cost/pc (Rs)", "Summary Stage", "Amount (Rs)"],
        `<tr><td>Tooling CapEx (${tl.amortize_tooling ? "Amortized" : "Upfront"})</td><td>Total Rs ${fmt2(tl.total_tooling_capex)}</td><td class="ac">${fmtInt(tl.amortization_volume)} pcs</td><td class="ar">${fmt2(tl.amortized_tooling_pc)}</td><td class="b">Ex-Works Price</td><td class="ar b">${fmt2(summ.ex_works_price_pc)}</td></tr>` +
          `<tr><td>Plant OH + SG&amp;A + Rej</td><td>OH ${oh.plant_oh_pct}% | SG&amp;A ${oh.sga_pct}%</td><td class="ac">Rej ${oh.rejection_pct}%</td><td class="ar">${fmt2((oh.plant_oh_cost_pc || 0) + (oh.sga_cost_pc || 0) + (oh.rejection_cost_pc || 0))}</td><td>Supplier Margin (${oh.profit_pct}%)</td><td class="ar">${fmt2(oh.profit_cost_pc)}</td></tr>` +
          `<tr><td>Packaging</td><td>Returnable / Corrugated</td><td class="ac">-</td><td class="ar">${fmt2(oh.packaging_cost_pc)}</td><td>Logistics / Freight</td><td class="ar">${fmt2(oh.freight_cost_pc)}</td></tr>`,
        "Total Tooling Amort. + OH + Margin",
        (summ.d_tooling_amort_pc || 0) + (summ.e_overheads_profit_pc || 0) + (summ.freight_cost_pc || 0)
      );
    grandLbl = "TOTAL DELIVERED UNIT PRICE (RS/PC)";
  } else if (fmtId === "format_03") {
    mainTitle = "SHEET METAL LASER CUTTING & FABRICATION QUOTATION";
    const sh = r.sheet || {};
    const ls = r.laser || {};
    const fab = r.fabrication || {};
    const com = r.commercial || {};
    metaHtml = `
      <tr><td>Part Name</td><td colspan="2" class="b">${esc(hdr.part_name || "-")}</td><td>Customer</td><td colspan="2">${esc(hdr.customer_name || "-")}</td></tr>
      <tr><td>Part Number</td><td colspan="2">${esc(hdr.part_number || "-")}</td><td>Batch / EAU</td><td colspan="2">${fmtInt(hdr.batch_qty)} pcs batch | ${fmtInt(hdr.volume_annum)} / yr</td></tr>
    `;
    bodyBlocks =
      blockTable(
        "A. SHEET METAL GAUGE & NESTING YIELD",
        ["Sheet Grade", "Thk (mm)", "Blank Size (mm)", "Nest Util %", "Net / Gross Wt", "Net RM/pc (Rs)"],
        `<tr><td>${esc(sh.material_grade)}</td><td class="ar">${fmt2(sh.thickness_mm)}</td><td class="ac">${fmtInt(sh.blank_len_mm)} x ${fmtInt(sh.blank_wid_mm)}</td><td class="ar">${Number(sh.nesting_utilization_pct || 0).toFixed(1)}%</td><td class="ac">${Number(sh.net_blank_weight_kg || 0).toFixed(3)} / ${Number(sh.gross_sheet_weight_kg || 0).toFixed(3)} kg</td><td class="ar b">${fmt2(sh.net_material_cost_pc)}</td></tr>`,
        "Net Sheet Material Cost (A)",
        sh.net_material_cost_pc
      ) +
      blockTable(
        "B. FIBER LASER PROFILING & ASSIST GAS",
        ["Laser Power", "Cut Perim (m)", "Pierces", "Cycle Time (s)", "Assist Gas", "Laser + Gas (Rs)"],
        `<tr><td>${esc(ls.laser_power_kw)}</td><td class="ar">${fmt2(ls.cut_perimeter_m)}</td><td class="ac">${ls.pierce_count ?? 0}</td><td class="ar">${fmt2(ls.total_laser_secs)}</td><td>${esc(ls.assist_gas_type)}</td><td class="ar b">${fmt2(ls.total_laser_cost_pc)}</td></tr>`,
        "Total Laser Profiling & Gas (B)",
        ls.total_laser_cost_pc
      ) +
      blockTable(
        "C. BENDING, WELDING, HARDWARE & FINISHING",
        ["Fabrication Step", "Specification", "Qty", "Rate (Rs)", "Remarks", "Cost/pc (Rs)"],
        `<tr><td>CNC Press Brake</td><td>Sheet Bending</td><td class="ac">${fab.bend_count ?? 0} bends</td><td class="ar">${fmt2(fab.cost_per_bend)}</td><td>Per fold</td><td class="ar">${fmt2(fab.bending_cost_pc)}</td></tr>` +
          `<tr><td>TIG / MIG Welding</td><td>Structural Seam</td><td class="ac">${fmt2(fab.weld_length_cm)} cm</td><td class="ar">${fmt2(fab.weld_cost_per_cm)}</td><td>Per cm</td><td class="ar">${fmt2(fab.welding_cost_pc)}</td></tr>` +
          `<tr><td>Surface Finishing</td><td>${esc(fab.surface_finish_name)}</td><td class="ac">1</td><td class="ar">${fmt2(fab.surface_finish_cost_pc)}</td><td>Coating</td><td class="ar">${fmt2(fab.surface_finish_cost_pc)}</td></tr>` +
          (fab.hardware_items || [])
            .map((h) => `<tr><td>${esc(h.item_name)}</td><td>PEM Hardware</td><td class="ac">${fmt2(h.qty)}</td><td class="ar">${fmt2(h.unit_price)}</td><td>Inserted</td><td class="ar">${fmt2(h.total_cost)}</td></tr>`)
            .join(""),
        "Total Bending, Fabrication & Coating (C)",
        fab.total_fabrication_cost_pc
      ) +
      blockTable(
        "D. SETUP AMORTIZATION & BATCH SUMMARY",
        ["Setup / Margin Element", "Basis", "Value / %", "Cost/pc (Rs)", "Batch Summary", "Amount (Rs)"],
        `<tr><td>CAM Setup &amp; Nesting</td><td>${fmtInt(hdr.batch_qty)} pcs batch</td><td class="ar">Rs ${fmt2(com.setup_programming_cost)}</td><td class="ar">${fmt2(com.setup_amortized_pc)}</td><td>Rejection (${com.rejection_pct}%) + Margin (${com.profit_pct}%)</td><td class="ar">${fmt2((com.rejection_cost_pc || 0) + (com.profit_cost_pc || 0))}</td></tr>` +
          `<tr><td>Packaging &amp; Freight</td><td>Batch delivery</td><td class="ac">-</td><td class="ar">${fmt2((com.packaging_pc || 0) + (com.freight_pc || 0))}</td><td class="b">Total Lot Value (${fmtInt(hdr.batch_qty)} pcs)</td><td class="ar b">${fmt2(summ.batch_total_value)}</td></tr>`,
        "Setup, Margin, Pack & Freight (D)",
        summ.d_setup_pack_margin_pc
      );
  } else if (fmtId === "format_04") {
    mainTitle = "DIE CASTING (HPDC) / FORGING + FINISH CNC QUOTATION";
    const al = r.alloy || {};
    const cs = r.casting || {};
    const tc = r.tooling_commercial || {};
    metaHtml = `
      <tr><td>Part Name</td><td colspan="2" class="b">${esc(hdr.part_name || "-")}</td><td>Process Route</td><td colspan="2">${esc(hdr.process_route || "HPDC + CNC")}</td></tr>
      <tr><td>Part Number</td><td colspan="2">${esc(hdr.part_number || "-")}</td><td>Annual Volume</td><td colspan="2">${fmtInt(hdr.volume_annum)} pcs | Customer: ${esc(hdr.customer_name || "-")}</td></tr>
    `;
    bodyBlocks =
      blockTable(
        "A. ALLOY / BILLET MELT & RUNNER YIELD",
        ["Alloy / Billet", "Net Wt (kg)", "Runner %", "Shot Wt (kg)", "Alloy / kg", "Net Alloy/pc"],
        `<tr><td>${esc(al.alloy_grade)}</td><td class="ar">${Number(al.net_casting_weight_kg || 0).toFixed(3)}</td><td class="ar">${Number(al.runner_overflow_pct || 0).toFixed(1)}%</td><td class="ar">${Number(al.gross_shot_weight_kg || 0).toFixed(3)}</td><td class="ar">${fmt2(al.alloy_rate_per_kg)}</td><td class="ar b">${fmt2(al.net_alloy_cost_pc)}</td></tr>`,
        "Net Alloy / Melt Cost (A)",
        al.net_alloy_cost_pc
      ) +
      blockTable(
        "B. CASTING / FORGING SHOT CYCLE",
        ["Machine / Tonnage", "Cavities", "Shot Cycle (s)", "Output / hr", "Scrap %", "Casting/pc (Rs)"],
        `<tr><td>${esc(cs.machine_tonnage)}</td><td class="ac">${cs.cavities ?? 1}</td><td class="ar">${fmt2(cs.shot_cycle_sec)}</td><td class="ar">${fmt2(cs.parts_per_hour)} pcs</td><td class="ar">${Number(cs.casting_rejection_pct || 0).toFixed(1)}%</td><td class="ar b">${fmt2(cs.total_casting_cost_pc)}</td></tr>`,
        "Total Casting Shot Conversion (B)",
        cs.total_casting_cost_pc
      ) +
      blockTable(
        "C. TRIMMING, HEAT TREAT & FINISH CNC STAGES",
        ["Secondary Stage", "Equipment / Cell", "Basis", "Status", "Notes", "Cost/pc (Rs)"],
        (r.secondary_ops || []).length
          ? (r.secondary_ops || []).map((s) => `<tr><td>${esc(s.stage_name)}</td><td>${esc(s.machine)}</td><td class="ac">Per Piece</td><td class="ac">Std</td><td>Included</td><td class="ar">${fmt2(s.cost_pc)}</td></tr>`).join("")
          : `<tr><td colspan="6" class="ac">No secondary stages</td></tr>`,
        "Total Trimming, Heat Treat & Finish CNC (C)",
        summ.c_secondary_cnc_pc
      ) +
      blockTable(
        "D. DIE MOLD NRE & COMMERCIAL SUMMARY",
        ["Tooling / NRE Item", "NRE Value (Rs)", "Amort Qty", "Tooling/pc", "Commercial Line", "Amount (Rs)"],
        `<tr><td>Die Mold + Trim + Fixture</td><td class="ar">${fmt2(tc.total_nre_tooling)}</td><td class="ac">${fmtInt(tc.amortization_qty)}</td><td class="ar">${fmt2(tc.tooling_amortized_pc)}</td><td class="b">Piece Price (Excl. Tooling)</td><td class="ar b">${fmt2(summ.piece_price_excl_tooling)}</td></tr>` +
          `<tr><td>OH (${tc.overhead_pct}%) + Margin (${tc.profit_pct}%)</td><td class="ar">${fmt2((tc.overhead_cost_pc || 0) + (tc.profit_cost_pc || 0))}</td><td class="ac">${tc.amortize_tooling ? "Amortized" : "Upfront"}</td><td class="ar">${fmt2(tc.packing_freight_pc)} pack</td><td>Tooling Amortization/pc</td><td class="ar">${fmt2(tc.tooling_amortized_pc)}</td></tr>`,
        "Die Amortization + OH + Margin + Pack",
        (summ.d_tooling_amort_pc || 0) + (summ.e_oh_profit_pack_pc || 0)
      );
  } else {
    mainTitle = "COMMERCIAL MULTI-TIER VOLUME-BREAK RFQ QUOTATION";
    const base = r.baseline || {};
    const nre = r.nre || {};
    metaHtml = `
      <tr><td>Part Name</td><td colspan="2" class="b">${esc(hdr.part_name || "-")}</td><td>Incoterms</td><td colspan="2">${esc(hdr.incoterms || "EXW")} | ${esc(hdr.payment_terms || "Net 30")}</td></tr>
      <tr><td>Part Number</td><td colspan="2">${esc(hdr.part_number || "-")}</td><td>Material Spec</td><td colspan="2">${esc(hdr.material_spec || "-")} | Validity: ${hdr.validity_days ?? 30} Days</td></tr>
    `;
    bodyBlocks =
      blockTable(
        "A. 1-PC RECURRING BASELINE & ONE-TIME NRE",
        ["Material/pc", "CNC/pc", "Surface/pc", "QA + Pack/pc", "One-Time NRE", "Base 1pc Price"],
        `<tr><td class="ar">${fmt2(base.material_cost_pc)}</td><td class="ar">${fmt2(base.cnc_machining_pc)}</td><td class="ar">${fmt2(base.surface_treatment_pc)}</td><td class="ar">${fmt2((base.inspection_qa_pc || 0) + (base.packaging_freight_pc || 0))}</td><td class="ar">Rs ${fmt2(nre.total_nre_cost)}</td><td class="ar b">${fmt2(base.base_1pc_price)}</td></tr>`,
        `Total One-Time NRE (${nre.amortize_nre_into_tiers ? "Amortized in matrix" : "Billed upfront"})`,
        nre.total_nre_cost
      ) +
      blockTable(
        "B. VOLUME-BREAK QUANTITY PRICING MATRIX",
        ["Quantity Tier", "MOQ Qty", "Vol Disc %", "NRE / pc", "Quoted Unit (Rs)", "Lot Value (Rs)"],
        (r.tiers || [])
          .map(
            (t) =>
              `<tr class="${t.is_primary ? "guic-bush-row" : ""}"><td>${esc(t.tier_label)}${t.is_primary ? " *" : ""}</td><td class="ar b">${fmtInt(t.moq_qty)}</td><td class="ar">${Number(t.volume_discount_pct || 0).toFixed(1)}%</td><td class="ar">${fmt2(t.setup_amortized_pc)}</td><td class="ar b">${fmt2(t.quoted_unit_price)}</td><td class="ar">${fmt2(t.lot_total_value)}</td></tr>`
          )
          .join(""),
        `Primary Reference Lot (${summ.reference_tier_label || ""} @ ${fmtInt(summ.reference_moq_qty)} pcs)`,
        summ.reference_lot_total
      );
    grandLbl = `PRIMARY QUOTED UNIT PRICE (${fmtInt(summ.reference_moq_qty)} PCS MOQ)`;
  }

  return `
    <table class="guic-sheet">
      <tbody>
        <tr class="guic-title-row">
          <td colspan="2" class="guic-brand">${logoHtml}</td>
          <td colspan="4" class="guic-main-title">${esc(mainTitle)}</td>
        </tr>
        ${metaHtml}
        ${bodyBlocks}
        <tr class="guic-grand-row">
          <td colspan="5" class="ac b">${esc(grandLbl)}</td>
          <td class="ar b">${fmt2(summ.total_cost_per_piece_rs)}</td>
        </tr>
      </tbody>
    </table>
  `;
}

// ── Save, Duplicate, Export & Print ───────────────────────────────────────────
async function saveCurrentQuotation(status) {
  if (!qState.inputs) return;
  const activeProj = qState.ctx.getProject?.();
  try {
    let saved;
    if (qState.editingId) {
      saved = await qApi(`/records/${encodeURIComponent(qState.editingId)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          status,
          inputs: qState.inputs,
          change_summary: qState.inputs.header?.notes || `Saved as ${status}`,
        }),
      });
    } else {
      saved = await qApi("/records", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format_id: qState.activeFormatId,
          status,
          project_id: activeProj?.id || null,
          inputs: qState.inputs,
          change_summary: `Created as ${status}`,
        }),
      });
    }
    qState.editingId = saved.id;
    qState.editingQuoteNumber = saved.quote_number;
    qState.result = saved.result;
    qState.revisions = saved.revisions || [];
    updateBuilderBadges();
    renderPreviewSheet();
    toast(`Quotation ${saved.quote_number} saved (${status.toUpperCase()})!`);
  } catch (err) {
    toast(`Save failed: ${err.message}`, true);
  }
}

async function duplicateActiveRecord() {
  if (!qState.editingId) return;
  try {
    const dup = await qApi(`/records/${encodeURIComponent(qState.editingId)}/duplicate`, { method: "POST" });
    await openSavedQuotation(dup.id);
    toast(`Duplicated as ${dup.quote_number} (Draft)`);
  } catch (err) {
    toast(`Duplicate failed: ${err.message}`, true);
  }
}

async function exportLive(kind) {
  if (!qState.inputs) return;
  try {
    const endpoint = kind === "excel" ? "/export/excel" : "/export/pdf";
    const res = await fetch(Q_API + endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format_id: qState.activeFormatId, inputs: qState.inputs }),
    });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const hdr = qState.inputs.header || {};
    const fmtId = qState.activeFormatId || "format_01";
    const prefix = fmtId === "format_01" ? "GUIC" : fmtId.toUpperCase();
    const baseName = (hdr.part_number || hdr.part_name || "Quotation").replace(/[^A-Za-z0-9._-]+/g, "_");
    const ext = kind === "excel" ? "xlsx" : "pdf";
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${prefix}_${baseName}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast(`Downloaded ${ext.toUpperCase()} quotation!`);
  } catch (err) {
    toast(`Export failed: ${err.message}`, true);
  }
}

function printLivePreview() {
  const sheet = $("#mfqLivePreviewSheet");
  if (!sheet) return;
  const w = window.open("", "_blank", "width=1024,height=840");
  if (!w) {
    window.print();
    return;
  }
  w.document.write(`<!DOCTYPE html><html><head><title>GUIC Cost Work Sheet</title><style>
    body{font-family:Calibri,Arial,sans-serif;margin:12px;color:#000}
    table{width:100%;border-collapse:collapse;font-size:11px}
    th,td{border:1px solid #111;padding:3px 5px}
    .guic-brand{color:#c81e1e;font-size:20px;font-weight:800}
    .guic-main-title{font-size:14px;font-weight:700;text-align:center}
    .guic-sec td{background:#e2e8f0;font-weight:700}
    .guic-subhdr th{background:#f1f5f9;font-weight:700;text-align:center}
    .guic-red{color:#b91c1c}
    .guic-bush-row td{background:#dcfce7}
    .guic-grand-row td{background:#86efac;font-weight:700}
    .ar{text-align:right}.ac{text-align:center}.b{font-weight:700}
  </style></head><body>${sheet.innerHTML}</body></html>`);
  w.document.close();
  w.focus();
  w.print();
}

// ── Dashboard, Format Cards & History ─────────────────────────────────────────
async function loadRecordsAndDashboard() {
  try {
    const res = await qApi("/records");
    qState.records = res.records || [];
    const total = qState.records.length;
    if ($("#mfqSavedCountPill")) {
      $("#mfqSavedCountPill").textContent = String(total);
    }
    const finals = qState.records.filter((r) => r.status === "final").length;
    const drafts = qState.records.filter((r) => r.status === "draft").length;
    const activeFormats = qState.templates.filter((t) => t.status === "active").length;

    if ($("#mfqDashKpis")) {
      $("#mfqDashKpis").innerHTML = `
        <div class="stat"><div class="stat-k">Active Formats</div><div class="stat-v">${activeFormats} / ${qState.templates.length || 5}</div></div>
        <div class="stat"><div class="stat-k">Final Quotations</div><div class="stat-v">${finals}</div></div>
        <div class="stat"><div class="stat-k">Saved Drafts</div><div class="stat-v">${drafts}</div></div>
        <div class="stat"><div class="stat-k">Total Saved</div><div class="stat-v">${total}</div></div>
      `;
    }
    renderDashCostChart();
    renderRecordsTable("#mfqDashRecentList", qState.records.slice(0, 8));
  } catch (err) {
    toast(`Failed loading dashboard: ${err.message}`, true);
  }
}

function renderDashCostChart() {
  const card = $("#mfqDashChartCard");
  const wrap = $("#mfqDashChart");
  const s = qState.result?.summary;
  if (!card || !wrap || !s) return;
  const total = Number(s.total_cost_per_piece_rs) || 0;
  if (total <= 0) { card.hidden = true; return; }
  card.hidden = false;
  const bars = Array.isArray(s.breakdown_bars)
    ? s.breakdown_bars.map((b) => [b.label, Number(b.cost_pc) || 0, b.color || "#0c6980"]).filter(([, v]) => v > 0)
    : [
        ["A. Material Cost", Number(s.a_material_cost_pc) || 0, "#0c6980"],
        ["B. Process Cost", Number(s.b_process_cost_pc) || 0, "#0284c7"],
        ["C. Internal Transport", Number(s.c_transport_cost_pc) || 0, "#0ea5e9"],
        ["D. Packing Cost", Number(s.d_packing_cost_pc) || 0, "#14b8a6"],
        ["E. Other & Profit", Number(s.e_other_cost_pc) || 0, "#f59e0b"],
        [s.taper_lock_bush_label || "Bought-Out Assembly", Number(s.taper_lock_bush_cost) || 0, "#16a34a"],
      ].filter(([, v]) => v > 0);
  wrap.innerHTML = bars
    .map(([lbl, val, col]) => {
      const pct = Math.min(100, Math.max(1, (val / total) * 100));
      return `
        <div class="mfq-chart-row">
          <div class="mfq-chart-lbl">${esc(lbl)}</div>
          <div class="mfq-chart-track"><div class="mfq-chart-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
          <div class="mfq-chart-val">&#8377; ${fmt2(val)} (${pct.toFixed(1)}%)</div>
        </div>`;
    })
    .join("");
}

function renderTemplatesGrid() {
  const grid = $("#mfqFormatGrid");
  if (!grid) return;
  grid.innerHTML = (qState.templates || [])
    .map((t) => {
      const active = t.status === "active";
      return `
        <div class="mfq-format-card ${active ? "active" : "pending"}">
          <div class="mfq-fc-top">
            <span class="badge ${active ? "ok" : "warn"}">${esc(t.code)}</span>
            <span class="hint">${active ? "Verified Engine + Excel & PDF" : "Reference Template Needed"}</span>
          </div>
          <h4>${esc(t.name)}</h4>
          <p class="hint" style="margin:6px 0 10px">${esc(t.description)}</p>
          <ul class="mfq-fc-secs">${(t.sections || []).map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
          <div class="row" style="gap:8px;margin-top:auto;padding-top:10px">
            ${
              active
                ? `<button type="button" class="btn primary sm" data-tpl-blank="${esc(t.format_id)}">Start Quotation</button>`
                : `<button type="button" class="btn sm" disabled>Awaiting Excel / PDF Template</button>`
            }
          </div>
        </div>
      `;
    })
    .join("");

  $$("[data-tpl-blank]", grid).forEach((b) =>
    b.addEventListener("click", () => loadStarter(b.dataset.tplBlank, "blank", true))
  );
  $$("[data-tpl-sample]", grid).forEach((b) =>
    b.addEventListener("click", () => loadStarter(b.dataset.tplSample, "sample", true))
  );
}

async function runHistorySearch() {
  const params = new URLSearchParams();
  const s = $("#mfqSearchInput")?.value.trim();
  const st = $("#mfqStatusFilter")?.value;
  const fmt = $("#mfqFormatFilter")?.value;
  const df = $("#mfqDateFrom")?.value;
  const dt = $("#mfqDateTo")?.value;
  if (s) params.set("search", s);
  if (st) params.set("status", st);
  if (fmt) params.set("format_id", fmt);
  if (df) params.set("date_from", df);
  if (dt) params.set("date_to", dt);
  try {
    const res = await qApi(`/records?${params.toString()}`);
    renderRecordsTable("#mfqHistoryTableWrap", res.records || []);
  } catch (err) {
    toast(`Search failed: ${err.message}`, true);
  }
}

function renderRecordsTable(targetSel, items) {
  const wrap = $(targetSel);
  if (!wrap) return;
  if (!items.length) {
  wrap.innerHTML = `<div class="hint" style="padding:12px">No quotations match your criteria yet. Click <b>+ New GUIC Quotation</b> or <b>Open NSK Format 01 Sample</b> to create one.</div>`;
    return;
  }
  wrap.innerHTML = `
    <table class="tbl">
      <thead>
        <tr>
          <th>Quote #</th>
          <th>Part Name / Number</th>
          <th>Customer / Supplier</th>
          <th>Format</th>
          <th>Status</th>
          <th class="ar">Total / Piece (&#8377;)</th>
          <th>Date</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody>
        ${items
          .map(
            (r) => `
          <tr>
            <td><b>${esc(r.quote_number)}</b><div class="hint" style="font-size:11px">v${r.version}</div></td>
            <td><div>${esc(r.part_name || r.title)}</div><div class="hint" style="font-size:11px">${esc(r.part_number)}</div></td>
            <td>${esc(r.customer_name || r.supplier_name || "-")}</td>
            <td>${esc(r.format_id.toUpperCase())}</td>
            <td><span class="badge ${r.status === "final" ? "ok" : "warn"}">${esc(r.status.toUpperCase())}</span></td>
            <td class="ar b">&#8377; ${fmt2(r.total_unit_cost)}</td>
            <td>${esc(r.quotation_date || (r.updated_at || "").slice(0, 10))}</td>
            <td>
              <div class="row" style="gap:4px;flex-wrap:wrap">
                <button type="button" class="btn sm" data-rec-open="${esc(r.id)}">Open</button>
                <button type="button" class="btn sm" data-rec-dup="${esc(r.id)}">Duplicate</button>
                <a class="btn sm" href="${Q_API}/records/${encodeURIComponent(r.id)}/export/excel" target="_blank" style="text-decoration:none">Excel</a>
                <a class="btn sm" href="${Q_API}/records/${encodeURIComponent(r.id)}/export/pdf" target="_blank" style="text-decoration:none">PDF</a>
                <button type="button" class="btn sm" data-rec-del="${esc(r.id)}" style="color:var(--bad)">Del</button>
              </div>
            </td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  $$("[data-rec-open]", wrap).forEach((b) => b.addEventListener("click", () => openSavedQuotation(b.dataset.recOpen)));
  $$("[data-rec-dup]", wrap).forEach((b) =>
    b.addEventListener("click", async () => {
      const dup = await qApi(`/records/${encodeURIComponent(b.dataset.recDup)}/duplicate`, { method: "POST" });
      toast(`Duplicated as ${dup.quote_number}`);
      await loadRecordsAndDashboard();
      if (qState.view === "history") await runHistorySearch();
    })
  );
  $$("[data-rec-del]", wrap).forEach((b) =>
    b.addEventListener("click", async () => {
      const ok = await window._nanviConfirm?.({
        title: "Delete Quotation?",
        message: "This will permanently delete this saved quotation and its revision history.",
        confirmText: "Delete",
        danger: true,
      });
      if (ok === false) return;
      await qApi(`/records/${encodeURIComponent(b.dataset.recDel)}`, { method: "DELETE" });
      toast("Quotation deleted");
      await loadRecordsAndDashboard();
      if (qState.view === "history") await runHistorySearch();
    })
  );
}

// ── Master Data Management ────────────────────────────────────────────────────
function renderMasterManager() {
  const cat = qState.masterCategory;
  const items = qState.masterData[cat] || [];
  const tableWrap = $("#mfqMasterTableWrap");
  const formCard = $("#mfqMasterFormCard");
  if (!tableWrap || !formCard) return;

  tableWrap.innerHTML = `
    <table class="tbl">
      <thead><tr><th>Name</th><th>Parameters</th><th>Actions</th></tr></thead>
      <tbody>
        ${items
          .map(
            (it) => `
          <tr>
            <td><b>${esc(it.name)}</b></td>
            <td style="font-size:11.5px;color:var(--mut)">${esc(
              Object.entries(it.data || {})
                .filter(([, v]) => typeof v !== "object")
                .slice(0, 6)
                .map(([k, v]) => `${k}: ${v}`)
                .join(" | ")
            )}</td>
            <td>
              <div class="row" style="gap:4px">
                <button type="button" class="btn sm" data-md-edit="${esc(it.id)}">Edit</button>
                <button type="button" class="btn sm" data-md-del="${esc(it.id)}" style="color:var(--bad)">Delete</button>
              </div>
            </td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  const editing = items.find((i) => i.id === qState.masterEditId) || null;
  formCard.innerHTML = buildMasterFormHtml(cat, editing);

  $$("[data-md-edit]", tableWrap).forEach((b) =>
    b.addEventListener("click", () => {
      qState.masterEditId = b.dataset.mdEdit;
      renderMasterManager();
    })
  );
  $$("[data-md-del]", tableWrap).forEach((b) =>
    b.addEventListener("click", async () => {
      await qApi(`/master-data/${encodeURIComponent(cat)}/${encodeURIComponent(b.dataset.mdDel)}`, { method: "DELETE" });
      await refreshMasterData();
      renderMasterManager();
      toast("Master item deleted");
    })
  );

  $("#mfqMasterSaveBtn", formCard)?.addEventListener("click", async () => {
    const name = $("#mfqMdName", formCard)?.value.trim();
    if (!name) {
      toast("Name is required", true);
      return;
    }
    const data = {};
    $$("[data-md-key]", formCard).forEach((el) => {
      const k = el.dataset.mdKey;
      if (el.type === "number") data[k] = el.value === "" ? null : Number(el.value);
      else if (el.dataset.mdJson === "true") {
        try { data[k] = JSON.parse(el.value || "[]"); } catch { data[k] = []; }
      } else data[k] = el.value;
    });
    if (cat === "materials" && !data.grade) data.grade = name;
    await qApi(`/master-data/${encodeURIComponent(cat)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: qState.masterEditId, name, data }),
    });
    qState.masterEditId = null;
    await refreshMasterData();
    renderMasterManager();
    toast("Master data saved!");
  });

  $("#mfqMasterCancelBtn", formCard)?.addEventListener("click", () => {
    qState.masterEditId = null;
    renderMasterManager();
  });
}

async function refreshMasterData() {
  const res = await qApi("/master-data");
  qState.masterData = res.master_data || qState.masterData;
  populatePresetDropdowns();
}

function buildMasterFormHtml(cat, editing) {
  const d = editing?.data || {};
  const fieldDefs = {
    materials: [
      ["description", "Description", "text", d.description || ""],
      ["density_g_cm3", "Density (g/cm³)", "number", d.density_g_cm3 ?? 7.85],
      ["landed_price_per_kg", "Landed Price/kg (₹)", "number", d.landed_price_per_kg ?? 70],
      ["scrap_rate_per_kg", "Scrap Rate/kg (₹)", "number", d.scrap_rate_per_kg ?? 24],
      ["scrap_ratio_pct", "Scrap Ratio (%)", "number", d.scrap_ratio_pct ?? 80],
    ],
    machines: [
      ["mhr", "Machine Hour Rate (₹/hr)", "number", d.mhr ?? 180],
      ["mode", "Mode (timed / fixed)", "text", d.mode || "timed"],
      ["default_et_pct", "Default ET Ratio (%)", "number", d.default_et_pct ?? 50],
      ["notes", "Notes", "text", d.notes || ""],
    ],
    operations: [
      ["operation", "Op Code (e.g. CNC #10)", "text", d.operation || "CNC #10"],
      ["machine", "Machine", "text", d.machine || "CNC LATHE"],
      ["mhr", "MHR (₹/hr)", "number", d.mhr ?? 180],
      ["mode", "Mode (timed / fixed)", "text", d.mode || "timed"],
      ["nett_ct_secs", "Nett C/T (secs)", "number", d.nett_ct_secs ?? 300],
      ["et_ratio_pct", "ET Ratio (%)", "number", d.et_ratio_pct ?? 50],
      ["manual_cost_pc", "Fixed Cost/pc (if fixed)", "number", d.manual_cost_pc ?? ""],
    ],
    overheads: [
      ["icc_pct", "ICC on RM (%)", "number", d.icc_pct ?? 2.5],
      ["admin_pct", "Admin on RM+Proc (%)", "number", d.admin_pct ?? 2.5],
      ["oh_pct", "OH on Process (%)", "number", d.oh_pct ?? 5.0],
      ["rejection_pct", "Rejection on RM+Proc (%)", "number", d.rejection_pct ?? 2.0],
      ["profit_pct", "Profit on RM+Proc (%)", "number", d.profit_pct ?? 10.0],
    ],
    transport_presets: [
      ["no_of_pcs", "No. of pcs / trip", "number", d.no_of_pcs ?? 50],
      ["distance_km", "Distance (km)", "number", d.distance_km ?? 150],
      ["mileage_km_per_ltr", "Mileage (km/ltr)", "number", d.mileage_km_per_ltr ?? 4],
      ["fuel_cost_per_ltr", "Fuel Cost/ltr", "number", d.fuel_cost_per_ltr ?? 95],
      ["exp_per_trip", "Exp/trip (₹)", "number", d.exp_per_trip ?? 3000],
      ["driver_wages", "Driver Wages (₹)", "number", d.driver_wages ?? 800],
      ["depreciation_cost", "Depreciation (₹)", "number", d.depreciation_cost ?? 240],
      ["maintenance_cost", "Maintenance (₹)", "number", d.maintenance_cost ?? 404],
      ["toll_fee", "Toll Fee (₹)", "number", d.toll_fee ?? 300],
      ["profit_on_trip_pct", "Profit on Trip (%)", "number", d.profit_on_trip_pct ?? 10],
    ],
    packing_presets: [
      ["bin_l_mm", "Bin L (mm)", "number", d.bin_l_mm ?? 360],
      ["bin_w_mm", "Bin W (mm)", "number", d.bin_w_mm ?? 260],
      ["bin_h_mm", "Bin H (mm)", "number", d.bin_h_mm ?? 175],
      ["price_per_bin", "Price / Bin (₹)", "number", d.price_per_bin ?? 400],
      ["bins_reqd", "Bins Reqd", "number", d.bins_reqd ?? 100],
      ["assumed_bin_life_years", "Bin Life (years)", "number", d.assumed_bin_life_years ?? 1],
      ["annual_vol", "Annual Volume", "number", d.annual_vol ?? 30000],
    ],
  }[cat] || [];

  return `
    <h4>${editing ? `Edit: ${esc(editing.name)}` : `Add New ${esc(cat.replace("_", " "))}`}</h4>
    <div style="margin-top:10px;display:flex;flex-direction:column;gap:8px">
      <div>
        <label class="mfq-lbl">Item Name</label>
        <input type="text" class="inp sm" id="mfqMdName" value="${esc(editing?.name || "")}" placeholder="Enter name"/>
      </div>
      ${fieldDefs
        .map(
          ([k, label, type, val]) => `
        <div>
          <label class="mfq-lbl">${esc(label)}</label>
          <input type="${type}" class="inp sm" data-md-key="${esc(k)}" value="${esc(val ?? "")}" step="any"/>
        </div>`
        )
        .join("")}
      <div class="row" style="gap:8px;margin-top:6px">
        <button type="button" class="btn primary sm" id="mfqMasterSaveBtn">${editing ? "Update Item" : "Add Item"}</button>
        ${editing ? `<button type="button" class="btn sm" id="mfqMasterCancelBtn">Cancel</button>` : ""}
      </div>
    </div>
  `;
}
