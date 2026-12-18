/**
 * Nanvi Manufacturing AI — Step 10: Measurement Calculation Engine UI Module.
 * Connects extracted drawing characteristics, calibrated instrument registry,
 * decimal-safe metrology formulas, CMM/Geometry/GD&T calculators, SPC analytics,
 * NCR disposition, append-only audit trail, and Excel/PDF/CSV/JSON reporting.
 */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const mcState = {
  workspace: null,
  instruments: [],
  activeTab: "halved",
  selectedChar: null,
  lastCalc: null,
  lastHalved: null,
  lastCmm: null,
  lastGeo: null,
  lastGdt: null,
  lastSpc: null,
  sortedChars: [],
  autoLoadedProjId: "",
  getProject: null,
  getUser: null,
  toast: null,
  initialized: false,
};

async function mcApi(path, opts = {}) {
  const r = await fetch(`/api/d3/metrology${path}`, opts);
  if (!r.ok) {
    let msg = await r.text();
    try {
      const j = JSON.parse(msg);
      msg = j.detail?.message || j.detail || msg;
    } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r.json();
}

function statusBadge(status) {
  const s = String(status || "NOT_EVALUATED").toUpperCase();
  if (s === "PASS" || s === "WITHIN_LIMITS" || s === "WITHIN_ZONE_SCREENING" || s === "CALIBRATED") {
    return `<span class="badge ok">${esc(status)}</span>`;
  }
  if (s === "FAIL" || s === "OUT_OF_LIMITS" || s === "OUT_OF_ZONE" || s === "EXPIRED" || s === "OPEN") {
    return `<span class="badge bad">${esc(status)}</span>`;
  }
  return `<span class="badge warn">${esc(status)}</span>`;
}

function switchMcTab(tabId) {
  mcState.activeTab = tabId;
  $$("#mcSubTabs [data-mc-tab]").forEach((b) => {
    const active = b.dataset.mcTab === tabId;
    b.classList.toggle("on", active);
    b.setAttribute("aria-selected", String(active));
  });
  $$("#screenMetrology .mc-pane").forEach((p) => {
    p.hidden = p.dataset.mcPane !== tabId;
  });
}

function renderHeaderAndKpis() {
  const proj = mcState.getProject?.();
  const ws = mcState.workspace;
  const modeBanner = $("#mcStandaloneBanner");
  const expRow = $("#mcExportBar");

  if (!proj) {
    if (modeBanner) modeBanner.hidden = false;
    if (expRow) expRow.hidden = true;
    return;
  }

  if (modeBanner) modeBanner.hidden = true;
  if (expRow) expRow.hidden = false;
  const pid = encodeURIComponent(proj.id);
  if ($("#mcDlXlsx")) $("#mcDlXlsx").href = `/api/d3/metrology/projects/${pid}/export/xlsx`;
  if ($("#mcDlPdf")) $("#mcDlPdf").href = `/api/d3/metrology/projects/${pid}/export/pdf`;
  if ($("#mcDlCsv")) $("#mcDlCsv").href = `/api/d3/metrology/projects/${pid}/export/csv`;
  if ($("#mcDlJson")) $("#mcDlJson").href = `/api/d3/metrology/projects/${pid}/export/json`;

  const meta = ws?.project || {};
  if ($("#mcStdChip")) {
    $("#mcStdChip").textContent = `${meta.standard_profile || "ISO_GPS"} · ${meta.general_tolerance || "ISO 2768-m"} · ${(meta.default_unit || "mm").toUpperCase()} · 20°C`;
  }
}

function _sortBalloonNum(a, b) {
  const pa = parseInt(String(a.balloon_number || "").replace(/\D+/g, ""), 10);
  const pb = parseInt(String(b.balloon_number || "").replace(/\D+/g, ""), 10);
  const na = Number.isNaN(pa) ? 999999 : pa;
  const nb = Number.isNaN(pb) ? 999999 : pb;
  if (na !== nb) return na - nb;
  return String(a.balloon_number || "").localeCompare(String(b.balloon_number || ""));
}

function populateQuickCharPicker() {
  const sel = $("#mcQuickCharSel");
  const lbl = $("#mcToggleAllCharsLbl");
  const chars = [...(mcState.workspace?.characteristics || [])].sort(_sortBalloonNum);
  mcState.sortedChars = chars;

  if (lbl) {
    const isOpen = !$("#mcAllCharsDrawer")?.hidden;
    lbl.innerHTML = `All Balloons (${chars.length}) ${isOpen ? "&#9652;" : "&#9662;"}`;
  }
  if (!sel) return;
  const curId = $("#mcCharId")?.value || mcState.selectedChar?.id || "";
  sel.innerHTML =
    `<option value="">— Manual Entry / Select a Balloon (${chars.length}) —</option>` +
    chars
      .map((c) => {
        const st = c.latest_record ? ` [${c.latest_record.conformity_status}]` : "";
        return `<option value="${esc(c.id)}">B${esc(c.balloon_number)} · ${esc(c.original_value)} — ${esc(c.feature_name)}${esc(st)}</option>`;
      })
      .join("");
  if (curId && chars.some((c) => c.id === curId)) {
    sel.value = curId;
  }
  const hasMany = chars.length > 0;
  if ($("#mcPrevCharBtn")) $("#mcPrevCharBtn").disabled = !hasMany;
  if ($("#mcNextCharBtn")) $("#mcNextCharBtn").disabled = !hasMany;
}

function renderCharacteristicsTable() {
  const tbody = $("#mcCharsTbl tbody");
  const gdtBody = $("#mcGdtQuickTbl tbody");
  if (!tbody) return;

  const proj = mcState.getProject?.();
  if (!proj || !mcState.workspace) {
    tbody.innerHTML = `<tr><td colspan="10" class="hint" style="padding:18px;text-align:center">No drawing loaded yet. Upload a drawing in Step 1 to auto-extract every ballooned characteristic, or switch to the <b>Instrument &amp; Tolerance Calculator</b> tab to calculate standalone values immediately.</td></tr>`;
    if (gdtBody) gdtBody.innerHTML = `<tr><td colspan="6" class="hint" style="padding:12px;text-align:center">Upload a drawing to auto-populate GD&amp;T controls.</td></tr>`;
    return;
  }

  const q = ($("#mcCharSearch")?.value || "").trim().toLowerCase();
  const list = (mcState.workspace.characteristics || []).filter((c) => {
    if (!q) return true;
    return `${c.balloon_number} ${c.feature_name} ${c.original_value} ${c.category} ${c.measurement_system}`.toLowerCase().includes(q);
  });

  tbody.innerHTML = list.length
    ? list
        .map((c) => {
          const tolBadge = c.requires_engineer_confirmation
            ? `<span class="badge warn" title="Tolerance inferred from general tolerance — confirm before approval">${esc(c.tolerance_source.replace(/_/g, " "))}</span>`
            : `<span class="badge ok">Drawing Spec</span>`;
          const latest = c.latest_record;
          const latestCell = latest
            ? `${statusBadge(latest.conformity_status)}<div class="hint mono-num" style="font-size:11px;margin-top:2px">${esc(latest.corrected_value)} ${esc(latest.unit)} (${c.measurement_count})</div>`
            : `<span class="hint">Not measured</span>`;
          return `
            <tr data-mc-cid="${esc(c.id)}">
              <td class="mono-num"><b>B${esc(c.balloon_number)}</b></td>
              <td>
                <b>${esc(c.feature_name)}</b>
                <div class="hint" style="font-size:11px">${esc(c.category)}</div>
              </td>
              <td class="mono-num">${esc(c.original_value)}</td>
              <td class="mono-num">${c.nominal ?? "—"} ${esc(c.unit)}</td>
              <td class="mono-num">${c.upper_deviation != null ? `+${String(c.upper_deviation).replace(/^\+/, "")}` : "—"} / ${c.lower_deviation ?? "—"}</td>
              <td class="mono-num">${c.lsl ?? "—"} .. ${c.usl ?? "—"}</td>
              <td class="mono-num">${c.required_gauge_resolution_10to1 ? `≤ ${c.required_gauge_resolution_10to1}` : "—"}</td>
              <td>
                <div>${esc(c.measurement_system)}</div>
                <div style="margin-top:2px">${tolBadge}</div>
              </td>
              <td>${latestCell}</td>
              <td>
                <button type="button" class="btn primary sm" data-mc-load-char="${esc(c.id)}">Evaluate</button>
              </td>
            </tr>
          `;
        })
        .join("")
    : `<tr><td colspan="10" class="hint" style="padding:16px;text-align:center">No matching characteristics found.</td></tr>`;

  // Populate GD&T controls quick-load table
  if (gdtBody) {
    const gdts = mcState.workspace.gdt_controls || [];
    gdtBody.innerHTML = gdts.length
      ? gdts
          .map(
            (g) => `
          <tr>
            <td style="font-size:16px;font-weight:700">${esc(g.symbol)}</td>
            <td><b>${esc(g.control_name)}</b><div class="hint" style="font-size:11px">${esc(g.category)}</div></td>
            <td class="mono-num">${esc(g.original_value || g.tolerance_zone)}</td>
            <td class="mono-num">${esc(g.modifier)} · DRF: ${esc(g.datum_reference_frame || "None")}</td>
            <td>${esc(g.inspection_instrument)}</td>
            <td><button type="button" class="btn sm" data-mc-load-gdt="${esc(g.id)}">Load in GD&amp;T</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="hint" style="padding:12px;text-align:center">No GD&amp;T callouts extracted for this drawing yet (you can still evaluate any GD&amp;T position manually in the CMM &amp; GD&amp;T tab).</td></tr>`;
  }

  // Populate SPC characteristic selector
  const spcSel = $("#mcSpcCharSel");
  if (spcSel) {
    const prev = spcSel.value;
    spcSel.innerHTML =
      `<option value="">— Manual LSL / USL Entry —</option>` +
      (mcState.workspace.characteristics || [])
        .filter((c) => c.lsl != null && c.usl != null)
        .map(
          (c) =>
            `<option value="${esc(c.id)}">B${esc(c.balloon_number)} · ${esc(c.feature_name)} (${c.lsl} .. ${c.usl} ${c.unit})</option>`
        )
        .join("");
    if (prev) spcSel.value = prev;
  }
}

function populateInstrumentDropdown() {
  const sel = $("#mcInstrumentSel");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML =
    `<option value="">Manual / Unregistered Instrument</option>` +
    mcState.instruments
      .map(
        (i) =>
          `<option value="${esc(i.id)}">${esc(i.instrument_code)} · ${esc(i.make_model || i.instrument_type)} [Res: ${esc(i.resolution)} ${esc(i.unit)} · ${esc(i.calibration_status)}]</option>`
      )
      .join("");
  if (prev) sel.value = prev;
  syncInstrumentCalibrationBadge();
}

function syncInstrumentCalibrationBadge() {
  const sel = $("#mcInstrumentSel");
  const badge = $("#mcInstCalBadge");
  if (!sel || !badge) return;
  const inst = mcState.instruments.find((x) => x.id === sel.value);
  if (!inst) {
    badge.innerHTML = `<span class="badge warn">Manual Entry (Verify Calibration)</span>`;
    return;
  }
  badge.innerHTML = `${statusBadge(inst.calibration_status)} <span class="hint mono-num">Due: ${esc(inst.calibration_due_date || "N/A")} · Cert: ${esc(inst.certificate_reference || "—")} · Default U: ±${esc(inst.default_uncertainty)} ${esc(inst.unit)}</span>`;
}

function syncMethodInputPanels() {
  const method = $("#mcMethodSel")?.value || "vernier_caliper";
  $$("#mcMethodFields .mc-method-group").forEach((g) => {
    const methods = (g.dataset.mcMethods || "").split(",");
    g.hidden = !methods.includes(method);
  });
  syncHeightSubmode();
}

function syncHeightSubmode() {
  const hm = $("#mcHeightMode")?.value || "direct";
  const diffBox = $("#mcHeightDiffFields");
  const gbBox = $("#mcHeightGbFields");
  if (diffBox) diffBox.hidden = hm !== "difference";
  if (gbBox) gbBox.hidden = hm !== "gauge_block";
}

function updateLiveSpecStrip() {
  const strip = $("#mcLiveSpecStrip");
  if (!strip) return;
  const n = parseFloat($("#mcNominal")?.value);
  const ut = parseFloat($("#mcUpperTol")?.value);
  const lt = parseFloat($("#mcLowerTol")?.value);
  const unit = $("#mcUnit")?.value || "mm";
  const signed = !!$("#mcSignedMode")?.checked;
  const halved = !!$("#mcHalvedMode")?.checked;

  if ([n, ut, lt].some((x) => Number.isNaN(x))) {
    strip.innerHTML = `<span class="hint">Enter Nominal + Upper/Lower tolerances to preview LSL, USL, Midpoint &amp; &frac12; Center Safe Target.</span>`;
    return;
  }
  const usl = n + ut;
  const lsl = signed ? n + lt : n - Math.abs(lt);
  if (lsl > usl) {
    strip.innerHTML = `<span class="badge bad">Invalid: LSL (${lsl.toFixed(4)}) &gt; USL (${usl.toFixed(4)})</span>`;
    return;
  }
  const mid = (lsl + usl) / 2;
  const width = usl - lsl;
  const hLsl = lsl / 2;
  const hUsl = usl / 2;
  const hMid = mid / 2;
  const hMidR = Math.round(hMid * 100) / 100;
  const hSafe = Math.floor(Math.min(hUsl - hMidR, hMidR - hLsl) * 100) / 100;

  strip.innerHTML = `
    <span class="mc-spec-pill"><b>Full:</b> <span class="mono-num">${lsl.toFixed(4)} .. ${usl.toFixed(4)} ${esc(unit)}</span></span>
    <span class="mc-spec-pill"><b>Mid:</b> <span class="mono-num">${mid.toFixed(4)} &plusmn; ${(width / 2).toFixed(4)}</span></span>
    <span class="mc-spec-pill highlight"><b>&frac12; Center:</b> <span class="mono-num">${hLsl.toFixed(4)} .. ${hUsl.toFixed(4)}</span></span>
    ${hSafe > 0 ? `<span class="mc-spec-pill highlight"><b>Safe &frac12; Target:</b> <span class="mono-num">${hMidR.toFixed(2)} &plusmn; ${hSafe.toFixed(2)} ${esc(unit)}</span></span>` : ""}
    ${halved ? `<span class="badge info">Halved (&divide;2) Mode Active</span>` : ""}
  `;
}

function loadCharacteristicIntoCalculator(charId, { silent = false, switchTab = true } = {}) {
  const ch = (mcState.workspace?.characteristics || []).find((c) => c.id === charId);
  if (!ch) return;
  mcState.selectedChar = ch;
  if ($("#mcCharId")) $("#mcCharId").value = ch.id;
  if ($("#mcQuickCharSel")) $("#mcQuickCharSel").value = ch.id;
  if ($("#mcBalloon")) $("#mcBalloon").value = ch.balloon_number || "";
  if ($("#mcFeatureName")) $("#mcFeatureName").value = ch.feature_name || "";
  if ($("#mcOrigSpec")) $("#mcOrigSpec").value = ch.original_value || "";
  if ($("#mcNominal")) $("#mcNominal").value = ch.nominal ?? "";
  if ($("#mcUpperTol")) $("#mcUpperTol").value = ch.upper_deviation ?? "";
  if ($("#mcLowerTol")) $("#mcLowerTol").value = ch.lower_deviation ?? "";
  if ($("#mcUnit")) $("#mcUnit").value = ch.unit || "mm";
  if ($("#mcSignedMode")) $("#mcSignedMode").checked = true;
  if ($("#mcHalvedMode")) $("#mcHalvedMode").checked = false;
  if ($("#mcCharVerified")) $("#mcCharVerified").checked = !ch.requires_engineer_confirmation;
  if ($("#mcStdProfile")) $("#mcStdProfile").value = mcState.workspace?.project?.standard_profile || "ISO_GPS";

  if ($("#mcMethodSel")) {
    const targetMethod = ["vernier_caliper", "micrometer", "height_gauge", "bore_gauge", "depth_gauge", "dial_indicator"].includes(ch.recommended_method)
      ? ch.recommended_method
      : "manual";
    $("#mcMethodSel").value = targetMethod;
    syncMethodInputPanels();
  }
  if ($("#mcInstrumentSel") && ch.recommended_instrument_id) {
    $("#mcInstrumentSel").value = ch.recommended_instrument_id;
    syncInstrumentCalibrationBadge();
  }
  if ($("#mcUncCal") && ch.recommended_uncertainty) {
    $("#mcUncCal").value = ch.recommended_uncertainty;
  }
  if ($("#mcMasterSize") && ch.nominal) {
    $("#mcMasterSize").value = ch.nominal;
  }

  updateLiveSpecStrip();
  if ($("#mcAllCharsDrawer")) {
    $("#mcAllCharsDrawer").hidden = true;
    if ($("#mcToggleAllCharsBtn")) $("#mcToggleAllCharsBtn").setAttribute("aria-expanded", "false");
    if ($("#mcToggleAllCharsLbl")) $("#mcToggleAllCharsLbl").innerHTML = `All Balloons (${mcState.sortedChars.length}) &#9662;`;
  }
  if (switchTab) {
    switchMcTab("calc");
  }
  if (!silent) {
    mcState.toast?.(`Loaded B${ch.balloon_number} (${ch.original_value}) into Calculator.`);
  }
}

function collectMeasurementPayload() {
  const method = $("#mcMethodSel")?.value || "manual";
  const inst = mcState.instruments.find((x) => x.id === $("#mcInstrumentSel")?.value);
  const unit = $("#mcUnit")?.value || "mm";
  const uList = [];
  const addU = (id, name) => {
    const raw = $(id)?.value;
    if (raw !== undefined && String(raw).trim() !== "" && Number(raw) >= 0) {
      uList.push({ name, value: String(raw).trim() });
    }
  };
  addU("#mcUncRep", "repeatability");
  addU("#mcUncCal", "calibration");
  addU("#mcUncTherm", "thermal");
  addU("#mcUncOp", "operator");

  const payload = {
    characteristic_id: $("#mcCharId")?.value || "",
    balloon_number: $("#mcBalloon")?.value || "",
    feature_name: $("#mcFeatureName")?.value || "Characteristic",
    original_spec: $("#mcOrigSpec")?.value || "",
    standard_profile: $("#mcStdProfile")?.value || "ISO_GPS",
    method,
    instrument_id: inst?.id || "",
    instrument_code: inst?.instrument_code || "MANUAL",
    calibration_status: inst?.calibration_status || ($("#mcCalOverride")?.value || "Calibrated"),
    operator: $("#mcOperator")?.value || mcState.getUser?.()?.username || "engineer",
    lot_number: $("#mcLotNo")?.value || "",
    temperature_c: $("#mcTempC")?.value || "20.0",
    unit,
    actual_unit: $("#mcActualUnit")?.value || unit,
    allow_unit_conversion: !!$("#mcAllowUnitConv")?.checked,
    nominal: $("#mcNominal")?.value,
    upper_tol: $("#mcUpperTol")?.value,
    lower_tol: $("#mcLowerTol")?.value,
    signed_mode: !!$("#mcSignedMode")?.checked,
    halved_mode: !!$("#mcHalvedMode")?.checked,
    split_factor: 2,
    decision_rule: $("#mcDecisionRule")?.value || "guard_band",
    guard_band_multiplier: $("#mcGuardMult")?.value || "1",
    coverage_factor: $("#mcCoverageK")?.value || "2",
    uncertainty_components: uList,
    characteristic_verified: !!$("#mcCharVerified")?.checked,
    engineer_notes: $("#mcEngNotes")?.value || "",
  };

  if (method === "vernier_caliper") {
    payload.main_scale = $("#mcVernMs")?.value;
    payload.aligned_divisions = $("#mcVernDiv")?.value || "0";
    payload.least_count = $("#mcVernLc")?.value || "0.02";
    payload.digital_reading = $("#mcVernDig")?.value || "";
    payload.zero_error = $("#mcZeroErr")?.value || "0";
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else if (method === "micrometer") {
    payload.sleeve = $("#mcMicSleeve")?.value;
    payload.thimble_divisions = $("#mcMicThimble")?.value || "0";
    payload.least_count = $("#mcMicLc")?.value || "0.01";
    payload.digital_reading = $("#mcMicDig")?.value || "";
    payload.zero_error = $("#mcZeroErr")?.value || "0";
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else if (method === "height_gauge") {
    payload.height_mode = $("#mcHeightMode")?.value || "direct";
    payload.indicated_height = $("#mcHeightVal")?.value;
    payload.reference_height = $("#mcHeightRefH")?.value;
    payload.reference_reading = $("#mcHeightRefR")?.value;
    payload.master_value = $("#mcHeightMaster")?.value;
    payload.instrument_master_value = $("#mcHeightInstMaster")?.value;
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else if (method === "bore_gauge" || method === "comparator") {
    payload.master_size = $("#mcMasterSize")?.value;
    payload.master_indication = $("#mcMasterInd")?.value || "0";
    payload.workpiece_indication = $("#mcWorkInd")?.value;
    payload.sign_convention = Number($("#mcSignConv")?.value || 1);
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else if (method === "depth_gauge") {
    payload.indicated_depth = $("#mcDepthVal")?.value;
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else if (method === "dial_indicator") {
    payload.readings = $("#mcDialReadings")?.value || "";
    payload.reference_reading = $("#mcDialRef")?.value || "";
    payload.dial_eval_target = $("#mcDialTarget")?.value || "tir";
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  } else {
    payload.actual = $("#mcManualActual")?.value;
    payload.readings = $("#mcManualRepeats")?.value || "";
    payload.calibration_correction = $("#mcCalCorr")?.value || "0";
  }
  return payload;
}

function buildToleranceVisualSvg(tol, decRes) {
  if (!tol) return "";
  const lsl = parseFloat(tol.lsl);
  const usl = parseFloat(tol.usl);
  const nom = parseFloat(tol.nominal);
  const act = parseFloat(tol.actual);
  const u = parseFloat(decRes?.expanded_uncertainty || 0);
  if ([lsl, usl, nom, act].some((x) => Number.isNaN(x))) return "";

  const width = Math.max(usl - lsl, 1e-6);
  const pad = width * 0.45;
  const lo = Math.min(lsl, act - u) - pad * 0.35;
  const hi = Math.max(usl, act + u) + pad * 0.35;
  const span = Math.max(hi - lo, 1e-6);
  const xOf = (v) => 28 + ((v - lo) / span) * 404;

  const xLsl = xOf(lsl);
  const xUsl = xOf(usl);
  const xNom = xOf(nom);
  const xAct = xOf(act);
  const xUlo = xOf(act - u);
  const xUhi = xOf(act + u);
  const st = decRes?.conformity_status || "REVIEW_REQUIRED";
  const dotColor = st === "PASS" ? "#16a34a" : st === "FAIL" ? "#dc2626" : "#d97706";

  return `
    <div class="mc-gauge-box">
      <div class="mc-gauge-title">Specification Band &amp; Uncertainty Interval Visualization</div>
      <svg viewBox="0 0 460 88" class="mc-svg-gauge" role="img" aria-label="Tolerance specification visualization">
        <line x1="20" y1="44" x2="440" y2="44" stroke="currentColor" stroke-opacity="0.22" stroke-width="4" stroke-linecap="round"/>
        <rect x="${xLsl.toFixed(1)}" y="34" width="${Math.max(2, xUsl - xLsl).toFixed(1)}" height="20" rx="4" fill="#16a34a" fill-opacity="0.16" stroke="#16a34a" stroke-opacity="0.55"/>
        <line x1="${xNom.toFixed(1)}" y1="26" x2="${xNom.toFixed(1)}" y2="62" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="3 2"/>
        <line x1="${xLsl.toFixed(1)}" y1="24" x2="${xLsl.toFixed(1)}" y2="64" stroke="#dc2626" stroke-width="2"/>
        <line x1="${xUsl.toFixed(1)}" y1="24" x2="${xUsl.toFixed(1)}" y2="64" stroke="#dc2626" stroke-width="2"/>
        ${u > 0 ? `<line x1="${xUlo.toFixed(1)}" y1="44" x2="${xUhi.toFixed(1)}" y2="44" stroke="${dotColor}" stroke-width="6" stroke-opacity="0.45" stroke-linecap="round"/>` : ""}
        <circle cx="${xAct.toFixed(1)}" cy="44" r="6" fill="${dotColor}" stroke="#ffffff" stroke-width="1.8"/>
        <text x="${xLsl.toFixed(1)}" y="18" text-anchor="middle" font-size="9.5" fill="currentColor" opacity="0.8">LSL ${tol.display?.lsl || tol.lsl}</text>
        <text x="${xUsl.toFixed(1)}" y="18" text-anchor="middle" font-size="9.5" fill="currentColor" opacity="0.8">USL ${tol.display?.usl || tol.usl}</text>
        <text x="${xNom.toFixed(1)}" y="78" text-anchor="middle" font-size="9.5" fill="#0284c7">Nom ${tol.display?.nominal || tol.nominal}</text>
        <text x="${xAct.toFixed(1)}" y="78" text-anchor="middle" font-size="9.5" font-weight="700" fill="${dotColor}">y=${tol.display?.actual || tol.actual}${u > 0 ? ` ±${decRes?.expanded_uncertainty}` : ""}</text>
      </svg>
    </div>
  `;
}

function renderCalculationPreview(res) {
  mcState.lastCalc = res;
  const box = $("#mcCalcResultBox");
  if (!box) return;
  const tol = res.tolerance_result;
  const decRes = res.decision_result;
  const unc = res.uncertainty_result;
  const instRes = res.instrument_result;
  const halved = res.halved_result;
  const warnings = [
    ...(instRes?.warning ? [instRes.warning] : []),
    ...(tol?.note ? [tol.note] : []),
    ...(unc?.warning ? [unc.warning] : []),
    ...(decRes?.reasons || []),
  ];
  const halvedBanner = halved
    ? `<div class="mc-verdict-box ${halved.measurement_check?.status === "PASS" ? "ok" : "bad"}" style="margin-bottom:10px">
         <b>Halved / Center-Distance Mode (&divide;${esc(halved.split_factor)}):</b>
         Full <code>${esc(halved.full.lsl)} .. ${esc(halved.full.usl)} ${esc(halved.unit)}</code> &rarr;
         Half <code>${esc(halved.half_exact.lsl)} .. ${esc(halved.half_exact.usl)}</code>
         (Safe target: <b>${esc(halved.shop_floor_safe_target.spec_label)}</b>) ·
         Doubled measured: <b>${esc(halved.measurement_check?.doubled_full)} ${esc(halved.unit)}</b>
       </div>`
    : "";

  box.innerHTML = `
    <div class="mc-res-head">
      <div>
        <div class="hint" style="font-size:11px;text-transform:uppercase;letter-spacing:.05em">Formula ${esc(res.formula_id)} · Engine v${esc(res.engine_version)}</div>
        <div class="mc-res-val mono-num">${esc(res.display_corrected ?? res.corrected_value)} <span class="mc-res-unit">${esc(res.unit)}</span></div>
        <div class="hint mono-num" style="font-size:12px">Raw Observed: ${esc(res.display_observed ?? res.observed_value)} ${esc(res.unit)} · Cal: ${esc(res.calibration_status)}</div>
      </div>
      <div style="text-align:right;display:flex;flex-direction:column;gap:6px;align-items:flex-end">
        <div><span class="hint" style="font-size:11px;margin-right:6px">Limit Screen:</span>${statusBadge(tol?.limit_check_status || "NO_LIMITS")}</div>
        <div><span class="hint" style="font-size:11px;margin-right:6px">Conformity (${esc(decRes?.rule || "—")}):</span>${statusBadge(decRes?.conformity_status || "NOT_EVALUATED")}</div>
      </div>
    </div>

    ${halvedBanner}
    ${buildToleranceVisualSvg(tol, decRes)}

    <div class="mc-kv-grid">
      <div class="mc-kv"><span>Nominal</span><b class="mono-num">${esc(tol?.display?.nominal ?? "—")} ${esc(res.unit)}</b></div>
      <div class="mc-kv"><span>LSL / USL</span><b class="mono-num">${tol ? `${esc(tol.display.lsl)} .. ${esc(tol.display.usl)}` : "—"}</b></div>
      <div class="mc-kv"><span>Deviation</span><b class="mono-num">${esc(tol?.display?.deviation ?? "—")} ${tol?.percent_deviation ? `(${tol.percent_deviation}%)` : ""}</b></div>
      <div class="mc-kv"><span>Tolerance Width</span><b class="mono-num">${esc(tol?.display?.tolerance_width ?? "—")} ${esc(res.unit)}</b></div>
      <div class="mc-kv"><span>Upper / Lower Margin</span><b class="mono-num">${tol ? `${esc(tol.display.upper_limit_margin)} / ${esc(tol.display.lower_limit_margin)}` : "—"}</b></div>
      <div class="mc-kv"><span>Expanded Uncertainty</span><b class="mono-num">${unc ? `±${esc(unc.display_U)} (k=${esc(unc.coverage_factor)})` : "0 (not entered)"}</b></div>
      ${instRes?.tir != null ? `<div class="mc-kv"><span>TIR / Peak-to-Peak</span><b class="mono-num">${esc(instRes.display_tir)} ${esc(res.unit)} (${instRes.count} pts)</b></div>` : ""}
      ${tol?.unit_conversion ? `<div class="mc-kv"><span>Unit Conversion</span><b class="mono-num">${esc(tol.unit_conversion.input_value)} ${esc(tol.unit_conversion.from_unit)} → ${esc(tol.unit_conversion.display_value)} ${esc(tol.unit_conversion.to_unit)}</b></div>` : ""}
    </div>

    <details class="mc-trace-details">
      <summary>Inspect Raw Inputs, Corrections &amp; Formula Trace (Immutable Audit Snapshot)</summary>
      <pre class="mc-trace-pre">${esc(JSON.stringify({ raw_inputs: res.raw_inputs, corrections: res.corrections, uncertainty: unc?.components || [], decision: decRes }, null, 2))}</pre>
    </details>

    ${warnings.length ? `<div class="mc-warn-list">${warnings.map((w) => `<div>&#9888; ${esc(w)}</div>`).join("")}</div>` : ""}
  `;
}

async function handleCalculatePreview() {
  try {
    const payload = collectMeasurementPayload();
    const res = await mcApi("/calculate/measurement", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderCalculationPreview(res);
  } catch (err) {
    mcState.toast?.(`Calculation error: ${err.message}`, true);
  }
}

async function handleSaveRecord() {
  const proj = mcState.getProject?.();
  if (!proj) {
    mcState.toast?.("Upload or open a drawing project in Step 1 to persist traceable records.", true);
    return;
  }
  try {
    const payload = collectMeasurementPayload();
    const res = await mcApi(`/projects/${encodeURIComponent(proj.id)}/records`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderCalculationPreview(res.calculation);
    mcState.toast?.(`Saved traceable record (${res.record.conformity_status}) with formula ${res.record.formula_id} v${res.record.formula_version}.`);
    await refreshMetrologyWorkspace();
  } catch (err) {
    mcState.toast?.(`Failed to save record: ${err.message}`, true);
  }
}

function loadWorkedExample() {
  if ($("#mcBalloon")) $("#mcBalloon").value = "12";
  if ($("#mcFeatureName")) $("#mcFeatureName").value = "Precision Bore Diameter";
  if ($("#mcOrigSpec")) $("#mcOrigSpec").value = "Ø20.00 +0.02 / -0.01 mm";
  if ($("#mcNominal")) $("#mcNominal").value = "20.00";
  if ($("#mcUpperTol")) $("#mcUpperTol").value = "0.02";
  if ($("#mcLowerTol")) $("#mcLowerTol").value = "-0.01";
  if ($("#mcSignedMode")) $("#mcSignedMode").checked = true;
  if ($("#mcUnit")) $("#mcUnit").value = "mm";
  if ($("#mcMethodSel")) $("#mcMethodSel").value = "bore_gauge";
  syncMethodInputPanels();
  if ($("#mcMasterSize")) $("#mcMasterSize").value = "20.000";
  if ($("#mcMasterInd")) $("#mcMasterInd").value = "0.000";
  if ($("#mcWorkInd")) $("#mcWorkInd").value = "0.007";
  if ($("#mcCalCorr")) $("#mcCalCorr").value = "0.001";
  if ($("#mcUncRep")) $("#mcUncRep").value = "0.001";
  if ($("#mcUncCal")) $("#mcUncCal").value = "0.001";
  if ($("#mcUncTherm")) $("#mcUncTherm").value = "0.0005";
  if ($("#mcCoverageK")) $("#mcCoverageK").value = "2";
  if ($("#mcDecisionRule")) $("#mcDecisionRule").value = "guard_band";
  updateLiveSpecStrip();
  handleCalculatePreview();
}

/* ---------- Halved / Center Distance & Split-Tolerance Analyzer ---------- */

async function runHalvedCheck() {
  const out = $("#mcHalfOut");
  if (!out) return;
  try {
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        category: "halved_center",
        full_nominal: $("#mcHalfFullNom")?.value,
        full_upper_tol: $("#mcHalfFullUp")?.value,
        full_lower_tol: $("#mcHalfFullLo")?.value,
        signed_mode: true,
        split_factor: $("#mcHalfFactor")?.value || "2",
        unit: $("#mcHalfUnit")?.value || "mm",
        proposed_half_nominal: $("#mcHalfPropNom")?.value,
        proposed_half_upper_tol: $("#mcHalfPropUp")?.value,
        proposed_half_lower_tol: $("#mcHalfPropLo")?.value,
        measured_half: $("#mcHalfMeasSingle")?.value,
        measured_left: $("#mcHalfMeasLeft")?.value,
        measured_right: $("#mcHalfMeasRight")?.value,
      }),
    });

    mcState.lastHalved = res;
    const f = res.full;
    const h = res.half_exact;
    const shop = res.shop_floor_safe_target;
    const prop = res.proposed_check;
    const meas = res.measurement_check;

    const propHtml = prop
      ? `<div class="mc-verdict-box ${prop.is_consistent ? "ok" : "bad"}">
           <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:6px">
             <b>Proposed Half Spec Check (${esc(prop.proposed_half_lsl)} .. ${esc(prop.proposed_half_usl)} ${esc(res.unit)})</b>
             ${statusBadge(prop.is_consistent ? "PASS" : "FAIL")}
           </div>
           <div>${esc(prop.explanation)}</div>
           <div class="mc-kv-grid" style="margin-top:8px">
             <div class="mc-kv"><span>Doubled Range (&times;${esc(res.split_factor)})</span><b class="mono-num">${esc(prop.doubled_lsl)} .. ${esc(prop.doubled_usl)} ${esc(res.unit)}</b></div>
             <div class="mc-kv"><span>Max Safe &plusmn; at ${esc(prop.proposed_half_nominal)}</span><b class="mono-num">&plusmn;${esc(prop.max_safe_symmetric_tol_at_target)} ${esc(res.unit)}</b></div>
           </div>
         </div>`
      : "";

    const measHtml = meas
      ? `<div class="mc-verdict-box ${meas.status === "PASS" ? "ok" : meas.status === "FAIL" ? "bad" : "warn"}">
           <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:6px">
             <b>Measured Verification (${meas.mode === "split_left_right" ? "Left + Right Split" : "Single Half &times;" + esc(res.split_factor)})</b>
             ${statusBadge(meas.status)}
           </div>
           <div>${esc(meas.note)}</div>
           <div class="mc-kv-grid" style="margin-top:8px">
             ${
               meas.mode === "split_left_right"
                 ? `<div class="mc-kv"><span>Reconstructed Full (L+R)</span><b class="mono-num">${esc(meas.reconstructed_full)} ${esc(res.unit)}</b></div>
                    <div class="mc-kv"><span>Asymmetry |L - R|</span><b class="mono-num">${esc(meas.asymmetry)} ${esc(res.unit)}</b></div>
                    <div class="mc-kv"><span>Centerline Shift</span><b class="mono-num">${esc(meas.center_shift)} ${esc(res.unit)}</b></div>`
                 : `<div class="mc-kv"><span>Measured Half</span><b class="mono-num">${esc(meas.measured_half)} ${esc(res.unit)}</b></div>
                    <div class="mc-kv"><span>Doubled Full</span><b class="mono-num">${esc(meas.doubled_full)} ${esc(res.unit)}</b></div>
                    <div class="mc-kv"><span>Dev from Half Midpoint</span><b class="mono-num">${esc(meas.deviation_from_half_midpoint)} ${esc(res.unit)}</b></div>`
             }
           </div>
         </div>`
      : "";

    out.innerHTML = `
      <div class="hint mono-num" style="margin-bottom:8px">${esc(res.formula_id)} v${esc(res.formula_version)} · Split Factor &divide;${esc(res.split_factor)}</div>
      <div class="mc-kv-grid">
        <div class="mc-kv"><span>Full Drawing Limits</span><b class="mono-num">${esc(f.lsl)} .. ${esc(f.usl)} ${esc(res.unit)}</b></div>
        <div class="mc-kv"><span>Full Centered Midpoint</span><b class="mono-num">${esc(f.centered_spec)}</b></div>
        <div class="mc-kv"><span>Exact Half Limits (&divide;${esc(res.split_factor)})</span><b class="mono-num">${esc(h.lsl)} .. ${esc(h.usl)} ${esc(res.unit)}</b></div>
        <div class="mc-kv"><span>Exact Half Centered</span><b class="mono-num">${esc(h.centered_spec)}</b></div>
      </div>

      <div class="mc-verdict-box ok" style="margin-top:10px">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:4px">
          <b>Recommended Safe Shop-Floor Half Target</b>
          <span class="badge ok">100% WITHIN FULL LIMITS</span>
        </div>
        <div class="mono-num" style="font-size:17px;font-weight:800;margin:4px 0">${esc(shop.spec_label)}</div>
        <div class="hint mono-num">Half range: ${esc(shop.half_range)} &nbsp;&rarr;&nbsp; Doubled (&times;${esc(res.split_factor)}): ${esc(shop.doubled_range)} (inside ${esc(f.lsl)} .. ${esc(f.usl)})</div>
      </div>

      ${propHtml}
      ${measHtml}
    `;
  } catch (err) {
    mcState.toast?.(`Halved tolerance check error: ${err.message}`, true);
  }
}

function sendCalcSpecToHalved() {
  if ($("#mcNominal")?.value) $("#mcHalfFullNom").value = $("#mcNominal").value;
  if ($("#mcUpperTol")?.value !== "") $("#mcHalfFullUp").value = $("#mcUpperTol").value;
  if ($("#mcLowerTol")?.value !== "") $("#mcHalfFullLo").value = $("#mcLowerTol").value;
  if ($("#mcUnit")?.value) $("#mcHalfUnit").value = $("#mcUnit").value;
  // Auto-fill safe rounded midpoint as initial proposed target
  const n = parseFloat($("#mcHalfFullNom")?.value);
  const u = parseFloat($("#mcHalfFullUp")?.value);
  const l = parseFloat($("#mcHalfFullLo")?.value);
  if (![n, u, l].some((x) => Number.isNaN(x))) {
    const hLsl = (n + l) / 2;
    const hUsl = (n + u) / 2;
    const hMidR = Math.round(((hLsl + hUsl) / 2) * 100) / 100;
    const hSafe = Math.max(0.01, Math.floor(Math.min(hUsl - hMidR, hMidR - hLsl) * 100) / 100);
    $("#mcHalfPropNom").value = hMidR.toFixed(2);
    $("#mcHalfPropUp").value = hSafe.toFixed(2);
    $("#mcHalfPropLo").value = (-hSafe).toFixed(2);
    updateDynamicHalfPresets(n, u, l);
  }
  switchMcTab("halved");
  runHalvedCheck();
}

/* ---------- CMM, Geometry & GD&T Handlers ---------- */

async function runCmmTool() {
  const mode = $("#mcCmmMode")?.value || "cmm_3d";
  const unit = $("#mcCmmUnit")?.value || "mm";
  const body = { category: mode, unit };
  try {
    if (mode === "cmm_2d") {
      body.p1 = [$("#mcCmmX1").value, $("#mcCmmY1").value];
      body.p2 = [$("#mcCmmX2").value, $("#mcCmmY2").value];
    } else if (mode === "cmm_3d") {
      body.p1 = [$("#mcCmmX1").value, $("#mcCmmY1").value, $("#mcCmmZ1").value];
      body.p2 = [$("#mcCmmX2").value, $("#mcCmmY2").value, $("#mcCmmZ2").value];
    } else if (mode === "cmm_angle") {
      body.v1 = [$("#mcCmmX1").value, $("#mcCmmY1").value, $("#mcCmmZ1").value].filter((x) => String(x).trim() !== "");
      body.v2 = [$("#mcCmmX2").value, $("#mcCmmY2").value, $("#mcCmmZ2").value].filter((x) => String(x).trim() !== "");
    } else if (mode === "cmm_circle3") {
      body.p1 = [$("#mcCmmX1").value, $("#mcCmmY1").value];
      body.p2 = [$("#mcCmmX2").value, $("#mcCmmY2").value];
      body.p3 = [$("#mcCmmX3").value, $("#mcCmmY3").value];
    } else if (mode === "cmm_flatness") {
      body.signed_distances = $("#mcCmmFlatInput").value;
    } else if (mode === "cmm_csv") {
      body.csv_text = $("#mcCmmCsvInput").value;
    }
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    mcState.lastCmm = { mode, unit, res };
    $("#mcCmmOut").innerHTML = renderGenericToolOutput(res);
  } catch (err) {
    mcState.toast?.(`CMM calculation error: ${err.message}`, true);
  }
}

async function runGeoTool() {
  const kind = $("#mcGeoKind")?.value || "taper";
  const unit = $("#mcGeoUnit")?.value || "mm";
  const params = {
    diameter: $("#mcGeoA")?.value,
    radius: $("#mcGeoA")?.value,
    large_diameter: $("#mcGeoA")?.value,
    chord: $("#mcGeoA")?.value,
    a: $("#mcGeoA")?.value,
    small_diameter: $("#mcGeoB")?.value,
    height: $("#mcGeoB")?.value,
    sagitta: $("#mcGeoB")?.value,
    b: $("#mcGeoB")?.value,
    length: $("#mcGeoC")?.value,
  };
  try {
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: "geometry", kind, unit, params }),
    });
    mcState.lastGeo = { kind, unit, res };
    $("#mcGeoOut").innerHTML = renderGenericToolOutput(res);
  } catch (err) {
    mcState.toast?.(`Geometry calculation error: ${err.message}`, true);
  }
}

async function runUnitConvert() {
  try {
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        category: "unit_convert",
        value: $("#mcConvVal")?.value,
        from_unit: $("#mcConvFrom")?.value,
        to_unit: $("#mcConvTo")?.value,
      }),
    });
    $("#mcConvOut").innerHTML = `<span class="badge ok mono-num">${esc(res.input_value)} ${esc(res.from_unit)} = ${esc(res.display_value)} ${esc(res.to_unit)}</span>`;
  } catch (err) {
    mcState.toast?.(`Unit conversion error: ${err.message}`, true);
  }
}

async function runGdtPosTool() {
  try {
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        category: "gdt_position",
        dx: $("#mcGdtDx")?.value,
        dy: $("#mcGdtDy")?.value,
        position_tolerance: $("#mcGdtTol")?.value,
        modifier: $("#mcGdtMod")?.value || "RFS",
        feature_type: $("#mcGdtFtype")?.value || "hole",
        actual_feature_size: $("#mcGdtActSize")?.value,
        mmc_size: $("#mcGdtMmcSize")?.value,
        lmc_size: $("#mcGdtLmcSize")?.value,
        datum_reference_frame: $("#mcGdtDrf")?.value,
        standard_profile: $("#mcGdtStd")?.value || "ASME_Y14_5",
        unit: $("#mcGdtUnit")?.value || "mm",
      }),
    });
    mcState.lastGdt = res;
    $("#mcGdtOut").innerHTML = `
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
        <span class="mono-num" style="font-size:16px;font-weight:700">Ø ${esc(res.display_position)} ${esc(res.unit)}</span>
        ${statusBadge(res.status)}
      </div>
      <div class="mc-kv-grid">
        <div class="mc-kv"><span>Bonus Tolerance</span><b class="mono-num">${esc(res.display_bonus)} ${esc(res.unit)}</b></div>
        <div class="mc-kv"><span>Allowable Zone</span><b class="mono-num">${res.display_allowable_zone ? `Ø ${esc(res.display_allowable_zone)} ${esc(res.unit)}` : "—"}</b></div>
        <div class="mc-kv"><span>Datum Frame</span><b class="mono-num">${esc(res.datum_reference_frame)}</b></div>
        <div class="mc-kv"><span>Origin / Standard</span><b>${esc(res.value_origin)} · ${esc(res.standard_profile)}</b></div>
      </div>
      <div class="hint" style="margin-top:6px">${esc(res.bonus_note)}</div>
      <div class="mc-warn-list">${(res.warnings || []).map((w) => `<div>&#9888; ${esc(w)}</div>`).join("")}</div>
    `;
  } catch (err) {
    mcState.toast?.(`GD&T position error: ${err.message}`, true);
  }
}

function renderGenericToolOutput(res) {
  const skip = new Set(["formula_id", "formula_version", "warning", "warnings", "points", "segments", "circle_fit_first_3_xy"]);
  const entries = Object.entries(res).filter(([k, v]) => !skip.has(k) && v !== null && v !== undefined && typeof v !== "object");
  const segHtml = Array.isArray(res.segments)
    ? `<div style="margin-top:8px"><b>Segments (${res.segments.length}):</b> ${res.segments.map((s) => `<span class="badge mono-num">${esc(s.from)}→${esc(s.to)}: ${esc(s.distance)}</span>`).join(" ")}</div>`
    : "";
  const circHtml = res.circle_fit_first_3_xy
    ? `<div class="hint mono-num" style="margin-top:6px"><b>3-Pt XY Circle Fit:</b> Center (${esc(res.circle_fit_first_3_xy.display_center.join(", "))}), Ø ${esc(res.circle_fit_first_3_xy.display_diameter)} ${esc(res.unit)}</div>`
    : "";
  return `
    <div class="hint mono-num" style="margin-bottom:6px">${esc(res.formula_id)} v${esc(res.formula_version)} ${res.value_origin ? `· Origin: ${esc(res.value_origin)}` : ""}</div>
    <div class="mc-kv-grid">
      ${entries.map(([k, v]) => `<div class="mc-kv"><span>${esc(k.replace(/_/g, " "))}</span><b class="mono-num">${esc(v)}</b></div>`).join("")}
    </div>
    ${segHtml}
    ${circHtml}
    ${res.warning ? `<div class="mc-warn-list"><div>&#9888; ${esc(res.warning)}</div></div>` : ""}
  `;
}

function syncCmmFieldLabels() {
  const mode = $("#mcCmmMode")?.value || "cmm_3d";
  if ($("#mcCmmPtRow")) $("#mcCmmPtRow").hidden = mode === "cmm_flatness" || mode === "cmm_csv";
  if ($("#mcCmmPt3Row")) $("#mcCmmPt3Row").hidden = mode !== "cmm_circle3";
  if ($("#mcCmmFlatRow")) $("#mcCmmFlatRow").hidden = mode !== "cmm_flatness";
  if ($("#mcCmmCsvRow")) $("#mcCmmCsvRow").hidden = mode !== "cmm_csv";
  if ($("#mcCmmZ1")) $("#mcCmmZ1").disabled = mode === "cmm_2d" || mode === "cmm_circle3";
  if ($("#mcCmmZ2")) $("#mcCmmZ2").disabled = mode === "cmm_2d" || mode === "cmm_circle3";
}

function syncGeoFieldLabels() {
  const kind = $("#mcGeoKind")?.value || "taper";
  const map = {
    circumference: ["Diameter (D)", null, null],
    circle_area: ["Radius (r)", null, null],
    cylinder_volume: ["Radius (r)", "Height (h)", null],
    taper: ["Large Diameter (D)", "Small Diameter (d)", "Axial Length (L)"],
    chord_sagitta: ["Chord Length (c)", "Sagitta (s)", null],
    pythagorean: ["Leg a", "Leg b", null],
  };
  const [la, lb, lc] = map[kind] || ["Value A", "Value B", "Value C"];
  if ($("#mcGeoLblA")) $("#mcGeoLblA").textContent = la || "Value A";
  if ($("#mcGeoWrapB")) $("#mcGeoWrapB").hidden = !lb;
  if ($("#mcGeoLblB") && lb) $("#mcGeoLblB").textContent = lb;
  if ($("#mcGeoWrapC")) $("#mcGeoWrapC").hidden = !lc;
  if ($("#mcGeoLblC") && lc) $("#mcGeoLblC").textContent = lc;
}

/* ---------- SPC Analytics ---------- */

function buildSpcChartsSvg(res) {
  const hist = res.histogram || [];
  const maxCnt = Math.max(1, ...hist.map((b) => b.count));
  const barW = hist.length ? 360 / hist.length : 40;
  const bars = hist
    .map((b, i) => {
      const h = (b.count / maxCnt) * 90;
      const x = 35 + i * barW;
      const y = 110 - h;
      return `
        <rect x="${(x + 2).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, barW - 4).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="#0c6980" fill-opacity="0.82"/>
        <text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(14, y - 4).toFixed(1)}" text-anchor="middle" font-size="9" fill="currentColor">${b.count || ""}</text>
        <text x="${(x + barW / 2).toFixed(1)}" y="124" text-anchor="middle" font-size="8" fill="currentColor" opacity="0.7">${b.from.toFixed(2)}</text>
      `;
    })
    .join("");

  const rds = res.readings || [];
  const lsl = parseFloat(res.lsl);
  const usl = parseFloat(res.usl);
  const yMin = Math.min(lsl, ...rds);
  const yMax = Math.max(usl, ...rds);
  const ySpan = Math.max(yMax - yMin, 1e-6);
  const yOf = (v) => 108 - ((v - yMin) / ySpan) * 88;
  const pts = rds
    .map((v, i) => {
      const x = rds.length > 1 ? 35 + (i / (rds.length - 1)) * 360 : 215;
      return `${x.toFixed(1)},${yOf(v).toFixed(1)}`;
    })
    .join(" ");

  return `
    <div class="grid2" style="margin-top:12px">
      <div class="mc-gauge-box">
        <div class="mc-gauge-title">Distribution Histogram (n = ${res.count})</div>
        <svg viewBox="0 0 420 134" class="mc-svg-gauge">${bars}</svg>
      </div>
      <div class="mc-gauge-box">
        <div class="mc-gauge-title">Run Chart vs LSL / USL</div>
        <svg viewBox="0 0 420 134" class="mc-svg-gauge">
          <line x1="35" y1="${yOf(usl).toFixed(1)}" x2="395" y2="${yOf(usl).toFixed(1)}" stroke="#dc2626" stroke-dasharray="4 2" stroke-width="1.4"/>
          <line x1="35" y1="${yOf(lsl).toFixed(1)}" x2="395" y2="${yOf(lsl).toFixed(1)}" stroke="#dc2626" stroke-dasharray="4 2" stroke-width="1.4"/>
          <line x1="35" y1="${yOf(res.mean).toFixed(1)}" x2="395" y2="${yOf(res.mean).toFixed(1)}" stroke="#16a34a" stroke-dasharray="3 3" stroke-width="1.2"/>
          <polyline fill="none" stroke="#0284c7" stroke-width="2" points="${pts}"/>
          ${rds
            .map((v, i) => {
              const x = rds.length > 1 ? 35 + (i / (rds.length - 1)) * 360 : 215;
              const oot = v < lsl || v > usl;
              return `<circle cx="${x.toFixed(1)}" cy="${yOf(v).toFixed(1)}" r="3.4" fill="${oot ? "#dc2626" : "#0284c7"}"/>`;
            })
            .join("")}
          <text x="398" y="${yOf(usl).toFixed(1)}" font-size="8.5" fill="#dc2626">USL</text>
          <text x="398" y="${yOf(lsl).toFixed(1)}" font-size="8.5" fill="#dc2626">LSL</text>
        </svg>
      </div>
    </div>
  `;
}

async function runSpcAnalysis() {
  try {
    const res = await mcApi("/calculate/tool", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        category: "spc",
        readings: $("#mcSpcReadings")?.value,
        lsl: $("#mcSpcLsl")?.value,
        usl: $("#mcSpcUsl")?.value,
        unit: $("#mcSpcUnit")?.value || "mm",
      }),
    });
    mcState.lastSpc = { lsl: $("#mcSpcLsl")?.value, usl: $("#mcSpcUsl")?.value, readings: $("#mcSpcReadings")?.value, res };
    const cpkTone = res.cpk === null ? "warn" : res.cpk >= 1.33 ? "ok" : res.cpk >= 1.0 ? "warn" : "bad";
    $("#mcSpcOut").innerHTML = `
      <div class="stats" style="margin-top:12px">
        <div class="stat"><div class="stat-k">SAMPLE n</div><div class="stat-v mono-num">${res.count}</div></div>
        <div class="stat"><div class="stat-k">MEAN (X&#772;)</div><div class="stat-v mono-num">${res.mean.toFixed(4)}</div></div>
        <div class="stat"><div class="stat-k">STD DEV (s)</div><div class="stat-v mono-num">${res.sample_std_dev.toFixed(5)}</div></div>
        <div class="stat"><div class="stat-k">RANGE (R)</div><div class="stat-v mono-num">${res.range.toFixed(4)}</div></div>
        <div class="stat"><div class="stat-k">Cp / Cpk</div><div class="stat-v mono-num">${esc(res.cp_display)} / ${esc(res.cpk_display)}</div></div>
        <div class="stat"><div class="stat-k">YIELD / DEFECT</div><div class="stat-v mono-num">${res.yield_pct}% / ${res.defect_rate_pct}%</div></div>
      </div>
      <div style="margin-bottom:8px"><span class="badge ${cpkTone}">${esc(res.capability_grade)}</span> <span class="hint mono-num">Accepted: ${res.accepted_count} · Defective: ${res.defective_count} · Min: ${res.min} · Max: ${res.max}</span></div>
      ${buildSpcChartsSvg(res)}
      <div class="mc-warn-list">${(res.warnings || []).map((w) => `<div>&#9888; ${esc(w)}</div>`).join("")}</div>
    `;
  } catch (err) {
    mcState.toast?.(`SPC calculation error: ${err.message}`, true);
  }
}

/* ---------- Records Log, NCR, Instruments & Audit ---------- */

function renderRecordsAndAudit() {
  const recBody = $("#mcRecordsTbl tbody");
  const instBody = $("#mcInstTbl tbody");
  const audBody = $("#mcAuditTbl tbody");

  if (recBody) {
    const recs = mcState.workspace?.records || [];
    recBody.innerHTML = recs.length
      ? recs
          .map(
            (r) => `
          <tr data-rec-id="${esc(r.id)}">
            <td class="mono-num"><b>B${esc(r.balloon_number || "-")}</b><div class="hint" style="font-size:10.5px">${esc(r.formula_id)} v${esc(r.formula_version)}</div></td>
            <td><b>${esc(r.feature_name)}</b><div class="hint mono-num" style="font-size:11px">${esc(r.original_spec)}</div></td>
            <td>${esc(r.method)}<div class="hint mono-num" style="font-size:11px">${esc(r.instrument_code)} (${esc(r.calibration_status)})</div></td>
            <td class="mono-num">${esc(r.lsl || "—")} .. ${esc(r.usl || "—")} ${esc(r.unit)}</td>
            <td class="mono-num"><b>${esc(r.corrected_value)} ${esc(r.unit)}</b><div class="hint" style="font-size:11px">Dev: ${esc(r.deviation || "—")} · U: ±${esc(r.expanded_uncertainty)} (k=${esc(r.coverage_factor)})</div></td>
            <td>${statusBadge(r.limit_check_status)}<div style="margin-top:3px">${statusBadge(r.conformity_status)}</div></td>
            <td>
              <select class="inp sm" data-ncr-status="${esc(r.id)}" style="min-width:118px">
                ${["None", "Pending Review", "Open", "Rework", "Use-As-Is", "Scrap", "Closed"]
                  .map((o) => `<option value="${o}" ${r.ncr_status === o ? "selected" : ""}>${o}</option>`)
                  .join("")}
              </select>
              <input type="text" class="inp sm" data-ncr-disp="${esc(r.id)}" placeholder="Disposition / note" value="${esc(r.ncr_disposition || "")}" style="margin-top:4px;min-width:130px"/>
            </td>
            <td>
              <div class="row" style="gap:4px">
                <button type="button" class="btn sm primary" data-ncr-save="${esc(r.id)}">Save</button>
                <button type="button" class="btn sm" data-rec-del="${esc(r.id)}" title="Delete record">&times;</button>
              </div>
            </td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="8" class="hint" style="padding:16px;text-align:center">No measurement records saved yet for this drawing. Evaluate a characteristic and click <b>Save Traceable Record</b>.</td></tr>`;
  }

  if (instBody) {
    instBody.innerHTML = mcState.instruments
      .map(
        (i) => `
      <tr>
        <td class="mono-num"><b>${esc(i.instrument_code)}</b></td>
        <td>${esc(i.instrument_type.replace(/_/g, " "))}</td>
        <td>${esc(i.make_model)}<div class="hint mono-num" style="font-size:11px">S/N: ${esc(i.serial_number)}</div></td>
        <td class="mono-num">${esc(i.resolution)} ${esc(i.unit)} · ${esc(i.measure_range)}</td>
        <td class="mono-num">${esc(i.calibration_due_date || "—")} · ${esc(i.certificate_reference || "—")}</td>
        <td>${statusBadge(i.calibration_status)}</td>
        <td class="mono-num">±${esc(i.default_uncertainty)} ${esc(i.unit)}</td>
      </tr>`
      )
      .join("");
  }

  if (audBody) {
    const evs = mcState.workspace?.audit_events || [];
    audBody.innerHTML = evs.length
      ? evs
          .map(
            (e) => `
          <tr>
            <td class="mono-num" style="font-size:11.5px">${esc((e.created_at || "").replace("T", " ").slice(0, 19))}</td>
            <td><b>${esc(e.actor)}</b></td>
            <td><span class="badge">${esc(e.action)}</span></td>
            <td class="mono-num" style="font-size:11.5px">${esc(e.record_id || "—")}</td>
            <td>${esc(e.reason)}</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="hint" style="padding:12px;text-align:center">No metrology audit events recorded yet.</td></tr>`;
  }
}

async function handleSaveInstrument() {
  try {
    const body = {
      instrument_code: $("#mcNewInstCode")?.value,
      instrument_type: $("#mcNewInstType")?.value || "vernier_caliper",
      make_model: $("#mcNewInstModel")?.value || "",
      serial_number: $("#mcNewInstSerial")?.value || "",
      resolution: $("#mcNewInstRes")?.value || "0.01",
      measure_range: $("#mcNewInstRange")?.value || "",
      unit: $("#mcNewInstUnit")?.value || "mm",
      calibration_due_date: $("#mcNewInstDue")?.value || "",
      calibration_status: $("#mcNewInstStatus")?.value || "Calibrated",
      certificate_reference: $("#mcNewInstCert")?.value || "",
      default_uncertainty: $("#mcNewInstUnc")?.value || "0.002",
    };
    const res = await mcApi("/instruments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    mcState.instruments = res.instruments || [];
    populateInstrumentDropdown();
    renderRecordsAndAudit();
    mcState.toast?.(`Instrument ${res.instrument.instrument_code} saved (${res.instrument.calibration_status}).`);
  } catch (err) {
    mcState.toast?.(`Failed to save instrument: ${err.message}`, true);
  }
}

function renderHalvedAutoAudit(autoLoadTop = false) {
  const kpiBox = $("#mcHalfAutoKpis");
  const tbody = $("#mcHalfAutoTbl tbody");
  const tabBadge = $("#mcHalvedTabBadge");
  const charSel = $("#mcHalfCharSel");
  const ha = mcState.workspace?.halved_analysis;

  // Populate balloon selector with ALL characteristics that have numeric limits
  if (charSel) {
    const prev = charSel.value;
    const chars = (mcState.workspace?.characteristics || []).filter(
      (c) => c.nominal != null && c.upper_deviation != null && c.lower_deviation != null
    );
    charSel.innerHTML =
      `<option value="">— Manual / Custom Full Spec —</option>` +
      chars
        .map(
          (c) =>
            `<option value="${esc(c.id)}">B${esc(c.balloon_number)} · ${esc(c.feature_name)} [${esc(c.original_value)} → ${c.lsl}..${c.usl} ${c.unit}]</option>`
        )
        .join("");
    if (prev && chars.some((c) => c.id === prev)) charSel.value = prev;
  }

  if (!ha) {
    if (tabBadge) tabBadge.hidden = true;
    if (kpiBox) {
      kpiBox.innerHTML = `<div class="stat"><div class="stat-k">STATUS</div><div class="stat-v">Standalone Mode</div></div>`;
    }
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="8" class="hint" style="padding:16px;text-align:center">Upload a drawing in Step 1 to automatically scan all dimensions for Full&harr;Half pairs, unilateral midpoint shifts, and radial/centerline targets — or test any dimension manually below.</td></tr>`;
    }
    return;
  }

  const s = ha.summary || {};
  const alertCnt = (s.pair_conflicts || 0) + (s.unilateral_shift_risks || 0);
  if (tabBadge) {
    tabBadge.hidden = alertCnt === 0;
    tabBadge.textContent = String(alertCnt);
    tabBadge.className = `badge ${s.pair_conflicts > 0 ? "bad" : "warn"}`;
  }

  if (kpiBox) {
    const revCnt = (s.pair_conflicts || 0) + (s.unilateral_shift_risks || 0);
    kpiBox.innerHTML = `
      <div class="stat"><div class="stat-k">FINDINGS</div><div class="stat-v mono-num">${s.total_findings ?? 0}</div></div>
      <div class="stat"><div class="stat-k">CONFLICTS / SHIFTS</div><div class="stat-v mono-num" style="color:${revCnt ? "var(--warn)" : "var(--ok)"}">${revCnt}</div></div>
      <div class="stat"><div class="stat-k">CONSISTENT PAIRS</div><div class="stat-v mono-num" style="color:var(--ok)">${s.consistent_pairs ?? 0}</div></div>
      <div class="stat"><div class="stat-k">DIAMETER &rarr; RADIUS</div><div class="stat-v mono-num">${s.diameter_to_radius ?? 0}</div></div>
    `;
  }

  const filterType = $("#mcHalfFilterType")?.value || "all";
  const list = (ha.findings || []).filter((f) => filterType === "all" || f.detection_type === filterType);

  if (tbody) {
    tbody.innerHTML = list.length
      ? list
          .map((f) => {
            const sevCls = f.severity === "bad" ? "bad" : f.severity === "warn" ? "warn" : f.severity === "ok" ? "ok" : "info";
            const pairCell = f.paired_half_spec
              ? `<div><b>B${esc(f.paired_half_balloon)}:</b> <span class="mono-num">${esc(f.paired_half_spec)}</span></div><div class="hint mono-num" style="font-size:11px">&times;2: ${esc(f.proposed_doubled_range)}</div>`
              : `<div class="mono-num">N&divide;2 = ${esc(f.naive_half_nominal)} ${esc(f.unit)}</div><div class="hint" style="font-size:11px">Exact mid: ${esc(f.exact_half_centered)}</div>`;
            return `
              <tr data-half-fid="${esc(f.finding_id)}">
                <td><span class="badge ${sevCls}">${esc(f.detection_label)}</span></td>
                <td><b>B${esc(f.full_balloon)}</b> · <span class="mono-num">${esc(f.full_original_spec)}</span><div class="hint" style="font-size:11px">${esc(f.full_feature)}</div></td>
                <td class="mono-num">${esc(f.full_limits)} ${esc(f.unit)}</td>
                <td>${pairCell}</td>
                <td class="mono-num"><b>${esc(f.safe_shop_target)}</b><div class="hint" style="font-size:10.5px">&times;2: ${esc(f.safe_doubled_range)}</div></td>
                <td><button type="button" class="btn primary sm" data-half-inspect="${esc(f.finding_id)}">Inspect</button></td>
              </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" class="hint" style="padding:16px;text-align:center">No halved or unilateral tolerance conflicts found on this drawing.</td></tr>`;
  }

  // Automatically load the #1 highest-priority finding from THIS uploaded drawing so the analyzer is live immediately!
  if (autoLoadTop && (ha.findings || []).length > 0) {
    loadHalvedFinding(ha.findings[0], true);
  }
}

function updateDynamicHalfPresets(fullNom, fullUp, fullLo) {
  const wrap = $("#mcHalfDynamicPresets");
  if (!wrap) return;
  const n = parseFloat(fullNom);
  const u = parseFloat(fullUp);
  const l = parseFloat(fullLo);
  if ([n, u, l].some((x) => Number.isNaN(x))) return;
  const hLsl = (n + l) / 2;
  const hUsl = (n + u) / 2;
  const hNom = n / 2;
  const hMid = (hLsl + hUsl) / 2;
  const hMidR = Math.round(hMid * 100) / 100;
  const safeMax = Math.max(0.01, Math.floor(Math.min(hUsl - hMidR, hMidR - hLsl) * 100) / 100);
  const tightTol = Math.max(0.01, Math.round(safeMax * 0.8 * 100) / 100);
  const trapTol = Math.max(0.05, Math.round(((hUsl - hLsl) / 2) * 100) / 100);

  wrap.innerHTML = `
    <span class="hint" style="font-size:11.5px">Quick compare for this spec:</span>
    <button type="button" class="btn sm" data-half-preset="${hMidR.toFixed(2)},${safeMax.toFixed(2)},-${safeMax.toFixed(2)}">${hMidR.toFixed(2)} &plusmn; ${safeMax.toFixed(2)} (Safe Target)</button>
    <button type="button" class="btn sm" data-half-preset="${hMidR.toFixed(2)},${tightTol.toFixed(2)},-${tightTol.toFixed(2)}">${hMidR.toFixed(2)} &plusmn; ${tightTol.toFixed(2)} (Tighter Safe)</button>
    <button type="button" class="btn sm" data-half-preset="${hNom.toFixed(2)},${trapTol.toFixed(2)},-${trapTol.toFixed(2)}">${hNom.toFixed(2)} &plusmn; ${trapTol.toFixed(2)} (Test Naive N&divide;2)</button>
  `;
}

function loadHalvedFinding(f, silent = false) {
  if (!f) return;
  if ($("#mcHalfCharSel") && f.full_id) $("#mcHalfCharSel").value = f.full_id;
  if ($("#mcHalfFullNom")) $("#mcHalfFullNom").value = f.full_nominal;
  if ($("#mcHalfFullUp")) $("#mcHalfFullUp").value = f.full_upper_dev;
  if ($("#mcHalfFullLo")) $("#mcHalfFullLo").value = f.full_lower_dev;
  if ($("#mcHalfFactor")) $("#mcHalfFactor").value = "2";
  if ($("#mcHalfUnit")) $("#mcHalfUnit").value = f.unit || "mm";
  if ($("#mcHalfPropNom")) $("#mcHalfPropNom").value = f.paired_half_nominal || "";
  if ($("#mcHalfPropUp")) $("#mcHalfPropUp").value = f.paired_half_upper_dev || "";
  if ($("#mcHalfPropLo")) $("#mcHalfPropLo").value = f.paired_half_lower_dev || "";
  if ($("#mcHalfMeasSingle")) $("#mcHalfMeasSingle").value = "";
  if ($("#mcHalfMeasLeft")) $("#mcHalfMeasLeft").value = "";
  if ($("#mcHalfMeasRight")) $("#mcHalfMeasRight").value = "";
  updateDynamicHalfPresets(f.full_nominal, f.full_upper_dev, f.full_lower_dev);
  runHalvedCheck();
  if (!silent) {
    mcState.toast?.(`Loaded B${f.full_balloon} (${f.full_original_spec}) into Halved / Center Verifier.`);
  }
}

async function exportMetrologySubTab(section, fmt) {
  const proj = mcState.getProject?.();
  const drawName = proj?.drawing_name || "Standalone";
  const tables = [];
  const meta = [];
  let title = "Measurement Calculation Report";
  let subtitle = `Project: ${drawName}`;
  let filenameStem = `${section}_${drawName}`;
  let sheetName = "Metrology";

  const flattenKv = (obj) =>
    Object.entries(obj || {})
      .filter(([, v]) => v !== null && v !== undefined && typeof v !== "object")
      .map(([k, v]) => [k.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase()), String(v)]);

  if (section === "metrology_halved") {
    title = "Halved / Center Tolerance Verification Report";
    sheetName = "Halved Tolerance";
    const findings = mcState.workspace?.halved_analysis?.findings || [];
    if (mcState.lastHalved) {
      const r = mcState.lastHalved;
      const f = r.full || {};
      const h = r.half_exact || {};
      const shop = r.shop_floor_safe_target || {};
      const prop = r.proposed_check;
      const rows = [
        ["Full Drawing Limits", `${f.lsl ?? "-"} .. ${f.usl ?? "-"} ${r.unit || "mm"}`],
        ["Full Centered Midpoint", `${f.midpoint ?? "-"} ± ${f.half_band ?? "-"} ${r.unit || "mm"}`],
        ["Exact Half Limits (÷" + (r.split_factor || 2) + ")", `${h.lsl ?? "-"} .. ${h.usl ?? "-"} ${r.unit || "mm"}`],
        ["Recommended Safe Shop-Floor Half Target", `${shop.target_display ?? "-"} ± ${shop.symmetric_tol_display ?? "-"} ${r.unit || "mm"}`],
      ];
      if (prop) {
        rows.push(["Proposed Half Range", `${prop.proposed_half_lsl} .. ${prop.proposed_half_usl} ${r.unit || "mm"}`]);
        rows.push(["Doubled Range", `${prop.doubled_lsl} .. ${prop.doubled_usl} ${r.unit || "mm"}`]);
        rows.push(["Proposed Check Status", prop.is_consistent ? "PASS" : "FAIL"]);
        rows.push(["Analysis", prop.explanation || ""]);
      }
      tables.push({ title: "Active Interactive Halved / Center Check", headers: ["Parameter", "Value"], rows });
    }
    tables.push({
      title: "Drawing-Wide Halved / Center Tolerance Audit",
      headers: ["Balloon", "Feature", "Full Spec", "Full Limits", "Exact Half Limits", "Safe Target", "Severity", "Notes"],
      rows: findings.map((f) => [
        `B${f.full_balloon}`,
        f.full_feature || "",
        f.full_original_spec || "",
        `${f.full_lsl} .. ${f.full_usl} ${f.unit || "mm"}`,
        `${f.exact_half_lsl} .. ${f.exact_half_usl}`,
        `${f.recommended_safe_target} ± ${f.recommended_safe_tol}`,
        f.severity || "",
        f.summary || "",
      ]),
    });
  } else if (section === "metrology_calc") {
    title = "Instrument, Tolerance & Uncertainty Calculation Report";
    sheetName = "Instrument & Tol";
    const p = collectMeasurementPayload();
    meta.push(["Balloon", p.balloon_number ? `B${p.balloon_number}` : "Manual"]);
    meta.push(["Feature", p.feature_name || "Characteristic"]);
    meta.push(["Specification", p.original_spec || "-"]);
    meta.push(["Method", p.method || "manual"]);
    const calcRows = [
      ["Balloon #", p.balloon_number ? `B${p.balloon_number}` : "-"],
      ["Feature Name", p.feature_name || "-"],
      ["Original Spec", p.original_spec || "-"],
      ["Nominal", `${p.nominal || "-"} ${p.unit}`],
      ["Upper / Lower Tol", `${p.upper_tol || "-"} / ${p.lower_tol || "-"}`],
      ["Instrument Code", p.instrument_code || "MANUAL"],
      ["Calibration Status", p.calibration_status || "-"],
      ["Decision Rule", p.decision_rule || "guard_band"],
    ];
    if (mcState.lastCalc) {
      const c = mcState.lastCalc;
      const tol = c.tolerance_result || {};
      const decR = c.decision_result || {};
      const unc = c.uncertainty_result || {};
      calcRows.push(["Observed Value", `${c.observed_value ?? "-"} ${c.unit || p.unit}`]);
      calcRows.push(["Corrected Value", `${c.corrected_value ?? "-"} ${c.unit || p.unit}`]);
      calcRows.push(["LSL .. USL", `${tol.lsl ?? "-"} .. ${tol.usl ?? "-"}`]);
      calcRows.push(["Deviation", `${tol.deviation ?? "-"}`]);
      calcRows.push(["Expanded Uncertainty U", `±${unc.expanded_uncertainty ?? "0"} (k=${unc.coverage_factor ?? "2"})`]);
      calcRows.push(["Conformity Status", decR.conformity_status || tol.limit_check_status || "NOT_EVALUATED"]);
    }
    tables.push({ title: "Active Instrument & Tolerance Calculation", headers: ["Field", "Value"], rows: calcRows });
    const recs = mcState.workspace?.records || [];
    if (recs.length) {
      tables.push({
        title: "Saved Measurement Evaluations",
        headers: ["Balloon", "Feature", "Spec", "Gauge", "Corrected", "LSL .. USL", "Conformity"],
        rows: recs.map((r) => [`B${r.balloon_number}`, r.feature_name || "", r.original_spec || "", r.instrument_code || "", `${r.corrected_value} ${r.unit || "mm"}`, `${r.lsl} .. ${r.usl}`, r.conformity_status || ""]),
      });
    }
  } else if (section === "metrology_cmm") {
    title = "CMM, Geometry & GD&T Evaluation Report";
    sheetName = "CMM & GD&T";
    if (mcState.lastCmm?.res) {
      tables.push({ title: `CMM Result (${mcState.lastCmm.mode})`, headers: ["Metric", "Value"], rows: flattenKv(mcState.lastCmm.res) });
    }
    if (mcState.lastGeo?.res) {
      tables.push({ title: `Geometry Result (${mcState.lastGeo.kind})`, headers: ["Metric", "Value"], rows: flattenKv(mcState.lastGeo.res) });
    }
    if (mcState.lastGdt) {
      tables.push({ title: "GD&T True Position Evaluation", headers: ["Metric", "Value"], rows: flattenKv(mcState.lastGdt) });
    }
    if (!tables.length) {
      tables.push({
        title: "CMM / Geometry / GD&T Status",
        headers: ["Module", "Status"],
        rows: [["CMM / Geometry / GD&T", "Run a calculation in this tab to include live computed metrics."]],
      });
    }
  } else if (section === "metrology_spc") {
    title = "SPC & Process Capability (Cp / Cpk) Report";
    sheetName = "SPC Capability";
    if (mcState.lastSpc?.res) {
      const s = mcState.lastSpc.res;
      tables.push({
        title: "SPC Capability Metrics",
        headers: ["Metric", "Value"],
        rows: [
          ["LSL", mcState.lastSpc.lsl || "-"],
          ["USL", mcState.lastSpc.usl || "-"],
          ["Sample Count (n)", s.count],
          ["Mean (X-bar)", Number(s.mean).toFixed(4)],
          ["Sample Std Dev (s)", Number(s.sample_std_dev).toFixed(5)],
          ["Range (R)", Number(s.range).toFixed(4)],
          ["Min / Max", `${s.min} / ${s.max}`],
          ["Cp", s.cp_display],
          ["Cpk", s.cpk_display],
          ["Yield %", `${s.yield_pct}%`],
          ["Defect Rate %", `${s.defect_rate_pct}%`],
          ["Capability Grade", s.capability_grade || "-"],
        ],
      });
      if (mcState.lastSpc.readings) {
        tables.push({
          title: "Input Readings",
          headers: ["Readings"],
          rows: [[String(mcState.lastSpc.readings)]],
        });
      }
    } else {
      tables.push({
        title: "SPC Capability Metrics",
        headers: ["Field", "Value"],
        rows: [
          ["LSL", $("#mcSpcLsl")?.value || "-"],
          ["USL", $("#mcSpcUsl")?.value || "-"],
          ["Readings", $("#mcSpcReadings")?.value || "No readings computed yet — click Compute SPC first."],
        ],
      });
    }
  } else if (section === "metrology_log") {
    if (proj?.id) {
      window.open(`/api/d3/projects/${encodeURIComponent(proj.id)}/exports/metrology_log/${encodeURIComponent(fmt)}`, "_blank");
      return;
    }
    title = "Calibrated Instrument Registry";
    sheetName = "Instruments";
    tables.push({
      title: "Registered Metrology Instruments",
      headers: ["Code", "Type", "Make / Model", "Resolution", "Range", "Status", "Cal Due"],
      rows: (mcState.instruments || []).map((i) => [i.instrument_code, i.instrument_type, i.make_model, `${i.resolution} ${i.unit || "mm"}`, i.measure_range, i.calibration_status, i.calibration_due_date]),
    });
  }

  try {
    const resp = await fetch(`/api/d3/exports/section/${encodeURIComponent(section)}/${encodeURIComponent(fmt)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        project_id: proj?.id || null,
        filename_stem: filenameStem,
        sheet_name: sheetName,
        title,
        subtitle,
        meta,
        tables,
      }),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const ext = fmt === "pdf" ? "pdf" : "xlsx";
    const safeName = filenameStem.replace(/[^a-zA-Z0-9._-]+/g, "_");
    a.href = url;
    a.download = `${safeName}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  } catch (err) {
    mcState.toast?.(`Export failed: ${err.message}`, true);
  }
}

export async function refreshMetrologyWorkspace() {
  const proj = mcState.getProject?.();
  try {
    if (proj?.id) {
      const ws = await mcApi(`/projects/${encodeURIComponent(proj.id)}/workspace`);
      mcState.workspace = ws;
      mcState.instruments = ws.instruments || [];
    } else {
      mcState.workspace = null;
      const res = await mcApi("/instruments");
      mcState.instruments = res.instruments || [];
    }
    populateInstrumentDropdown();
    renderHeaderAndKpis();
    renderCharacteristicsTable();
    populateQuickCharPicker();
    renderHalvedAutoAudit(true);
    renderRecordsAndAudit();
    if (proj?.id && mcState.autoLoadedProjId !== proj.id && mcState.sortedChars.length > 0) {
      mcState.autoLoadedProjId = proj.id;
      loadCharacteristicIntoCalculator(mcState.sortedChars[0].id, { silent: true, switchTab: false });
    }
  } catch (err) {
    mcState.toast?.(`Failed to load Measurement Calculation workspace: ${err.message}`, true);
  }
}

export function initMetrologyModule({ getProject, getUser, toast }) {
  mcState.getProject = getProject;
  mcState.getUser = getUser;
  mcState.toast = toast;
  if (mcState.initialized) return;
  mcState.initialized = true;

  // Sub-tabs
  $("#mcSubTabs")?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-mc-tab]");
    if (b) switchMcTab(b.dataset.mcTab);
  });

  // Quick 1-line Balloon Picker + Prev/Next + Collapsible All Balloons Drawer
  $("#mcQuickCharSel")?.addEventListener("change", () => {
    const cid = $("#mcQuickCharSel").value;
    if (cid) {
      loadCharacteristicIntoCalculator(cid, { silent: true });
    } else {
      mcState.selectedChar = null;
      if ($("#mcCharId")) $("#mcCharId").value = "";
    }
  });
  const stepQuickBalloon = (delta) => {
    const list = mcState.sortedChars || [];
    if (!list.length) return;
    const curId = $("#mcCharId")?.value || $("#mcQuickCharSel")?.value || "";
    const curIdx = list.findIndex((c) => c.id === curId);
    const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + list.length) % list.length;
    loadCharacteristicIntoCalculator(list[nextIdx].id, { silent: true });
  };
  $("#mcPrevCharBtn")?.addEventListener("click", () => stepQuickBalloon(-1));
  $("#mcNextCharBtn")?.addEventListener("click", () => stepQuickBalloon(1));
  const toggleAllCharsDrawer = (forceClose = false) => {
    const drawer = $("#mcAllCharsDrawer");
    const btn = $("#mcToggleAllCharsBtn");
    const lbl = $("#mcToggleAllCharsLbl");
    if (!drawer) return;
    const nextHidden = forceClose ? true : !drawer.hidden;
    drawer.hidden = nextHidden;
    if (btn) btn.setAttribute("aria-expanded", String(!nextHidden));
    if (lbl) lbl.innerHTML = `All Balloons (${mcState.sortedChars.length}) ${nextHidden ? "&#9662;" : "&#9652;"}`;
  };
  $("#mcToggleAllCharsBtn")?.addEventListener("click", () => toggleAllCharsDrawer(false));
  $("#mcCloseAllCharsBtn")?.addEventListener("click", () => toggleAllCharsDrawer(true));

  $("#mcRefreshBtn")?.addEventListener("click", refreshMetrologyWorkspace);
  $("#mcCharSearch")?.addEventListener("input", renderCharacteristicsTable);
  $("#mcMethodSel")?.addEventListener("change", syncMethodInputPanels);
  $("#mcHeightMode")?.addEventListener("change", syncHeightSubmode);
  $("#mcInstrumentSel")?.addEventListener("change", syncInstrumentCalibrationBadge);
  $("#mcCalcBtn")?.addEventListener("click", handleCalculatePreview);
  $("#mcSaveRecBtn")?.addEventListener("click", handleSaveRecord);
  $("#mcSendToHalvedBtn")?.addEventListener("click", sendCalcSpecToHalved);
  ["#mcNominal", "#mcUpperTol", "#mcLowerTol", "#mcUnit", "#mcSignedMode", "#mcHalvedMode"].forEach((sel) => {
    $(sel)?.addEventListener("input", updateLiveSpecStrip);
    $(sel)?.addEventListener("change", updateLiveSpecStrip);
  });

  // Halved / Center-Distance listeners
  $("#mcHalfRunBtn")?.addEventListener("click", runHalvedCheck);
  $("#mcHalfFilterType")?.addEventListener("change", () => renderHalvedAutoAudit(false));
  $("#mcHalfAutoTbl")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-half-inspect]");
    if (!btn) return;
    const f = (mcState.workspace?.halved_analysis?.findings || []).find((x) => x.finding_id === btn.dataset.halfInspect);
    if (f) loadHalvedFinding(f);
  });
  $("#mcHalfCharSel")?.addEventListener("change", () => {
    const cid = $("#mcHalfCharSel").value;
    if (!cid) return;
    const existing = (mcState.workspace?.halved_analysis?.findings || []).find((x) => x.full_id === cid);
    if (existing) {
      loadHalvedFinding(existing);
      return;
    }
    const ch = (mcState.workspace?.characteristics || []).find((c) => c.id === cid);
    if (!ch) return;
    $("#mcHalfFullNom").value = ch.nominal ?? "";
    $("#mcHalfFullUp").value = ch.upper_deviation ?? "0";
    $("#mcHalfFullLo").value = ch.lower_deviation ?? "0";
    $("#mcHalfUnit").value = ch.unit || "mm";
    const n = parseFloat(ch.nominal);
    const u = parseFloat(ch.upper_deviation);
    const l = parseFloat(ch.lower_deviation);
    if (![n, u, l].some((x) => Number.isNaN(x))) {
      const hLsl = (n + l) / 2;
      const hUsl = (n + u) / 2;
      const hMidR = Math.round(((hLsl + hUsl) / 2) * 100) / 100;
      const hSafe = Math.max(0.01, Math.floor(Math.min(hUsl - hMidR, hMidR - hLsl) * 100) / 100);
      $("#mcHalfPropNom").value = hMidR.toFixed(2);
      $("#mcHalfPropUp").value = hSafe.toFixed(2);
      $("#mcHalfPropLo").value = (-hSafe).toFixed(2);
      updateDynamicHalfPresets(ch.nominal, ch.upper_deviation, ch.lower_deviation);
    }
    runHalvedCheck();
  });
  $("#mcHalfDynamicPresets")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-half-preset]");
    if (!btn) return;
    const [pn, pu, pl] = btn.dataset.halfPreset.split(",");
    if ($("#mcHalfPropNom")) $("#mcHalfPropNom").value = pn;
    if ($("#mcHalfPropUp")) $("#mcHalfPropUp").value = pu;
    if ($("#mcHalfPropLo")) $("#mcHalfPropLo").value = pl;
    runHalvedCheck();
  });

  // Characteristic & GD&T table delegated clicks
  $("#mcCharsTbl")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-mc-load-char]");
    if (btn) loadCharacteristicIntoCalculator(btn.dataset.mcLoadChar);
  });
  $("#mcGdtQuickTbl")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-mc-load-gdt]");
    if (!btn) return;
    const g = (mcState.workspace?.gdt_controls || []).find((x) => x.id === btn.dataset.mcLoadGdt);
    if (!g) return;
    if ($("#mcGdtTol")) $("#mcGdtTol").value = g.tolerance_numeric || "";
    if ($("#mcGdtMod")) $("#mcGdtMod").value = ["RFS", "MMC", "LMC"].includes(g.modifier) ? g.modifier : "RFS";
    if ($("#mcGdtDrf")) $("#mcGdtDrf").value = g.datum_reference_frame || "";
    switchMcTab("cmm");
    mcState.toast?.(`Loaded GD&T ${g.control_name} (${g.original_value}) into GD&T Evaluator.`);
  });

  // CMM / Geometry / Unit / GD&T listeners
  $("#mcCmmMode")?.addEventListener("change", syncCmmFieldLabels);
  $("#mcCmmRunBtn")?.addEventListener("click", runCmmTool);
  $("#mcGeoKind")?.addEventListener("change", syncGeoFieldLabels);
  $("#mcGeoRunBtn")?.addEventListener("click", runGeoTool);
  $("#mcConvBtn")?.addEventListener("click", runUnitConvert);
  $("#mcGdtRunBtn")?.addEventListener("click", runGdtPosTool);

  // SPC listeners
  $("#mcSpcCharSel")?.addEventListener("change", () => {
    const cid = $("#mcSpcCharSel").value;
    const ch = (mcState.workspace?.characteristics || []).find((c) => c.id === cid);
    if (!ch) return;
    if ($("#mcSpcLsl")) $("#mcSpcLsl").value = ch.lsl ?? "";
    if ($("#mcSpcUsl")) $("#mcSpcUsl").value = ch.usl ?? "";
    if ($("#mcSpcUnit")) $("#mcSpcUnit").value = ch.unit || "mm";
    const matchingVals = (mcState.workspace?.records || [])
      .filter((r) => r.characteristic_id === cid && r.corrected_value)
      .map((r) => r.corrected_value);
    if (matchingVals.length >= 2 && $("#mcSpcReadings")) {
      $("#mcSpcReadings").value = matchingVals.join(", ");
    }
  });
  $("#mcSpcRunBtn")?.addEventListener("click", runSpcAnalysis);

  // Records NCR Save / Delete
  $("#mcRecordsTbl")?.addEventListener("click", async (e) => {
    const proj = mcState.getProject?.();
    if (!proj) return;
    const saveBtn = e.target.closest("[data-ncr-save]");
    if (saveBtn) {
      const rid = saveBtn.dataset.ncrSave;
      const st = $(`[data-ncr-status="${rid}"]`)?.value;
      const disp = $(`[data-ncr-disp="${rid}"]`)?.value;
      try {
        await mcApi(`/projects/${encodeURIComponent(proj.id)}/records/${encodeURIComponent(rid)}/ncr`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ncr_status: st, ncr_disposition: disp }),
        });
        mcState.toast?.("NCR disposition saved & audited.");
        await refreshMetrologyWorkspace();
      } catch (err) {
        mcState.toast?.(`Failed to save NCR: ${err.message}`, true);
      }
      return;
    }
    const delBtn = e.target.closest("[data-rec-del]");
    if (delBtn) {
      const rid = delBtn.dataset.recDel;
      try {
        await mcApi(`/projects/${encodeURIComponent(proj.id)}/records/${encodeURIComponent(rid)}`, { method: "DELETE" });
        mcState.toast?.("Record deleted & audited.");
        await refreshMetrologyWorkspace();
      } catch (err) {
        mcState.toast?.(`Delete failed: ${err.message}`, true);
      }
    }
  });

  $("#mcAddInstBtn")?.addEventListener("click", handleSaveInstrument);

  // Per-sub-tab Excel & PDF export buttons inside Measurement Calculation
  $("#screenMetrology")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-mc-export]");
    if (btn) exportMetrologySubTab(btn.dataset.mcExport, btn.dataset.mcFmt || "xlsx");
  });

  syncMethodInputPanels();
  syncCmmFieldLabels();
  syncGeoFieldLabels();
  updateLiveSpecStrip();
}
