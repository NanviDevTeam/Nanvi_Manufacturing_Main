/**
 * Complete DrawTo3D v0.12.0 workflow UI for Step 4 (3D Model).
 * Directly mirrors DrawTo3D desktop app:
 * - Strict drawing check verdict & plain-English reasons
 * - Open tolerance sizes chooser with live chain validation
 * - 14 grouped materials (instant live WebGL + STEP AP214 sync)
 * - Exact PartDialog modal (sheet preview, recognised numbers, outside/inside steps,
 *   round/hex holes beside the axis, bore offset, left/right rims, live 2D section/end preview)
 * - Dimensions used table, section vs solid overlay, quarter cutaway preview, face inspector
 */

(() => {
  const state = {
    projectId: null,
    data: null,
    materials: [],
    openSizes: null,
    draftValues: {},
    lastAutoOpenedFor: null,
  };

  function el(id) {
    return document.getElementById(id);
  }

  function esc(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function notify(msg, isError = false) {
    if (typeof window.toast === "function") {
      window.toast(msg, isError);
    } else if (isError) {
      console.error("[DrawTo3D]", msg);
    } else {
      console.log("[DrawTo3D]", msg);
    }
  }

  function applyStage3d(data) {
    if (typeof window.__onDrawTo3DRebuild === "function") {
      // __onDrawTo3DRebuild calls renderInspection3dPanel(data) -> window.renderDrawTo3DPanel(data) once.
      window.__onDrawTo3DRebuild(data);
    } else {
      render(data);
    }
  }

  function badgeClass(verdict) {
    if (verdict === "PASS") return "ok";
    if (verdict === "PASS WITH CHECKS") return "warn";
    if (verdict === "FAIL" || verdict === "NOT READABLE") return "err";
    return "info";
  }

  function buildMaterialOptionsHtml(mats, current) {
    const groups = [];
    const byGroup = new Map();
    mats.forEach((m) => {
      const g = m.group && m.group !== "Default" ? m.group : "";
      if (!byGroup.has(g)) {
        byGroup.set(g, []);
        groups.push(g);
      }
      byGroup.get(g).push(m);
    });
    return groups
      .map((g) => {
        const opts = byGroup
          .get(g)
          .map((m) => `<option value="${esc(m.name)}" ${m.name === current ? "selected" : ""}>${esc(m.name)}</option>`)
          .join("");
        return g ? `<optgroup label="${esc(g)}">${opts}</optgroup>` : opts;
      })
      .join("");
  }

  function renderMaterials(d23) {
    const mats = d23.materials || state.materials || [];
    state.materials = mats;
    const current = d23.appearance || "Polished steel";
    const html = buildMaterialOptionsHtml(mats, current);
    ["d23MaterialSel", "viewerMaterialSel"].forEach((id) => {
      const sel = el(id);
      if (sel) sel.innerHTML = html;
    });
  }

  async function selectMaterial(mat) {
    ["d23MaterialSel", "viewerMaterialSel"].forEach((id) => {
      const sel = el(id);
      if (sel && sel.value !== mat) sel.value = mat;
    });
    if (typeof window.__applyLiveDrawTo3DMaterial === "function") {
      window.__applyLiveDrawTo3DMaterial(mat);
    }
    if (!state.projectId) return;
    try {
      const res = await fetch(`/api/inspection/projects/${state.projectId}/drawto3d/material`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ material: mat }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.drawto3d) state.data = data;
      renderVerdict(data.drawto3d || {}, data.urls || {});
      notify(`Applied '${mat}' to 3D view & STEP file.`);
    } catch (e) {
      notify("Material update failed: " + (e.message || e), true);
    }
  }

  function renderVerdict(d23, urls) {
    const badge = el("d23VerdictBadge");
    const box = el("d23ReasonsBox");
    if (badge) {
      badge.textContent = d23.verdict || "—";
      badge.className = `badge ${badgeClass(d23.verdict)}`;
    }
    if (box) {
      const lines = [];
      if (d23.verdict_text) lines.push(`<div><b>${esc(d23.verdict_text)}</b></div>`);
      (d23.reasons || []).forEach((r) => lines.push(`<div style="margin-top:2px">&bull; ${esc(r)}</div>`));
      if (d23.derivation?.length) {
        lines.push(
          `<div style="margin-top:6px;color:#64748b"><b>How it was read:</b> ${d23.derivation.map((n) => esc(n)).join(" &bull; ")}</div>`
        );
      }
      if (d23.notes_for_review?.length) {
        lines.push(
          `<div style="margin-top:6px;color:#b45309"><b>Notes for review:</b> ${d23.notes_for_review.map((n) => esc(n)).join(" &bull; ")}</div>`
        );
      }
      const tim = d23.timings_s || {};
      if (tim.total != null) {
        lines.push(`<div style="margin-top:4px;font-size:11px;color:#64748b">DrawTo3D v${esc(d23.version || "0.12.0")} completed in ${Number(tim.total).toFixed(2)} s</div>`);
      }
      box.innerHTML = lines.join("") || "Click 'Convert with DrawTo3D'.";
    }

    const notReadBox = el("d23NotReadableAction");
    if (notReadBox) {
      notReadBox.hidden = !(d23.readable === false && d23.suggested_part);
    }

    const setLink = (id, href, ok) => {
      const a = el(id);
      if (!a) return;
      a.href = ok && href ? href : "#";
      a.style.pointerEvents = ok && href ? "" : "none";
      a.style.opacity = ok && href ? "" : "0.45";
    };
    const b3d = state.data?.build3d || {};
    setLink("dlD23Step", urls?.step, Boolean(b3d.step_path));
    setLink("dlD23Stl", urls?.stl, Boolean(b3d.stl_path));
    setLink("dlD23Glb", urls?.glb, Boolean(b3d.glb_path));
    setLink("dlD23Report", urls?.drawto3d_report, Boolean(d23.readable));
    const cutWrap = el("d23CutawayWrap");
    const cutImg = el("d23CutawayImg");
    const hasCut = Boolean(d23.cutaway_png && urls?.cutaway);
    if (cutWrap) cutWrap.hidden = !hasCut;
    if (cutImg && hasCut) cutImg.src = urls.cutaway;
    setLink("dlD23Cutaway", urls?.cutaway, hasCut);

    const dimsWrap = el("d23DimsUsedWrap");
    const dimsBody = el("d23DimsUsedTbody");
    const dimsCnt = el("d23DimsUsedCount");
    const dlist = d23.dimension_use || [];
    if (dimsCnt) dimsCnt.textContent = String(dlist.length);
    if (dimsWrap) dimsWrap.hidden = dlist.length === 0;
    if (dimsBody) {
      dimsBody.innerHTML = dlist
        .map((d) => {
          const lim = Array.isArray(d.limits) && d.limits[0] != null ? `${d.limits[0]} – ${d.limits[1]}` : (d.limit || "—");
          const flags = [
            d.reference ? "ref" : "",
            d.basic ? "basic" : "",
            d.confirmed_by_user ? "chosen" : "",
            d.adjusted_to_add_up ? "adjusted" : "",
          ].filter(Boolean).join(", ");
          return `<tr>
            <td><b>${esc(d.text)}</b>${flags ? ` <span class="badge info" style="font-size:10px">${esc(flags)}</span>` : ""}</td>
            <td>${esc(d.kind)}</td>
            <td>${d.build_value != null ? esc(d.build_value) : "—"}</td>
            <td style="font-size:11px">${esc(lim)}</td>
            <td style="font-size:11px">${esc(d.used_for || "not used")}</td>
          </tr>`;
        })
        .join("");
    }

    const rep = state.data?.validation3d?.reprojection || {};
    const repWrap = el("d23ReprojWrap");
    const repImg = el("d23ReprojImg");
    const repBadge = el("d23ReprojBadge");
    const hasRep = Boolean(rep.overlay_path && urls?.reprojection);
    if (repWrap) repWrap.hidden = !hasRep;
    if (repImg && hasRep) repImg.src = urls.reprojection;
    if (repBadge) {
      repBadge.textContent = rep.max_deviation_mm != null ? `Max diff: ${Number(rep.max_deviation_mm).toFixed(3)} mm` : "—";
      repBadge.className = `badge ${badgeClass(d23.verdict)}`;
    }
  }

  function renderOpenSizes(openSizes) {
    const wrap = el("d23OpenSizesWrap");
    const tbody = el("d23OpenSizesTbody");
    const countBadge = el("d23OpenSizesCount");
    const chainNote = el("d23ChainNote");
    if (!wrap || !tbody) return;
    const qs = openSizes?.questions || [];
    state.openSizes = openSizes;
    if (countBadge) countBadge.textContent = String(qs.length);
    wrap.hidden = qs.length === 0;
    if (chainNote) chainNote.hidden = !openSizes?.has_chain;
    if (!qs.length) {
      tbody.innerHTML = "";
      return;
    }

    qs.forEach((q) => {
      if (state.draftValues[q.key] == null) {
        state.draftValues[q.key] = q.remembered != null ? q.remembered : q.suggested;
      }
    });

    tbody.innerHTML = qs
      .map((q) => {
        const cur = state.draftValues[q.key] ?? q.suggested;
        const optBtns = (q.options || [])
          .map(
            (o) =>
              `<button type="button" class="btn sm d23-opt-btn" data-key="${esc(q.key)}" data-val="${esc(o.value)}" style="padding:2px 6px;font-size:11px">${esc(o.label)} (${esc(Number(o.value).toPrecision(6).replace(/\.?0+$/, ""))})</button>`
          )
          .join(" ");
        return `<tr data-key="${esc(q.key)}">
          <td><b>${esc(q.text)}</b>${q.must_confirm ? ' <span class="badge warn" style="font-size:10px">confirm</span>' : ""}<div class="hint" style="font-size:11px">${esc(q.why)}</div></td>
          <td style="font-size:11px">${esc(q.allowed)}</td>
          <td><input type="number" step="any" class="inp sm d23-size-inp" data-key="${esc(q.key)}" value="${esc(cur)}" style="width:92px" /></td>
          <td><div class="row" style="gap:4px;flex-wrap:wrap">${optBtns}</div></td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".d23-opt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.key;
        const v = Number(btn.dataset.val);
        const inp = tbody.querySelector(`.d23-size-inp[data-key="${CSS.escape(k)}"]`);
        if (inp) inp.value = String(v);
        state.draftValues[k] = v;
        validateLive(k);
      });
    });
    tbody.querySelectorAll(".d23-size-inp").forEach((inp) => {
      inp.addEventListener("change", () => {
        const k = inp.dataset.key;
        const v = Number(inp.value);
        if (Number.isFinite(v) && v > 0) {
          state.draftValues[k] = v;
          validateLive(k);
        }
      });
    });
  }

  async function validateLive(lastKey) {
    const errBox = el("d23OpenSizesMsg");
    if (!state.projectId) return;
    try {
      const res = await fetch(`/api/inspection/projects/${state.projectId}/drawto3d/validate-values`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ values: state.draftValues, last_key: lastKey }),
      });
      const out = await res.json();
      if (!out.ok) {
        if (errBox) {
          errBox.textContent = out.error || "Value outside allowed limits.";
          errBox.style.color = "#dc2626";
        }
        return;
      }
      if (out.adjusted) {
        Object.entries(out.adjusted).forEach(([k, v]) => {
          state.draftValues[k] = v;
          const inp = el("d23OpenSizesTbody")?.querySelector(`.d23-size-inp[data-key="${CSS.escape(k)}"]`);
          if (inp) {
            inp.value = String(v);
            inp.style.borderColor = "#2563eb";
          }
        });
      }
      if (errBox) {
        const nAdj = Object.keys(out.adjusted || {}).length;
        errBox.textContent = nAdj ? `${nAdj} linked width(s) adjusted inside limits to add up.` : "All sizes fit inside printed limits.";
        errBox.style.color = nAdj ? "#2563eb" : "#16a34a";
      }
    } catch (e) {
      if (errBox) {
        errBox.textContent = String(e.message || e);
        errBox.style.color = "#dc2626";
      }
    }
  }

  function renderFaces(d23) {
    const wrap = el("d23FacesWrap");
    const tbody = el("d23FacesTbody");
    const cnt = el("d23FacesCount");
    if (!wrap || !tbody) return;
    const faces = d23.face_info || [];
    if (cnt) cnt.textContent = String(faces.length);
    wrap.hidden = faces.length === 0;
    tbody.innerHTML = faces
      .map((f) => {
        const vals = (f.rows || []).map((r) => `${esc(r.label)}: <b>${esc(r.value)}</b>`).join(" &bull; ");
        const dims = (f.dims || []).map((d) => `<span class="badge info" style="font-size:10px;margin-right:3px">${esc(d)}</span>`).join("");
        return `<tr><td><b>${esc(f.title)}</b></td><td style="font-size:11px">${vals}</td><td>${dims || '<span class="hint">—</span>'}</td></tr>`;
      })
      .join("");
  }

  // ==================== Exact DrawTo3D PartDialog ====================

  function addStepRow(tbodyId, d = "", len = "", note = "") {
    const tb = el(tbodyId)?.querySelector("tbody");
    if (!tb) return;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><input type="number" step="any" class="inp sm d23-step-d" value="${esc(d)}" style="width:92px" /></td>
      <td><input type="number" step="any" class="inp sm d23-step-l" value="${esc(len)}" style="width:92px" /></td>
      <td class="hint" style="font-size:11px;color:#64748b">${esc(note)}</td>
      <td><button type="button" class="btn sm d23-row-del" style="padding:2px 6px">&times;</button></td>
    `;
    tr.querySelectorAll("input").forEach((inp) => inp.addEventListener("input", drawPartPreview));
    tr.querySelector(".d23-row-del").addEventListener("click", () => {
      tr.remove();
      drawPartPreview();
    });
    tb.appendChild(tr);
  }

  function addHoleRow(cut = {}, note = "") {
    const tb = el("d23HoleTbl")?.querySelector("tbody");
    if (!tb) return;
    const shape = cut.shape || "round";
    const end = cut.end || "left";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><select class="inp sm d23-h-shape" style="width:110px">
        <option value="round" ${shape === "round" ? "selected" : ""}>Round hole</option>
        <option value="hexagon" ${shape === "hexagon" ? "selected" : ""}>Hexagon A/F</option>
      </select></td>
      <td><input type="number" step="any" class="inp sm d23-h-size" value="${esc(cut.size ?? "")}" style="width:66px" /></td>
      <td><input type="number" step="any" class="inp sm d23-h-x" value="${esc(cut.x ?? 0)}" style="width:58px" /></td>
      <td><input type="number" step="any" class="inp sm d23-h-y" value="${esc(cut.y ?? 0)}" style="width:58px" /></td>
      <td><input type="number" step="any" class="inp sm d23-h-depth" value="${esc(cut.depth ?? 0)}" style="width:60px" /></td>
      <td><select class="inp sm d23-h-end" style="width:76px">
        <option value="left" ${end === "left" ? "selected" : ""}>Left</option>
        <option value="right" ${end === "right" ? "selected" : ""}>Right</option>
      </select></td>
      <td class="hint" style="font-size:11px;color:#64748b">${esc(note)}</td>
      <td><button type="button" class="btn sm d23-row-del" style="padding:2px 6px">&times;</button></td>
    `;
    tr.querySelectorAll("input,select").forEach((inp) => inp.addEventListener("input", drawPartPreview));
    tr.querySelectorAll("select").forEach((inp) => inp.addEventListener("change", drawPartPreview));
    tr.querySelector(".d23-row-del").addEventListener("click", () => {
      tr.remove();
      drawPartPreview();
    });
    tb.appendChild(tr);
  }

  function readPartFromModal() {
    const readSteps = (id) => {
      const rows = [];
      el(id)?.querySelectorAll("tbody tr").forEach((tr) => {
        const ds = tr.querySelector(".d23-step-d").value.trim();
        const ls = tr.querySelector(".d23-step-l").value.trim();
        if (!ds && !ls) return;
        const d = Number(ds);
        const l = Number(ls);
        if (!Number.isFinite(d) || !Number.isFinite(l)) throw new Error("Enter valid numbers for every step row.");
        rows.push({ diameter: d, length: l });
      });
      return rows;
    };

    const outside = readSteps("d23OutTbl");
    const inside = readSteps("d23InTbl");
    const cuts = [];
    el("d23HoleTbl")?.querySelectorAll("tbody tr").forEach((tr) => {
      const szText = tr.querySelector(".d23-h-size").value.trim();
      if (!szText) return;
      const size = Number(szText);
      const x = Number(tr.querySelector(".d23-h-x").value || 0);
      const y = Number(tr.querySelector(".d23-h-y").value || 0);
      const depth = Number(tr.querySelector(".d23-h-depth").value || 0);
      if (!Number.isFinite(size) || size <= 0) throw new Error("Every hole needs a size greater than 0.");
      cuts.push({
        shape: tr.querySelector(".d23-h-shape").value || "round",
        size,
        x,
        y,
        depth,
        end: tr.querySelector(".d23-h-end").value || "left",
        start: 0,
      });
    });

    const bore_offset = Number(el("d23ModalOffset")?.value || 0);
    const edges = {};
    const lk = el("d23ModalRimLKind")?.value;
    const ls = Number(el("d23ModalRimLSize")?.value || 0);
    const rk = el("d23ModalRimRKind")?.value;
    const rs = Number(el("d23ModalRimRSize")?.value || 0);
    if (lk && ls > 0) edges.left = { kind: lk, size: ls };
    if (rk && rs > 0) edges.right = { kind: rk, size: rs };

    return { outside, inside, bore_offset, cuts, edges };
  }

  function drawPartPreview() {
    const canvas = el("d23PartPreviewCanvas");
    const status = el("d23ModalStatus");
    const buildBtn = el("d23ModalBuildBtn");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    let part;
    try {
      part = readPartFromModal();
      if (!part.outside.length) throw new Error("Enter at least one outside step (diameter and length).");
      if (part.outside.some((s) => s.diameter <= 0 || s.length <= 0)) throw new Error("Every outside step needs Ø > 0 and length > 0.");
      const totalLen = part.outside.reduce((a, b) => a + b.length, 0);
      if (part.inside.reduce((a, b) => a + b.length, 0) > totalLen + 1e-6) {
        throw new Error(`The inside steps are longer than the part (${totalLen.toFixed(2)} mm).`);
      }
      if (status) {
        status.textContent = `Length ${Number(totalLen.toFixed(3))} mm · ${part.cuts.length} hole(s). The model is not compared with the drawing: check it yourself.`;
        status.style.color = "#15803d";
      }
      if (buildBtn) buildBtn.disabled = false;
    } catch (err) {
      if (status) {
        status.textContent = err.message;
        status.style.color = "#d97706";
      }
      if (buildBtn) buildBtn.disabled = true;
      return;
    }

    // Exact port of DrawTo3D PartDialog.Preview (section on left, left-end view on right)
    const length = part.outside.reduce((a, b) => a + b.length, 0);
    const big = Math.max(...part.outside.map((s) => s.diameter));
    const k = Math.min((W - 70) / (length + big), (H - 24) / big);
    const x0 = 24;
    const mid = H / 2;

    const drawSteps = (rows, offset, fill) => {
      let z = 0;
      for (const s of rows) {
        if (s.diameter > 0) {
          ctx.fillStyle = fill;
          ctx.strokeStyle = "#1d2a3a";
          ctx.lineWidth = 1.4;
          ctx.fillRect(x0 + z * k, mid - (s.diameter / 2 + offset) * k, s.length * k, s.diameter * k);
          ctx.strokeRect(x0 + z * k, mid - (s.diameter / 2 + offset) * k, s.length * k, s.diameter * k);
        }
        z += s.length;
      }
    };

    drawSteps(part.outside, 0, "#b9c7d8");
    drawSteps(part.inside, part.bore_offset, "#ffffff");

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#c2410c";
    ctx.lineWidth = 1.2;
    for (const c of part.cuts) {
      const depth = c.depth || length;
      const z = c.end === "left" ? 0 : length - depth;
      ctx.strokeRect(x0 + z * k, mid - (c.x + c.size / 2) * k, depth * k, c.size * k);
    }
    ctx.restore();

    const cx = x0 + length * k + 26 + (big * k) / 2;
    ctx.strokeStyle = "#1d2a3a";
    ctx.lineWidth = 1.4;
    [...part.outside].sort((a, b) => b.diameter - a.diameter).forEach((s) => {
      ctx.beginPath();
      ctx.fillStyle = "#b9c7d8";
      ctx.arc(cx, mid, (s.diameter * k) / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    [...part.inside].filter((s) => s.diameter > 0).sort((a, b) => b.diameter - a.diameter).forEach((s) => {
      ctx.beginPath();
      ctx.fillStyle = "#ffffff";
      ctx.arc(cx, mid - part.bore_offset * k, (s.diameter * k) / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.strokeStyle = "#c2410c";
    ctx.lineWidth = 1.3;
    for (const c of part.cuts) {
      ctx.beginPath();
      if (c.shape === "hexagon") {
        const r = (c.size / 2) / Math.cos(Math.PI / 6) * k;
        const hx = cx - c.y * k;
        const hy = mid - c.x * k;
        for (let i = 0; i < 6; i++) {
          const ang = (Math.PI / 3) * i;
          const px = hx + r * Math.cos(ang);
          const py = hy + r * Math.sin(ang);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
      } else {
        ctx.arc(cx - c.y * k, mid - c.x * k, (c.size * k) / 2, 0, Math.PI * 2);
      }
      ctx.stroke();
    }
  }

  function populatePartModal(part, whyText = "") {
    if (el("d23ModalWhy")) {
      el("d23ModalWhy").innerHTML = whyText
        ? `${esc(whyText)} — <b>The app measured these sizes on the sheet. Compare each one with the drawing and correct it.</b>`
        : "Enter the part from the sheet on the left: steps from one end to the other, then holes beside it.";
    }
    const sheetImg = el("d23ModalSheetImg");
    if (sheetImg && state.projectId) {
      const targetSrc = `/api/inspection/projects/${state.projectId}/drawto3d/sheet-image`;
      if (!sheetImg.getAttribute("src")?.startsWith(targetSrc)) {
        sheetImg.src = targetSrc;
      }
    }

    const numsBox = el("d23ModalNumbers");
    if (numsBox) {
      const nums = part?.printed_numbers || [];
      numsBox.hidden = nums.length === 0;
      numsBox.innerHTML = nums.length
        ? `<b>Numbers recognised on the sheet:</b> ${nums.map((n) => esc(n)).join(" &nbsp; ")}`
        : "";
    }

    ["d23OutTbl", "d23InTbl", "d23HoleTbl"].forEach((id) => {
      const tb = el(id)?.querySelector("tbody");
      if (tb) tb.innerHTML = "";
    });

    if (part?.outside?.length) {
      part.outside.forEach((s, i) => addStepRow("d23OutTbl", s.diameter, s.length, part.outside_why?.[i] || ""));
    } else {
      addStepRow("d23OutTbl");
    }
    if (part?.inside?.length) {
      part.inside.forEach((s, i) => addStepRow("d23InTbl", s.diameter, s.length, part.inside_why?.[i] || ""));
    }
    (part?.cuts || []).forEach((c, i) => addHoleRow(c, part.holes_why?.[i] || ""));

    if (el("d23ModalOffset")) el("d23ModalOffset").value = String(part?.bore_offset ?? 0);
    const lEdge = part?.edges?.left;
    const rEdge = part?.edges?.right;
    if (el("d23ModalRimLKind")) el("d23ModalRimLKind").value = lEdge?.kind || "";
    if (el("d23ModalRimLSize")) el("d23ModalRimLSize").value = String(lEdge?.size ?? 0);
    if (el("d23ModalRimRKind")) el("d23ModalRimRKind").value = rEdge?.kind || "";
    if (el("d23ModalRimRSize")) el("d23ModalRimRSize").value = String(rEdge?.size ?? 0);

    drawPartPreview();
  }

  async function submitManualBuild(partPayload) {
    if (!state.projectId) return;
    const material = el("viewerMaterialSel")?.value || el("d23MaterialSel")?.value || "Polished steel";
    const btn = el("d23ModalBuildBtn");
    const qbtn = el("d23QuickBuildSuggestedBtn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Building…";
    }
    if (qbtn) qbtn.disabled = true;
    try {
      const res = await fetch(`/api/inspection/projects/${state.projectId}/drawto3d/manual-build`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...partPayload, material }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (el("d23PartModal")) el("d23PartModal").hidden = true;
      applyStage3d(data);
      notify("Built 3D model with DrawTo3D.");
    } catch (e) {
      notify("Manual build failed: " + (e.message || e), true);
      if (el("d23ModalStatus")) {
        el("d23ModalStatus").textContent = String(e.message || e);
        el("d23ModalStatus").style.color = "#dc2626";
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Build the model";
      }
      if (qbtn) qbtn.disabled = false;
    }
  }

  async function openPartDialog() {
    const modal = el("d23PartModal");
    if (!modal || !state.projectId) return;
    const d23 = state.data?.drawto3d || {};
    const start = d23.manual_input || d23.suggested_part || null;
    if (start) {
      populatePartModal(start, d23.message || "");
      modal.hidden = false;
      return;
    }
    try {
      const res = await fetch(`/api/inspection/projects/${state.projectId}/drawto3d/manual-suggestion`);
      const out = await res.json();
      populatePartModal(out.suggested_part || null, d23.message || "");
      modal.hidden = false;
    } catch (e) {
      populatePartModal(null, d23.message || "");
      modal.hidden = false;
    }
  }

  function bindControls() {
    const bind = (id, evt, fn) => {
      const node = el(id);
      if (node && !node.dataset.d23Bound) {
        node.dataset.d23Bound = "1";
        node.addEventListener(evt, fn);
      }
    };

    bind("d23ConvertBtn", "click", async () => {
      if (!state.projectId) return notify("Upload a drawing first.", true);
      const btn = el("d23ConvertBtn");
      btn.disabled = true;
      btn.textContent = "Converting…";
      try {
        const mat = el("viewerMaterialSel")?.value || el("d23MaterialSel")?.value || "Polished steel";
        const res = await fetch(`/api/inspection/projects/${state.projectId}/build3d?refresh=true`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ material: mat }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        applyStage3d(data);
        notify(`DrawTo3D complete: ${data.drawto3d?.verdict || "done"}`);
      } catch (e) {
        notify("DrawTo3D conversion failed: " + (e.message || e), true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Convert with DrawTo3D";
      }
    });

    bind("d23ApplyOpenSizesBtn", "click", async () => {
      if (!state.projectId) return;
      const btn = el("d23ApplyOpenSizesBtn");
      btn.disabled = true;
      btn.textContent = "Rebuilding…";
      try {
        const mat = el("viewerMaterialSel")?.value || el("d23MaterialSel")?.value || "Polished steel";
        const res = await fetch(`/api/inspection/projects/${state.projectId}/build3d?refresh=true`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ values: state.draftValues, material: mat, remember_choices: true }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        applyStage3d(data);
        notify("Rebuilt 3D solid with chosen DrawTo3D tolerance values.");
      } catch (e) {
        notify("DrawTo3D rebuild failed: " + (e.message || e), true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Apply & Rebuild 3D";
      }
    });

    ["d23MaterialSel", "viewerMaterialSel"].forEach((id) => bind(id, "change", (e) => selectMaterial(e.target.value)));

    bind("d23OpenPartDialogBtn", "click", openPartDialog);
    bind("d23ReviewPartBtn", "click", openPartDialog);
    bind("d23QuickBuildSuggestedBtn", "click", () => {
      const sp = state.data?.drawto3d?.suggested_part;
      if (sp) submitManualBuild(sp);
    });
    bind("d23PartModalClose", "click", () => { el("d23PartModal").hidden = true; });
    bind("d23PartModalCancel", "click", () => { el("d23PartModal").hidden = true; });
    bind("d23AddOutRow", "click", () => { addStepRow("d23OutTbl"); drawPartPreview(); });
    bind("d23AddInRow", "click", () => { addStepRow("d23InTbl"); drawPartPreview(); });
    bind("d23AddHoleRow", "click", () => { addHoleRow(); drawPartPreview(); });
    ["d23ModalOffset", "d23ModalRimLKind", "d23ModalRimLSize", "d23ModalRimRKind", "d23ModalRimRSize"].forEach((id) => {
      bind(id, "input", drawPartPreview);
      bind(id, "change", drawPartPreview);
    });
    bind("d23ModalSuggestBtn", "click", async () => {
      if (!state.projectId) return;
      try {
        const res = await fetch(`/api/inspection/projects/${state.projectId}/drawto3d/manual-suggestion`);
        const out = await res.json();
        populatePartModal(out.suggested_part || null, state.data?.drawto3d?.message || "");
        notify("Re-measured steps & holes from the drawing sheet.");
      } catch (e) {
        notify("Could not suggest part: " + (e.message || e), true);
      }
    });
    bind("d23ModalBuildBtn", "click", () => {
      try {
        submitManualBuild(readPartFromModal());
      } catch (err) {
        notify(err.message, true);
      }
    });
  }

  function render(data) {
    const card = el("drawto3dPanelCard");
    if (!card || !data) return;
    const d23 = data.drawto3d;
    if (!d23) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    if (state.projectId !== data.project_id) {
      state.draftValues = {};
    }
    state.projectId = data.project_id;
    state.data = data;
    bindControls();
    renderMaterials(d23);
    renderVerdict(d23, data.urls || {});
    renderOpenSizes(d23.open_sizes || { questions: [] });
    renderFaces(d23);

    // Mirror DrawTo3D desktop app: when a sheet is NotReadable and DrawTo3D measured a suggested part,
    // pop open the PartDialog beside the sheet automatically once per project.
    if (d23.readable === false && d23.suggested_part && state.lastAutoOpenedFor !== data.project_id) {
      state.lastAutoOpenedFor = data.project_id;
      populatePartModal(d23.suggested_part, d23.message || "");
      const modal = el("d23PartModal");
      if (modal) modal.hidden = false;
    }
  }

  window.renderDrawTo3DPanel = render;
})();
