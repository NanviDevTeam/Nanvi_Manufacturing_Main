"""Honest ground-truth detection evaluator for rendered PDFs forced through OCR.

Compares `ingest_drawing(..., force_ocr=True)` -> `analyze_layout` -> `detect_items` ->
`associate_characteristics` -> `validate_items` against private JSON ground truth in
`tests/ground_truth/*.json`, converting pixel boxes to PDF points (`72.0 / dpi`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def _iou_xywh(a: list[float], b: list[float]) -> float:
    ax0, ay0, aw, ah = a[:4]
    bx0, by0, bw, bh = b[:4]
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _contains_center(box: list[float], target: list[float], pad: float = 0.0) -> bool:
    cx = target[0] + target[2] / 2.0
    cy = target[1] + target[3] / 2.0
    return (
        box[0] - pad <= cx <= box[0] + box[2] + pad
        and box[1] - pad <= cy <= box[1] + box[3] + pad
    )


def _center_dist(a: list[float], b: list[float]) -> float:
    return math.hypot((a[0] + a[2] / 2.0) - (b[0] + b[2] / 2.0), (a[1] + a[3] / 2.0) - (b[1] + b[3] / 2.0))


def _extract_detected_nominal(item: dict[str, Any]) -> float | None:
    p = item.get("parsed") or {}
    for k in ("nominal", "value", "gdt_tolerance", "chamfer_length", "chamfer_angle", "roughness_ra", "depth"):
        v = p.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    txt = str(item.get("text", "")).replace(",", ".")
    nums = [float(x) for x in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", txt)]
    if nums:
        return nums[0]
    return None


def _values_match(gt_nom: float, det_item: dict[str, Any]) -> bool:
    det_nom = _extract_detected_nominal(det_item)
    tol = max(0.05, 0.02 * abs(gt_nom))
    if det_nom is not None and abs(det_nom - gt_nom) <= tol:
        return True
    # Also check any extracted number inside raw text (e.g. '2x Ø17.5' where nominal parsed was 2 vs 17.5)
    txt = str(det_item.get("text", "")).replace(",", ".")
    for x in re.findall(r"\d+(?:\.\d+)?", txt):
        try:
            if abs(float(x) - gt_nom) <= tol:
                return True
        except ValueError:
            pass
    return False


def _det_balloon_set(det_item: dict[str, Any]) -> set[str]:
    if det_item.get("balloon_source") == "added":
        return set()
    bnums = det_item.get("balloon_numbers")
    if isinstance(bnums, list) and bnums:
        return {str(x).strip() for x in bnums if x is not None and str(x).strip()}
    b = det_item.get("balloon_number")
    return {str(b).strip()} if b is not None and str(b).strip() else set()


def match_predictions_to_gt(
    gt_balloons: list[dict[str, Any]],
    det_items: list[dict[str, Any]],
    dpi: float,
    *,
    all_detected_balloons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Match detected items (in pixel coordinates) against GT balloons (in PDF points)."""
    scale_pt = 72.0 / max(float(dpi), 1.0)
    det_pt: list[dict[str, Any]] = []
    for idx, it in enumerate(det_items):
        bx = it.get("bbox") or [0, 0, 0, 0]
        box_pt = [float(bx[0]) * scale_pt, float(bx[1]) * scale_pt, float(bx[2]) * scale_pt, float(bx[3]) * scale_pt]
        det_pt.append({**it, "_idx": idx, "bbox_pt": box_pt})

    # Identify GT balloons that share the exact same printed callout bbox
    gt_cluster_size: list[int] = [1] * len(gt_balloons)
    gt_shared_peers: list[list[str]] = [[] for _ in gt_balloons]
    for gi, g1 in enumerate(gt_balloons):
        b1 = [float(v) for v in g1["bbox_pt"][:4]]
        peers: list[str] = []
        for gj, g2 in enumerate(gt_balloons):
            if gi == gj:
                continue
            b2 = [float(v) for v in g2["bbox_pt"][:4]]
            if _iou_xywh(b1, b2) >= 0.35 or _center_dist(b1, b2) <= 16.0:
                peers.append(str(g2["balloon_number"]))
        gt_cluster_size[gi] = 1 + len(peers)
        gt_shared_peers[gi] = peers

    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_balloons):
        g_box = [float(v) for v in g["bbox_pt"][:4]]
        gt_nom = (g.get("parsed") or {}).get("nominal")
        bid = str(g["balloon_number"]).strip()
        for di, d in enumerate(det_pt):
            d_box = d["bbox_pt"]
            iou = _iou_xywh(g_box, d_box)
            dist = _center_dist(g_box, d_box)
            inside = _contains_center(g_box, d_box, pad=20.0) or _contains_center(d_box, g_box, pad=20.0)
            eligible = iou >= 0.06 or inside or dist <= 40.0
            if not eligible:
                continue
            val_bonus = 0.6 if (gt_nom is not None and _values_match(float(gt_nom), d)) else 0.0
            bnum_bonus = 0.45 if bid in _det_balloon_set(d) else 0.0
            score = (1.0 if iou >= 0.06 else 0.0) + iou * 2.0 + val_bonus + bnum_bonus - dist / 200.0
            candidates.append((score, gi, di))

    candidates.sort(key=lambda c: -c[0])
    matched_g: dict[int, int] = {}
    matched_d: set[int] = set()
    det_match_counts: dict[int, int] = {}
    for _sc, gi, di in candidates:
        if gi in matched_g:
            continue
        d = det_pt[di]
        cap = max(1, len(_det_balloon_set(d)), gt_cluster_size[gi])
        if det_match_counts.get(di, 0) >= cap:
            continue
        matched_g[gi] = di
        matched_d.add(di)
        det_match_counts[di] = det_match_counts.get(di, 0) + 1

    page_balloon_map: dict[str, dict[str, Any]] = {}
    for b_it in all_detected_balloons or []:
        bn = b_it.get("balloon_number") or (b_it.get("parsed") or {}).get("balloon_number")
        if bn is not None:
            page_balloon_map[str(bn).strip()] = b_it

    missed: list[str] = []
    wrong_value: list[str] = []
    wrong_pairings: list[dict[str, Any]] = []
    val_checked = 0
    val_correct = 0
    balloon_correct = 0

    for gi, g in enumerate(gt_balloons):
        bid = str(g["balloon_number"]).strip()
        g_nom = (g.get("parsed") or {}).get("nominal")
        if gi not in matched_g:
            missed.append(f"#{bid} ({g['kind']}) {g['text_normalized'][:48]}")
            continue
        d = det_pt[matched_g[gi]]
        if g_nom is not None:
            val_checked += 1
            if _values_match(float(g_nom), d):
                val_correct += 1
            else:
                wrong_value.append(f"#{bid}: expected {g_nom} ({g['text_normalized'][:32]}) vs got {d.get('text')!r}")
        det_bset = _det_balloon_set(d)
        if bid in det_bset:
            balloon_correct += 1
        else:
            got_str = ", ".join(sorted(det_bset)) if det_bset else "None"
            b_obj = page_balloon_map.get(bid)
            if b_obj is None:
                reason = "OCR miss"
                detail = f"pill #{bid} number not read by OCR; callout paired with #{got_str}"
            elif gt_cluster_size[gi] > 1 or len(det_bset) > 1:
                reason = "shared callout"
                peers_str = ",".join(gt_shared_peers[gi]) if gt_shared_peers[gi] else got_str
                detail = f"shared callout with #{peers_str}; detector assigned #{got_str}"
            elif d.get("association_method") in ("nearest", "nearest_neighbor", "unlinked", None) or b_obj.get("association_method") in ("nearest", "nearest_neighbor", "unlinked", None):
                reason = "no leader found"
                detail = f"no continuous leader traced for #{bid}; nearest fallback assigned #{got_str}"
            else:
                reason = "leader crosses another"
                detail = f"leader trace from #{bid} crossed/jumped to adjacent callout (assigned #{got_str})"
            wrong_pairings.append({
                "balloon_number": bid,
                "expected_text": g.get("text_normalized", ""),
                "got_balloon": got_str,
                "got_text": str(d.get("text", "")),
                "reason": reason,
                "one_line": f"#{bid} ({g.get('text_normalized', '')[:28]}): {reason} — {detail}",
                "gt_bbox_pt": g["bbox_pt"],
                "det_bbox_px": d.get("bbox"),
                "pill_bbox_px": b_obj.get("bbox") if b_obj else d.get("balloon_bbox"),
                "leader_path": (b_obj.get("leader_path") if b_obj and b_obj.get("leader_path") else d.get("leader_path")),
                "severity": _center_dist(g["bbox_pt"], d["bbox_pt"]) + (40.0 if reason == "leader crosses another" else 20.0),
            })

    extra: list[str] = []
    for di, d in enumerate(det_pt):
        if di not in matched_d:
            extra.append(f"{d.get('cls')}: {str(d.get('text', ''))[:40]!r} @ {[round(v, 1) for v in d['bbox_pt']]}")

    expected = len(gt_balloons)
    detected = len(det_pt)
    matched = len(matched_g)
    recall = (matched / expected) if expected > 0 else 1.0
    precision = (len(matched_d) / detected) if detected > 0 else 0.0
    val_acc = (val_correct / val_checked) if val_checked > 0 else 1.0
    bnum_acc = (balloon_correct / matched) if matched > 0 else 0.0

    # Also compute callout-only recall (excluding notes)
    non_notes = [i for i, g in enumerate(gt_balloons) if g.get("kind") != "note"]
    non_note_matched = sum(1 for i in non_notes if i in matched_g)
    callout_recall = (non_note_matched / len(non_notes)) if non_notes else 1.0

    return {
        "expected": expected,
        "detected": detected,
        "matched": matched,
        "unique_detected_matched": len(matched_d),
        "recall": round(recall, 4),
        "callout_recall": round(callout_recall, 4),
        "non_note_expected": len(non_notes),
        "non_note_matched": non_note_matched,
        "precision": round(precision, 4),
        "value_correct": val_correct,
        "value_checked": val_checked,
        "value_accuracy": round(val_acc, 4),
        "balloon_correct": balloon_correct,
        "balloon_number_accuracy": round(bnum_acc, 4),
        "missed": missed,
        "extra": extra,
        "wrong_value": wrong_value,
        "wrong_pairings": wrong_pairings,
    }


def _save_worst_pairing_overlays(
    all_wrong_pairings: list[dict[str, Any]],
    overlays_dir: Path = Path("training/reports/overlays"),
    limit: int = 10,
) -> list[str]:
    """Render and save crop overlays of the top `limit` worst balloon-to-callout pairings."""
    import cv2

    overlays_dir.mkdir(parents=True, exist_ok=True)
    for old_f in overlays_dir.glob("worst_pairing_*.png"):
        try:
            old_f.unlink()
        except OSError:
            pass

    # Prioritize dev drawings first, then sort by severity descending
    ranked = sorted(
        all_wrong_pairings,
        key=lambda w: (0 if w.get("split") == "dev" else 1, -float(w.get("severity", 0.0))),
    )[:limit]

    saved_paths: list[str] = []
    for idx, wp in enumerate(ranked, start=1):
        gray = wp.get("_gray")
        if gray is None or gray.size == 0:
            continue
        dpi = float(wp.get("dpi", 150.0))
        scale_px = dpi / 72.0
        h, w = gray.shape[:2]
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        gt_pt = wp.get("gt_bbox_pt") or [0, 0, 10, 10]
        gx = int(round(gt_pt[0] * scale_px))
        gy = int(round(gt_pt[1] * scale_px))
        gw = max(8, int(round(gt_pt[2] * scale_px)))
        gh = max(8, int(round(gt_pt[3] * scale_px)))

        boxes_px = [[gx, gy, gw, gh]]
        # Draw GT callout box in GREEN
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (20, 180, 20), 2)
        cv2.putText(canvas, f"GT #{wp['balloon_number']}: {wp.get('expected_text', '')[:22]}", (gx, max(16, gy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 150, 20), 1, cv2.LINE_AA)

        det_bx = wp.get("det_bbox_px")
        if isinstance(det_bx, (list, tuple)) and len(det_bx) >= 4:
            dx, dy, dw, dh = [int(round(v)) for v in det_bx[:4]]
            boxes_px.append([dx, dy, dw, dh])
            # Draw Det callout box in BLUE/CYAN
            cv2.rectangle(canvas, (dx - 2, dy - 2), (dx + dw + 2, dy + dh + 2), (210, 120, 0), 2)
            cv2.putText(canvas, f"DET got #{wp.get('got_balloon')}: {wp.get('got_text', '')[:20]}", (dx, min(h - 8, dy + dh + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 100, 0), 1, cv2.LINE_AA)

        pill_bx = wp.get("pill_bbox_px")
        if isinstance(pill_bx, (list, tuple)) and len(pill_bx) >= 4:
            px, py, pw, ph = [int(round(v)) for v in pill_bx[:4]]
            boxes_px.append([px, py, pw, ph])
            # Draw Balloon pill in ORANGE/RED
            cv2.rectangle(canvas, (px - 2, py - 2), (px + pw + 2, py + ph + 2), (0, 80, 240), 2)
            cv2.putText(canvas, f"Pill #{wp['balloon_number']}", (px, max(16, py - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 60, 230), 1, cv2.LINE_AA)

        lpath = wp.get("leader_path")
        if isinstance(lpath, list) and len(lpath) >= 2:
            pts = [(int(round(p[0])), int(round(p[1]))) for p in lpath if isinstance(p, (list, tuple)) and len(p) >= 2]
            for p_a, p_b in zip(pts, pts[1:]):
                cv2.line(canvas, p_a, p_b, (0, 0, 235), 2, cv2.LINE_AA)

        x0 = max(0, min(b[0] for b in boxes_px) - 150)
        y0 = max(0, min(b[1] for b in boxes_px) - 120)
        x1 = min(w, max(b[0] + b[2] for b in boxes_px) + 150)
        y1 = min(h, max(b[1] + b[3] for b in boxes_px) + 120)
        crop = canvas[y0:y1, x0:x1]
        if crop.size == 0:
            continue

        # Add dark header bar explaining the pairing error
        ch_c, cw_c = crop.shape[:2]
        target_w = max(560, cw_c)
        padded = cv2.copyMakeBorder(crop, 44, 10, 10, max(10, target_w - cw_c + 10), cv2.BORDER_CONSTANT, value=(245, 247, 250))
        cv2.rectangle(padded, (0, 0), (padded.shape[1], 38), (30, 41, 59), -1)
        hdr1 = f"[{idx:02d}] {wp.get('drawing_file', '')[:38]} ({wp.get('split', 'dev')}) | Balloon #{wp['balloon_number']} -> got #{wp.get('got_balloon')}"
        hdr2 = f"Reason: {wp.get('reason')} | Exp: {wp.get('expected_text', '')[:26]} | Det: {wp.get('got_text', '')[:26]}"
        cv2.putText(padded, hdr1, (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(padded, hdr2, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 220, 255), 1, cv2.LINE_AA)

        out_file = overlays_dir / f"worst_pairing_{idx:02d}.png"
        cv2.imwrite(str(out_file), padded)
        saved_paths.append(str(out_file).replace("\\", "/"))
    return saved_paths


def _load_id_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.add(s)
    return out


def evaluate_ground_truth(
    gt_dir: Path,
    raw_dir: Path,
    *,
    holdout_ids_path: Path = Path("training/holdout_ids.txt"),
) -> list[dict[str, Any]]:
    from inspection.associate import associate_characteristics
    from inspection.detect import detect_items
    from inspection.ingest import ingest_drawing
    from inspection.layout import analyze_layout
    from inspection.validate import validate_items

    if not gt_dir.exists():
        return []
    holdout_ids = _load_id_set(holdout_ids_path)
    gt_files = sorted(gt_dir.glob("*.json"))
    results: list[dict[str, Any]] = []

    for gt_path in gt_files:
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        drawing_file = gt["drawing_file"]
        pdf_path = raw_dir / drawing_file
        if not pdf_path.exists():
            continue

        # 1. Measure production path timing (text layer when present)
        t_prod_0 = time.perf_counter()
        pg_prod = ingest_drawing(pdf_path, max_pages=1, force_ocr=False)[0]
        layout_prod = analyze_layout(pg_prod.gray_image, pg_prod.tokens, pg_prod.callouts)
        det_prod = detect_items(pg_prod.gray_image, pg_prod.tokens, pg_prod.callouts, layout_prod)
        assoc_prod = associate_characteristics(pg_prod.gray_image, det_prod["items"], layout_prod)
        _ = validate_items(assoc_prod, layout_prod)
        prod_s = round(time.perf_counter() - t_prod_0, 2)

        # 2. Forced-OCR path evaluation + timing
        t_ocr_0 = time.perf_counter()
        pg = ingest_drawing(pdf_path, max_pages=1, force_ocr=True)[0]
        t_post_0 = time.perf_counter()
        layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
        det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
        assoc = associate_characteristics(pg.gray_image, det["items"], layout)
        val = validate_items(assoc, layout)
        post_ocr_s = time.perf_counter() - t_post_0
        ocr_wall_s = round(time.perf_counter() - t_ocr_0, 2)
        ocr_timings = dict(getattr(pg, "ocr_timings", {}) or {})
        uncached_ocr_s = float(ocr_timings.get("total_ocr_s", ocr_wall_s - post_ocr_s))
        forced_ocr_total_s = round(uncached_ocr_s + post_ocr_s, 2)

        det_chars = (
            list(val.get("characteristics") or [])
            + list(val.get("notes") or [])
            + [d for d in (val.get("datum_links") or []) if d.get("balloon_number") is not None]
        )
        if not det_chars:
            det_chars = det["items"]
        all_det_balloons = list(val.get("balloons") or [it for it in det.get("items", []) if it.get("cls") == "balloon"])
        comp = det.get("completeness") or {}
        metrics = match_predictions_to_gt(
            gt["balloons"],
            det_chars,
            pg.dpi,
            all_detected_balloons=all_det_balloons,
        )
        split = "holdout" if drawing_file in holdout_ids else "dev"
        for wp in metrics.get("wrong_pairings") or []:
            wp["drawing_file"] = drawing_file
            wp["split"] = split
            wp["dpi"] = pg.dpi
            wp["_gray"] = pg.gray_image
        results.append({
            "drawing_file": drawing_file,
            "split": split,
            "dpi": pg.dpi,
            "ocr_engine": pg.ocr_engine,
            "tokens": len(pg.tokens),
            "completeness": comp,
            "prod_s": prod_s,
            "forced_ocr_s": forced_ocr_total_s,
            "ocr_wall_s": ocr_wall_s,
            "post_ocr_s": round(post_ocr_s, 2),
            "ocr_timings": ocr_timings,
            **metrics,
        })

    all_wps: list[dict[str, Any]] = []
    for r in results:
        all_wps.extend(r.get("wrong_pairings") or [])
    saved_overlays = _save_worst_pairing_overlays(all_wps)
    for r in results:
        for wp in r.get("wrong_pairings") or []:
            wp.pop("_gray", None)
    if results:
        results[0]["saved_worst_overlays"] = saved_overlays
    return results


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_exp = sum(r["expected"] for r in rows)
    tot_det = sum(r["detected"] for r in rows)
    tot_mat = sum(r["matched"] for r in rows)
    tot_uniq_det = sum(int(r.get("unique_detected_matched", r["matched"])) for r in rows)
    tot_nn_exp = sum(r["non_note_expected"] for r in rows)
    tot_nn_mat = sum(r["non_note_matched"] for r in rows)
    tot_vc = sum(r["value_correct"] for r in rows)
    tot_vt = sum(r["value_checked"] for r in rows)
    tot_bc = sum(r["balloon_correct"] for r in rows)
    tot_prod_s = sum(float(r.get("prod_s", 0.0)) for r in rows)
    tot_ocr_s = sum(float(r.get("forced_ocr_s", 0.0)) for r in rows)
    n = max(1, len(rows))
    return {
        "count": len(rows),
        "expected": tot_exp,
        "detected": tot_det,
        "matched": tot_mat,
        "non_note_expected": tot_nn_exp,
        "non_note_matched": tot_nn_mat,
        "recall": tot_mat / tot_exp if tot_exp else 1.0,
        "callout_recall": tot_nn_mat / tot_nn_exp if tot_nn_exp else 1.0,
        "precision": min(1.0, tot_uniq_det / tot_det) if tot_det else 0.0,
        "value_correct": tot_vc,
        "value_checked": tot_vt,
        "value_accuracy": tot_vc / tot_vt if tot_vt else 1.0,
        "balloon_correct": tot_bc,
        "balloon_number_accuracy": tot_bc / tot_mat if tot_mat else 0.0,
        "prod_s_total": round(tot_prod_s, 2),
        "prod_s_avg": round(tot_prod_s / n, 2),
        "ocr_s_total": round(tot_ocr_s, 2),
        "ocr_s_avg": round(tot_ocr_s / n, 2),
    }


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _render_subset_table(rows: list[dict[str, Any]], label: str) -> list[str]:
    lines = [
        f"## {label}",
        "",
        "| Drawing | Exp | Det | Matched | Recall | Callout Recall | Precision | Value Acc | Balloon Acc | Cache | Prod (s) | Uncached OCR (s) | Cached OCR (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for r in rows:
        ot = r.get("ocr_timings") or {}
        cache_str = "HIT" if ot.get("cache_hit") else "MISS"
        lines.append(
            f"| {r['drawing_file']} | {r['expected']} | {r['detected']} | {r['matched']} "
            f"| {r['recall']*100:.1f}% | {r['callout_recall']*100:.1f}% "
            f"| {r['precision']*100:.1f}% | {r['value_correct']}/{r['value_checked']} ({r['value_accuracy']*100:.1f}%) "
            f"| {r['balloon_correct']}/{r['matched']} ({r['balloon_number_accuracy']*100:.1f}%) "
            f"| {cache_str} | {r.get('prod_s', 0.0):.2f}s | {r.get('forced_ocr_s', 0.0):.2f}s | {r.get('ocr_wall_s', 0.0):.2f}s |"
        )
    if rows:
        s = _summarize_subset(rows)
        tot_wall = sum(float(r.get("ocr_wall_s", 0.0)) for r in rows) / max(1, len(rows))
        hits = sum(1 for r in rows if (r.get("ocr_timings") or {}).get("cache_hit"))
        lines.append(
            f"| **TOTAL / OVERALL ({s['count']})** | **{s['expected']}** | **{s['detected']}** | **{s['matched']}** "
            f"| **{s['recall']*100:.1f}%** | **{s['callout_recall']*100:.1f}%** "
            f"| **{s['precision']*100:.1f}%** | **{s['value_correct']}/{s['value_checked']} ({s['value_accuracy']*100:.1f}%)** "
            f"| **{s['balloon_correct']}/{s['matched']} ({s['balloon_number_accuracy']*100:.1f}%)** "
            f"| **{hits}/{s['count']} HIT** | **{s['prod_s_avg']:.2f}s avg** | **{s['ocr_s_avg']:.2f}s avg** | **{tot_wall:.2f}s avg** |"
        )
    lines.append("")
    return lines


def format_markdown_report(results: list[dict[str, Any]], title: str = "Detection Evaluation Report") -> str:
    commit = _get_git_commit()
    lines = [
        f"# {title}",
        "",
        f"- **Git Commit:** `{commit}`",
        f"- **Drawings Evaluated:** `{len(results)}`",
        "",
    ]
    dev_rows = [r for r in results if r.get("split") != "holdout"]
    hold_rows = [r for r in results if r.get("split") == "holdout"]

    if dev_rows:
        lines.extend(_render_subset_table(dev_rows, f"Development Drawings ({len(dev_rows)})"))
    if hold_rows:
        lines.extend(_render_subset_table(hold_rows, f"Held-Out Drawings ({len(hold_rows)})"))
    if dev_rows and hold_rows:
        lines.extend(_render_subset_table(results, f"Combined All Drawings ({len(results)})"))
        ds = _summarize_subset(dev_rows)
        hs = _summarize_subset(hold_rows)
        lines.extend([
            "## Development vs. Held-Out Generalization Gap",
            "",
            "| Metric | Development (4) | Held-Out (6) | Gap (Held-Out - Dev) |",
            "|---|---:|---:|---:|",
            f"| Recall | {ds['recall']*100:.1f}% | {hs['recall']*100:.1f}% | {(hs['recall']-ds['recall'])*100:+.1f} pp |",
            f"| Callout Recall | {ds['callout_recall']*100:.1f}% | {hs['callout_recall']*100:.1f}% | {(hs['callout_recall']-ds['callout_recall'])*100:+.1f} pp |",
            f"| Precision | {ds['precision']*100:.1f}% | {hs['precision']*100:.1f}% | {(hs['precision']-ds['precision'])*100:+.1f} pp |",
            f"| Value Accuracy | {ds['value_accuracy']*100:.1f}% | {hs['value_accuracy']*100:.1f}% | {(hs['value_accuracy']-ds['value_accuracy'])*100:+.1f} pp |",
            f"| Balloon-Number Accuracy | {ds['balloon_number_accuracy']*100:.1f}% | {hs['balloon_number_accuracy']*100:.1f}% | {(hs['balloon_number_accuracy']-ds['balloon_number_accuracy'])*100:+.1f} pp |",
            "",
        ])

    # OCR Pass Timing Table
    lines.extend([
        "## OCR Pass Timing Breakdown (Forced-OCR Uncached vs Cached)",
        "",
        "| Drawing | Split | Prod (s) | Full Pass (s) | Tiled 2x (s / calls) | Vert Crop (s / calls) | Rot 90+270 (s / calls) | Stage 2-3 Post (s) | Uncached Total (s) | Cached Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        ot = r.get("ocr_timings") or {}
        lines.append(
            f"| {r['drawing_file']} | {r.get('split', 'dev')} | {r.get('prod_s', 0.0):.2f}s "
            f"| {float(ot.get('full_pass_s', 0.0)):.2f}s "
            f"| {float(ot.get('tiled_2x_s', 0.0)):.2f}s ({int(ot.get('tiled_2x_calls', 0))}) "
            f"| {float(ot.get('vert_crop_s', 0.0)):.2f}s ({int(ot.get('vert_crop_calls', 0))}) "
            f"| {float(ot.get('rot_90_270_s', 0.0)):.2f}s ({int(ot.get('rot_calls', 0))}) "
            f"| {r.get('post_ocr_s', 0.0):.2f}s "
            f"| {r.get('forced_ocr_s', 0.0):.2f}s "
            f"| {r.get('ocr_wall_s', 0.0):.2f}s |"
        )
    lines.append("")

    for r in results:
        lines.append(f"## {r['drawing_file']} [{r.get('split', 'dev')}] (dpi={r['dpi']}, tokens={r['tokens']})")
        if r.get("completeness"):
            lines.append(f"- Completeness: `{r['completeness']}`")
        lines.append(f"- Missed ({len(r['missed'])}): " + (", ".join(r["missed"][:20]) if r["missed"] else "none"))
        lines.append(f"- Wrong value ({len(r['wrong_value'])}): " + ("; ".join(r["wrong_value"][:15]) if r["wrong_value"] else "none"))
        wps = r.get("wrong_pairings") or []
        lines.append(f"- Wrong balloon pairings ({len(wps)}): " + ("none" if not wps else ""))
        for wp in wps:
            lines.append(f"  - {wp['one_line']}")
        lines.append(f"- Extra ({len(r['extra'])}): " + ("; ".join(r["extra"][:15]) if r["extra"] else "none"))
        lines.append("")

    if results and results[0].get("saved_worst_overlays"):
        lines.append("## 10 Worst Pairing Overlays (`training/reports/overlays/`)")
        lines.append("")
        for p in results[0]["saved_worst_overlays"]:
            lines.append(f"- `{p}`")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate detector recall/precision against tests/ground_truth/*.json.")
    parser.add_argument("--gt-dir", type=Path, default=Path("tests/ground_truth"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/NSKManufacturing"))
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--title", type=str, default="Detection Evaluation Report")
    args = parser.parse_args()

    results = evaluate_ground_truth(args.gt_dir, args.raw_dir)
    if not results:
        print(f"No ground truth JSONs or drawings found in {args.gt_dir} / {args.raw_dir}")
        return
    md = format_markdown_report(results, title=args.title)
    print(md)
    if args.out_md is not None:
        args.out_md.write_text(md, encoding="utf-8")
        print(f"\nSaved markdown report to {args.out_md}")


if __name__ == "__main__":
    main()
