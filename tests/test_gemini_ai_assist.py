"""Unit and integration tests for Gemini 3.5 Flash-Lite AI safety, ballooning, 3D QA, and ablation tools."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_gemini_client_disabled_and_paid_tier_guard(monkeypatch):
    from app import gemini_client

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gemini_client.vision_enabled() is False

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_VISION_ENABLED", "false")
    assert gemini_client.vision_enabled() is False

    monkeypatch.setenv("GEMINI_VISION_ENABLED", "true")
    assert gemini_client.vision_enabled() is True
    assert gemini_client.model_for_task("crop_ocr") == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_REQUIRE_PAID_TIER", "true")
    monkeypatch.setenv("GEMINI_PAID_TIER_CONFIRMED", "false")
    with pytest.raises(RuntimeError, match="Paid Tier"):
        gemini_client.get_client()


def test_gemini_cache_budget_and_provenance(monkeypatch, tmp_path):
    from app import gemini_client
    from inspection.ai_assist import CropCalloutResponse

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_VISION_ENABLED", "true")
    monkeypatch.setenv("GEMINI_REQUIRE_PAID_TIER", "false")

    calls = {"count": 0}

    class _FakeModels:
        def generate_content(self, model, contents, config):
            calls["count"] += 1
            return SimpleNamespace(
                text=json.dumps({
                    "status": "ok",
                    "normalized_text": "Ø12.5 ±0.1",
                    "kind": "diameter",
                    "qty": 1,
                    "nominal": 12.5,
                    "tol_plus": 0.1,
                    "tol_minus": -0.1,
                    "unit": "mm",
                    "depth": None,
                    "gdt_symbol": None,
                    "diameter_zone": None,
                    "modifiers": [],
                    "datums": [],
                    "confidence": 0.94,
                }),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1200,
                    candidates_token_count=80,
                    thoughts_token_count=20,
                    cached_content_token_count=0,
                ),
            )

    monkeypatch.setattr(gemini_client, "get_client", lambda: SimpleNamespace(models=_FakeModels()))

    cache_db = tmp_path / "cache.sqlite3"
    budget = gemini_client.DrawingBudgetTracker(project_id="p_test", max_usd=0.05, max_calls=1)

    parsed1, meta1 = gemini_client.generate_structured_vision_sync(
        images=[(b"fake-png-bytes", "image/png", "high")],
        prompt="read crop",
        schema_cls=CropCalloutResponse,
        prompt_version="v1",
        task="crop_ocr",
        budget=budget,
        cache_db_path=cache_db,
    )
    assert parsed1 is not None
    assert parsed1.nominal == 12.5
    assert meta1["cache_hit"] is False
    assert calls["count"] == 1
    assert budget.calls == 1
    assert budget.estimated_cost_usd > 0.0

    # Second identical call hits cache without spending budget or calling API
    parsed2, meta2 = gemini_client.generate_structured_vision_sync(
        images=[(b"fake-png-bytes", "image/png", "high")],
        prompt="read crop",
        schema_cls=CropCalloutResponse,
        prompt_version="v1",
        task="crop_ocr",
        budget=budget,
        cache_db_path=cache_db,
    )
    assert parsed2 is not None
    assert meta2["cache_hit"] is True
    assert calls["count"] == 1
    assert budget.cache_hits == 1

    # New uncached crop is blocked by max_calls=1 budget cap
    parsed3, meta3 = gemini_client.generate_structured_vision_sync(
        images=[(b"different-crop", "image/png", "high")],
        prompt="read crop",
        schema_cls=CropCalloutResponse,
        prompt_version="v1",
        task="crop_ocr",
        budget=budget,
        cache_db_path=cache_db,
    )
    assert parsed3 is None
    assert meta3["reason"] == "drawing_budget_exhausted"
    assert budget.fallbacks == 1


def test_title_block_pii_redaction():
    from app.gemini_client import redact_title_block_pii

    img = np.zeros((200, 300), dtype=np.uint8)
    layout = {
        "title_block": {"bbox": [180, 140, 110, 50]},
        "revision_table": {"bbox": [10, 10, 80, 30]},
    }
    redacted = redact_title_block_pii(img, layout, enabled=True)
    # View middle remains untouched (black=0), title block masked white (255)
    assert int(redacted[100, 100]) == 0
    assert int(np.mean(redacted[140:190, 180:290])) > 180
    assert int(np.mean(redacted[10:40, 10:90])) > 180


def test_reference_pack_context_caching_eligibility(monkeypatch):
    from app.gemini_client import build_reference_pack_cache

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = build_reference_pack_cache()
    assert res["pdf_count"] == 11
    assert res["total_pages"] == 132
    assert res["estimated_tokens"] >= 4096
    assert res["eligible"] is True


def test_cross_check_ocr_vlm_and_hard_plausibility():
    from inspection.ai_assist import CropCalloutResponse, check_hard_plausibility, cross_check_ocr_and_vlm

    vlm_ok = CropCalloutResponse(status="ok", normalized_text="Ø10.5 ±0.1", kind="diameter", nominal=10.5, tol_plus=0.1, tol_minus=-0.1, unit="mm", confidence=0.95)
    agree = cross_check_ocr_and_vlm("Ø10.5 ±0.1", {"nominal": 10.5, "tol_plus": 0.1, "tol_minus": 0.1}, vlm_ok)
    assert agree["agreed"] is True
    assert agree["cross_check_status"] == "agreed"
    assert agree["needs_review"] is False

    disagree = cross_check_ocr_and_vlm("Ø16.5 ±0.1", {"nominal": 16.5, "tol_plus": 0.1, "tol_minus": 0.1}, vlm_ok)
    assert disagree["agreed"] is False
    assert disagree["cross_check_status"] == "disagreed_needs_review"
    assert disagree["needs_review"] is True
    assert disagree["ocr_reading"] == "Ø16.5 ±0.1"
    assert disagree["vlm_reading"] == "Ø10.5 ±0.1"

    vlm_ill = CropCalloutResponse(status="illegible", normalized_text=None, confidence=0.2)
    ill = cross_check_ocr_and_vlm("10.5", {"nominal": 10.5}, vlm_ill)
    assert ill["cross_check_status"] == "illegible"
    assert ill["needs_review"] is True

    flags = check_hard_plausibility({"nominal": 5.0, "tol_plus": 4.0, "tol_minus": 4.0})
    assert any(code == "tolerance_exceeds_nominal" for code, _ in flags)


def test_balloon_vector_skips_gemini_and_raster_skeleton_picker(monkeypatch, tmp_path):
    from inspection import ai_assist, associate

    gray = np.full((300, 400), 255, dtype=np.uint8)
    cv2.circle(gray, (60, 60), 16, 0, 2)
    cv2.line(gray, (76, 60), (200, 60), 0, 2)
    cv2.putText(gray, "25.0", (205, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)

    items = [
        {"id": "b1", "cls": "balloon", "bbox": [42, 42, 36, 36], "text": "1", "balloon_number": 1, "balloon_source": "existing", "parsed": {"balloon_number": 1}},
        {"id": "d1", "cls": "linear_dim", "bbox": [200, 42, 60, 28], "text": "25.0", "parsed": {"kind": "LINEAR", "nominal": 25.0, "unit": "mm"}},
    ]

    called = {"vlm": 0}
    monkeypatch.setattr(ai_assist, "resolve_balloon_target_with_gemini", lambda *a, **kw: called.__setitem__("vlm", called["vlm"] + 1))

    # Vector PDF skips Gemini completely
    res_vec = associate.associate_characteristics(
        gray,
        items,
        layout={"views": [{"id": 1, "bbox": [20, 20, 360, 260]}]},
        vector_segments=[[76, 60, 200, 60]],
        page_kind="VECTOR",
    )
    assert called["vlm"] == 0
    assert res_vec["characteristics"][0]["balloon_number"] == 1

    # Skeleton candidate graph builder detects ink connectivity on raster crop
    vis, meta = ai_assist.build_skeleton_candidate_paths(
        gray,
        [42, 42, 36, 36],
        [{"id": "d1", "bbox": [200, 42, 60, 28], "text": "25.0"}],
    )
    assert vis.shape[0] > 0 and vis.shape[1] > 0
    assert meta[0]["candidate_id"] == "C1"
    assert meta[0]["connected_via_ink_graph"] is True


def test_hint_and_snap_view_sweep_snaps_to_ink(monkeypatch, tmp_path):
    from app import gemini_client
    from inspection.ai_assist import ViewSweepResponse, HintedCalloutBox, hint_and_snap_view_sweep

    gray = np.full((200, 300), 255, dtype=np.uint8)
    cv2.putText(gray, "24.0", (110, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_VISION_ENABLED", "true")
    monkeypatch.setenv("GEMINI_SHADOW_MODE", "false")
    monkeypatch.setattr(gemini_client, "SHADOW_LOG_PATH", tmp_path / "shadow.jsonl")

    fake_resp = ViewSweepResponse(
        hints=[HintedCalloutBox(box_2d=[350, 300, 620, 650], hint_text="Ø24.0", kind="diameter", confidence=0.88)]
    )
    monkeypatch.setattr(
        "inspection.ai_assist.generate_structured_vision_sync",
        lambda **kwargs: (fake_resp, {"model_version": "gemini-3.5-flash-lite", "crop_hash": "abc", "usage": {}}),
    )

    snapped = hint_and_snap_view_sweep(
        gray,
        [0, 0, 300, 200],
        existing_items=[],
        ocr_patch_fn=lambda patch: [{"text": "Ø24.0", "confidence": 0.91}],
        shadow_mode=False,
    )
    assert len(snapped) == 1
    sb = snapped[0]["snapped_bbox"]
    assert sb[2] < 140 and sb[3] < 80  # snapped tightly to ink pixels rather than full hint
    assert snapped[0]["ocr_snapped_text"] == "Ø24.0"


def test_constrained_feature_tree_rejects_unbound_numbers():
    from inspection.ai_assist import (
        BoundParam,
        ConstrainedFeature,
        ConstrainedFeatureTreeResponse,
        validate_constrained_feature_tree,
    )

    resp = ConstrainedFeatureTreeResponse(
        part_class="TURNED",
        unit="mm",
        confidence=0.91,
        features=[
            ConstrainedFeature(
                feature_type="outer_cylinder",
                params=[
                    BoundParam(field_name="diameter", value=72.4, source_dim_id="dim_od"),
                    BoundParam(field_name="length", value=25.5, source_dim_id="dim_len"),
                    BoundParam(field_name="invented_depth", value=99.0, source_dim_id=None),
                ],
                confidence=0.9,
            )
        ],
    )
    dims_by_id = {
        "dim_od": {"id": "dim_od", "nominal": 72.4},
        "dim_len": {"id": "dim_len", "nominal": 25.5},
    }
    accepted, rejected = validate_constrained_feature_tree(resp, dims_by_id)
    assert len(accepted) == 1
    assert accepted[0]["diameter"] == 72.4
    assert "invented_depth" not in accepted[0]
    assert "invented_depth" in accepted[0]["missing_fields"]
    assert len(rejected) == 1


def test_silhouette_xor_diff_and_capped_3d_qa(monkeypatch, tmp_path):
    from app import gemini_client
    from inspection.ai_assist import MAX_3D_QA_ITERATIONS, Visual3DQAResponse, render_silhouette_xor_diff, run_3d_visual_qa_with_gemini

    d_mask = np.zeros((100, 100), dtype=np.uint8)
    p_mask = np.zeros((100, 100), dtype=np.uint8)
    d_mask[20:80, 20:80] = 255
    p_mask[20:60, 20:90] = 255  # missing bottom, extra right

    xor_vis, stats = render_silhouette_xor_diff(d_mask, p_mask)
    assert stats["missing_ratio"] > 0.0
    assert stats["extra_ratio"] > 0.0
    # Red channel high in missing region (row 70, col 40), Blue channel high in extra region (row 40, col 85)
    assert int(xor_vis[70, 40, 2]) == 235 and int(xor_vis[70, 40, 0]) == 0
    assert int(xor_vis[40, 85, 0]) == 235 and int(xor_vis[40, 85, 2]) == 0

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_VISION_ENABLED", "true")
    monkeypatch.setattr(gemini_client, "SHADOW_LOG_PATH", tmp_path / "shadow.jsonl")
    monkeypatch.setattr(
        "inspection.ai_assist.call_with_escalation_sync",
        lambda **kw: (Visual3DQAResponse(status="mismatch", discrepancy_kinds=["missing_step_or_groove"], summary="Missing step", confidence=0.86), {"model_version": "gemini-3.5-flash-lite", "crop_hash": "x", "usage": {}}),
    )

    qa1 = run_3d_visual_qa_with_gemini(d_mask, xor_vis, attempt_idx=1)
    assert qa1 is not None and qa1["qa"]["status"] == "mismatch"
    qa_over = run_3d_visual_qa_with_gemini(d_mask, xor_vis, attempt_idx=MAX_3D_QA_ITERATIONS + 1)
    assert qa_over is None


def test_3d_gt_scorer_shadow_ablation_and_yolo_feedback(tmp_path):
    from app.gemini_client import log_shadow_event
    from eval_3d_ground_truth import evaluate_3d_ground_truth_suite
    from eval_ablation import evaluate_shadow_ablation
    from inspection.feedback import export_confirmed_vlm_correction

    gt_path = ROOT / "tests" / "fixtures" / "3d_gt_sample.json"
    gt_cases = json.loads(gt_path.read_text(encoding="utf-8"))
    preds = {c["name"]: c["ground_truth_tree"] for c in gt_cases}
    report = evaluate_3d_ground_truth_suite(gt_path, preds)
    assert report["avg_feature_type_f1"] == 1.0
    assert report["avg_param_exact_rate"] == 1.0
    assert report["avg_source_dim_binding_accuracy"] == 1.0
    assert report["total_unbound_numeric"] == 0

    log_path = tmp_path / "shadow.jsonl"
    log_shadow_event(trigger="crop_ocr", project_id="p1", item_id="i1", deterministic_value="p12", vlm_value="Ø12", agreed=True, applied=True, model_version="gemini-3.5-flash-lite", prompt_version="v1", cost_usd=0.0004, outcome="fixed", log_path=log_path)
    ablation = evaluate_shadow_ablation(log_path)
    assert ablation["triggers"]["crop_ocr"]["fixed"] == 1
    assert ablation["recommendations"]["crop_ocr"] == "auto_apply_on_agree"

    sheet = np.full((120, 180, 3), 255, dtype=np.uint8)
    fb_rec = export_confirmed_vlm_correction(
        sheet,
        item={"cls": "diameter_dim", "text": "Ø12.0 ±0.05", "bbox": [30, 30, 60, 24], "parsed": {"nominal": 12.0, "tol_plus": 0.05, "tol_minus": 0.05}},
        feedback_dir=tmp_path / "fb",
    )
    assert Path(fb_rec["crop_image_path"]).is_file()
    assert Path(fb_rec["yolo_label_path"]).is_file()
    assert "diameter_symbol" in fb_rec["corrected_values"]["distillation_tags"]


def test_assistant_provider_routing_gemini_vs_groq(monkeypatch):
    from app.assistant import config, llm

    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm.active_provider() == "gemini"
    assert llm.enabled() is True

    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake-groq-key")
    assert llm.active_provider() == "groq"

    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert llm.active_provider() == "deterministic"
