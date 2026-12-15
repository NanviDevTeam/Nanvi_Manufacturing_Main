"""3D Ground-Truth Scorer for FeatureTree reconstruction accuracy.

Scores predicted FeatureTree outputs against known-correct 3D ground-truth JSONs on:
- Feature type F1 (macro/micro match across expected vs predicted feature types)
- Parameter exact-match rate (within numeric tolerance)
- `source_dim_id` binding accuracy (and unbound numeric hallucination count)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def _norm_feature_type(ft: str | None) -> str:
    return str(ft or "").strip().lower()


def score_feature_tree_against_gt(
    pred_tree: dict[str, Any],
    gt_tree: dict[str, Any],
    *,
    rel_tol: float = 0.01,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Compare one predicted feature tree against a ground-truth feature tree."""
    pred_feats = list(pred_tree.get("features") or [])
    gt_feats = list(gt_tree.get("features") or [])

    # Greedy 1-to-1 matching by feature type + closest numeric parameters
    used_pred: set[int] = set()
    matched_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for gt_f in gt_feats:
        gt_type = _norm_feature_type(gt_f.get("type"))
        best_idx = None
        best_err = float("inf")
        for pidx, pr_f in enumerate(pred_feats):
            if pidx in used_pred:
                continue
            if _norm_feature_type(pr_f.get("type")) != gt_type:
                continue
            # Compare shared numeric keys
            num_keys = [k for k, v in gt_f.items() if isinstance(v, (int, float)) and k not in ("confidence", "source_view_id")]
            err = 0.0
            for nk in num_keys:
                pv = pr_f.get(nk)
                if isinstance(pv, (int, float)):
                    err += abs(float(pv) - float(gt_f[nk]))
                else:
                    err += 1000.0
            if err < best_err:
                best_err = err
                best_idx = pidx
        if best_idx is not None:
            used_pred.add(best_idx)
            matched_pairs.append((pred_feats[best_idx], gt_f))

    tp = len(matched_pairs)
    fp = len(pred_feats) - tp
    fn = len(gt_feats) - tp
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)

    param_total = 0
    param_exact = 0
    dim_total = 0
    dim_matched = 0
    unbound_count = 0

    skip_num_keys = {"confidence", "source_view_id"}
    for pr_f, gt_f in matched_pairs:
        for k, gv in gt_f.items():
            if not isinstance(gv, (int, float)) or isinstance(gv, bool) or k in skip_num_keys:
                continue
            param_total += 1
            pv = pr_f.get(k)
            if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                if abs(float(pv) - float(gv)) <= max(abs_tol, rel_tol * abs(float(gv))):
                    param_exact += 1
                if not pr_f.get("supporting_dims") and not pr_f.get("source_dim_id") and not pr_f.get("formulas"):
                    unbound_count += 1

        gt_dims = set(str(x) for x in (gt_f.get("supporting_dims") or ([gt_f["source_dim_id"]] if gt_f.get("source_dim_id") else [])))
        pr_dims = set(str(x) for x in (pr_f.get("supporting_dims") or ([pr_f["source_dim_id"]] if pr_f.get("source_dim_id") else [])))
        if gt_dims:
            dim_total += len(gt_dims)
            dim_matched += len(gt_dims & pr_dims)

    for pidx, pr_f in enumerate(pred_feats):
        if pidx not in used_pred:
            has_num = any(isinstance(v, (int, float)) and not isinstance(v, bool) and k not in skip_num_keys for k, v in pr_f.items())
            if has_num and not pr_f.get("supporting_dims") and not pr_f.get("source_dim_id") and not pr_f.get("formulas"):
                unbound_count += 1

    return {
        "part_class_match": str(pred_tree.get("part_class", "")).upper() == str(gt_tree.get("part_class", "")).upper(),
        "feature_type_tp": tp,
        "feature_type_fp": fp,
        "feature_type_fn": fn,
        "feature_type_f1": f1,
        "param_matched": param_exact,
        "param_total": param_total,
        "param_exact_rate": round(param_exact / max(1, param_total), 4) if param_total else 1.0,
        "source_dim_matched": dim_matched,
        "source_dim_total": dim_total,
        "source_dim_binding_accuracy": round(dim_matched / max(1, dim_total), 4) if dim_total else 1.0,
        "unbound_numeric_count": unbound_count,
    }


def evaluate_3d_ground_truth_suite(gt_file: Path, predictions_by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score a batch of predicted feature trees against a JSON list of GT cases."""
    cases: Sequence[dict[str, Any]] = json.loads(gt_file.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for case in cases:
        name = str(case["name"])
        gt_tree = case["ground_truth_tree"]
        pred_tree = predictions_by_name.get(name, {"part_class": "UNKNOWN", "features": []})
        sc = score_feature_tree_against_gt(pred_tree, gt_tree)
        results.append({"name": name, **sc})

    n = max(1, len(results))
    return {
        "cases": len(results),
        "avg_feature_type_f1": round(sum(r["feature_type_f1"] for r in results) / n, 4),
        "avg_param_exact_rate": round(sum(r["param_exact_rate"] for r in results) / n, 4),
        "avg_source_dim_binding_accuracy": round(sum(r["source_dim_binding_accuracy"] for r in results) / n, 4),
        "total_unbound_numeric": sum(r["unbound_numeric_count"] for r in results),
        "per_case": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score predicted 3D FeatureTrees against ground truth JSON.")
    parser.add_argument("--gt", type=Path, default=Path("tests/fixtures/3d_gt_sample.json"))
    parser.add_argument("--pred", type=Path, required=True, help="JSON mapping case name -> predicted feature_spec")
    args = parser.parse_args()
    preds = json.loads(args.pred.read_text(encoding="utf-8"))
    summary = evaluate_3d_ground_truth_suite(args.gt, preds)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
