"""Fine-tune the drawing YOLO detector from user corrections saved in `/feedback/`.

Usage (Windows):
    .\\.venv\\Scripts\\python.exe train_from_feedback.py --feedback feedback --epochs 25

Uses existing local weights discovered via `inspection.detect.discover_yolo_weights()`
(or falls back to `yolov8n.pt` base model), validates the YOLO dataset generated
under `/feedback/`, runs `YOLO(base_weights).train(...)` when `ultralytics` is
installed, and updates `models/drawing_yolo.pt`. If `ultralytics` is not installed
in the current environment, exits cleanly with clear diagnostics instead of faking
a training run.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from inspection.detect import DETECTION_CLASSES, discover_yolo_weights
from inspection.feedback import ensure_feedback_dataset

logger = logging.getLogger(__name__)


def inspect_yolo_feedback_dataset(feedback_dir: str | Path) -> dict[str, Any]:
    """Validate `/feedback/` images + labels and summarize class distribution."""
    root = ensure_feedback_dataset(feedback_dir)
    img_dir = root / "images"
    lbl_dir = root / "labels"

    image_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    matched_pairs: list[tuple[Path, Path]] = []
    class_counts: Counter[str] = Counter()
    negative_samples = 0

    for im_p in image_files:
        lb_p = lbl_dir / f"{im_p.stem}.txt"
        if not lb_p.is_file():
            continue
        matched_pairs.append((im_p, lb_p))
        lines = [ln.strip() for ln in lb_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            negative_samples += 1
            continue
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 5:
                cid = int(float(parts[0]))
                cname = DETECTION_CLASSES[cid] if 0 <= cid < len(DETECTION_CLASSES) else f"class_{cid}"
                class_counts[cname] += 1

    return {
        "feedback_dir": str(root),
        "data_yaml": str(root / "data.yaml"),
        "image_count": len(image_files),
        "matched_pair_count": len(matched_pairs),
        "negative_samples": negative_samples,
        "class_counts": dict(class_counts),
    }


def _assert_feedback_test_isolation(feedback_dir: str | Path) -> None:
    """Enforce DOC-POL-DATA-001: never train YOLO on feedback records from test/holdout drawings."""
    repo_root = Path(__file__).resolve().parent
    training_dir = repo_root / "training"
    protected_names: set[str] = set()
    for list_name in ("ground_truth_ids.txt", "holdout_ids.txt"):
        lp = training_dir / list_name
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    protected_names.add(line.strip().lower())
                    protected_names.add(Path(line.strip()).stem.lower())

    split_path = training_dir / "split.json"
    if split_path.is_file():
        try:
            sp_data = json.loads(split_path.read_text(encoding="utf-8"))
            for t in sp_data.get("test_drawings", []):
                fn = str(t.get("filename", "")).strip()
                if fn:
                    protected_names.add(fn.lower())
                    protected_names.add(Path(fn).stem.lower())
        except Exception:
            pass

    rec_dir = Path(feedback_dir) / "records"
    if rec_dir.is_dir() and protected_names:
        for rf in rec_dir.glob("*.json"):
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                dname = str(rec.get("drawing_name", "")).strip()
                if dname and (dname.lower() in protected_names or Path(dname).stem.lower() in protected_names):
                    raise RuntimeError(
                        f"TEST ISOLATION VIOLATION: Feedback record '{rf.name}' was derived from "
                        f"protected test/holdout drawing '{dname}'. Training aborted."
                    )
            except RuntimeError:
                raise
            except Exception:
                pass


def train_yolo_from_feedback(
    feedback_dir: str | Path = "feedback",
    *,
    base_weights: str | Path | None = None,
    output_weights: str | Path = "models/drawing_yolo.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cpu",
    dry_run: bool = False,
    yolo_cls: Any = None,
) -> dict[str, Any]:
    """Fine-tune YOLO on `/feedback/` dataset and save updated weights."""
    _assert_feedback_test_isolation(feedback_dir)
    stats = inspect_yolo_feedback_dataset(feedback_dir)
    if stats["matched_pair_count"] == 0:
        return {
            "ok": False,
            "trained": False,
            "reason": "No matched image/label training samples found in feedback directory.",
            "dataset": stats,
        }

    resolved_base = Path(base_weights) if base_weights else discover_yolo_weights()
    base_str = str(resolved_base) if resolved_base else "yolov8n.pt"
    out_path = Path(output_weights)

    if yolo_cls is None:
        try:
            from ultralytics import YOLO  # type: ignore
            yolo_cls = YOLO
        except ImportError:
            yolo_cls = None

    if dry_run or yolo_cls is None:
        reason = (
            "Dry run requested; YOLO dataset validated."
            if dry_run
            else (
                "ultralytics is not installed in the current environment; prepared and validated "
                f"{stats['matched_pair_count']} YOLO training sample(s) in '{stats['feedback_dir']}'. "
                "Install ultralytics + PyTorch (`pip install ultralytics`) and re-run train_from_feedback.py to execute fine-tuning."
            )
        )
        return {
            "ok": True if dry_run else False,
            "trained": False,
            "ultralytics_available": yolo_cls is not None,
            "base_weights": base_str,
            "output_weights": str(out_path),
            "dataset": stats,
            "reason": reason,
        }

    runs_dir = Path(feedback_dir) / "runs"
    model = yolo_cls(base_str)
    results = model.train(
        data=stats["data_yaml"],
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(runs_dir),
        name="feedback_finetune",
        exist_ok=True,
    )

    # Locate produced best.pt / last.pt weights
    candidate_best: Optional[Path] = None
    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        for nm in ("best.pt", "last.pt"):
            cand = Path(save_dir) / "weights" / nm
            if cand.is_file():
                candidate_best = cand
                break
    if candidate_best is None:
        for nm in ("best.pt", "last.pt"):
            cand = runs_dir / "feedback_finetune" / "weights" / nm
            if cand.is_file():
                candidate_best = cand
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_best and candidate_best.is_file():
        if out_path.is_file():
            shutil.copy2(out_path, out_path.with_suffix(".pt.bak"))
        shutil.copy2(candidate_best, out_path)

    return {
        "ok": True,
        "trained": True,
        "ultralytics_available": True,
        "base_weights": base_str,
        "trained_weights": str(candidate_best) if candidate_best else None,
        "output_weights": str(out_path),
        "dataset": stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Nanvi drawing YOLO weights from /feedback/")
    parser.add_argument("--feedback", default="feedback", help="Feedback directory containing images/, labels/, data.yaml")
    parser.add_argument("--weights", default=None, help="Base .pt weights path (defaults to discovered drawing_yolo.pt or yolov8n.pt)")
    parser.add_argument("--output", default="models/drawing_yolo.pt", help="Destination path for fine-tuned weights")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset without running PyTorch training")
    args = parser.parse_args(argv)

    result = train_yolo_from_feedback(
        feedback_dir=args.feedback,
        base_weights=args.weights,
        output_weights=args.output,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("ok") or result.get("trained") else 1


if __name__ == "__main__":
    raise SystemExit(main())
