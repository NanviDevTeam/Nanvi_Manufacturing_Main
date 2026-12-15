"""Unit tests enforcing DOC-POL-DATA-001 test isolation across make_splits, verify_splits, augment, and train_from_feedback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from train_from_feedback import train_yolo_from_feedback
from training.augment import get_vetted_training_manifest
from training.make_splits import hamming_distance
from training.verify_splits import verify_splits


def test_split_json_enforces_zero_test_leakage() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    split_path = repo_root / "training" / "split.json"
    assert split_path.is_file(), "training/split.json must exist (run training/make_splits.py)"

    data = json.loads(split_path.read_text(encoding="utf-8"))
    test_drawings = data["test_drawings"]
    train_drawings = data["train_drawings"]

    test_names = {t["filename"] for t in test_drawings}
    train_names = {t["filename"] for t in train_drawings}
    assert not (test_names & train_names)

    test_md5s = {t["md5"] for t in test_drawings}
    train_md5s = {t["md5"] for t in train_drawings}
    assert not (test_md5s & train_md5s)

    test_families = {t["family"] for t in test_drawings}
    train_families = {t["family"] for t in train_drawings}
    assert not (test_families & train_families)

    # Verify cross-part perceptual threshold respected
    max_dist = data["metadata"]["perceptual_hash_max_distance"]
    for tr in train_drawings:
        for te in test_drawings:
            assert hamming_distance(tr["dhash"], te["dhash"]) > max_dist

    # Verify verify_splits passes cleanly
    assert verify_splits() is True

    # Verify augment manifest contains ONLY train drawings
    vetted = get_vetted_training_manifest()
    assert [v["filename"] for v in vetted] == [t["filename"] for t in train_drawings]


def test_feedback_trainer_blocks_test_drawing_contamination(tmp_path: Path) -> None:
    fb_dir = tmp_path / "contaminated_fb"
    (fb_dir / "images").mkdir(parents=True)
    (fb_dir / "labels").mkdir(parents=True)
    (fb_dir / "records").mkdir(parents=True)
    (fb_dir / "images" / "sample.png").write_bytes(b"PNG")
    (fb_dir / "labels" / "sample.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (fb_dir / "records" / "fb_bad.json").write_text(
        json.dumps({"drawing_name": "HYUNDAI_SLEEVE OBSOLETE.pdf"}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="TEST ISOLATION VIOLATION"):
        train_yolo_from_feedback(fb_dir, dry_run=True)
