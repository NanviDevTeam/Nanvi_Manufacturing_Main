#!/usr/bin/env python3
"""
nanvi_drawing_to_3d / training / augment.py

Zero-Contamination Training Data Augmentation & Cache Preparation Pipeline.
Requirement 4 of DOC-POL-DATA-001:
  Training caches and augmentation outputs derived from test drawings must NEVER
  be created. This pipeline runs `verify_splits()` first and reads EXCLUSIVELY
  from the approved `train_drawings` list in `training/split.json`.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from training.make_splits import compute_md5, load_approved_training_files
from training.verify_splits import verify_splits


def get_vetted_training_manifest(split_json_path: Optional[Path] = None) -> List[Dict]:
    """
    Runs full pre-training isolation verification (`verify_splits`) and returns
    strictly the approved training entries from `split.json`.
    Raises RuntimeError if ANY test isolation check fails.
    """
    if not verify_splits():
        raise RuntimeError(
            "Pre-training verification failed! Halting augmentation/cache pipeline "
            "to prevent test data leakage."
        )

    training_dir = Path(__file__).resolve().parent
    sp = split_json_path or (training_dir / "split.json")
    data = json.loads(sp.read_text(encoding="utf-8"))

    test_names = {t["filename"] for t in data.get("test_drawings", [])}
    test_md5s = {t["md5"] for t in data.get("test_drawings", [])}

    vetted = []
    for entry in data.get("train_drawings", []):
        fn = entry["filename"]
        md5 = entry["md5"]
        if fn in test_names or md5 in test_md5s:
            raise RuntimeError(f"ISOLATION VIOLATION: Test drawing '{fn}' attempted to enter augmentation!")
        vetted.append(entry)

    return vetted


def prepare_augmentation_inputs(
    output_manifest: Optional[Path] = None,
) -> Dict:
    """
    Prepares the strictly isolated augmentation manifest reading ONLY from the
    approved training list in split.json. Does not touch test or holdout files.
    """
    training_dir = Path(__file__).resolve().parent
    aug_dir = training_dir / "augmented"
    manifest_path = output_manifest or (aug_dir / "train_manifest.json")

    vetted_train = get_vetted_training_manifest()
    approved_paths = load_approved_training_files()

    # Verify paths align 1-to-1
    repo_root = training_dir.parent
    for entry, path in zip(vetted_train, approved_paths):
        if not path.exists():
            raise FileNotFoundError(f"Missing approved training file: {path}")
        if compute_md5(path) != entry["md5"]:
            raise RuntimeError(f"MD5 mismatch on disk for '{entry['filename']}'! Re-run make_splits.py.")

    aug_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": "DOC-POL-DATA-001",
        "source": "split.json -> train_drawings ONLY",
        "train_count": len(vetted_train),
        "files": [
            {
                "filename": e["filename"],
                "family": e["family"],
                "relative_path": e["relative_path"],
                "md5": e["md5"],
            }
            for e in vetted_train
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[✓] Prepared isolated augmentation manifest with {len(vetted_train)} training files -> {manifest_path}")
    return payload


if __name__ == "__main__":
    print("Note: Running augmentation pre-check (manifest preparation only; no training).")
    prepare_augmentation_inputs()
