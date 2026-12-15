#!/usr/bin/env python3
"""
nanvi_drawing_to_3d / training / verify_splits.py

Pre-training verification gate.
Run this script before ANY training, augmentation, feature extraction, or model fine-tuning:
    python training/verify_splits.py

Enforces:
  1. All ground-truth and holdout IDs are accounted for in test_drawings.
  2. Zero filename overlap between train_drawings and test_drawings.
  3. Zero part-family overlap between train_drawings and test_drawings.
  4. Zero MD5 cryptographic hash collisions (recomputed live from disk).
  5. Zero perceptual hash collisions (64-bit dHash within max Hamming distance).
  6. Training caches, augmentation outputs, and feedback datasets contain ZERO entries
     derived from test or holdout drawings.
Exits with 0 on PASS, or non-zero with detailed diagnostic output on FAIL.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf


def compute_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def render_first_page_gray(path: Path, dpi: int = 100):
    try:
        suffix = path.suffix.lower()
        if suffix in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]:
            return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        doc = pymupdf.open(str(path))
        if len(doc) == 0:
            return None
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        elif pix.n == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img
    except Exception as e:
        sys.stderr.write(f"Warning: could not render {path.name}: {e}\n")
        return None


def compute_dhash(img_gray, hash_size: int = 8) -> str:
    if img_gray is None:
        return ""
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def hamming_distance(h1: str, h2: str) -> int:
    v1 = int(h1, 16)
    v2 = int(h2, 16)
    return bin(v1 ^ v2).count("1")


def verify_splits() -> bool:
    training_dir = Path(__file__).resolve().parent
    repo_root = training_dir.parent
    split_file = training_dir / "split.json"
    gt_file = training_dir / "ground_truth_ids.txt"
    holdout_file = training_dir / "holdout_ids.txt"

    print("=" * 84)
    print("NANVI MANUFACTURING AI — PRE-TRAINING TEST ISOLATION AUDIT")
    print("=" * 84)

    if not split_file.exists():
        print(f"[FAIL] split.json does not exist at {split_file}!")
        print("Run 'python training/make_splits.py' first.")
        return False

    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    test_drawings = split_data.get("test_drawings", [])
    train_drawings = split_data.get("train_drawings", [])
    excluded_files = split_data.get("excluded_files", [])

    print(f"Loaded split configuration from: {split_file.name}")
    print(f"  • Test Drawings:     {len(test_drawings)}")
    print(f"  • Training Drawings: {len(train_drawings)}")
    print(f"  • Excluded Files:    {len(excluded_files)}")
    print("-" * 84)

    # 1. Verify Ground Truth and Holdout coverage
    gt_ids = set(line.strip() for line in gt_file.read_text(encoding="utf-8").splitlines() if line.strip())
    holdout_ids = set(line.strip() for line in holdout_file.read_text(encoding="utf-8").splitlines() if line.strip())
    test_filenames = set(t["filename"] for t in test_drawings)

    missing_gt = gt_ids - test_filenames
    if missing_gt:
        print(f"[FAIL] Ground truth drawing(s) missing from test split: {missing_gt}")
        return False

    missing_ho = holdout_ids - test_filenames
    if missing_ho:
        print(f"[FAIL] Holdout drawing(s) missing from test split: {missing_ho}")
        return False

    print("[PASS] Check 1: All ground-truth and holdout IDs registered in test split.")

    # 2. Check direct name overlap
    train_filenames = set(t["filename"] for t in train_drawings)
    overlap = train_filenames & test_filenames
    if overlap:
        print(f"[FAIL] CRITICAL LEAKAGE: Drawings found in both train and test: {overlap}")
        return False

    print("[PASS] Check 2: Zero filename overlap between train and test.")

    # 3. Check Family overlap
    test_families = set(t["family"] for t in test_drawings)
    train_families = set(t["family"] for t in train_drawings)
    family_overlap = train_families & test_families
    if family_overlap:
        print(f"[FAIL] CRITICAL LEAKAGE: Family overlap detected between train and test: {family_overlap}")
        return False

    print(f"[PASS] Check 3: Zero family overlap ({len(train_families)} train families vs {len(test_families)} test families).")

    # 4. Check Cryptographic MD5 Collisions (recomputed live from disk)
    test_md5_map = {}
    for t in test_drawings:
        path = repo_root / t["relative_path"]
        if not path.is_file():
            print(f"[FAIL] Test file not found on disk for MD5 verification: {path}")
            return False
        test_md5_map[compute_md5(path)] = t["filename"]

    for tr in train_drawings:
        path = repo_root / tr["relative_path"]
        if not path.is_file():
            print(f"[FAIL] Training file not found on disk for MD5 verification: {path}")
            return False
        current_md5 = compute_md5(path)
        if current_md5 in test_md5_map:
            print(f"[FAIL] CRITICAL LEAKAGE: MD5 collision detected!")
            print(f"  Train File: {tr['filename']}")
            print(f"  Test File:  {test_md5_map[current_md5]}")
            print(f"  MD5 Hash:   {current_md5}")
            return False

    print("[PASS] Check 4: Zero MD5 cryptographic hash collisions between train and test.")

    # 5. Check Perceptual Hash (dHash) Collisions (live on disk)
    test_dhashes = {}
    for t in test_drawings:
        path = repo_root / t["relative_path"]
        g = render_first_page_gray(path)
        test_dhashes[t["filename"]] = compute_dhash(g)

    threshold = split_data.get("metadata", {}).get("perceptual_hash_max_distance", 6)
    for tr in train_drawings:
        path = repo_root / tr["relative_path"]
        g = render_first_page_gray(path)
        tr_dhash = compute_dhash(g)

        if tr_dhash:
            for test_name, t_dhash in test_dhashes.items():
                if t_dhash:
                    dist = hamming_distance(tr_dhash, t_dhash)
                    if dist <= threshold:
                        print(f"[FAIL] CRITICAL LEAKAGE: Perceptual hash collision detected (distance={dist} <= {threshold})!")
                        print(f"  Train File: {tr['filename']} (dHash: {tr_dhash})")
                        print(f"  Test File:  {test_name} (dHash: {t_dhash})")
                        return False

    print(f"[PASS] Check 5: Zero perceptual hash collisions (Hamming distance <= {threshold}).")

    # 6. Check Training Caches, Augmentation Outputs & Feedback Records
    test_stems = {Path(fn).stem.lower() for fn in test_filenames}
    check_dirs = [
        training_dir / "cache",
        training_dir / "augmented",
        training_dir / "runs",
    ]
    for cdir in check_dirs:
        if cdir.exists():
            for item in cdir.rglob("*"):
                if item.is_file():
                    nm_lower = item.name.lower()
                    for tstem in test_stems:
                        if tstem and tstem in nm_lower:
                            print(f"[FAIL] CACHE CONTAMINATION: Training artifact '{item}' matches test drawing stem '{tstem}'!")
                            return False

    fb_records = repo_root / "feedback" / "records"
    if fb_records.exists():
        for rf in fb_records.glob("*.json"):
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                dname = str(rec.get("drawing_name", "")).strip()
                if dname in test_filenames or Path(dname).stem.lower() in test_stems:
                    print(f"[FAIL] FEEDBACK CONTAMINATION: Feedback record '{rf.name}' comes from test drawing '{dname}'!")
                    return False
            except Exception:
                pass

    print("[PASS] Check 6: Training caches, augmentation directories, and feedback datasets contain zero test artifacts.")

    print("-" * 84)
    print(">>> [PASS] TEST ISOLATION VERIFIED: Zero data leakage between train and test. <<<")
    print("=" * 84)
    return True


if __name__ == "__main__":
    success = verify_splits()
    sys.exit(0 if success else 1)
