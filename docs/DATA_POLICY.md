# Nanvi Manufacturing AI — Data Governance & Confidentiality Policy

**Document ID:** `DOC-POL-DATA-001`  
**Classification:** Internal / Engineering Standard  
**Effective Date:** November 2026  
**Status:** Approved & Enforced  

---

## 1. Executive Purpose & Scope

Nanvi Manufacturing AI operates on sensitive engineering drawings, proprietary computer-aided design (CAD) geometry, geometric dimensioning and tolerancing (GD&T) specifications, and quality inspection work standards provided by manufacturing enterprises and industrial clients.

This policy governs the absolute protection, containment, and strict isolation of customer engineering drawings, ground-truth inspection records, and derived artificial intelligence models. **This policy contains no customer data and is permanently tracked in version control.**

---

## 2. Protected Folders & Local Data Containment

The following folders and data directories are designated as **Protected Containment Directories**. They contain proprietary customer drawings, ground-truth annotations, evaluation benchmarks, or local runtime caches:

| Protected Directory Path | Contents & Sensitivity | Version Control Status | Docker Status |
| :--- | :--- | :--- | :--- |
| `tests/ground_truth/` | Customer ground-truth JSON inspection records & characteristics | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `training/reports/` | Detailed evaluation scorecards and regression reports | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `training/gold/` | Verified gold-standard customer labels & reference balloons | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `models/` | Trained model weights, checkpoints, and engine exports | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `training/runs/` | YOLO / neural network training logs, runs, and artifacts | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `training/cache/` | Precomputed training feature caches | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `training/augmented/` | Generated training manifests and augmented images | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `data/processed/ocr_cache/` | Extracted OCR wordboxes, feature caches, and crops | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `data/raw/` | Original customer drawing PDFs, DXFs, and raster scans | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `data/processed/` | Preprocessed binary images and coordinate arrays | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `data/uploads/` | User drawing uploads received via web gateway | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |
| `data/outputs/` | Generated inspection reports, STEP files, and DXF exports | **Ignored** (`.gitignore`) | **Excluded** (`.dockerignore`) |

### Exclusion Verification Mechanism
Every protected directory listed above is strictly registered in `.gitignore` and `.dockerignore`. Developers and CI/CD pipelines must verify this registration via:
```bash
git check-ignore -v tests/ground_truth/ training/reports/ training/gold/ models/ training/runs/ data/processed/ocr_cache/
```

---

## 3. Internal Model Weights & Deployment Isolation

Trained machine learning weights, neural network parameters, and fine-tuned feature extractors derived from proprietary drawings constitute internal intellectual property and confidential operational assets.

1. **Internal Retention Mandate:**
   - All trained weights (`*.pt`, `*.pth`, `*.onnx`, `*.bin`, `*.engine`) must remain strictly internal to authorized on-premise development environments.
2. **Prohibition on Deployment Bundling:**
   - Trained model weights must **NEVER** be copied into the `deployment/` directory.
   - Trained model weights must **NEVER** be baked into public or client-facing Docker container images.
   - Build definitions, including `Dockerfile`, `docker-compose.yml`, and `render.yaml`, are strictly prohibited from copying, pulling, or embedding proprietary weights.
3. **Prohibition on External SaaS / Hub Publishing:**
   - Trained weights must **NEVER** be pushed, uploaded, or mirrored to external cloud model hubs, including Hugging Face (such as the Hugging Face YOLO service), AWS S3 public buckets, or public model registries.
4. **Build File Verification:**
   - Every build script and deployment manifest must be audited to ensure zero references to internal weights files.

---

## 4. Test Set Isolation & Anti-Contamination Rules

To ensure objective validation, prevent data leakage, and guarantee that models are never evaluated on data they were exposed to during training:

1. **Family / Part-Level Partitioning:**
   - Splitting must occur at the **PART / FAMILY** level, not at the individual file level.
   - Drawings sharing the same base part number across different engineering change revisions (e.g. `Rev A` vs `Rev B`), file copies (e.g. `(1)` copies), or identical title-block layouts and part families must reside on the **same side** of the split.
   - If a part or family is designated as **Ground Truth** or **Holdout**, **ALL** associated revisions and duplicate files are strictly quarantined to the test side and permanently excluded from training.
2. **Dual-Layer Hash Quarantine:**
   - **Cryptographic MD5:** Every candidate training file has its raw byte MD5 computed. If it matches the MD5 of any test or holdout drawing, it is immediately excluded.
   - **Perceptual Hash (dHash):** The first rendered page of every drawing is computed into a 64-bit difference hash. Any candidate drawing within a Hamming distance of $\le 4$ of a test drawing is excluded as a duplicate or near-duplicate.
3. **Fail-Safe Pre-Training Gate:**
   - The script `training/make_splits.py` programmatically partitions the data and outputs `training/split.json`.
   - If any training file matches a test drawing by MD5, perceptual hash, or family, the script fails with a descriptive error.
   - Prior to launching any training iteration, `training/verify_splits.py` must be executed. Training pipelines must halt immediately if `verify_splits.py` returns a non-zero exit code.
4. **Zero-Contamination Cache & Augmentation Rule:**
   - Training caches, OCR caches, preprocessed feature maps, and data augmentation outputs must **only** be generated from the vetted `train_drawings` list in `split.json`.
   - Under no circumstances may feature extraction or augmentation pipelines read, process, or generate cached artifacts from ground-truth or holdout drawings.

---

## 5. Audit & Compliance

Compliance with this policy is enforced continuously through automated scripts:
- **Ignore Audit:** `git check-ignore -v <protected_paths>`
- **Split Audit:** `python training/verify_splits.py`
- **Build File Audit:** Automated inspection of `Dockerfile`, `docker-compose.yml`, and `render.yaml`.
