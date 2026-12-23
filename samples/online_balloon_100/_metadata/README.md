# Online Balloon Extraction Test Dataset (100 Drawings)

Curated collection of **100 unique, verified 2D mechanical engineering drawings** collected from open public sources for testing balloon values extraction (dimensions, tolerances, GD&T, datums, surface finish, threads, chamfers, radii, notes, title blocks, and assembly balloons).

All files are stored flat in `samples/online_balloon_100/` (compatible with `run_regression.py --samples-dir samples/online_balloon_100`), with metadata and ground-truth labels isolated under `_metadata/`.

## Summary

- **Total drawings:** 100 unique files (SHA-256 deduplicated internally and against existing `samples/` and `New folder/data/`)
- **Formats:** 27 PDF (vector), 61 PNG, 12 JPG
- **Total size:** 13.84 MB
- **Ground-truth sidecars:** 30 Cadsy structured JSON labels (`_metadata/cadsy_labels/`), 12 NIST PMI metadata JSONs (`_metadata/nist_ground_truth/`)

## Sources & Coverage

| Index | Source | Count | Format | Standard / Features | License |
|---|---|---|---|---|---|
| 001 | `JedWalton/FeatureExtractorPy` | 1 | PDF | Gas turbine assembly with literal numbered leader balloons 1–27 & Parts List BOM | Public GitHub repo fixture |
| 002–003 | `zxc252257911-ui/gb-drawing-kit` | 2 | 1 PDF, 1 PNG | GB/T stepped shaft (keyway section C-C, ISO fits, Ra) & worm gear drawing (gear table, detail 5:1) | Public GitHub repo |
| 004–008 | `arushi-kri/2D-Mechanical-Drawings` | 5 | PDF | Classic mechanical parts (Bearing Block, Connecting Rod, Gib & Cutter, Random Component, Screw Jack); leading-zero-omitted inch decimals | Public GitHub repo |
| 009–028 | `Night-E-ye/Drawing_ocr_extractor` | 20 | PDF | Real industrial manufacturing PDFs (Proteck Machinery): stacked unilateral tolerances, GD&T, datums, N7/N8 finish, M-threads, title blocks | Public GitHub repo sample |
| 029–040 | `CLARKBENHAM/nist-gdt-pmi-vlm-benchmark` | 12 | JPG (3000×2250 / 3300×2550) | Official NIST Fully-Toleranced Test Cases (FTC-06 to FTC-09): ASME Y14.5 GD&T frames, modifiers (`Ⓜ`, `Ⓟ`), depths, countersinks, `SØ`, datums | NIST usage terms |
| 041–070 | `cadsy/cad-technical-drawings` | 30 | PNG (2480×1754) | 15 ASME (decimal dot, CBORE/CSINK/DEPTH/THRU) + 15 ISO (decimal comma, ISO 2768-f) with ground-truth label JSONs | Apache-2.0 |
| 071–100 | `dattasid/draftforge-cad-engineering-drawings` | 30 | PNG (white bg) | 15 mechanical part families (2 each: flangehousing, conrod, pillowblock, clevis, eyebolt, hexnut, knob, lever, linearblock, link, masterrod, locknut, key, pin, disc) | CC-BY-4.0 |

## Run Regression Test

```powershell
.\.venv\Scripts\python.exe run_regression.py --samples-dir "samples\online_balloon_100" --output-dir "data\outputs\online_balloon_100_audit"
```

Full per-file records (source URLs, hashes, dimensions, page counts, notes) are in `manifest.json` and `manifest.csv`.
