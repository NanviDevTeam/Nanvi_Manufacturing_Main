# Windows installation (all free)

## 1. Install the free tools (once)
1. **Miniforge** (free Conda): https://github.com/conda-forge/miniforge/releases  -> "Miniforge3-Windows-x86_64.exe"
2. **Tesseract OCR** (free): https://github.com/UB-Mannheim/tesseract/wiki  -> install to the default folder
   `C:\Program Files\Tesseract-OCR`  (the app finds it automatically).
3. *(Optional, only for .dwg files)* **LibreDWG** or **ODA File Converter** (free). Without them, export DXF from your CAD software.

## 2. Create the environment (PowerShell)
Open **Miniforge Prompt** or PowerShell, then:

```powershell
cd path\to\nanvi_drawing_to_3d
conda create -n nanvi-cad python=3.11 -y
conda activate nanvi-cad
pip install -r requirements.txt
```
If `pip install cadquery` fails, use: `conda install -c conda-forge cadquery -y`

## 3. Run the tests (recommended)
```powershell
python -m pytest -q
```
## 4. Start the app
```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser. Try the files in the `samples` folder.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Tesseract OCR is not installed" | Install Tesseract, or set `$env:TESSERACT_CMD="C:\path\tesseract.exe"` |
| `cadquery` import error | Use Python 3.11 in a fresh Conda env; `conda install -c conda-forge cadquery` |
| Port in use | Change `--port 8000` to another port |
| OCR misses dimensions | Normal for scans: type/correct them in step 3 (Dimension Review) |

## If you see "No module named 'mupdf'" (PDF upload fails)
PyMuPDF is broken on that PC. Fix (VS Code terminal, venv active):
```powershell
pip uninstall fitz pymupdf -y
pip install pymupdf pypdfium2
```
The newest app version also falls back to `pypdfium2` automatically.

## If the app says "Tesseract OCR is not installed" (0 dimensions found)
Option A (no installer needed, pure pip - recommended if Windows blocks programs):
```powershell
python -m pip install rapidocr-onnxruntime
```
Restart the server. The app uses RapidOCR automatically when Tesseract is missing.

Option B: install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki (default folder), restart the server.
