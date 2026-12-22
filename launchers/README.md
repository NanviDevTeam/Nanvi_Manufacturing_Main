# Cross-Platform Launchers (Windows, macOS, Linux)

All scripts launch [`../launcher.py`](../launcher.py) — no `.bat` files required.

## One-time setup (any OS)
1. Install **Git** and **Python 3.11** (optional: **Tesseract OCR** for scanned PDF OCR in the AI assistant).
2. Clone the repo and create `.venv`:
   - **Windows:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\python.exe -m pip install -r requirements.txt
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     .venv/bin/python -m pip install -r requirements.txt
     ```
3. Copy your `.env` file into the repo root (it is gitignored, so `git pull` will never overwrite it).

---

## Running the 2 Buttons

### Windows (no `.bat`, never opens in VS Code)
Windows opens `.ps1` files in Notepad/VS Code when double-clicked, so run this **once** to create real double-clickable Desktop shortcuts (`.lnk`):
```powershell
powershell -ExecutionPolicy Bypass -File .\launchers\Create_Windows_Shortcuts.ps1
```
This puts two icons right on the Desktop:
- **Nanvi Open App** — starts the server automatically and opens `http://127.0.0.1:8000` in your browser (Chrome/default)
- **Nanvi Update App** — pulls the latest Git updates and refreshes dependencies only if `requirements.txt` changed

### macOS
1. Run once in Terminal (if permissions were not preserved):
   ```bash
   chmod +x launchers/*.command
   ```
2. Double-click:
   - **`launchers/Nanvi_Launcher.command`** (both buttons in one window), **or**
   - **`launchers/Update_App.command`** and **`launchers/Open_App.command`**
3. *(First time only)* If macOS Gatekeeper warns on double-click, **right-click → Open**.

### Linux
1. Run once in Terminal:
   ```bash
   chmod +x launchers/*.sh
   ```
2. Run:
   - **`./launchers/nanvi_launcher.sh`** (GUI window; falls back to a terminal menu if `tkinter` isn't installed), **or**
   - **`./launchers/update_app.sh`** and **`./launchers/open_app.sh`**
3. Optional Desktop shortcut (`~/Desktop/Nanvi.desktop`):
   ```ini
   [Desktop Entry]
   Type=Application
   Name=Nanvi Drawing-to-3D
   Exec=/path/to/repo/launchers/nanvi_launcher.sh
   Terminal=false
   ```
   Then run `chmod +x ~/Desktop/Nanvi.desktop`.
