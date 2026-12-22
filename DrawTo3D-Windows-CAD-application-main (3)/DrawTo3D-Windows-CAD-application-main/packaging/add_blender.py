"""Put Blender's Python API into the built app, as a small Python of its own: dist/DrawTo3D/_internal/blender.

    python -m venv .blender
    .blender/Scripts/python -m pip install bpy==4.5.18
    python packaging/add_blender.py

It stays a separate program that DrawTo3D starts; nothing of it is loaded into DrawTo3D itself.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / ".blender" / "Lib" / "site-packages"
LEFT_OUT = ("site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "__pycache__")
NOTICE = """This folder holds Blender {version} as a Python module (bpy), with Python and numpy.
DrawTo3D starts it as a separate program to make the "Realistic picture".

Blender:  GNU General Public License, version 3 (GPL-3.0.txt).  Unchanged, from https://pypi.org/project/bpy/
          Source code: https://download.blender.org/source/blender-{version}.tar.xz
Scene:    core/export/blender_script.py of DrawTo3D uses Blender's API.  Source code:
          https://github.com/DELHIKRISHNAN/DrawTo3D-Windows-CAD-application
Python:   PSF License (Python-LICENSE.txt).   numpy: BSD License (in Lib/site-packages).
"""


def gpl_text() -> str:
    """The licence text, from the copy that comes with Git for Windows."""
    for base in (Path("C:/Program Files/Git"), Path(shutil.which("git") or ".").parents[1]):
        for p in sorted(base.glob("**/share/licenses/**/*")):
            if p.is_file() and p.stat().st_size < 60_000 and "COPYING" in p.name.upper():
                text = p.read_text(encoding="utf-8", errors="replace")
                whole = "END OF TERMS AND CONDITIONS" in text and "17. Interpretation of Sections 15 and 16" in text
                if whole and re.match(r"\s*GNU GENERAL PUBLIC LICENSE\s+Version 3,", text):
                    return text
    raise SystemExit("The text of the GPL-3.0 was not found; the setup must contain it.")


def add(app: Path) -> Path:
    if not (SITE / "bpy").is_dir():
        raise SystemExit("Install the Blender API first (see the top of packaging/add_blender.py).")
    home, out = Path(sys.base_prefix), app / "_internal" / "blender"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("python.exe", "python3.dll", "python311.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copy2(home / name, out / name)
    shutil.copytree(home / "DLLs", out / "DLLs", ignore=shutil.ignore_patterns("tcl*", "tk*", "_tkinter*", "_test*", "*.ico"))
    shutil.copytree(home / "Lib", out / "Lib", ignore=shutil.ignore_patterns(*LEFT_OUT))
    for p in SITE.iterdir():
        if p.is_dir() and p.name.startswith(("bpy", "numpy")):
            shutil.copytree(p, out / "Lib" / "site-packages" / p.name, ignore=shutil.ignore_patterns("__pycache__", "tests"))
    version = next(SITE.glob("bpy-*.dist-info")).name.split("-")[1].removesuffix(".dist")
    (out / "README.txt").write_text(NOTICE.format(version=version), encoding="utf-8")
    (out / "GPL-3.0.txt").write_text(gpl_text(), encoding="utf-8")
    test = "import bpy, numpy; print(bpy.app.version_string)"  # -B: leaves no files behind
    subprocess.run([str(out / "python.exe"), "-I", "-B", "-c", test], check=True, cwd=out)
    shutil.copy2(home / "LICENSE.txt", out / "Python-LICENSE.txt")  # last: shows that all of it is here
    return out


if __name__ == "__main__":
    print(add(ROOT / "dist" / "DrawTo3D"))
