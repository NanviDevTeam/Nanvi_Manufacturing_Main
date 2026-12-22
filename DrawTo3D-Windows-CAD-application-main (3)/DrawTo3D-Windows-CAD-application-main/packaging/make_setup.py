"""Pack dist/DrawTo3D into a zip and one setup file people can double-click.

    python -m PyInstaller -y --distpath dist --workpath build packaging/drawto3d.spec
    python packaging/add_blender.py
    python packaging/make_setup.py [--zip existing.zip]

The setup program is compiled with the C# compiler that is part of Windows.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST, HERE = ROOT / "dist", ROOT / "packaging" / "installer"


def make_zip(out: Path) -> None:
    app = DIST / "DrawTo3D"
    if not (app / "_internal" / "blender" / "Python-LICENSE.txt").is_file():
        raise SystemExit("Run packaging/add_blender.py first: the app has no Blender in it.")
    shutil.copy(ROOT / "packaging" / "README.txt", app / "README.txt")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(app.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(DIST))


def compile_setup(version: str, out: Path) -> None:
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    ver = ROOT / "build" / "Version.cs"
    ver.parent.mkdir(exist_ok=True)
    ver.write_text(f'static class App {{ public const string Version = "{version}"; }}\n', encoding="utf-8")
    libs = ("System.Core", "System.Drawing", "System.Windows.Forms", "System.IO.Compression", "Microsoft.CSharp")
    refs = [f"/r:{n}.dll" for n in (*libs, "System.IO.Compression.FileSystem")]
    flags = ["/nologo", "/target:winexe", "/platform:x64", "/optimize+", f"/win32manifest:{HERE / 'setup.manifest'}"]
    subprocess.run([str(csc), *flags, *refs, f"/out:{out}", str(HERE / "Setup.cs"), str(ver)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, help="use this zip instead of packing dist/DrawTo3D")
    a = ap.parse_args()
    version = re.search(r'^version = "([\d.]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    archive = a.zip or DIST / f"DrawTo3D-{version}-win64.zip"
    if not a.zip:
        make_zip(archive)
    stub, out = ROOT / "build" / "setup_stub.exe", DIST / f"DrawTo3D-{version}-Setup.exe"
    compile_setup(version, stub)
    digest = hashlib.sha256()
    with out.open("wb") as f, archive.open("rb") as z:
        f.write(stub.read_bytes())
        while block := z.read(1 << 20):
            digest.update(block)
            f.write(block)
        f.write(digest.digest() + archive.stat().st_size.to_bytes(8, "little") + b"DT3DPAY1")
    print(f"{out}  {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
