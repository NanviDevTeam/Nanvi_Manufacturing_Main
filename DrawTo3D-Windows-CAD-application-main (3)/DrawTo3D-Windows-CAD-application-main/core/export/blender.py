"""A photo-like picture of the part, made by the Blender installed on this computer.

The setup brings Blender's Python API along; an installed Blender works too.  It runs as a program of its own,
without a window and without the user's Blender settings, and gets only the triangles of the part.  Nothing leaves the computer.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from core.export.blender_script import SCRIPT
from core.materials import Material, flat_color

log = logging.getLogger(__name__)
SAMPLES = 160
TIMEOUT = 1800  # seconds


class BlenderError(RuntimeError):
    """Blender gave no picture; the text says why."""


class JobCancelled(RuntimeError):
    pass


def own_api() -> Path | None:
    """The Python that holds Blender's API: ``_internal/blender`` in the installed app, or ``.blender`` in the project."""
    if getattr(sys, "frozen", False):
        python = Path(sys._MEIPASS) / "blender" / "python.exe"
    else:
        python = Path(__file__).resolve().parents[2] / ".blender" / "Scripts" / "python.exe"
    return python if python.is_file() else None


def find_blender(chosen: str | None = None) -> Path | None:
    """What makes the pictures: the Blender API that comes with DrawTo3D, else an installed Blender."""
    own = own_api()
    if own:
        return own
    if chosen and Path(chosen).is_file():
        return Path(chosen)
    found = shutil.which("blender")
    if found:
        return Path(found)
    env = os.environ
    places = []
    for base in {env.get("ProgramFiles"), env.get("ProgramW6432"), env.get("ProgramFiles(x86)")} - {None}:
        places += Path(base).glob("Blender Foundation/Blender*/blender.exe")
        places += Path(base).glob("Steam/steamapps/common/Blender/blender.exe")
    if env.get("LOCALAPPDATA"):
        places += Path(env["LOCALAPPDATA"]).glob("Programs/Blender*/blender.exe")
        places += Path(env["LOCALAPPDATA"]).glob("Programs/Blender Foundation/Blender*/blender.exe")

    def version(p: Path) -> tuple[int, ...]:
        return tuple(int(n) for n in re.findall(r"\d+", p.parent.name))

    return max(places, key=version, default=None)


def describe(m: Material) -> dict:
    """The material in the terms of the scene; colours as shares of light."""

    def light(c):
        return [round(float(v) ** 2.2, 5) for v in c]

    kind = {"Metal": "metal", "Wood": "wood", "Glass": "glass"}.get(m.group, "plain")
    color = list(m.reflect) if m.reflect else light(m.color if m.wood is None else flat_color(m))
    return {
        "name": m.name,
        "kind": kind,
        "color": color,
        "metallic": float(m.metallic),
        "roughness": float(m.roughness),
        "grooves": float(m.grooves),
        "wood": [light(c) for c in m.wood] if m.wood else None,
    }


def render_picture(
    blender: str | Path,
    mesh: tuple[np.ndarray, np.ndarray, np.ndarray],
    material: Material,
    view: tuple,
    picture: str | Path,
    size: tuple[int, int] = (1600, 1000),
    samples: int = SAMPLES,
    progress=lambda p: None,
    cancelled=lambda: False,
) -> Path:
    """``mesh``: points, triangles, normals; ``view``: (direction towards the viewer, up)."""
    points, triangles, normals = mesh
    picture = Path(picture)
    with tempfile.TemporaryDirectory(prefix="drawto3d_", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        (folder / "scene.py").write_text(SCRIPT, encoding="utf-8")
        np.savez(folder / "part.npz", points=points, triangles=triangles, normals=normals)
        made = folder / "picture.png"
        job = {
            "mesh": str(folder / "part.npz"),
            "picture": str(made),
            "material": describe(material),
            "direction": [float(v) for v in view[0]],
            "up": [float(v) for v in view[1]],
            "size": [int(v) for v in size],
            "samples": int(samples),
        }
        for gpu in (True, False):  # a graphics driver may fail where the processor does not
            (folder / "job.json").write_text(json.dumps({**job, "gpu": gpu}), encoding="utf-8")
            code, said = _run(blender, folder, samples, progress, cancelled)
            if code == 0 and made.is_file() and made.stat().st_size:
                break
            log.warning("Blender stopped with code %s%s.", code, "; trying again without the graphics card" if gpu else "")
            log.debug("Blender said:\n%s", said)
            made.unlink(missing_ok=True)
        else:
            why = next((s for s in reversed(said.splitlines()) if "Error" in s), "It gave no reason.")
            raise BlenderError(f"Blender could not make the picture. {why.strip()[:300]}")
        picture.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(made), str(picture))
    progress(100)
    return picture


def _own_dlls_first(on: bool) -> None:
    """A program started by the packed app would look for its libraries in the app's folder first."""
    if getattr(sys, "frozen", False):
        import ctypes

        ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS if on else None)


def _run(blender, folder: Path, samples: int, progress, cancelled) -> tuple[int, str]:
    if Path(blender).stem.lower().startswith("python"):  # Blender's Python API
        command = [str(blender), "-I", "-u", str(folder / "scene.py")]
    else:  # the Blender program
        command = [str(blender), "--background", "--factory-startup", "-noaudio", "--python-exit-code", "3"]
        command += ["--python", str(folder / "scene.py")]
    command += ["--", str(folder / "job.json")]
    try:
        _own_dlls_first(False)
        p = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=folder,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
    except OSError as exc:
        raise BlenderError(f"Blender could not be started: {exc}") from exc
    finally:
        _own_dlls_first(True)
    lines: queue.Queue = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(s) for s in p.stdout], daemon=True)
    reader.start()
    said, until = [], time.monotonic() + TIMEOUT
    try:
        while p.poll() is None or reader.is_alive() or not lines.empty():
            if cancelled():
                raise JobCancelled()
            if time.monotonic() > until:
                raise BlenderError("Blender took longer than 30 minutes and was stopped.")
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            said.append(line.rstrip())
            at = re.search(r"Sample (\d+)/(\d+)", line)
            if at:
                progress(5 + int(90 * int(at.group(1)) / max(int(at.group(2)), 1)))
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        reader.join(timeout=5)
        p.stdout.close()
    return p.returncode, "\n".join(said[-200:])
