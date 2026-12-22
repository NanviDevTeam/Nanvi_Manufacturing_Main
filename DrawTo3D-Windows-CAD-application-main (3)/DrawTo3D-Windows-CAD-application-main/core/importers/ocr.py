"""Text reader of Windows 10/11 (Windows.Media.Ocr): part of the system, works offline.

It is reached through Windows PowerShell, so nothing has to be installed or shipped.  The picture is
written to a private temporary folder and deleted again.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)
MAX_SIDE = 9900  # Windows.Media.Ocr refuses pictures above 10000 pixels

_SCRIPT = r"""
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=New-Object Text.UTF8Encoding $false
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime]
$null=[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]
$m=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Await($o,$t){$k=$m.MakeGenericMethod($t).Invoke($null,@($o));$k.Wait();$k.Result}
$e=$null
foreach($t in 'en-US','en-GB'){ if(-not $e){ try{ $e=[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($t)) }catch{} } }
if(-not $e){ $e=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if(-not $e){ Write-Output 'NO-LANGUAGE'; exit 3 }
$f=Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:DT3D_OCR)) ([Windows.Storage.StorageFile])
$s=Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$d=Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])
$b=Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$r=Await ($e.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
$s.Dispose()
$ws=New-Object Collections.ArrayList
foreach($l in $r.Lines){ foreach($w in $l.Words){ $q=$w.BoundingRect; $null=$ws.Add(@($w.Text,$q.X,$q.Y,$q.Width,$q.Height)) } }
ConvertTo-Json -Compress -InputObject @($ws.ToArray())
"""


class OcrUnavailable(RuntimeError):
    """This computer has no text recognition to read a scan with."""


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


def read_words(image: np.ndarray, again: bool = True) -> list[Word]:
    """Words of a picture (uint8, dark on white), in its own pixel coordinates."""
    side = max(image.shape[:2])
    if side > MAX_SIDE:  # read a smaller copy
        f = MAX_SIDE / side
        small = Image.fromarray(image).resize((int(image.shape[1] * f), int(image.shape[0] * f)), Image.BOX)
        return [Word(w.text, w.x0 / f, w.y0 / f, w.x1 / f, w.y1 / f) for w in read_words(np.asarray(small))]
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    if not shell.exists():
        raise OcrUnavailable("Scanned drawings need the text recognition of Windows 10 or 11.")
    with tempfile.TemporaryDirectory(prefix="drawto3d_", ignore_cleanup_errors=True) as tmp:
        png = Path(tmp) / "page.png"
        Image.fromarray(image).save(png, compress_level=1)
        code = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode()
        done = subprocess.run(
            [str(shell), "-NoProfile", "-NonInteractive", "-EncodedCommand", code],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=180,
            env={**os.environ, "DT3D_OCR": str(png)},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    out = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode and out != "NO-LANGUAGE":
        log.warning("Windows text recognition failed (%s): %s", done.returncode, done.stderr.decode("utf-8", "replace")[:600])
        if again:
            return read_words(image, again=False)
        raise OcrUnavailable(
            "Windows text recognition stopped with an error. This can happen when the computer is short of memory: "
            "close other programs and try again."
        )
    if out == "NO-LANGUAGE":
        raise OcrUnavailable(
            "Windows text recognition is not available, so the numbers on this scan cannot be read. Add English in "
            "Windows Settings > Time & language > Language & region (with its optional language features), then try again."
        )
    rows = json.loads(out or "[]")
    if rows and not isinstance(rows[0], list):  # PowerShell unrolls a single row
        rows = [rows]
    return [Word(str(t), float(x), float(y), float(x + w), float(y + h)) for t, x, y, w, h in rows]
