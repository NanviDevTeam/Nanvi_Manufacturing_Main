#!/usr/bin/env python3
"""Cross-platform launcher for Nanvi Drawing-to-3D.

Works on Windows (even when .bat files are blocked), macOS, and Linux.
Provides two simple actions:
  1. Update App - pulls latest code via git and installs dependencies only if requirements.txt changed.
  2. Open App   - starts the local server (if not already running) and opens it in your browser.

Usage:
  python launcher.py           # Opens the 2-button desktop GUI (falls back to menu if tkinter unavailable)
  python launcher.py --update  # Runs update in terminal
  python launcher.py --open    # Starts server and opens browser in terminal
"""
from __future__ import annotations

import hashlib
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
APP_HOST = os.getenv("NANVI_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("NANVI_PORT", "8000"))
APP_URL = f"http://{APP_HOST}:{APP_PORT}"
HEALTH_URL = f"{APP_URL}/api/health"
REQUIREMENTS_FILE = ROOT / "requirements.txt"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE_FILE = ROOT / ".env.example"


def find_python_executable() -> str:
    """Prefer the project's virtual environment Python when available."""
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
        ROOT / "venv" / "Scripts" / "python.exe",
        ROOT / "venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_server_healthy(timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _popen_kwargs(*, hide_window: bool = False) -> dict:
    kwargs: dict = {
        "cwd": str(ROOT),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "nt":
        if hide_window:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    return kwargs


def run_streaming(cmd: list[str], log: Callable[[str], None], *, hide_window: bool = True) -> int:
    """Run a command and stream combined output lines to `log`."""
    proc = subprocess.Popen(cmd, **_popen_kwargs(hide_window=hide_window))
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            text = line.rstrip("\r\n")
            if text:
                log(text)
    finally:
        proc.stdout.close()
    return proc.wait()


def perform_update(log: Callable[[str], None]) -> tuple[bool, bool, str]:
    """Pull latest code and update Python packages if requirements.txt changed.

    Returns (success, needs_restart, summary_message).
    """
    git = shutil.which("git")
    if not git:
        return False, False, "Git is not installed or not in PATH. Please install Git first."

    if not (ROOT / ".git").exists():
        return False, False, "This folder is not a Git repository (.git folder missing)."

    req_before = file_sha256(REQUIREMENTS_FILE)
    env_ex_before = file_sha256(ENV_EXAMPLE_FILE)

    log("Checking for latest updates (git pull)...")
    rc = run_streaming([git, "pull", "--ff-only"], log)
    if rc != 0:
        return (
            False,
            False,
            "Update failed. Check internet/Git access or local edits (see log).",
        )

    req_after = file_sha256(REQUIREMENTS_FILE)
    env_ex_after = file_sha256(ENV_EXAMPLE_FILE)
    needs_restart = False

    if req_after != req_before and REQUIREMENTS_FILE.is_file():
        py_exe = find_python_executable()
        log("requirements.txt changed — installing updated dependencies...")
        pip_rc = run_streaming([py_exe, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)], log)
        if pip_rc != 0:
            return (
                False,
                False,
                "Code updated, but dependency installation failed (see log).",
            )
        needs_restart = True
        log("Dependencies updated successfully.")
    else:
        log("Dependencies unchanged — skipped pip install.")

    if not ENV_FILE.is_file():
        log("NOTE: .env file not found. Copy .env to the project folder once for AI/email features.")
    elif env_ex_after != env_ex_before:
        log("NOTE: .env.example changed — ask the developer if any new API key is needed in .env.")

    if needs_restart:
        return True, True, "Updated! Restart the app if it is already running."
    return True, False, "App is up to date!"


class ServerManager:
    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    @property
    def managed_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start_and_wait(self, *, hide_window: bool = True, max_wait: float = 90.0) -> tuple[bool, str]:
        if is_server_healthy():
            self._log(f"Server already running at {APP_URL}. Opening browser...")
            webbrowser.open(APP_URL)
            return True, f"Opened {APP_URL} (already running)"

        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                py_exe = find_python_executable()
                cmd = [
                    py_exe,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    APP_HOST,
                    "--port",
                    str(APP_PORT),
                    "--reload",
                ]
                self._log(f"Starting server using {py_exe} ...")
                self._proc = subprocess.Popen(cmd, **_popen_kwargs(hide_window=hide_window))
                proc = self._proc
                threading.Thread(target=self._drain_output, args=(proc,), daemon=True).start()
            else:
                proc = self._proc

        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False, f"Server exited early (code {proc.returncode}). Check the log."
            if is_server_healthy(timeout=1.0):
                self._log(f"Server is ready at {APP_URL}. Opening browser...")
                webbrowser.open(APP_URL)
                return True, f"Running at {APP_URL}"
            time.sleep(0.5)

        return False, f"Timed out waiting for server at {APP_URL}. Check the log."

    def _drain_output(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                text = line.rstrip("\r\n")
                if text:
                    self._log(text)
        finally:
            proc.stdout.close()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None or proc.poll() is not None:
            return
        self._log("Stopping server...")
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=5,
                )
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                pass
        self._log("Server stopped.")


def run_gui(auto_action: str | None = None) -> int:
    import tkinter as tk
    from tkinter import scrolledtext

    ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()

    def post_log(message: str) -> None:
        ui_queue.put(("log", message))

    def post_status(text: str, color: str = "#cbd5e1") -> None:
        ui_queue.put(("status", (text, color)))

    def post_busy(is_busy: bool) -> None:
        ui_queue.put(("busy", is_busy))

    server = ServerManager(post_log)
    busy = False

    win = tk.Tk()
    win.title("Nanvi Drawing-to-3D Launcher")
    win.geometry("660x440")
    win.minsize(560, 360)
    win.configure(bg="#0f172a")

    ui_font = "Segoe UI" if sys.platform == "win32" else ("Helvetica Neue" if sys.platform == "darwin" else "Sans")
    mono_font = "Consolas" if sys.platform == "win32" else ("Menlo" if sys.platform == "darwin" else "Monospace")

    header = tk.Frame(win, bg="#0f172a", padx=18, pady=14)
    header.pack(fill="x")

    tk.Label(
        header,
        text="Nanvi Drawing-to-3D",
        font=(ui_font, 16, "bold"),
        fg="#f8fafc",
        bg="#0f172a",
    ).pack(anchor="w")

    tk.Label(
        header,
        text=f"Local Workspace: {ROOT}",
        font=(ui_font, 9),
        fg="#94a3b8",
        bg="#0f172a",
    ).pack(anchor="w", pady=(2, 0))

    btn_row = tk.Frame(win, bg="#0f172a", padx=18, pady=4)
    btn_row.pack(fill="x")

    def on_update() -> None:
        nonlocal busy
        if busy:
            return
        busy = True
        post_busy(True)
        post_status("Updating code from Git...", "#38bdf8")

        def worker() -> None:
            nonlocal busy
            try:
                ok, needs_restart, summary = perform_update(post_log)
                if ok and needs_restart and server.managed_running:
                    post_log("Restarting server to load updated dependencies...")
                    server.stop()
                    ok2, msg2 = server.start_and_wait()
                    summary = msg2 if not ok2 else "Updated & restarted! Browser opened."
                    ok = ok2
                post_status(summary, "#4ade80" if ok else "#f87171")
            except Exception as exc:
                post_log(f"ERROR: {exc}")
                post_status(f"Update error: {exc}", "#f87171")
            finally:
                busy = False
                post_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def on_open() -> None:
        nonlocal busy
        if busy:
            return
        busy = True
        post_busy(True)
        post_status("Starting / opening Nanvi app...", "#38bdf8")

        def worker() -> None:
            nonlocal busy
            try:
                ok, summary = server.start_and_wait()
                post_status(summary, "#4ade80" if ok else "#f87171")
            except Exception as exc:
                post_log(f"ERROR: {exc}")
                post_status(f"Start error: {exc}", "#f87171")
            finally:
                busy = False
                post_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def on_stop() -> None:
        def worker() -> None:
            server.stop()
            post_status("Server stopped.", "#cbd5e1")

        threading.Thread(target=worker, daemon=True).start()

    btn_update = tk.Button(
        btn_row,
        text="Update App",
        command=on_update,
        font=(ui_font, 11, "bold"),
        bg="#2563eb",
        fg="#ffffff",
        activebackground="#1d4ed8",
        activeforeground="#ffffff",
        relief="flat",
        padx=18,
        pady=10,
        cursor="hand2",
    )
    btn_update.pack(side="left", padx=(0, 10))

    btn_open = tk.Button(
        btn_row,
        text="Open App",
        command=on_open,
        font=(ui_font, 11, "bold"),
        bg="#16a34a",
        fg="#ffffff",
        activebackground="#15803d",
        activeforeground="#ffffff",
        relief="flat",
        padx=18,
        pady=10,
        cursor="hand2",
    )
    btn_open.pack(side="left", padx=(0, 10))

    btn_stop = tk.Button(
        btn_row,
        text="Stop Server",
        command=on_stop,
        font=(ui_font, 10),
        bg="#334155",
        fg="#e2e8f0",
        activebackground="#475569",
        activeforeground="#ffffff",
        relief="flat",
        padx=14,
        pady=10,
        cursor="hand2",
    )
    btn_stop.pack(side="right")

    status_var = tk.StringVar(value="Ready. Click 'Update App' or 'Open App'.")
    status_label = tk.Label(
        win,
        textvariable=status_var,
        font=(ui_font, 10),
        fg="#cbd5e1",
        bg="#0f172a",
        anchor="w",
        padx=18,
        pady=8,
    )
    status_label.pack(fill="x")

    log_frame = tk.Frame(win, bg="#0f172a", padx=18, pady=4)
    log_frame.pack(fill="both", expand=True)

    log_box = scrolledtext.ScrolledText(
        log_frame,
        state="disabled",
        wrap="word",
        font=(mono_font, 9),
        bg="#020617",
        fg="#e2e8f0",
        insertbackground="#e2e8f0",
        relief="flat",
        padx=8,
        pady=8,
    )
    log_box.pack(fill="both", expand=True)

    footer = tk.Label(
        win,
        text="Keep this window open while using the app. Closing it stops the server if started here.",
        font=(ui_font, 8),
        fg="#64748b",
        bg="#0f172a",
        anchor="w",
        padx=18,
        pady=8,
    )
    footer.pack(fill="x")

    def append_log(text: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", text + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    def pump_queue() -> None:
        try:
            while True:
                kind, payload = ui_queue.get_nowait()
                if kind == "log":
                    append_log(str(payload))
                elif kind == "status":
                    text, color = payload  # type: ignore[misc]
                    status_var.set(str(text))
                    status_label.configure(fg=str(color))
                elif kind == "busy":
                    state = "disabled" if payload else "normal"
                    btn_update.configure(state=state)
                    btn_open.configure(state=state)
        except queue.Empty:
            pass
        win.after(100, pump_queue)

    def on_close() -> None:
        server.stop()
        win.destroy()

    win.protocol("WM_DELETE_WINDOW", on_close)

    append_log(f"Python: {find_python_executable()}")
    append_log(f"URL:    {APP_URL}")
    if not ENV_FILE.is_file():
        append_log("NOTE:   .env file not found. Copy .env once for AI/email features.")
    if is_server_healthy():
        status_var.set(f"Server is already running at {APP_URL}.")
        status_label.configure(fg="#4ade80")

    win.after(100, pump_queue)
    if auto_action == "open":
        win.after(200, on_open)
    elif auto_action == "update":
        win.after(200, on_update)
    win.mainloop()
    return 0


def run_cli() -> int:
    def log(msg: str) -> None:
        print(msg, flush=True)

    server = ServerManager(log)
    while True:
        print("\n=== Nanvi Drawing-to-3D Launcher ===")
        print("1. Update App (git pull)")
        print("2. Open App (start server & browser)")
        print("3. Quit")
        choice = input("Choose [1-3]: ").strip()
        if choice == "1":
            ok, _restart, summary = perform_update(log)
            print(("\n[OK] " if ok else "\n[ERROR] ") + summary)
        elif choice == "2":
            ok, summary = server.start_and_wait(hide_window=False)
            print(("\n[OK] " if ok else "\n[ERROR] ") + summary)
            if ok and server.managed_running:
                input("Press Enter to stop the server and return to menu...")
                server.stop()
        elif choice == "3":
            server.stop()
            return 0
        else:
            print("Invalid choice.")


def main() -> int:
    args = sys.argv[1:]
    if "--auto-open" in args:
        try:
            import tkinter  # noqa: F401
        except Exception:
            args.append("--open")
        else:
            return run_gui(auto_action="open")
    if "--auto-update" in args:
        try:
            import tkinter  # noqa: F401
        except Exception:
            args.append("--update")
        else:
            return run_gui(auto_action="update")

    if "--update" in args:
        ok, _restart, summary = perform_update(lambda m: print(m, flush=True))
        print(("\n[OK] " if ok else "\n[ERROR] ") + summary)
        return 0 if ok else 1
    if "--open" in args:
        server = ServerManager(lambda m: print(m, flush=True))
        ok, summary = server.start_and_wait(hide_window=False)
        print(("\n[OK] " if ok else "\n[ERROR] ") + summary)
        if not ok:
            return 1
        if server.managed_running:
            try:
                input("Press Enter to stop the server...")
            except (KeyboardInterrupt, EOFError):
                pass
            finally:
                server.stop()
        return 0

    try:
        import tkinter  # noqa: F401
    except Exception:
        return run_cli()
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
