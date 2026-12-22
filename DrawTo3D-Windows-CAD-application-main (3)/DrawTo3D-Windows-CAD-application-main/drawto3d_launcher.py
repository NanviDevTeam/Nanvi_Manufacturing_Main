"""Top-level entry point used by PyInstaller (keeps ``app`` and ``core`` importable)."""

import sys

from app.main import main

if __name__ == "__main__":
    sys.exit(main())
