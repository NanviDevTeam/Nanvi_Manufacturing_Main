import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.sample_drawings import make_sample_dxf, make_sample_pdf  # noqa: E402


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> Path:
    return make_sample_pdf(tmp_path_factory.mktemp("pdf") / "sample_bush.pdf")


@pytest.fixture(scope="session")
def sample_dxf(tmp_path_factory) -> Path:
    return make_sample_dxf(tmp_path_factory.mktemp("dxf") / "sample_bush.dxf")


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    QCoreApplication.setOrganizationName("DrawTo3D-tests")
    yield app
