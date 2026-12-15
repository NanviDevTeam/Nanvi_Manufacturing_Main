"""Excel and PDF quotation exporters."""
from typing import Any

from .excel_format_01 import export_format_01_excel
from .multi_format_exporter import export_multi_format_excel, export_multi_format_pdf
from .pdf_format_01 import export_format_01_pdf


def export_quotation_excel(format_id: str, calc_result: dict[str, Any], raw_inputs: dict[str, Any] | None = None) -> bytes:
    if format_id == "format_01":
        return export_format_01_excel(calc_result, raw_inputs=raw_inputs)
    return export_multi_format_excel(format_id, calc_result, raw_inputs=raw_inputs)


def export_quotation_pdf(format_id: str, calc_result: dict[str, Any]) -> bytes:
    if format_id == "format_01":
        return export_format_01_pdf(calc_result)
    return export_multi_format_pdf(format_id, calc_result)


__all__ = [
    "export_format_01_excel",
    "export_format_01_pdf",
    "export_quotation_excel",
    "export_quotation_pdf",
]
