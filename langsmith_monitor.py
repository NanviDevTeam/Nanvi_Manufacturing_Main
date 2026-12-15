"""Privacy-preserving LangSmith tracing helpers for Nanvi manufacturing workflows."""

import logging
import os
from collections.abc import Mapping
from pathlib import Path

from langsmith import traceable
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=False)

_LOG = logging.getLogger("nanvi.pipeline")
_APP = "nanvi-ai-manufacturing"
_SAFE_OUTPUT_FIELDS = (
    "status",
    "success",
    "geometry_valid",
    "is_valid",
    "execution_time_ms",
    "model",
    "model_name",
)


def _shape(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "size_bytes": len(value)}
    if isinstance(value, str):
        return {"type": "string", "length": len(value)}
    if isinstance(value, Mapping):
        return {"type": "mapping", "item_count": len(value)}
    if isinstance(value, (list, tuple, set)):
        return {"type": "sequence", "item_count": len(value)}
    if value is None:
        return {"type": "none"}
    return {"type": type(value).__name__}


def _safe_inputs(inputs):
    if not isinstance(inputs, Mapping):
        return {"input": _shape(inputs)}
    return {str(name): _shape(value) for name, value in inputs.items()}


def _safe_outputs(outputs):
    summary = _shape(outputs)
    if isinstance(outputs, Mapping):
        for field in _SAFE_OUTPUT_FIELDS:
            value = outputs.get(field)
            if isinstance(value, (bool, int, float)):
                summary[field] = value
            elif field in ("status", "model", "model_name") and isinstance(value, str):
                summary[field] = value[:80]
        summary["collection_counts"] = {
            str(name): len(value)
            for name, value in outputs.items()
            if isinstance(value, (list, tuple))
        }
    else:
        for field in _SAFE_OUTPUT_FIELDS:
            value = getattr(outputs, field, None)
            if isinstance(value, (bool, int, float)):
                summary[field] = value
            elif field == "status" and isinstance(value, str):
                summary[field] = value[:80]
    return summary


def trace_stage(name, tags=None):
    """Trace a stage while recording only argument shapes and safe status metadata."""
    environment = os.getenv("LANGSMITH_ENVIRONMENT", "development")[:40]
    return traceable(
        name=name,
        tags=["nanvi-manufacturing", *(tags or [])],
        metadata={"application": _APP, "environment": environment},
        process_inputs=_safe_inputs,
        process_outputs=_safe_outputs,
    )


def log_pipeline_error(stage, error):
    """Log the failure class locally without copying potentially sensitive error text."""
    _LOG.error("Pipeline failure | Stage: %s | Error type: %s", stage, type(error).__name__)
