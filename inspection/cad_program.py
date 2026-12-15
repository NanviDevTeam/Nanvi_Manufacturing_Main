"""Emit editable, deterministic CAD programs from reconstructed feature trees.

The format follows the useful CadQuarry pattern (PARAMS + build(p)) while
keeping drawing-derived geometry and provenance in this application's feature
spec. Generated programs call the same validated builder as the upload flow.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


_NON_PARAMETERS = {"confidence", "source_order"}


def _is_parameter_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_is_parameter_value(item) for item in value)
    return False


def parameter_schema(feature_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Describe editable numeric feature fields without inventing limits."""
    schema: list[dict[str, Any]] = []
    unit = str(feature_spec.get("unit") or "mm")
    for index, feature in enumerate(feature_spec.get("features") or []):
        feature_id = str(feature.get("id") or f"feature_{index + 1:03d}")
        feature_type = str(feature.get("type") or "feature")
        for field, value in feature.items():
            if field in _NON_PARAMETERS or field in {"id", "type", "supporting_dims", "supporting_views"}:
                continue
            if not _is_parameter_value(value):
                continue
            dimension_unit = "deg" if "angle" in field.lower() else unit
            schema.append({
                "key": f"{feature_id}.{field}",
                "feature_id": feature_id,
                "feature_type": feature_type,
                "field": field,
                "label": f"{feature_type.replace('_', ' ').title()} {field.replace('_', ' ')}",
                "type": "array" if isinstance(value, list) else "number",
                "unit": dimension_unit,
                "default": value,
            })
    return schema


def _program_text(feature_spec: dict[str, Any], schema: list[dict[str, Any]]) -> str:
    spec_json = json.dumps(feature_spec, ensure_ascii=False, separators=(",", ":"))
    schema_json = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return '''"""Editable CAD program generated from a drawing feature tree.

Run from any directory with the project's Python environment. Edit PARAMS
defaults or pass overrides to build(); the validated application CAD builder
then regenerates the STEP and STL files.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

for _root in Path(__file__).resolve().parents:
    if (_root / "inspection" / "build3d.py").is_file():
        sys.path.insert(0, str(_root))
        break
else:
    raise RuntimeError("Could not locate the project inspection CAD builder")

from inspection.build3d import build_solid_from_features

FEATURE_SPEC = json.loads(%r)
PARAMS = json.loads(%r)
_PARAMS_BY_KEY = {item["key"]: item for item in PARAMS}


def _finite_numeric_tree(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return all(_finite_numeric_tree(item) for item in value)
    return False


def build(p=None, out_dir=None, stem="editable_model"):
    """Build the part; p maps PARAMS keys such as 'feature_001.length' to values."""
    spec = copy.deepcopy(FEATURE_SPEC)
    features = {str(item.get("id")): item for item in spec.get("features", [])}
    for descriptor in PARAMS:
        feature = features.get(descriptor["feature_id"])
        if feature is not None:
            feature[descriptor["field"]] = copy.deepcopy(descriptor["default"])
    for key, value in (p or {}).items():
        descriptor = _PARAMS_BY_KEY.get(str(key))
        if descriptor is None:
            raise KeyError("Unknown CAD parameter: " + str(key))
        if descriptor["type"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("Parameter must be a finite number: " + str(key))
        elif not isinstance(value, list) or not _finite_numeric_tree(value):
            raise ValueError("Parameter must be a numeric array: " + str(key))
        feature = features.get(descriptor["feature_id"])
        if feature is None:
            raise ValueError("Feature no longer exists: " + descriptor["feature_id"])
        feature[descriptor["field"]] = value

    result = build_solid_from_features(spec, out_dir=out_dir, stem=stem)
    if not result.get("ok") or not result.get("solid_valid", True):
        raise RuntimeError("CAD build failed: " + "; ".join(result.get("build_warnings", [])))
    return result


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "editable_model_output"
    result = build(out_dir=output)
    print(json.dumps({key: result.get(key) for key in ("backend", "volume_mm3", "bounding_box_mm", "step_path", "stl_path", "build_warnings")}, indent=2))
''' % (spec_json, schema_json)


def write_parametric_program(feature_spec: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Write source, parameter schema, and machine-readable feature spec."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    schema = parameter_schema(feature_spec)
    program_path = target / "inspection_model.py"
    params_path = target / "inspection_model_params.json"
    spec_path = target / "inspection_model_features.json"
    program_path.write_text(_program_text(feature_spec, schema), encoding="utf-8")
    params_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    spec_path.write_text(json.dumps(feature_spec, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return {"program_path": str(program_path), "parameters_path": str(params_path), "feature_spec_path": str(spec_path)}


__all__ = ["parameter_schema", "write_parametric_program"]
