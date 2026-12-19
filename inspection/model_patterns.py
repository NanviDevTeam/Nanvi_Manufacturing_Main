"""Editable CAD templates and conservative drawing-to-template matching."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from string import Formatter
from typing import Any, Mapping, Sequence


_CATALOG_PATH = Path(__file__).with_name("model_patterns.json")
PATTERNS: dict[str, dict[str, Any]] = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
_MIN_ESTIMATED_FEATURE_CONFIDENCE = 0.5


def _number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Pattern parameter {label!r} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"Pattern parameter {label!r} must be finite.")
    return number


def render_pattern_code(pattern_key: str, parameters: Mapping[str, Any]) -> str:
    """Render a trusted catalog template after validating every numeric parameter."""
    pattern = PATTERNS.get(pattern_key)
    if pattern is None:
        raise ValueError(f"Unknown CAD pattern {pattern_key!r}.")
    values = pattern.get("params") or {}
    if set(parameters) != set(values):
        raise ValueError(f"Pattern {pattern_key!r} requires exactly these parameters: {', '.join(values)}.")

    clean_values = {key: _number(parameters[key], key) for key in values}
    code = str(pattern.get("code") or "")
    required_fields = {
        field_name
        for _, field_name, _, _ in Formatter().parse(code)
        if field_name is not None
    }
    if not required_fields.issubset(values):
        raise ValueError(f"Pattern {pattern_key!r} references undeclared parameters.")
    rendered = code.format(**clean_values)
    axial_axis = str(pattern.get("axial_axis") or "z").lower()
    if axial_axis == "x":
        rendered += "\nresult = result.rotate((0, 0, 0), (0, 1, 0), 90)\n"
    elif axial_axis != "z":
        raise ValueError(f"Pattern {pattern_key!r} has unsupported axial axis {axial_axis!r}.")
    return rendered


def build_pattern_workplane(cq: Any, pattern_spec: Mapping[str, Any]) -> Any:
    """Build a catalog template using only validated numeric values and return its CadQuery workplane."""
    key = str(pattern_spec.get("key") or "")
    code = render_pattern_code(key, pattern_spec.get("parameters") or {})
    namespace: dict[str, Any] = {"cq": cq, "math": math}
    exec(code, namespace)
    result = namespace.get("result")
    if not isinstance(result, cq.Workplane):
        raise ValueError(f"Pattern {key!r} did not produce a CadQuery workplane.")
    shape = result.val()
    if not shape.isValid() or float(shape.Volume()) <= 1.0:
        raise ValueError(f"Pattern {key!r} produced an invalid or empty solid.")
    return result


def _to_mm(value: Any, unit: str, *, angular: bool = False) -> float | None:
    if value is None:
        return None
    number = _number(value, "dimension")
    if angular:
        return number
    unit_norm = str(unit or "mm").strip().lower()
    if unit_norm in {"in", "inch", "inches", '"'}:
        return number * 25.4
    if unit_norm in {"cm", "centimeter", "centimeters"}:
        return number * 10.0
    return number


def _distinct_diameters(dimensions: Sequence[dict[str, Any]]) -> list[float]:
    values: set[float] = set()
    for dimension in dimensions:
        cls = str(dimension.get("cls") or "").lower()
        parsed_type = str((dimension.get("parsed") or {}).get("type") or "").lower()
        text = str(dimension.get("text") or "").lower()
        if "diam" not in cls and parsed_type != "diameter" and not re.match(r"\s*[ø⌀φ]", text):
            continue
        if re.search(r"\b(?:gage|gauge|ball|pcd|pitch circle|thread)\b", text):
            continue
        nominal = _to_mm(dimension.get("nominal"), dimension.get("source_unit") or "mm")
        if nominal is not None and nominal > 0:
            values.add(round(nominal, 4))
    return sorted(values, reverse=True)


def _binding_value(
    binding: Mapping[str, Any],
    features: Sequence[dict[str, Any]],
    unit: str,
    dimensions: Sequence[dict[str, Any]] = (),
    excluded_candidate_ids: set[tuple[int, str]] | None = None,
) -> tuple[float | None, dict[str, Any] | None]:
    excluded_candidate_ids = excluded_candidate_ids or set()
    dimension_value = binding.get("dimension_value")
    if dimension_value is not None:
        target = _number(dimension_value, "dimension_value")
        tolerance = _number(binding.get("dimension_match_tolerance", 0.02), "dimension_match_tolerance")

        def candidate_id(dimension: dict[str, Any]) -> tuple[int, str]:
            return (id(dimension), "dimension")

        def dimension_nominal(dimension: dict[str, Any]) -> float:
            value = dimension["nominal"]
            value_type = str(binding.get("value_type") or "length")
            if value_type == "length":
                return float(_to_mm(value, str(dimension.get("unit") or dimension.get("source_unit") or unit)))
            return _number(value, "dimension nominal")

        candidates = [
            dimension for dimension in dimensions
            if candidate_id(dimension) not in excluded_candidate_ids
            if dimension.get("nominal") is not None
            and abs(dimension_nominal(dimension) - target) <= tolerance
            and (
                not binding.get("dimension_class")
                or dimension.get("cls") == binding["dimension_class"]
                or (
                    binding["dimension_class"] == "linear_dim"
                    and dimension.get("cls") in {"diameter_dim", "chamfer_dim"}
                )
            )
            and (
                not binding.get("view_type")
                or dimension.get("view_type") == binding["view_type"]
            )
            and (
                binding.get("dimension_qty") is None
                or int(dimension.get("qty") or 1) == int(binding["dimension_qty"])
            )
        ]
        if not candidates:
            return None, None

        def convert_dimension(dimension: dict[str, Any]) -> float:
            value = dimension["nominal"]
            value_type = str(binding.get("value_type") or "length")
            if value_type == "count":
                converted = _number(value, "dimension nominal")
                if not converted.is_integer():
                    raise ValueError("Pattern dimension count bindings must use whole-number dimensions.")
                return converted
            if value_type == "angle":
                return _number(value, "dimension nominal")
            if value_type != "length":
                raise ValueError(f"Unsupported pattern binding value type {value_type!r}.")
            return float(_to_mm(value, str(dimension.get("unit") or dimension.get("source_unit") or unit)))

        selector = str(binding.get("selector") or "first")
        if selector in {"largest", "smallest"}:
            candidates.sort(key=convert_dimension, reverse=selector == "largest")
        elif selector != "first":
            raise ValueError(f"Unsupported pattern binding selector {selector!r}.")
        return convert_dimension(candidates[0]), candidates[0]

    feature_type = str(binding.get("feature_type") or "")
    field = str(binding.get("field") or "")
    value_type = str(binding.get("value_type") or "length")
    candidates = [
        feature for feature in features
        if (id(feature), field) not in excluded_candidate_ids
        if feature.get("type") == feature_type and feature.get(field) is not None
        and (
            not feature.get("estimated")
            or _number(feature.get("confidence") or 0.0, "feature confidence") >= _MIN_ESTIMATED_FEATURE_CONFIDENCE
        )
    ]
    if not candidates:
        return None, None

    def convert(feature: dict[str, Any]) -> float:
        value = feature[field]
        if value_type == "angle":
            return _number(value, field)
        if value_type == "count":
            converted = _number(value, field)
            if not converted.is_integer():
                raise ValueError(f"Pattern binding {feature_type}.{field} must be a whole-number count.")
            return converted
        if value_type != "length":
            raise ValueError(f"Unsupported pattern binding value type {value_type!r}.")
        return float(_to_mm(value, str(feature.get("unit") or unit)))

    selector = str(binding.get("selector") or "first")
    if selector in {"largest", "smallest"}:
        candidates.sort(key=convert, reverse=selector == "largest")
    elif selector != "first":
        raise ValueError(f"Unsupported pattern binding selector {selector!r}.")

    return convert(candidates[0]), candidates[0]


def _identity_matches(text: str, term: str) -> bool:
    term_norm = term.strip().lower()
    if not term_norm:
        return False
    if re.fullmatch(r"[a-z0-9]+", term_norm):
        return re.search(rf"(?<![a-z0-9]){re.escape(term_norm)}(?![a-z0-9])", text) is not None
    return term_norm in text


def _select_pattern(drawing_text: str, drawing_name: str | None = None) -> str | None:
    text = str(drawing_text or "").lower()
    identified = [
        (key, sum(1 for term in pattern.get("auto_match_terms") or [] if _identity_matches(text, term)))
        for key, pattern in PATTERNS.items()
    ]
    identified = [(key, score) for key, score in identified if score]
    if len(identified) == 1:
        return identified[0][0]
    if len(identified) > 1:
        return None

    if drawing_name:
        filename = re.sub(r"^\s*\d+\s*[._-]\s*", "", Path(drawing_name).stem.lower())
        compact_filename = re.sub(r"[^a-z0-9]", "", filename)
        filename_matches = {
            key
            for key, pattern in PATTERNS.items()
            for term in pattern.get("auto_match_terms") or []
            if re.fullmatch(r"[a-z0-9]+", str(term).strip().lower())
            and compact_filename.startswith(str(term).strip().lower())
        }
        if len(filename_matches) == 1:
            return next(iter(filename_matches))
        if len(filename_matches) > 1:
            return None

    keyword_scores = [
        (
            key,
            sum(2 for term in pattern.get("keywords") or [] if _identity_matches(text, str(term))),
        )
        for key, pattern in PATTERNS.items()
    ]
    keyword_scores.sort(key=lambda item: item[1], reverse=True)
    if not keyword_scores or keyword_scores[0][1] < 4:
        return None
    if len(keyword_scores) > 1 and keyword_scores[0][1] - keyword_scores[1][1] < 2:
        return None
    return keyword_scores[0][0]


def detect_pattern_key(drawing_text: str, drawing_name: str | None = None) -> str | None:
    """Return a unique high-confidence catalog match, otherwise None."""
    return _select_pattern(drawing_text, drawing_name)


def resolve_model_pattern(
    drawing_text: str,
    features: Sequence[dict[str, Any]],
    unit: str,
    dimensions: Sequence[dict[str, Any]] = (),
    drawing_name: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resolve catalog-declared feature bindings into a template's CAD parameters."""
    key = _select_pattern(drawing_text, drawing_name)
    if key is None:
        return None, []

    pattern = PATTERNS[key]
    template_values = {
        name: _number(value, name)
        for name, value in (pattern.get("params") or {}).items()
    }
    parameters = dict(template_values)
    sources = {name: "registered pattern template" for name in parameters}
    bindings = pattern.get("bindings") or {}
    unknown_parameters = set(bindings) - set(parameters)
    if unknown_parameters:
        raise ValueError(f"Pattern {key!r} binds unknown parameters: {', '.join(sorted(unknown_parameters))}.")

    warnings: list[str] = []
    derived_bindings: list[tuple[str, Mapping[str, Any]]] = []
    source_dimensions: dict[str, dict[str, Any]] = {}
    bound_candidates: dict[str, dict[str, Any]] = {}
    for name, binding in bindings.items():
        if binding.get("derive"):
            derived_bindings.append((name, binding))
            continue

        is_dimension_binding = binding.get("dimension_value") is not None
        if not is_dimension_binding and (not binding.get("feature_type") or not binding.get("field")):
            raise ValueError(
                f"Pattern binding for {name!r} in {key!r} needs feature_type/field, dimension_value, or derive."
            )
        excluded_candidate_ids: set[tuple[int, str]] = set()
        distinct_from = binding.get("distinct_from")
        if distinct_from is not None:
            if distinct_from not in bindings:
                raise ValueError(f"Pattern binding for {name!r} in {key!r} references unknown parameter {distinct_from!r}.")
            previous_candidate = bound_candidates.get(str(distinct_from))
            if previous_candidate is not None:
                previous_binding = bindings[str(distinct_from)]
                previous_key = (
                    "dimension"
                    if previous_binding.get("dimension_value") is not None
                    else str(previous_binding.get("field") or "")
                )
                excluded_candidate_ids.add((id(previous_candidate), previous_key))
        value, feature = _binding_value(
            binding,
            features,
            unit,
            dimensions,
            excluded_candidate_ids=excluded_candidate_ids,
        )
        if feature is None or value is None:
            _, previously_used = _binding_value(binding, features, unit, dimensions)
            candidate_field = "dimension" if is_dimension_binding else str(binding.get("field") or "")
            if previously_used is not None and (id(previously_used), candidate_field) in excluded_candidate_ids:
                warnings.append(
                    f"Pattern parameter {name!r} retained its template value because its matching drawing evidence was already bound to another parameter."
                )
            continue
        if value <= 0:
            warnings.append(
                f"Pattern parameter {name!r} was not updated from non-positive feature value {value:g}."
            )
            continue

        estimated_flag = binding.get("estimated_flag")
        is_estimated = bool(estimated_flag and feature.get(estimated_flag))
        if is_dimension_binding:
            source = f"drawing dimension {feature.get('text') or feature.get('nominal')}"
            source_dimensions[name] = {
                field: feature.get(field)
                for field in ("id", "view_id", "view_label", "view_type", "text", "unit", "nominal")
                if feature.get(field) is not None
            }
        else:
            source = f"drawing feature {binding['feature_type']}.{binding['field']}"
        if is_estimated:
            source = f"estimated {source}"
            warnings.append(f"Pattern parameter {name!r} comes from an estimated drawing feature; confirm it.")
        sources[name] = source
        parameters[name] = value
        bound_candidates[name] = feature

    for name, binding in derived_bindings:
        derive = binding["derive"]
        if derive == "sum_parameters":
            component_names = binding.get("parameters") or []
            if not component_names or any(component not in parameters for component in component_names):
                raise ValueError(f"Pattern {key!r} has an invalid parameter sum for {name!r}.")
            parameters[name] = sum(parameters[component] for component in component_names)
            source_prefix = (
                "sum of drawing dimensions"
                if all(
                    sources[component].startswith("drawing dimension")
                    for component in component_names
                )
                else "sum of pattern parameters"
            )
            sources[name] = source_prefix + ": " + ", ".join(component_names)
            continue
        if derive != "preserve_template_offset":
            raise ValueError(f"Pattern {key!r} has unsupported derivation {derive!r}.")
        base_name = str(binding.get("base_parameter") or "")
        if base_name not in parameters or base_name not in template_values:
            raise ValueError(f"Pattern {key!r} derives {name!r} from unknown base parameter {base_name!r}.")
        if sources[base_name] == "registered pattern template":
            continue
        value = parameters[base_name] - (template_values[base_name] - template_values[name])
        required_name = binding.get("must_exceed_parameter")
        if required_name is not None:
            if required_name not in parameters:
                raise ValueError(f"Pattern {key!r} references unknown parameter {required_name!r}.")
            if value <= parameters[required_name]:
                warnings.append(
                    f"Derived pattern parameter {name!r} is not larger than {required_name!r}; template value retained."
                )
                continue
        if value > 0:
            parameters[name] = value
            sources[name] = f"template offset applied to live {base_name}"

    missing_sources = [
        name for name, source in sources.items()
        if source == "registered pattern template"
    ]
    if missing_sources:
        warnings.append(
            f"Registered CAD pattern {pattern['name']!r} used template values for "
            f"{', '.join(missing_sources)} because matching drawing features were not identified; review before manufacture."
        )

    estimated_parameters = [
        name for name, source in sources.items()
        if source.startswith("estimated drawing feature")
    ]
    if "groove_depth" in estimated_parameters:
        warnings.append("The registered pulley pattern uses an estimated groove depth; confirm it before manufacture.")

    derived_parameters = [
        name for name, source in sources.items()
        if source.startswith("template offset applied")
    ]
    if derived_parameters:
        warnings.append(
            "Pattern parameters derived from template geometry rather than explicit dimensions: "
            + ", ".join(derived_parameters)
            + "."
        )

    result = {
        "key": key,
        "name": pattern.get("name") or key,
        "parameters": parameters,
        "parameter_sources": sources,
        "unit": "mm",
        "parameter_dimensions": source_dimensions,
    }
    if pattern.get("feature_overrides"):
        result["feature_overrides"] = pattern["feature_overrides"]
    return result, warnings


__all__ = [
    "PATTERNS",
    "build_pattern_workplane",
    "detect_pattern_key",
    "render_pattern_code",
    "resolve_model_pattern",
]
