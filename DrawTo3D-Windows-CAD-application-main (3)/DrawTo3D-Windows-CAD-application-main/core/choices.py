"""Values the drawing leaves open: what to ask, what to suggest, and the answers.

A tolerance allows a range of sizes.  ``questions`` lists every dimension that drives the model and
has such a range (or is unclear), with the value the sheet itself supports best: the printed value,
the middle of two limits, or the stated MIN / MAX.  The sheet does not say which size suits a fit or
a process, so no suggestion claims to.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from core.chain import Chain, ChainConflict
from core.models.dimension import DimKind

log = logging.getLogger(__name__)
MEASURED = "measured on the drawing"  # how a size starts that was taken from the outline
EPS = 1e-9
CLEARLY_OFF = 0.25  # mm between a radius/chamfer callout and its drawn size


class ValueNotAllowed(ValueError):
    """A chosen value the drawing does not allow."""


@dataclass
class Question:
    key: str
    text: str  # as printed, Ø added where the sheet draws it as a symbol
    kind: str
    lower: float | None  # None = open
    upper: float | None
    suggested: float
    why: str
    must_confirm: bool = False
    options: list[tuple[str, float]] = field(default_factory=list)  # quick choices
    measured: float | None = None  # taken from the outline because the sheet could not be read

    @property
    def allowed(self) -> str:
        if self.lower is None and self.upper is None:
            return "no tolerance printed"
        if self.upper is None:
            return f"{num(self.lower)} or more"
        if self.lower is None:
            return f"{num(self.upper)} or less"
        if num(self.lower) == num(self.upper):
            return f"only {num(self.lower)}"
        return f"{num(self.lower)} – {num(self.upper)}"

    def problem(self, value: float) -> str | None:
        """Why this value cannot be used, or None."""
        return range_problem(value, self.lower, self.upper)


def num(v: float) -> str:
    return f"{round(v, 6):.10g}"


def range_problem(value: float, lower: float | None, upper: float | None) -> str | None:
    if not math.isfinite(value) or value <= 0:
        return "enter a number greater than 0"
    if lower is not None and value < lower - EPS:
        return f"{num(value)} is below the smallest allowed size, {num(lower)}"
    if upper is not None and value > upper + EPS:
        return f"{num(value)} is above the largest allowed size, {num(upper)}"
    return None


def parse_value(text: str) -> float:
    """A typed number; decimal comma or point.  Raises ValueError."""
    t = text.strip().lstrip("ØøRr⌀").strip()
    if t.count(",") == 1 and "." not in t:
        t = t.replace(",", ".")
    return float(t)


def allowed_range(pd) -> tuple[float | None, float | None]:
    """Absolute limits of a parsed dimension; None on a side the sheet leaves open."""
    if pd.unclear:  # the number itself may be misread: the user may correct it to anything
        return None, None
    if pd.lower is not None and pd.upper is not None:
        return pd.lower, pd.upper
    return (pd.value if pd.limit_kind == "MIN" else None, pd.value if pd.limit_kind == "MAX" else None)


def keys_of(dims) -> list[str]:
    """A stable name for each dimension: its text, numbered when the sheet repeats it."""
    seen: dict[str, int] = {}
    out = []
    for d in dims:
        base = f"{d.parsed.kind.value}|{d.raw}"
        seen[base] = seen.get(base, 0) + 1
        out.append(f"{base}|{seen[base]}")
    return out


def apply_values(dims, values: dict[str, float] | None) -> None:
    """Attach the chosen values to the dimensions; refuse any the sheet does not allow."""
    for key, d in zip(keys_of(dims), dims, strict=True):
        v = (values or {}).get(key)
        if v is None:
            continue
        why = range_problem(float(v), *allowed_range(d.parsed))
        if why:
            raise ValueNotAllowed(f"{d.raw}: {why}.")
        pd = d.parsed
        pd.chosen = float(v)
        if pd.unclear and pd.lower is not None and not pd.lower - EPS <= pd.chosen <= (pd.upper or 0) + EPS:
            pd.lower = pd.upper = None  # the reader was wrong, so its limits are too
            pd.is_limit_pair = False


def chain_limits(pd) -> tuple[float | None, float | None]:
    """Like allowed_range, but a size printed without any tolerance stays as printed."""
    if pd.unclear and pd.lower is not None and pd.upper is not None:
        return pd.lower, pd.upper
    lo, hi = allowed_range(pd)
    return (pd.value, pd.value) if lo is None and hi is None else (lo, hi)


def fit_chain(chain: Chain, dims) -> dict[int, str]:
    """Move unfixed widths inside their limits so that all widths add up.  Returns what was moved, in
    words.  A conflict with the user's sizes is refused; a sheet that contradicts itself is left to
    the solver and shows up in the check."""
    base = {k: dims[k].parsed.value for k in chain.dims}
    limits = {k: chain_limits(dims[k].parsed) for k in chain.dims}
    fixed = {k: dims[k].parsed.chosen for k in chain.dims if dims[k].parsed.chosen is not None}
    try:
        fitted = chain.fit(base, limits, fixed)
    except ChainConflict as exc:
        if not fixed:
            return {}
        k = next(iter(sorted(set(fixed) & set(exc.linked), key=lambda m: -abs(fixed[m] - base[m]))), next(iter(fixed)))
        raise ValueNotAllowed(conflict_text(chain, k, base, limits, fixed, lambda m: dims[m].raw)) from exc
    out = {}
    for k, v in fitted.items():
        if k not in fixed and abs(v - base[k]) > 1e-6:
            dims[k].parsed.adjusted = v
            out[k] = f"{dims[k].raw}: built at {num(v)} instead of {num(base[k])} so that the widths add up."
    return out


def conflict_text(chain: Chain, k: int, base, limits, fixed, name) -> str:
    others = " and ".join(name(m) for m in chain.linked(k))
    text = f"{name(k)}: {num(fixed[k])} does not add up with {others}"
    reach = chain.reach(k, base, limits, fixed)
    if reach is None:
        return text + ", whatever its size"
    return text + f"; {Question('', '', '', *_open(reach), 0, '').allowed} would fit"


def _open(r: tuple[float, float]) -> tuple[float | None, float | None]:
    return (r[0] if math.isfinite(r[0]) else None, r[1] if math.isfinite(r[1]) else None)


class OpenSizes(list):
    """The questions of one drawing plus the widths that have to add up."""

    def __init__(self, items: list[Question], section=None) -> None:
        super().__init__(items)
        self.section = section
        self.chain: Chain | None = getattr(section, "chain", None)
        self._key, self._limits, self._value, self._name = {}, {}, {}, {}
        if self.chain:
            keys = keys_of(section.dims)
            for k in self.chain.dims:
                d = section.dims[k]
                self._key[k], self._limits[k], self._name[k] = keys[k], chain_limits(d.parsed), d.raw
                self._value[k] = d.parsed.value

    def fit(self, base: dict[str, float], fixed: dict[str, float], last: str | None = None) -> dict[str, float]:
        """``base`` with the sizes that must follow the ``fixed`` ones moved.  ``last`` is the size to
        blame when nothing fits.  Raises ValueNotAllowed."""
        if not self.chain or not self.chain.closed:
            return {**base, **fixed}
        b = {k: base.get(key, self._value[k]) for k, key in self._key.items()}
        f = {k: fixed[key] for k, key in self._key.items() if key in fixed}
        try:
            got = self.chain.fit(b, self._limits, f)
        except ChainConflict as exc:
            inside = [k for k in f if k in exc.linked]
            k = next((k for k in inside if self._key[k] == last), inside[0] if inside else None)
            if k is None:
                raise ValueNotAllowed("the widths on this drawing do not add up inside their limits") from exc
            raise ValueNotAllowed(conflict_text(self.chain, k, b, self._limits, f, self._name.get)) from exc
        keys = {q.key for q in self}
        return {**base, **fixed, **{self._key[k]: v for k, v in got.items() if self._key[k] in keys}}


def questions(section) -> OpenSizes:
    """Dimensions of a SectionResult whose size is the user's choice, unclear ones first."""
    from core.annotations import printed_text

    keys = keys_of(section.dims)
    out = []
    for k in sorted(
        {
            a.index
            for a in [*section.annotations, *(section.bore.annotations if getattr(section, "bore", None) else [])]
            if not a.reference and a.index >= 0
        }
    ):
        d = section.dims[k]
        pd = d.parsed
        lo, hi = allowed_range(pd)
        drawn = section.drawn.get(k)
        corner = pd.kind in (DimKind.RADIUS, DimKind.CHAMFER)
        mismatch = corner and drawn is not None and abs(drawn - pd.value) > CLEARLY_OFF
        if lo is None and hi is None and not mismatch and not pd.unclear:
            continue
        if lo is not None and hi is not None and hi - lo < EPS:
            continue
        if pd.limit_kind:
            why, name = {"MIN": ("Smallest size the note allows", "Minimum"), "MAX": ("Largest size the note allows", "Maximum")}[
                pd.limit_kind
            ]
            opts = [(name, pd.value)]
        elif lo is None:
            why, opts = "Printed on the sheet", [("Printed", pd.value)]
        else:
            why = "Middle of the two limits" if pd.is_limit_pair else "Printed on the sheet"
            if not pd.is_limit_pair and abs(pd.value - (lo + hi) / 2) < 1e-7:
                opts = [("Printed", pd.value), ("Lowest", lo), ("Highest", hi)]
            elif pd.is_limit_pair:
                opts = [("Middle", pd.value), ("Lowest", lo), ("Highest", hi)]
            else:
                opts = [("Printed", pd.value), ("Lowest", lo), ("Middle", (lo + hi) / 2), ("Highest", hi)]
        if drawn is not None and abs(drawn - pd.value) > 0.01:
            size = round(drawn, 2)
            outside = range_problem(size, lo, hi)
            why += f"; drawn as {size:.2f}" + (", outside the limits" if outside else "")
            if not outside and all(abs(size - v) > 1e-6 for _, v in opts):
                opts.append(("As drawn", size))
        if pd.unclear:
            why = f"Hard to read on the scan ({pd.unclear}). Compare with the sheet"
        size = re.match(rf"{MEASURED} as ([\d.]+)", pd.unclear or "")
        if size:
            why = pd.unclear[0].upper() + pd.unclear[1:]
            opts = [(n if n != "Printed" else "Suggested", v) for n, v in opts]
        out.append(
            Question(
                key=keys[k],
                text=printed_text(d.raw, pd.kind.value, pd.value, False),
                kind=pd.kind.value,
                lower=lo,
                upper=hi,
                suggested=pd.value,
                why=why,
                must_confirm=bool(pd.limit_kind) or bool(mismatch) or bool(pd.unclear),
                options=opts,
                measured=float(size.group(1)) if size else None,
            )
        )
    return OpenSizes(sorted(out, key=lambda q: not q.must_confirm), section)  # stable: sheet order within each part


def propose(document, progress=lambda p: None, cancelled=lambda: False) -> OpenSizes:
    """Read a loaded drawing up to the point where its sizes are known, without building anything."""
    from core.pipeline import read_section

    progress(20)
    out = questions(read_section(document))
    if cancelled():
        raise RuntimeError("Cancelled")
    progress(100)
    return out


# ----------------------------------------------------------------------------- remembered answers
def _store_file() -> Path:
    from core.logging_setup import app_data_dir

    return app_data_dir() / "chosen_values.json"


def _drawing_id(path: str | Path) -> str:
    """Identifies the file by its content: an edited drawing starts fresh, a moved one does not."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_store(file: Path) -> dict:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("Remembered values could not be read; starting fresh.")
        return {}


def remembered(path: str | Path, file: Path | None = None) -> dict[str, float]:
    """Values chosen for this drawing before ({} when there are none)."""
    try:
        got = _read_store(file or _store_file()).get(_drawing_id(path), {})
        return {str(k): float(v) for k, v in got.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def remember(path: str | Path, values: dict[str, float], file: Path | None = None) -> None:
    file = file or _store_file()
    data = _read_store(file)
    data[_drawing_id(path)] = values
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, file)
