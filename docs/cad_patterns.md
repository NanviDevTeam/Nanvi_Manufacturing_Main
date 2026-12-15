# Parametric CAD hole patterns

The drawing pipeline stores repeated holes as one `hole_pattern` feature. A
pattern can retain measured `positions` or describe a layout parametrically.
When a complete layout is present, the CAD builder regenerates positions from
its parameters; otherwise it uses the measured positions.

Supported `pattern_type` values:

| Layout | Required fields | Optional fields |
|---|---|---|
| `pcd` / `bolt_circle` | `hole_count`, `pcd_diameter` (or `bolt_circle_r`) | `center`, `start_angle` |
| `corners` | `spacing_x`, `spacing_y` | `center` |
| `grid` | `nx`, `ny`, `spacing_x`, `spacing_y` | `center` |
| `staggered` | `nx`, `spacing_x`, `spacing_y` | `center` |

Coordinates and pitches use the feature's drawing units. Layouts are centered
on `center`; if omitted, prismatic layouts use the base-block center and turned
layouts use the rotation axis. Explicit measured `positions` remain in the
part's drawing coordinate system. A staggered layout follows the two-row
arrangement: `nx` holes in the first row and `nx - 1` holes shifted by half a
pitch in the second row. Patterns are limited to 512 positions.

`shape` can be `round`, `square`, `slot`, `counterbore`, or `countersink`.
Slots use `slot_length` (or `slot_len`) and optional `angle`. Counterbores use
`counterbore_diameter` and `counterbore_depth`; countersinks use
`countersink_diameter` (or `outer_diameter`) and `countersink_angle` (or
`angle`). Blind patterns require `through: false` and a positive `depth`.
`at: "bottom"` or `at: "top"` selects the end for blind cuts; turned parts can
use `at: "auto"` to choose the end face that can contain the pattern.

Missing layout measurements are reported as review fields rather than being
sampled. This follows the useful pattern vocabulary in
[CadQuarry](https://github.com/jacobjennings/CadQuarry), but the drawing
pipeline uses deterministic measured feature data rather than CadQuarry's
randomized dataset generator.
