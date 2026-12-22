"""Draws the materials of ``core.materials`` in the 3D view.

Everything is computed here
(a small studio made of soft lights to reflect, wood grain in a shader), no picture files are needed.
"""

from __future__ import annotations

import numpy as np

from core.materials import DEFAULT, MATERIALS, RGB, Material, get  # noqa: F401  (used by the view)


def studio_picture(h: int = 256) -> np.ndarray:
    """Surroundings to reflect, as an (h, 2h, 3) panorama: a photo studio with soft boxes, strip lights and black flags.

    Metal has no colour of its own, it shows its surroundings: dark and bright places next to each other make it look real."""
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(2 * h) + 0.5) / (2 * h), indexing="ij")
    turn = 2 * np.pi * u
    room = 0.46 + 0.55 * np.clip((v - 0.25) / 0.75, 0, 1) ** 1.3  # darker floor, lighter ceiling (v = 1 is up)
    room *= 1.0 + 0.28 * np.sin(turn + 0.6) + 0.22 * np.sin(2 * turn + 2.1) + 0.10 * np.sin(5 * turn)

    def panel(u0, u1, v0, v1, power, soft=0.03):
        def edge(x, a, b):
            q = np.clip((x - a) / soft, 0, 1) * np.clip((b - x) / soft, 0, 1)
            return q * q * (3 - 2 * q)

        return power * edge(u, u0, u1) * edge(v, v0, v1)

    light = room + panel(0.04, 0.22, 0.42, 0.82, 2.3, 0.05) + panel(0.33, 0.40, 0.25, 0.88, 1.9)
    light += panel(0.53, 0.72, 0.48, 0.80, 2.0, 0.05) + panel(0.84, 0.89, 0.25, 0.88, 1.7) + panel(0.0, 1.0, 0.90, 1.02, 1.3)
    for at in (0.27, 0.47, 0.78, 0.945):  # black flags give the dark lines along a polished edge
        light *= 1 - 0.72 * np.exp(-(((u - at) / 0.016) ** 2))
    tint = np.stack([1.02 - 0.05 * v, np.ones_like(v), 0.97 + 0.06 * v], axis=2)  # warm floor, cool ceiling
    return (0.62 * light[..., None] * tint).astype(np.float32)


def studio_texture():
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    a = studio_picture()
    img = vtk.vtkImageData()
    img.SetDimensions(a.shape[1], a.shape[0], 1)
    img.GetPointData().SetScalars(numpy_to_vtk(a.reshape(-1, 3), deep=True))
    tex = vtk.vtkTexture()
    tex.SetInputDataObject(img)
    tex.SetColorModeToDirectScalars()
    tex.MipmapOn()
    tex.InterpolateOn()
    return tex


def shown_color(m: Material, color: RGB) -> np.ndarray:
    """0-255 colour for the renderer.  The realistic shading calculates with light, not with screen values."""
    if m.reflect is not None and tuple(color) == tuple(m.color):
        return np.round(255 * np.asarray(m.reflect)).astype(np.uint8)
    c = np.asarray(color, float)
    return np.round(255 * (c if m.plain else c**2.2)).astype(np.uint8)


def light_scene(plotter, material: Material, texture) -> None:
    """Switch the reflected studio on or off."""
    r = plotter.renderer
    for lamp in r.lights:  # with the studio on, the lamps only add highlights
        lamp.SetIntensity(_lamp(lamp) * (1.0 if material.plain else 0.45))
    if material.plain:
        r.UseImageBasedLightingOff()
        r.SetEnvironmentTexture(None)
    else:
        r.SetEnvironmentUp(1, 0, 0)  # the view stands on the X axis
        r.SetEnvironmentRight(0, 0, 1)
        r.SetEnvironmentTexture(texture, False)
        r.UseImageBasedLightingOn()
    if material.opacity < 1:
        plotter.enable_depth_peeling(6)
    else:
        plotter.disable_depth_peeling()


def _lamp(lamp) -> float:
    """Brightness the lamp had at first."""
    if not hasattr(lamp, "_drawto3d_full"):
        object.__setattr__(lamp, "_drawto3d_full", lamp.GetIntensity())
    return lamp._drawto3d_full


def mesh_options(m: Material) -> dict:
    """Arguments for ``Plotter.add_mesh``."""
    if m.plain:
        return dict(specular=0.15, ambient=0.38, diffuse=0.7)
    return dict(pbr=True, metallic=m.metallic, roughness=m.roughness, opacity=m.opacity)


def grain_shader(m: Material, size: float) -> str:
    """GLSL that colours a point by where it lies in the trunk: growth rings, fibres, slow variation.
    Only white areas are coloured, so the cut faces keep their own colour."""
    a, b = (", ".join(f"{c:.4f}" for c in col) for col in m.wood)
    return f"""
  if (min(diffuseColor.r, min(diffuseColor.g, diffuseColor.b)) > 0.98) {{
    vec3 q = grainMC / {size:.6f};
    vec3 p = q + vec3(0.83 + 0.10 * q.z, 0.41 - 0.06 * q.z, 0.0);
    float wob = grainNoise(vec3(p.xy * 2.2, p.z * 0.7)) - 0.5;
    float ring = fract(length(p.xy) * 9.0 + 1.5 * wob);
    float late = smoothstep(0.30, 0.92, ring) * (1.0 - smoothstep(0.92, 1.0, ring));
    float fibre = grainNoise(vec3(p.xy * 85.0, p.z * 3.5));
    float slow = grainNoise(vec3(p.xy * 1.6, p.z * 0.9) + 7.0);
    vec3 c = mix(vec3({a}), vec3({b}), clamp(0.80 * late + 0.22 * (fibre - 0.5), 0.0, 1.0));
    diffuseColor = pow(c * (0.80 + 0.22 * fibre + 0.20 * slow), vec3(2.2));
  }}
"""


_NOISE = """
in vec3 grainMC;
float grainHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float grainNoise(vec3 x) {
  vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(grainHash(i), grainHash(i + vec3(1,0,0)), f.x),
                 mix(grainHash(i + vec3(0,1,0)), grainHash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(grainHash(i + vec3(0,0,1)), grainHash(i + vec3(1,0,1)), f.x),
                 mix(grainHash(i + vec3(0,1,1)), grainHash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
"""


_MARKS = """
in vec3 grainMC;
in vec3 partX;
in vec3 partY;
in vec3 partZ;
float markHash(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float markNoise(float x) {
  float i = floor(x); float f = fract(x);
  return mix(markHash(i), markHash(i + 1.0), f * f * (3.0 - 2.0 * f)); }
float marks(float s) {  // marks finer than the picture fade out, so that nothing flickers when the part turns
  float sum = 0.0;
  float f = 95.0; float a = 0.30;
  for (int i = 0; i < 4; i++) {
    float w = fwidth(s * f);
    sum += a * (markNoise(s * f + 17.0 * float(i)) - 0.5) * (1.0 - smoothstep(0.35, 0.9, w));
    f *= 1.9; a *= 1.15;
  }
  return 2.0 * sum;
}
"""


def groove_shader(m: Material, size: float) -> str:
    """GLSL that tilts the surface as turning on a lathe does: rings on the faces, fine threads along the outside."""
    return f"""
  {{
    float far = max(length(grainMC.xy), 1e-6);
    vec3 outward = normalize(grainMC.x * partX + grainMC.y * partY);
    vec3 axis = normalize(partZ);
    vec3 n0 = normalVCVSOutput;
    vec3 around = cross(axis, outward);
    vec3 across = cross(around, n0);
    if (length(across) > 0.2) {{
      across = normalize(across);
      float s = abs(dot(n0, axis)) > 0.5 ? far : grainMC.z;
      normalVCVSOutput = normalize(n0 + {m.grooves:.4f} * marks(s / {size:.6f}) * across);
    }}
  }}
"""


def add_grain(actor, mesh, m: Material, size: float) -> None:
    """Wood grain, or the marks that turning leaves on metal."""
    if m.wood is None and not m.grooves:
        return
    import vtk

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    mapper.SetScalarModeToUseCellFieldData()
    mapper.SelectColorArray("rgb")
    mapper.SetColorModeToDirectScalars()
    mapper.SetVBOShiftScaleMethod(0)  # the shader needs true model coordinates
    vtk.vtkActor.SetMapper(actor, mapper)
    sp = actor.GetShaderProperty()
    metal = m.wood is None
    out = "out vec3 grainMC;\n" + ("out vec3 partX;\nout vec3 partY;\nout vec3 partZ;\n" if metal else "")
    turn = "  partX = normalMatrix[0]; partY = normalMatrix[1]; partZ = normalMatrix[2];\n" if metal else ""
    sp.AddVertexShaderReplacement("//VTK::PositionVC::Dec", True, "//VTK::PositionVC::Dec\n" + out, False)
    sp.AddVertexShaderReplacement(
        "//VTK::PositionVC::Impl", True, "//VTK::PositionVC::Impl\n  grainMC = vertexMC.xyz;\n" + turn, False
    )
    sp.AddFragmentShaderReplacement("//VTK::Color::Dec", True, "//VTK::Color::Dec\n" + (_MARKS if metal else _NOISE), False)
    if metal:
        sp.AddFragmentShaderReplacement("//VTK::Normal::Impl", True, "//VTK::Normal::Impl\n" + groove_shader(m, size), False)
    else:
        sp.AddFragmentShaderReplacement("//VTK::Color::Impl", True, "//VTK::Color::Impl\n" + grain_shader(m, size), False)
