"""The program that Blender runs (Blender 3.6 or newer).  It is kept as text: Blender has its own Python."""

SCRIPT = r'''
import json, math, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
look = job["material"]
data = np.load(job["mesh"])
pts, tris, normals = data["points"], data["triangles"], data["normals"]
low, high = pts.min(axis=0), pts.max(axis=0)
unit = 2.0 / float(np.linalg.norm(high - low))  # the part is made about 2 units big, whatever its size
pts = (pts - (low + high) / 2) * unit
low, high = pts.min(axis=0), pts.max(axis=0)

bpy.ops.wm.read_factory_settings(use_empty=True)  # never the user's own Blender settings
if not hasattr(bpy.types, "CyclesRenderSettings") and "cycles" not in bpy.context.preferences.addons:
    bpy.ops.preferences.addon_enable(module="cycles")
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene


def add(obj):
    scene.collection.objects.link(obj)
    return obj


mesh = bpy.data.meshes.new("part")
mesh.from_pydata(pts.tolist(), [], tris.tolist())
mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
if hasattr(mesh, "use_auto_smooth"):
    mesh.use_auto_smooth = True
mesh.normals_split_custom_set_from_vertices(normals.tolist())
part = add(bpy.data.objects.new("part", mesh))


class Nodes:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.tree.nodes.clear()
        self.bsdf = self.new("ShaderNodeBsdfPrincipled")
        out = self.new("ShaderNodeOutputMaterial")
        self.join(self.bsdf.outputs[0], out.inputs["Surface"])

    def new(self, kind, **props):
        n = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def join(self, a, b):
        self.tree.links.new(a, b)

    def set(self, value, *names):
        """The inputs have other names in older versions."""
        for n in names:
            if n in self.bsdf.inputs:
                self.bsdf.inputs[n].default_value = value
                return

    def math(self, op, a, b=None):
        n = self.new("ShaderNodeMath", operation=op)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.join(v, n.inputs[i])
        return n.outputs[0]


def place(n):
    """(distance from the axis, position along it, 1 on end faces)"""
    xyz = n.new("ShaderNodeSeparateXYZ")
    n.join(n.new("ShaderNodeTexCoord").outputs["Object"], xyz.inputs[0])
    x, y, z = xyz.outputs
    far = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x), n.math("MULTIPLY", y, y)))
    up = n.new("ShaderNodeSeparateXYZ")
    n.join(n.new("ShaderNodeTexCoord").outputs["Normal"], up.inputs[0])
    flat = n.math("GREATER_THAN", n.math("ABSOLUTE", up.outputs[2]), 0.5)
    return far, z, flat


def part_material():
    n = Nodes(look["name"])
    n.set((*look["color"], 1.0), "Base Color")
    n.set(look["metallic"], "Metallic")
    n.set(look["roughness"], "Roughness")
    if look["kind"] == "metal":
        far, z, flat = place(n)
        along = n.math("ADD", n.math("MULTIPLY", far, flat), n.math("MULTIPLY", z, n.math("SUBTRACT", 1.0, flat)))
        marks = n.new("ShaderNodeTexNoise", noise_dimensions="1D")  # the marks that turning leaves
        n.join(along, marks.inputs["W"])
        n.set(0.75 * look["roughness"], "Roughness")
        marks.inputs["Scale"].default_value = 170.0
        marks.inputs["Detail"].default_value = 6.0
        marks.inputs["Roughness"].default_value = 0.75
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = min(1.0, 3.0 * look["grooves"])
        bump.inputs["Distance"].default_value = 0.004
        n.join(marks.outputs[0], bump.inputs["Height"])
        edge = n.new("ShaderNodeBevel", samples=4)  # no real edge is perfectly sharp
        edge.inputs["Radius"].default_value = 0.006
        n.join(edge.outputs[0], bump.inputs["Normal"])
        n.join(bump.outputs[0], n.bsdf.inputs["Normal"])
        n.set(0.55, "Anisotropic")
        n.join(n.new("ShaderNodeTangent", direction_type="RADIAL", axis="Z").outputs[0], n.bsdf.inputs["Tangent"])
    elif look["kind"] == "wood":
        move = n.new("ShaderNodeMapping")
        move.inputs["Location"].default_value = (0.83, 0.41, 0.0)
        move.inputs["Scale"].default_value = (1.0, 1.0, 0.12)
        n.join(n.new("ShaderNodeTexCoord").outputs["Object"], move.inputs[0])
        rings = n.new("ShaderNodeTexWave", wave_type="RINGS", rings_direction="Z", wave_profile="SAW")
        rings.inputs["Scale"].default_value = 3.6
        rings.inputs["Distortion"].default_value = 3.0
        rings.inputs["Detail"].default_value = 3.0
        rings.inputs["Detail Scale"].default_value = 0.8
        n.join(move.outputs[0], rings.inputs["Vector"])
        thin = n.new("ShaderNodeMapping")
        thin.inputs["Scale"].default_value = (60.0, 60.0, 1.6)
        n.join(n.new("ShaderNodeTexCoord").outputs["Object"], thin.inputs[0])
        fibre = n.new("ShaderNodeTexNoise")  # the fibres run along the part
        fibre.inputs["Scale"].default_value = 1.6
        fibre.inputs["Detail"].default_value = 5.0
        n.join(thin.outputs[0], fibre.inputs["Vector"])
        year = n.math("MULTIPLY", rings.outputs["Fac"], rings.outputs["Fac"])
        grain = n.math("ADD", n.math("MULTIPLY", year, 0.62), n.math("SUBTRACT", fibre.outputs[0], 0.28))
        ramp = n.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*look["wood"][0], 1.0)
        ramp.color_ramp.elements[1].color = (*look["wood"][1], 1.0)
        n.join(grain, ramp.inputs[0])
        n.join(ramp.outputs[0], n.bsdf.inputs["Base Color"])
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.12
        bump.inputs["Distance"].default_value = 0.005
        n.join(grain, bump.inputs["Height"])
        n.join(bump.outputs[0], n.bsdf.inputs["Normal"])
    elif look["kind"] == "glass":
        n.set(1.0, "Transmission Weight", "Transmission")
        n.set(1.5, "IOR")
        n.set(0.0, "Roughness")
    return n.mat


mesh.materials.append(part_material())

# camera: the direction of the 3D view, moved back until the whole part is in the picture
back, up = Vector(job["direction"]).normalized(), Vector(job["up"]).normalized()
right = up.cross(back).normalized()
up = back.cross(right)
turn = Matrix((right, up, back)).transposed()
wide, tall = job["size"]
cam = bpy.data.cameras.new("camera")
cam.lens, cam.sensor_width, cam.sensor_fit = 85.0, 36.0, "HORIZONTAL"
tx = 18.0 / 85.0
ty = tx * tall / wide
v = pts @ np.array([right, up, back]).T
away = 2.0 / tx
for _ in range(20):  # the distance at which the part fills the picture, with the part in the middle
    seen = v[:, :2] / (away - v[:, 2:3])
    least, most = seen.min(axis=0), seen.max(axis=0)
    fills = max((most[0] - least[0]) / (2 * tx), (most[1] - least[1]) / (2 * ty))
    away *= 1 + 0.8 * (float(fills) / 0.80 - 1)
cam.shift_x, cam.shift_y = [float(m) / (2 * tx) for m in (least + most) / 2]
eye = add(bpy.data.objects.new("camera", cam))
eye.matrix_world = Matrix.Translation(back * away) @ turn.to_4x4()
cam.clip_end = 1000.0
scene.camera = eye

# the part lies on a table if the view looks down at it
axis = max(range(3), key=lambda i: abs(up[i]))
sign = 1.0 if up[axis] > 0 else -1.0
if back[axis] * sign > 0.08:
    floor = bpy.data.meshes.new("table")
    a, b = [i for i in range(3) if i != axis]
    height = float(low[axis]) if sign > 0 else float(high[axis])
    corners = []
    for p, q in ((-60, -60), (60, -60), (60, 60), (-60, 60)):
        c = [0.0, 0.0, 0.0]
        c[a], c[b], c[axis] = p, q, height - sign * 0.001
        corners.append(c)
    floor.from_pydata(corners, [], [(0, 1, 2, 3)])
    n = Nodes("table")
    n.set((0.62, 0.64, 0.67, 1.0), "Base Color")
    n.set(0.45, "Roughness")
    floor.materials.append(n.mat)
    add(bpy.data.objects.new("table", floor))


def lamp(x, y, z, w, h, power):
    """An area light at a place seen from the camera, aimed at the part."""
    light = bpy.data.lights.new("lamp", "AREA")
    light.shape, light.size, light.size_y, light.energy = "RECTANGLE", w, h, power
    at = right * x + up * y + back * z
    o = add(bpy.data.objects.new("lamp", light))
    o.location = at
    o.rotation_euler = (-at).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = False


lamp(-3.2, 2.6, 2.4, 2.4, 3.4, 230)  # large soft box
lamp(3.6, 1.4, 1.0, 0.5, 3.6, 150)  # strip light: the long highlight on a round part
lamp(0.4, 4.2, -1.4, 4.2, 1.6, 210)  # from behind and above: bright rim
world = bpy.data.worlds.new("room")
world.use_nodes = True
sky = world.node_tree.nodes["Background"]
sky.inputs[0].default_value, sky.inputs[1].default_value = (0.80, 0.85, 0.92, 1.0), 0.22
scene.world = world

scene.render.engine = "CYCLES"
c = scene.cycles
c.samples, c.use_denoising, c.use_adaptive_sampling = job["samples"], True, True
c.max_bounces, c.transmission_bounces = 12, 12
c.device = "CPU"
if job["gpu"]:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            c.device = "GPU"
            break
print("DRAWTO3D device", c.device, flush=True)
r = scene.render
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:  # older versions have other looks
    pass
r.resolution_x, r.resolution_y, r.resolution_percentage = wide, tall, 100
r.image_settings.file_format = "PNG"
r.filepath = job["picture"]
bpy.ops.render.render(write_still=True)
print("DRAWTO3D done", flush=True)
'''
