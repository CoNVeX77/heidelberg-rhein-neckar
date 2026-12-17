"""Blender-Headless-Vorschau der erzeugten KN5-Dateien.

blender -b --python render_preview.py -- out.png camX camY camZ targetX targetY targetZ  (AC-Koordinaten)
"""
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kn5_read import read  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
out = argv[0]
cam = [float(v) for v in argv[1:4]]
tgt = [float(v) for v in argv[4:7]]
files = argv[7:]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
tmp = Path(tempfile.mkdtemp())


def bl(p):  # AC -> Blender
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


for f in files:
    tex, mats, meshes, dummies = read(f)
    images = {}
    for name, data in tex:
        p = tmp / name
        p.write_bytes(data)
        images[name] = bpy.data.images.load(str(p))
    bmats = []
    for m in mats:
        bm = bpy.data.materials.new(Path(f).stem + m["name"])
        bm.use_nodes = True
        bm.use_backface_culling = True         # wie AC: nur Vorderseiten (sonst bleiben verkehrte Wände unbemerkt)
        bsdf = bm.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = 0.9
        t = m["tex"].get("txDiffuse")
        if t in images:
            n = bm.node_tree.nodes.new("ShaderNodeTexImage")
            n.image = images[t]
            bm.node_tree.links.new(n.outputs["Color"], bsdf.inputs["Base Color"])
        bmats.append(bm)
    for m in meshes:
        if not m['visible'] or not m['renderable']:
            continue  # unsichtbare Kollisionsobjekte nicht als Gebäude anzeigen
        if m["name"].startswith("far_"):      # Fernstufe (in AC erst ab 1,5 km sichtbar)
            continue
        v = m["v"]
        c = v[:, :3].mean(0)
        if np.hypot(c[0] - cam[0], c[2] - cam[2]) > 1600:   # weit weg: für Vorschau weglassen
            continue
        me = bpy.data.meshes.new(m["name"])
        me.from_pydata(bl(v[:, :3]).tolist(), [], m["i"].tolist())
        uv = me.uv_layers.new()
        loops = np.array([l.vertex_index for l in me.loops])
        uvs = v[loops, 6:8].copy()
        uvs[:, 1] = 1 - uvs[:, 1]
        uv.data.foreach_set("uv", uvs.ravel())
        me.materials.append(bmats[m["mat"]])
        ob = bpy.data.objects.new(m["name"], me)
        sc.collection.objects.link(ob)
    for name, mat in dummies:
        if name.startswith("AC_PIT"):
            pos = bl(mat[3:4, :3])[0]
            bpy.ops.mesh.primitive_cube_add(size=1, location=pos + np.array([0, 0, 0.75]))
            c = bpy.context.object
            c.scale = (2, 4.5, 1.5)
            fwd = bl(-mat[2:3, :3])[0]
            c.rotation_euler[2] = np.arctan2(-fwd[0], fwd[1])
            cm = bpy.data.materials.new("car")
            cm.diffuse_color = (1, 0, 0, 1)
            cm.use_nodes = True
            cm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0, 0, 1)
            c.data.materials.append(cm)

camd = bpy.data.cameras.new("cam")
camd.lens = 28
camd.clip_end = 20000
co = bpy.data.objects.new("cam", camd)
sc.collection.objects.link(co)
co.location = bl(np.array([cam]))[0]
d = bl(np.array([tgt]))[0] - co.location
co.rotation_mode = "QUATERNION"
from mathutils import Vector  # noqa: E402
co.rotation_quaternion = Vector(d).to_track_quat("-Z", "Y")
sc.camera = co
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 4
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (0.7, 0.2, 0.8)
sc.collection.objects.link(so)
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.6, 0.75, 0.95, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
sc.world = w
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y = 1600, 900
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("RENDER OK", out)
