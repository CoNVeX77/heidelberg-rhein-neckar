"""Blender-Helfer für paket78.py. Ein gemeinsames Fernmodell mit UVs aus dem Original."""
import sys
from pathlib import Path
import bpy
import bmesh
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kn5_merge

src, dst = sys.argv[sys.argv.index("--") + 1:]
parts = [m for m in kn5_merge.parse(Path(src).read_bytes())[2] if m["name"].startswith("lm_michaelskloster_")]
xyz = np.vstack([m["v"][:, :3] for m in parts])
origin = xyz.mean(axis=0, dtype=np.float64)
uv = np.vstack([m["v"][:, 6:8] for m in parts])
offset = np.cumsum([0] + [len(m["v"]) for m in parts])
faces = np.vstack([m["i"].astype(int) + o for m, o in zip(parts, offset)])
mesh = bpy.data.meshes.new("Kloster")
mesh.from_pydata((xyz-origin).tolist(), [], faces.tolist())
layer = mesh.uv_layers.new()
layer.data.foreach_set("uv", uv[faces.ravel()].ravel())
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.00015)
bm.to_mesh(mesh)
bm.free()
ob = bpy.data.objects.new("Fern", mesh)
bpy.context.scene.collection.objects.link(ob)
dec = ob.modifiers.new("Fernstufe", "DECIMATE")
dec.ratio = .10
dec.use_collapse_triangulate = True
evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
m = evaluated.to_mesh()
m.calc_loop_triangles()
verts = np.array([v.co for v in m.vertices]) + origin
normals = np.array([v.normal for v in m.vertices])
idx = np.array([l.vertex_index for l in m.loops])
uv = np.array([l.uv for l in m.uv_layers.active.data])
tri = np.array([f.loops for f in m.loop_triangles])
vb = np.c_[verts[idx], normals[idx], uv, np.tile([1., 0., 0.], (len(idx), 1))].astype("f4")
vb, remap = np.unique(vb, axis=0, return_inverse=True)
tri = remap.ravel()[tri]
assert len(vb) < 65000 and len(tri) < 35000 and np.isfinite(vb).all()
assert np.abs(vb[:, :3].min(0)-xyz.min(0)).max() < 1 and np.abs(vb[:, :3].max(0)-xyz.max(0)).max() < 1
np.savez(dst, v=vb, i=tri.astype("u2"))
print("Kloster", len(faces), "->", len(tri), "Dreiecke,", len(vb), "Ecken")

