"""Lokales Probemodell für den Feldrand. Erfordert build/paket10/felder.geojson und Messroute."""
import io
import json
import struct
from pathlib import Path
import numpy as np
import shapely as sh
from PIL import Image
from pyproj import Transformer
import geo
import kn5
import kn5_read
import paket10 as p
from dds import dds_bc1
import config
from config import ORIGIN_E, ORIGIN_N

TRACK = config.AC_ROOT / "content" / "tracks" / config.TRACK_NAME

W = Path("build/paket10")
OUT = W / "feldprobe"
BLOCK = "block_473_5470.kn5"


def upgrade():
    src = (TRACK / BLOCK).read_bytes()
    entries, end = p.textures(src)
    out = bytearray(src)
    changed = {}
    for name, pos, size in reversed(entries):
        if name not in ("dop_473_5470.dds", "dop_473_5471.dds"):
            continue
        _, e, n = name[:-4].split("_")
        im = geo.dop_tile(int(e), int(n), 2048)
        assert size == 699192 and im.size == (2048, 2048)
        data = dds_bc1(im)
        assert len(data) == 2796344
        with Image.open(io.BytesIO(data)) as decoded:
            decoded.load()
            assert decoded.size == im.size
        out[pos-4:pos+size] = struct.pack("<I", len(data)) + data
        changed[name] = p.digest(data)
    assert len(changed) == 2
    path = OUT / BLOCK
    path.write_bytes(out)
    new = path.read_bytes()
    items, tail = p.textures(new)
    assert src[end:] == new[tail:]
    for (a, x, n), (b, y, m) in zip(entries, items, strict=True):
        assert a == b and p.digest(new[y:y+m]) == changed.get(a, p.digest(src[x:x+n]))
    print("Boden", len(new)-len(src), "Byte zusätzlich")
    return dict(block=BLOCK, before=p.digest(src), after=p.digest(new), textures=changed)


def surface(meshes, prefix, clip):
    parts = []
    for m in meshes:
        if not m["name"].startswith(prefix):
            continue
        pts = m["v"][:, :3].astype(float)
        pts[:, 0] += ORIGIN_E
        pts[:, 2] = ORIGIN_N - pts[:, 2]
        tri = pts[m["i"]]
        polys = sh.polygons(tri[:, :, [0, 2]])
        use = sh.intersects(polys, clip) & (sh.area(polys) > .001)
        parts.append(tri[use])
    return np.concatenate(parts)


def verge(meshes):
    data = json.loads((W / "felder.geojson").read_text())
    project = Transformer.from_crs(4326, 25832, always_xy=True).transform
    fields = sh.union_all([sh.transform(sh.geometry.shape(f["geometry"]), project,
                                        interleaved=False) for f in data["features"]])
    _, _, x, z, *_ = np.loadtxt("build/paket9/online/online1/run1.csv", delimiter=";").T
    line = sh.LineString(np.column_stack([ORIGIN_E+x, ORIGIN_N-z])).simplify(.35)
    near = fields.buffer(18).intersection(line.buffer(16)).intersection(
        sh.box(473001, 5470001, 473999, 5471999))
    pavement = surface(meshes, "1ROAD", near.buffer(6))
    road = sh.union_all(sh.polygons(pavement[:, :, [0, 2]]))
    base = surface(meshes, "1GRASS", near)
    # Nur oberhalb bestehender Grasdreiecke. Abstand vom Straßen- und Gehwegrand.
    edge = near.intersection(road.buffer(4.5)).difference(road.buffer(.65))
    edge = edge.difference(fields.buffer(.25)).buffer(-.42).buffer(.42).simplify(.08)
    assert edge.area > 20
    parts = []
    for tri in base:
        uv = tri[:, [0, 2]]
        piece = sh.Polygon(uv).intersection(edge)
        if piece.area < .005:
            continue
        slope = np.linalg.solve(uv[1:]-uv[0], tri[1:, 1]-tri[0, 1])
        if np.linalg.norm(slope) > .55:
            continue
        for g in sh.get_parts(piece):
            if g.area < .005:
                continue
            for face in sh.get_parts(sh.constrained_delaunay_triangles(g.segmentize(1.6))):
                a = np.array(face.exterior.coords[:3])
                if face.area < .001:
                    continue
                center = a.mean(axis=0)
                # Nur breite Flächen ohne innere Stützpunkte brauchen eine Wölbung.
                fan = (face.area > .45 and sh.distance(sh.points(a), edge.boundary).max() < .35)
                for j in range(3 if fan else 1):
                    v = np.stack((a[j], a[(j+1)%3], center)) if fan else a
                    heights = tri[0, 1] + (v-uv[0]) @ slope
                    parts.append(np.column_stack((v[:, 0]-ORIGIN_E, heights, ORIGIN_N-v[:, 1])))
    tris = np.stack(parts)
    verts, inverse = np.unique(tris.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    pts = sh.points(verts[:, 0]+ORIGIN_E, ORIGIN_N-verts[:, 2])
    d = sh.distance(pts, road)
    assert d.min() > .4
    # Relief außen absenken, zur Mitte mit zwei unterschiedlichen Wellen anheben.
    weight = np.minimum(1, sh.distance(pts, edge.boundary)/.75)
    wave = .065 + .025*np.sin(verts[:, 0]*.63) + .015*np.sin(verts[:, 2]*1.67)
    verts[:, 1] += .012 + wave*weight
    a, b, c = verts[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    good = np.abs(normals[:, 1]) > .0001
    faces[normals[:, 1] < 0] = faces[normals[:, 1] < 0, ::-1]
    faces = faces[good]
    # Prüfe die ganze projizierte Fläche inklusive der Kanten.
    world = verts[faces][:, :, [0, 2]]*[1, -1]+[ORIGIN_E, ORIGIN_N]
    footprint = sh.union_all(sh.polygons(world))
    print(footprint.distance(road), footprint.distance(fields))
    assert footprint.distance(road) > .4 and not footprint.intersects(fields)
    assert abs(footprint.area - np.abs(normals[good, 1]).sum()/2) < .1
    print("Mindestabstand Fläche", footprint.distance(road))
    file = OUT / "p10_feldsaum.kn5"
    k = kn5.KN5("P10_Feldsaum")
    tex = dict(kn5_read.read(TRACK / "nordschleife_gelaende.kn5")[0])["ns_grass.dds"]
    k.add_texture("p10_wiese.dds", tex)
    k.add_material("p10_wiese", "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45,
                   "ksSpecular": 0., "ksSpecularEXP": 1.}, {"txDiffuse": "p10_wiese.dds"})
    k.add_mesh("P10_Feldrain", verts, faces, "p10_wiese", uv=verts[:, [0, 2]]/7.,
               lod_out=180., cast_shadows=False)
    k.write(file)
    _, _, check, _ = kn5_read.read(file)
    for m in check:
        assert not m["name"][0].isdigit() and not m["cast_shadows"]
        assert np.isfinite(m["v"]).all() and m["i"].max() < len(m["v"])
        a, b, c = m["v"][m["i"], :3].transpose(1, 0, 2)
        assert np.all(np.cross(b-a, c-a)[:, 1] > 0)
    print("Saum", len(faces), "Dreiecke", len(check), "Meshes", d.min(), "m Abstand")
    return dict(file=file.name, sha256=p.digest(file.read_bytes()), meshes=len(check),
                triangles=len(faces), distance=float(footprint.distance(road)), area=float(np.abs(normals[good, 1]).sum()/2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python ohne -O erforderlich")
    OUT.mkdir(exist_ok=True)
    info = upgrade()
    info["verge"] = verge(kn5_read.read(OUT / BLOCK)[2])
    (OUT / "probe.json").write_text(json.dumps(info, indent=2))
    print(info["verge"])
