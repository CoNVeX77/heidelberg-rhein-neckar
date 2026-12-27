"""Paket 10, landwirtschaftliche Sichtgeometrie auf dem realen Bodennetz.
Nach paket10_feld.py aus der Projektwurzel starten. Keine Änderung der Installation.
"""
import json
from pathlib import Path
import numpy as np
import shapely as sh
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
import kn5
import kn5_read
from dds import dds_bc1
from paket10 import digest
from paket10_feld import W, OUT, BLOCK, ORIGIN_E, ORIGIN_N, surface

ORIGIN = np.array([ORIGIN_E, ORIGIN_N])
CROPS = [
    ("Weizen", (133, 100, 46), .51, 18.0),
    ("Stoppeln", (111, 82, 51), .052, 12.0),
    ("Junggetreide", (61, 83, 31), .31, 16.0),
]


def fields():
    raw = json.loads((W / "felder.geojson").read_text())
    project = Transformer.from_crs(4326, 25832, always_xy=True).transform
    return [sh.transform(sh.geometry.shape(f["geometry"]), project, interleaved=False)
            for f in raw["features"]]


def grain_material(i):
    # Periodische Saatreihen, Doppelspur und Halmschatten im lokalen Koordinatensystem.
    _, palette, _, width = CROPS[i]
    n = 1024
    rng = np.random.default_rng(411+i)
    def noise(sigma):
        v = gaussian_filter(rng.standard_normal((n, n)), sigma, mode="wrap")
        return v/v.std()
    x = width * (np.arange(n)[None, :]+.5)/n
    y = (np.arange(n)[:, None]+.5)/n
    row = x + .012*noise((18, 8)) + .014*np.sin(2*np.pi*y)
    wave = np.cos(2*np.pi*round(width/.17)*row/width)
    wheel = np.abs(np.abs(x-width/2+.033*np.sin(2*np.pi*y))-1.02)
    rut = np.clip((.22-wheel+.018*noise((6, 2)))/.085, 0, 1)
    tone = 1 + .048*noise((45, 28)) + .064*noise((7, 2)) + .126*noise((1.1, .65))
    tone += .052*wave - .09*np.maximum(wave, 0)**5
    tone *= 1-rut*(.21 if i == 1 else .43)
    rgb = tone[..., None]*np.array(palette)
    return dds_bc1(Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')))


def add_material(k, name, data):
    k.add_texture(name+'.dds', data)
    ambient = .27 if name == "p10_bankett" else .45
    k.add_material(name, "ksPerPixel",
                   {"ksAmbient": ambient, "ksDiffuse": ambient, "ksSpecular": 0., "ksSpecularEXP": 1.},
                   {"txDiffuse": name+'.dds'})


def cut(terrain, bounds, step):
    parts = []
    polys = sh.polygons(terrain[:, :, [0, 2]])
    for idx in np.where(sh.intersects(polys, bounds))[0]:
        tri = terrain[idx]
        uv = tri[:, [0, 2]]
        slope = np.linalg.solve(uv[1:]-uv[0], tri[1:, 1]-tri[0, 1])
        if np.linalg.norm(slope) > .42:
            continue
        piece = polys[idx].intersection(bounds)
        for g in sh.get_parts(piece):
            if g.area < .004:
                continue
            for face in sh.get_parts(sh.constrained_delaunay_triangles(g.segmentize(step))):
                if face.area < .0005:
                    continue
                q = np.array(face.exterior.coords[:3])
                h = tri[0, 1]+(q-uv[0])@slope
                parts.append(np.column_stack((q[:, 0]-ORIGIN_E, h, ORIGIN_N-q[:, 1])))
    verts, inverse = np.unique(np.stack(parts).reshape(-1, 3).round(4), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    a, b, c = verts[faces].transpose(1, 0, 2)
    flip = np.cross(b-a, c-a)[:, 1] < 0
    faces[flip] = faces[flip, ::-1]
    xy = verts[:, [0, 2]]*[1, -1]+ORIGIN
    return verts, faces, xy


def basis(poly):
    a = np.array(poly.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(a, axis=0)
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis /= np.linalg.norm(axis)
    return np.column_stack(([axis[1], -axis[0]], axis))


def crop(k, terrain, roads, poly, i):
    cropname, _, height, width = CROPS[i]
    mat = 'p10_'+cropname.lower()
    add_material(k, mat, grain_material(i))
    clip = poly.difference(roads.buffer(7.5)).buffer(-.18).simplify(.08)
    v, f, xy = cut(terrain, clip, 5.)
    coord = (xy-np.array(poly.centroid.coords[0]))@basis(poly)
    uv = coord/[width, width*.76]+.5
    d = sh.distance(sh.points(xy), clip.boundary)
    x, y = coord.T
    growth = .95+.047*np.sin(x*.84+y*.44)+.058*np.sin(y*.97-x*.37)
    v[:, 1] += .035+height*growth*np.clip(d/1.3, 0, 1)
    k.add_mesh('P10_'+cropname, v, f, mat, uv=uv, lod_out=850., cast_shadows=False)
    area = sh.union_all(sh.polygons(xy[f]))
    assert area.distance(roads) >= 7.3
    return area


def bank(k, terrain, roads, fs):
    near = sh.union_all(fs).buffer(17).union(sh.box(473393, 5470330, 473435, 5470564))
    shoulder = roads.buffer(.49).difference(roads.buffer(.055)).intersection(near)
    shoulder = shoulder.simplify(.024)
    v, f, xy = cut(terrain, shoulder, 2.)
    d = sh.distance(sh.points(xy), roads)
    v[:, 1] += .014+.014*np.sin(np.pi*d/.55)
    name = 'p10_bankett'
    add_material(k, name, Path('data/import_assets/de2/gravel.dds').read_bytes())
    k.add_mesh("P10_Bankett", v, f, name, uv=v[:, [0, 2]]/2.5,
               lod_out=145., cast_shadows=False)
    mat = sh.union_all(sh.polygons(xy[f]))
    assert mat.distance(roads) > .015
    return mat


def blades(i):
    # Prozedurales Pflanzenmaterial. Jeder Halm hat eine eigene Neigung und Ährenhöhe.
    from zaeune import _dds_rgba_mips
    rng = np.random.default_rng(59+i)
    n = 512
    a = np.zeros((256, n, 4), dtype=np.uint8)
    base = np.array([(142, 106, 44), (61, 72, 33), (65, 87, 29)][i])
    for j in range(345):
        h = int(rng.uniform(100, 242))
        y = np.arange(h)
        t = y/h
        lean = rng.uniform(-38, 42) if i == 1 else rng.uniform(-19, 29)
        x = (rng.uniform(0, n)+lean*t**2+3*np.sin(t*5+j)).astype(int)
        col = base*rng.uniform(.69, 1.24)
        light = .51+.48*t+.31*(t > .81)
        if i == 1:
            light = .51+.48*t
        color = np.minimum(255, col*light[:, None])
        for offset in range(-3, 4):
            keep = ((t > .81) & (t < .986)) if abs(offset)>1 else (t < 1)
            if i == 1:
                keep = abs(offset) <= 2.8*(1-t**1.4)
            px = (x[keep]+offset)%n
            py = 255-y[keep]
            a[py, px, :3] = color[keep]
            a[py, px, 3] = 255
        # Halmblatt mit schmaler Spitze.
        leaf = (x[int(h*.43)] + rng.choice([-1, 1])*t*28).astype(int)%n
        line = 255-(h*(.43+.3*t-.13*t*t)).astype(int)
        a[line, leaf, :3] = col*.87
        a[line, leaf, 3] = 255
    return _dds_rgba_mips(a)


def fringe(k, i, clip, terrain, roads, radius):
    mat = "p10_aehren_"+str(i)
    rng = np.random.default_rng(78+i)
    # Kurze, beidseitige Streifen laufen entlang der wirklichen Feldkontur.
    poly = sh.polygons(terrain[:, :, [0, 2]])
    lookup = sh.STRtree(poly)
    verts, uvs, faces = [], [], []
    def height(pt):
        idx = lookup.nearest(sh.Point(pt))
        if poly[idx].distance(sh.Point(pt)) > .03:
            return None
        a, b, c = terrain[idx]
        co = np.linalg.solve(np.stack([(b-a)[[0,2]], (c-a)[[0,2]]]).T, pt-a[[0,2]])
        return a[1]+co[0]*(b[1]-a[1])+co[1]*(c[1]-a[1])
    buffered = clip.buffer(.16)
    sh.prepare(buffered)
    for level in ([.09, .66, 1.48, 2.67] if i!=1 else [.24, 1.31]):
        for g in sh.get_parts(clip.buffer(-level)):
            if g.area < 3:
                continue
            path = g.exterior
            for s in np.arange(0, path.length, 1.7):
                a, b = [np.array(path.interpolate(d).coords[0]) for d in (s, min(path.length,s+1.85))]
                if np.linalg.norm(b-a)<.33 or sh.Point(a).distance(roads)>radius:
                    continue
                a += rng.uniform(-.08,.08,2)
                b += rng.uniform(-.08,.08,2)
                if not buffered.covers(sh.LineString([a,b])):
                    continue
                ya, yb = height(a), height(b)
                if ya is None or yb is None or abs(ya-yb)>.4:
                    continue
                start = len(verts)
                off = rng.uniform(0, 1)
                for pt, h, u in [(a,ya,off),(b,yb,off+1)]:
                    x, n = pt-ORIGIN
                    tip = [.87, .28, .54][i]*rng.uniform(.79,1.12)
                    if i == 1:
                        tip *= .86+.26*np.sin(x*.88+n*.61)
                    verts.extend([(x,h-.025,-n),(x+.065,h+tip,-n+.016)])
                    uvs.extend([(u,.997),(u,.002)])
                for tri in [(0,1,2),(2,1,3)]:
                    faces.extend([[start+j for j in tri],[start+j for j in reversed(tri)]])
    assert faces
    k.add_texture(mat+'.dds', blades(i))
    k.add_material(mat, 'ksPerPixelAT',
                   {'ksAmbient':.52, 'ksDiffuse':.38, 'ksSpecular':0., 'ksAlphaRef':.45},
                   {'txDiffuse':mat+'.dds'}, alpha_tested=True)
    k.add_mesh('P10_Rand_'+str(i), np.array(verts), np.array(faces), mat, uv=np.array(uvs),
               normals=np.tile([0.,1.,0.],(len(verts),1)), lod_out=105., cast_shadows=False)


def green(k, terrain, roads, fs, grown):
    # Nur die mit dem Acker verbundenen Flächen. Kein Grün auf der anderen Straßenseite.
    areas = []
    for p, crop in zip(fs, grown, strict=True):
        border = p.buffer(5).union(p.buffer(9).intersection(roads.buffer(8)))
        if p.area > 25000:
            border = border.union(sh.box(473393, 5470330, 473435, 5470564))
        border = border.difference(roads.buffer(.48))
        for part in sh.get_parts(border):
            if part.intersects(crop):
                areas.append(part)
    zone = sh.union_all(areas).difference(sh.union_all(grown).buffer(-.14))
    zone = zone.simplify(.034)
    v, f, xy = cut(terrain, zone, 3.2)
    d = sh.distance(sh.points(xy),zone.boundary)
    x, y = xy.T
    v[:,1] += .017+np.minimum(1,d/.8)*(.066+.028*np.sin(.72*x+.37*y)+.018*np.sin(1.7*y))
    name = 'p10_rain'
    import config
    TRACK = config.AC_ROOT / "content" / "tracks" / config.TRACK_NAME
    tex = dict(kn5_read.read(TRACK / "nordschleife_gelaende.kn5")[0])["ns_grass.dds"]
    add_material(k, name, tex)
    uv = (xy-ORIGIN)/7. + np.stack([np.sin(y*.6),np.cos(x*.45)], axis=1)*.059
    k.add_mesh('P10_Rain', v, f, name, uv=uv, lod_out=360., cast_shadows=False)
    area = sh.union_all(sh.polygons(xy[f]))
    assert area.distance(roads) > .4
    return area


def main():
    if not __debug__:
        raise RuntimeError("Python ohne -O erforderlich")
    import config
    TRACK = config.AC_ROOT / "content" / "tracks" / config.TRACK_NAME
    stage = json.loads((OUT / 'probe.json').read_text())
    if (digest((TRACK / BLOCK).read_bytes()) != stage['before']
            or digest((OUT / BLOCK).read_bytes()) != stage['after']):
        raise RuntimeError("Kartenversion verändert. Geländeprobe neu bauen.")
    ms = kn5_read.read(OUT / BLOCK)[2]
    fs = fields()
    zone = sh.union_all(fs).buffer(45)
    roads = sh.union_all(sh.polygons(surface(ms, '1ROAD', zone)[:, :, [0, 2]]))
    terrain = surface(ms, "1GRASS", zone)
    k = kn5.KN5("P10_Feldlandschaft")
    shapes = [crop(k, terrain, roads, poly, i) for i, poly in enumerate(fs)]
    shapes.append(bank(k, terrain, roads, fs))
    shapes.append(green(k,terrain,roads,fs,shapes[:3]))
    for i in [0,2]:
        fringe(k,i,shapes[i].simplify(.05),terrain,roads,42)
    fringe(k,1,shapes[4].simplify(.09),terrain,roads,14)
    dest = OUT / "p10_landwirtschaft.kn5"
    temp = dest.with_suffix(".kn5.part")
    k.write(temp)
    textures, mats, check, _ = kn5_read.read(temp)
    assert len(mats) == len(textures) == len(check) == 8
    report = []
    for m, g in zip(check[:5], shapes, strict=True):
        assert not m["name"][0].isdigit() and not m["cast_shadows"]
        assert np.isfinite(m["v"]).all() and m["i"].max() < len(m["v"])
        a, b, c = m["v"][m["i"], :3].transpose(1, 0, 2)
        assert np.all(np.cross(b-a, c-a)[:, 1] > 0)
        data = dict(name=m["name"], triangles=len(m["i"]), area=round(g.area, 2),
                    min_road=round(g.distance(roads), 3))
        print(data)
        report.append(data)
    for m in check[5:]:
        assert m['name'].startswith("P10_Rand_") and not m["cast_shadows"]
        assert np.isfinite(m["v"]).all() and m["i"].max() < len(m["v"])
        points = m['v'][:,[0,2]]*[1,-1]+ORIGIN
        dist = sh.distance(sh.points(points),roads).min()
        print(m['name'],len(m['i']),dist)
        assert dist > .25
        report.append(dict(name=m['name'], triangles=len(m["i"]), min_road=float(dist)))
    temp.replace(dest)
    result = dict(meshes=report, bytes=dest.stat().st_size, sha256=digest(dest.read_bytes()))
    (OUT / "landschaft.json").write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
