"""Belag auf Parkflächen/Zufahrten und Randstreifen neben den Fahrbahnen, kartenweit.

Außerhalb des Heidelberger Kerns (paved.py) trägt das Gelände nur das Luftbild (1 m je Pixel). Dieses Modul legt eine
dünne Belagsschicht exakt auf das gebaute Gelände: Die Geländedreiecke (1GRASS_* aus build/kn5/block_*.kn5) werden an
den Flächen ausgeschnitten und wenige Zentimeter angehoben – kein Blockneubau, keine Lücken, kein Durchstoßen.
  Asphalt     OSM-Parkflächen und Zufahrten/Parkgassen (4,4 m breit). Mit Fahrbahnphysik (Netzname 1ROAD_…).
  Randstreifen RAND_M neben jeder ebenerdigen Fahrbahn: Gras, wo das Luftbild grün ist, sonst heller Belag (Schotter/
              Pflaster). Nur sichtbar, das Gelände darunter behält seine Physik.
Wo schon Gehweg oder Asphalt gebaut ist, gibt es kein Geländedreieck – dort bleibt alles, wie es ist.
Je 2-km-Block build/bodenbelag/bodenbelag_<E>_<N>.kn5, 200-m-Zellen, Sichtweite 250 m.

    python bodenbelag.py                 alle Blöcke
    python bodenbelag.py 473 5474        nur dieser Block (Test)

Daten: (c) OpenStreetMap-Mitwirkende, ODbL; Luftbild (c) LGL BW, dl-de/by-2-0
"""
import collections
import pickle
import re
import sys

import numpy as np
import shapely
import shapely.geometry

from config import BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR, tiles_2km
from zaeune import Netz, _ac

AUSGABE = BUILD / "bodenbelag"
LOD = 250.0
ZELLE = 200.0
RAND_M = 0.0                 # m Randstreifen; 0 = aus (Randstreifen kosteten online zu viel Rechenzeit)
ZUFAHRT_B = 4.4              # m Breite der Zufahrten/Parkgassen (wie paved.py)
HUB_ASPHALT, HUB_RAND = 0.035, 0.025
WINTER_PLUS = 0.05          # Gras/Belag sind dunkler als das Luftbild -> etwas mehr Reif
KACHEL_ASPHALT, KACHEL_GRAS, KACHEL_RAND = 5.0, 3.0, 3.0
GRASS_RE = re.compile(r"1GRASS_(\d+)_(\d+)(_\w+)?")     # auch geteilte Netze …_0, …_1 und Zellen …_cN
HOCKENHEIMRING = shapely.box(467500, 5462500, 470500, 5465500)

_DATEN = None


def _daten():
    """-> (Asphaltflächen, Baum darüber, Straßen, Baum)"""
    global _DATEN
    if _DATEN is None:
        from roads import load_roads
        A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
        fl = []
        for r in A["parking"]:
            if r.get("covered") == "yes" or str(r.get("layer", "")).startswith("-"):
                continue
            g = shapely.from_wkb(r["wkb"])
            if not g.is_empty and not g.intersects(HOCKENHEIMRING):
                fl.append(g.buffer(0.2))
        for w in A["service"]:
            if w.get("bridge") or len(w["xy"]) < 2:
                continue
            ln = shapely.LineString(np.asarray(w["xy"])[:, :2])
            if ln.length >= 3 and not ln.intersects(HOCKENHEIMRING):
                fl.append(ln.buffer(ZUFAHRT_B / 2, quad_segs=2))
        roads = [r for r in load_roads() if not r["tunnel"] and not r["bridge"]]
        _DATEN = (fl, shapely.STRtree(fl), roads, shapely.STRtree([r["line"] for r in roads]))
    return _DATEN


# ---------------------------------------------------------------- Texturen
def gras_tex():
    import textures
    from dds import dds_bc1
    from PIL import Image
    S = 256
    n = textures._noise(S, [(1, 7), (3, 6), (12, 5), (50, 4)], 71)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (74, 96, 52)
    img += n[..., None] * np.array([0.9, 1.2, 0.6])
    r = np.random.default_rng(71)
    halme = r.random((S, S)) > 0.9
    img[halme] += (16, 22, 8)
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def erde_tex():
    """Ackerboden/Feldrand: braun mit groben Schollen."""
    import textures
    from dds import dds_bc1
    from PIL import Image
    S = 256
    n = textures._noise(S, [(1, 6), (4, 8), (20, 7), (70, 5)], 73)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (112, 94, 70)
    img += n[..., None] * np.array([1.0, 0.9, 0.7])
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def rand_tex():
    """heller Belag: feiner Schotter/Pflaster, neutral grau-beige."""
    import textures
    from dds import dds_bc1
    from PIL import Image
    S = 256
    n = textures._noise(S, [(1, 9), (2, 6), (16, 4), (64, 3)], 72)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (132, 129, 122)
    img += n[..., None]
    r = np.random.default_rng(72)
    img[r.random((S, S)) > 0.94] -= 26
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


# ---------------------------------------------------------------- Ausschneiden
def schneiden(T, TP, baum, flaeche):
    """Geländedreiecke T (n,3,3 UTM), TP = Shapely-Dreiecke, an `flaeche` ausschneiden -> Dreiecke (m,3,3)."""
    if flaeche.is_empty:
        return np.zeros((0, 3, 3))
    shapely.prepare(flaeche)
    idx = baum.query(flaeche, predicate="intersects")
    if not len(idx):
        return np.zeros((0, 3, 3))
    ganz = shapely.contains_properly(flaeche, TP[idx])
    out = [T[idx[ganz]]]
    teil = idx[~ganz]
    if len(teil):
        sch = shapely.intersection(TP[teil], flaeche)
        for j, g in zip(teil, sch):
            if g.is_empty or g.area < 0.02:
                continue
            a, b, c = T[j]
            nrm = np.cross(b - a, c - a)
            if abs(nrm[2]) < 1e-9:
                continue
            tri = shapely.constrained_delaunay_triangles(g)
            for q in getattr(tri, "geoms", []):
                if q.geom_type != "Polygon" or q.area < 0.005:
                    continue
                xy = np.asarray(q.exterior.coords)[:3]
                z = a[2] - (nrm[0] * (xy[:, 0] - a[0]) + nrm[1] * (xy[:, 1] - a[1])) / nrm[2]
                out.append(np.column_stack([xy, z])[None])
    R = np.vstack(out)
    n = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])[:, 2]       # Vorderseite nach oben
    R[n < 0] = R[n < 0][:, ::-1]
    return R


def _flaechen(ke, kn):
    """Luftbild der Kachel -> (Gras, Erde) als glatte Polygone (UTM); None = kein Luftbild. Rest = heller Belag."""
    import build
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy import ndimage
    img = build._dop_image(ke, kn)
    if img is None:
        return None
    a = ndimage.gaussian_filter(np.asarray(img.convert("RGB").resize((250, 250)), np.float32), (1.0, 1.0, 0))
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    gras = (g - np.maximum(r, b)) > 3.0
    erde = ~gras & ((r - b) > 16.0) & (r < 215)                # braun/ocker: Acker, Feldrand, Waldboden
    tr = from_origin(ke * 1000, kn * 1000 + 1000, 4.0, 4.0)
    out = []
    for m in (gras, erde):
        m = ndimage.binary_opening(m, iterations=1).astype(np.uint8)
        teile = [shapely.geometry.shape(q) for q, w in features.shapes(m, mask=m.astype(bool), transform=tr) if w]
        teile = [q for q in teile if q.area >= 60.0]
        out.append(shapely.make_valid(shapely.union_all(teile).buffer(3).buffer(-3).simplify(1.5)) if teile
                   else shapely.Polygon())
    return out[0], shapely.make_valid(out[1].difference(out[0]))


def _netz(M, R, hub, kachel, e0, n0):
    """Dreiecke R (UTM) -> Netz mit gemeinsamen Eckpunkten und weichen Normalen."""
    if not len(R):
        return 0
    P, inv = np.unique(np.round(R.reshape(-1, 3), 2), axis=0, return_inverse=True)
    T = inv.reshape(-1, 3)
    fn = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])
    nrm = np.zeros_like(P)
    for i in range(3):
        np.add.at(nrm, T[:, i], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    N = np.column_stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]])
    UV = np.column_stack([(P[:, 0] - e0) / kachel, (P[:, 1] - n0) / kachel])
    M.add(_ac(P[:, 0], P[:, 1], P[:, 2] + hub), N, T, UV)
    return len(R)


def ext_config():
    """Winter: Randstreifen bereifen wie den Boden daneben (winter.py); der Asphalt bleibt wie die Fahrbahn."""
    import winter
    return "".join(winter._adj([f"bb_gras_{i}", f"bb_erde_{i}", f"bb_rand_{i}"], [("seasonWinter", w + WINTER_PLUS, 0)],
                               f"Randstreifen Klasse {i} (bodenbelag.py)") for i, w in enumerate(winter.BODEN))


def _klasse(be, bn):
    """Winterklasse des Blocks nach mittlerer Geländehöhe (wie winter.klassen)."""
    import winter
    h = winter._hoehen()
    zs = [h[k] for k in ((be, bn), (be + 1, bn), (be, bn + 1), (be + 1, bn + 1)) if k in h]
    return int(np.searchsorted(winter.BODEN_M, float(np.mean(zs)))) if zs else 0


def bau_block(be_bn):
    import kn5_read
    import textures
    from kn5 import KN5
    be, bn = be_bn
    zaehl = collections.Counter()
    src = BUILD / "kn5" / f"block_{be}_{bn}.kn5"
    ziel = AUSGABE / f"bodenbelag_{be}_{bn}.kn5"
    if not src.exists():
        return zaehl
    fl, fbaum, roads, rbaum = _daten()
    je = collections.defaultdict(list)
    for m in kn5_read.read(src)[2]:
        mm = GRASS_RE.fullmatch(m["name"])
        if mm:
            v = m["v"][:, :3][m["i"]].astype(np.float64)
            je[int(mm.group(1)), int(mm.group(2))].append(
                np.stack([v[:, :, 0] + ORIGIN_E, ORIGIN_N - v[:, :, 2], v[:, :, 1] + 100.0], 2))
    netze = collections.defaultdict(Netz)
    e0, n0 = be * 1000, bn * 1000
    for (ke, kn), teile in sorted(je.items()):
        T = np.vstack(teile)
        TP = shapely.polygons(T[:, :, :2])
        ok = shapely.is_valid(TP) & (shapely.area(TP) > 1e-4)
        T, TP = T[ok], TP[ok]
        baum = shapely.STRtree(TP)
        kachel = shapely.box(ke * 1000, kn * 1000, ke * 1000 + 1000, kn * 1000 + 1000)
        ia = fbaum.query(kachel, predicate="intersects")
        asphalt = shapely.union_all([fl[i] for i in ia]) if len(ia) else shapely.Polygon()
        if ke >= 495 and kn >= 5452:     # Ost-Stufe 2 endet an der Genauigkeitsgrenze (ost2_grenze.py)
            asphalt = asphalt.intersection(shapely.box(495000, 5452000, 508750, 5485998))
        A = schneiden(T, TP, baum, asphalt)
        zaehl["Asphalt-Dreiecke"] += _netz(netze["asphalt"], A, HUB_ASPHALT, KACHEL_ASPHALT, e0, n0)
        zaehl["Asphalt m²"] += int(shapely.area(shapely.polygons(A[:, :, :2])).sum()) if len(A) else 0
        ir = rbaum.query(kachel.buffer(20), predicate="intersects")
        if not len(ir) or RAND_M <= 0:
            continue
        rand = shapely.union_all([roads[i]["line"].buffer(roads[i]["w"] / 2 + RAND_M, quad_segs=3) for i in ir])
        if not asphalt.is_empty:
            rand = rand.difference(asphalt.buffer(0.05))
        rand = rand.simplify(0.05)
        fe = _flaechen(ke, kn)
        if fe is None:
            teile = (("gras", rand),)
        else:
            gras, erde = fe
            teile = (("gras", rand.intersection(gras)), ("erde", rand.intersection(erde)),
                     ("rand", rand.difference(shapely.union_all([gras, erde]))))
        for name, g in teile:
            zaehl[f"{name}-Dreiecke"] += _netz(netze[name], schneiden(T, TP, baum, shapely.make_valid(g)), HUB_RAND,
                                               KACHEL_RAND if name == "rand" else KACHEL_GRAS, e0, n0)
    if not any(M.V for M in netze.values()):
        ziel.unlink(missing_ok=True)                           # nur eigene Ausgabe
        return zaehl
    k = KN5(f"bodenbelag_{be}_{bn}")
    kl = _klasse(be, bn)
    pr = {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.02, "ksSpecularEXP": 6.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    # Asphalt NICHT mehr physisch (vorher 1ROAD_bb_*): online verspätete das die Physik dauernd (gemessen).
    for name, tex, mesh in (("asphalt", textures.asphalt_dds(), "bb_asphalt"), ("gras", gras_tex(), "bb_gras"),
                            ("erde", erde_tex(), "bb_erde"), ("rand", rand_tex(), "bb_rand")):
        M = netze.get(name)
        if M is None or not M.V:
            continue
        k.add_texture(f"bb_{name}.dds", tex)
        mn = f"bb_{name}" if name == "asphalt" else f"bb_{name}_{kl}"
        k.add_material(mn, "ksPerPixel", dict(pr, ksAmbient=0.42, ksDiffuse=0.42) if name == "asphalt" else pr,
                       {"txDiffuse": f"bb_{name}.dds"})
        V, N, Tt, UV = M.mesh()
        k.add_mesh(mesh, V, Tt, mn, normals=N, uv=UV, cast_shadows=False, lod_out=LOD, group=mesh)
    k.flush_groups(cell=ZELLE)
    k.write(ziel)
    return zaehl


def build(nur=None):
    from multiprocessing import Pool
    AUSGABE.mkdir(parents=True, exist_ok=True)
    ges = collections.Counter()
    if nur:
        erg = [bau_block(nur)]
    else:
        with Pool(6) as p:
            erg = p.map(bau_block, sorted(set(tiles_2km())), chunksize=2)
    for z in erg:
        ges.update(z)
    print(f"{len(list(AUSGABE.glob('bodenbelag_*.kn5')))} Blockdateien in {AUSGABE}")
    for k_, v in ges.most_common():
        print(f"  {k_:20s} {v:,}")


if __name__ == "__main__":
    build((int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else None)
