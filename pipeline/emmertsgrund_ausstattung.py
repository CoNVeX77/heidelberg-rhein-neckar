"""Bäume, Laternen, parkende Autos, Parkplatzbelag und Kanaldeckel für die neuen Straßen.

Ruft die vorhandenen Module für das Gebiet je einmal ohne und mit den neuen Straßen auf. Was nur „mit“ entsteht, kommt in
emmertsgrund_ausstattung.kn5, was wegfällt, blendet hd_emmertsgrund.py in den fertigen Modellen aus. Alle Pfade zeigen für den
Lauf in den Bauordner, build/ und data/ werden nur gelesen.

    python emmertsgrund_ausstattung.py BAU ohne|mit         -> BAU/w_ohne|w_mit/*.kn5
"""
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import shapely

import emmertsgrund_netz as netz

BOX = shapely.box(477900, 5467000, 479050, 5469995)
BL = netz.BLOECKE
KACHELN = [(478, 5467), (478, 5468), (478, 5469)]


def vorbereiten(bau, art):
    """Pfade umlenken und Straßen auf das Gebiet begrenzen"""
    import chains
    mit = art == "mit"
    netz.einbau(bau / "profile.pkl" if mit else chains.CACHE, bau / "dz_leer", mit=mit)
    import gehweg_dz
    import roads
    gehweg_dz.DIR = bau / f"dz_{art}"
    w = bau / f"w_{art}"
    (w / "kn5").mkdir(parents=True, exist_ok=True)
    for e, n in BL:
        z = w / "kn5" / f"block_{e}_{n}.kn5"
        if not z.exists() or z.stat().st_mtime_ns != (bau / art / z.name).stat().st_mtime_ns:
            shutil.copy2(bau / art / z.name, z)
    if mit:                                         # Fußpunkte auf die gebaute Oberfläche, wo sie vom Geländemodell abweicht
        import geo
        from emmertsgrund_bauten import Gelaende
        boden, dgm, dz = Gelaende([bau / art / f"block_{e}_{n}.kn5" for e, n in BL]), geo.sample, gehweg_dz.lookup

        def hoehe(x, y, *a, **k):
            x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
            z = np.asarray(dgm(x, y, *a, **k), float) + dz(x, y)
            s = boden(np.c_[x, y])
            return np.where(np.isfinite(s) & ~(np.abs(s - z) < .06), s, z)
        geo.sample, gehweg_dz.lookup = hoehe, lambda x, y: np.zeros(len(np.atleast_1d(x)))
    alle = roads.load_roads()
    nah = [r for r in alle if r["line"].intersects(BOX.buffer(300))]
    roads.load_roads = lambda *a, **k: nah
    return w, nah


def belag(w):
    import bodenbelag as b
    b.BUILD, b.AUSGABE = w, w / "bodenbelag"
    b.AUSGABE.mkdir(exist_ok=True)
    for q in BL:
        print("Belag", q, dict(b.bau_block(q)))


def deckel(w, roads):
    import fahrbahndetails as f
    from config import OSM_DIR
    f.BUILD, f.AUSGABE = w, w / "fahrbahndetails"
    f.AUSGABE.mkdir(exist_ok=True)
    p = OSM_DIR / "maxspeed.pkl"
    je, _ = f.planen([r for r in roads if r["line"].intersects(BOX)], pickle.load(open(p, "rb")) if p.exists() else {})
    for q in BL:
        print("Deckel", q, dict(f.bau_block((q, je.get(q, [])))))


def autos(w):
    import parkautos as p
    A = pickle.load(open(p.OSM_DIR / "areas.pkl", "rb"))
    A = {k: [r for r in v if (shapely.from_wkb(r["wkb"]) if "wkb" in r else shapely.LineString(np.asarray(r["xy"])[:, :2]) if len(r["xy"]) > 1 else shapely.Point(0, 0)).intersects(BOX)]
         if k in ("parking", "service") else v for k, v in A.items()}
    (w / "osm").mkdir(exist_ok=True)
    pickle.dump(A, open(w / "osm" / "areas.pkl", "wb"))
    p.OSM_DIR, p.BUILD, p.AUSGABE = w / "osm", w, w / "parkautos"
    p.build()


def laternen(w, roads):
    import lamps
    from config import DATA
    import gehweg_dz
    import textures
    from geo import sample
    from kn5 import KN5
    ort = shapely.from_wkb((DATA / "bdlm" / "ortslage.wkb").read_bytes()).intersection(BOX)
    pl, n = lamps.drop_in_buildings(lamps.placements(roads, ort))
    xs, ys = np.array([q[0] for q in pl]), np.array([q[1] for q in pl])
    z = np.asarray(sample(xs, ys, nan=True), float) + gehweg_dz.lookup(xs, ys)
    k = KN5("lamps")
    for name, col in ((lamps.MAT_POLE, (78, 82, 86)), (lamps.MAT_HEAD, (60, 63, 66)), (lamps.MAT_GLOW, (250, 238, 214))):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45, "ksSpecular": .3 if name != lamps.MAT_GLOW else .05, "ksSpecularEXP": 30.,
                                            "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.}, {"txDiffuse": f"{name}.dds"})
    gut = 0
    for (x, y, dx, dy, hw), zz in zip(pl, z):
        if np.isfinite(zz):
            gut += 1
            for mat, objs in lamps.lamp_geometry((x - 476000, zz + .12 - 100, 5469000 - y), (dx, -dy), hw).items():
                for V, N, T in objs:
                    k.add_mesh("lamps", V, T, mat, normals=N, cast_shadows=False, lod_out=lamps.LOD_OUT, group=f"lamps_{mat}")
    k.write(w / "lamps.kn5")
    print("Laternen", gut, "in Gebäuden verworfen", n)


def baeume(w, bau):
    """Baumliste je Kachel. Erst „ohne“, dann „mit“: „mit“ baut nur die Bäume, die es ohne die Straßen nicht gab"""
    import build_trees as bt
    import trees
    from kn5 import KN5
    bt._init()
    L, G = {}, {}
    detect = trees.detect
    alt = bau / "w_ohne" / "baeume.pkl"
    alt = pickle.load(open(alt, "rb")) if w.name == "w_mit" else None

    def neu(ke, kn, *a):
        T = detect(ke, kn, *a)
        L[ke, kn] = T
        if alt is None:
            return T
        vorher = {(x, y) for x, y in np.round(alt[ke, kn][:, :2], 1)}
        s = np.array([(x, y) not in vorher for x, y in np.round(T[:, :2], 1)], bool)
        return T[s]
    trees.detect = neu
    k = KN5("trees")
    trees.material(k)
    for t in KACHELN:
        g = bt._tile(t)[1]
        print("Bäume", t, len(L[t]), "davon gebaut", 0 if g is None else g[4])
        if g is not None:
            for mat, P, I, N, UV in trees.aufteilen(*g[:4]):
                k.add_mesh(f"trees_{t[0]}_{t[1]}{mat[5:]}", P, I, mat, normals=N, uv=UV, lod_out=1000., group=f"trees_{t[0]}_{t[1]}")
    pickle.dump(L, open(w / "baeume.pkl", "wb"))
    k.write(w / "trees.kn5")


if __name__ == "__main__":
    bau, art = Path(sys.argv[1]).resolve(), sys.argv[2]
    teile = sys.argv[3].split(",") if len(sys.argv) > 3 else ["belag", "deckel", "autos", "laternen", "baeume"]
    w, roads = vorbereiten(bau, art)
    if "belag" in teile:
        belag(w)
    if "deckel" in teile:
        deckel(w, roads)
    if "laternen" in teile:
        laternen(w, roads)
    if "autos" in teile:
        autos(w)
    if "baeume" in teile:
        baeume(w, bau)
