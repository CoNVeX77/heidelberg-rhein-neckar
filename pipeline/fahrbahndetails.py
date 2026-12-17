"""Kanaldeckel, Gullys, Asphaltflicken und Rissverguss auf den Fahrbahnen, kartenweit.
(Aufwertungsliste).

Alles sind flache Auflagen, die exakt auf der gebauten Fahrbahn liegen: Die Höhe jedes Eckpunkts kommt aus dem
Fahrbahndreieck darunter (1ROAD_block_* aus build/kn5/block_*.kn5), darüber LIFT. Liegt ein Eckpunkt nicht auf der
Fahrbahn (Rand, Gehweg, Brücke, Nachbarblock), entfällt die ganze Auflage. Rein sichtbar – keine Physik, kein Grip-
Unterschied, kein Schattenwurf.
  Kanaldeckel   innerorts (Tempo <= 50) alle 38–75 m, rund 62 cm, in einer Fahrspur
  Gully         innerorts an beiden Fahrbahnrändern alle 28–45 m, 50 × 30 cm
  Flicken       rechteckige Asphaltflicken (frisch dunkel / mittel / alt hell) mit Bitumenfuge; innerorts zusätzlich
                Leitungsgräben quer und längs; außerorts und auf Autobahnen seltener
  Rissverguss   schmale schwarze Bitumenlinien längs, leicht geschlängelt (vor allem außerorts)
Zufall fest je OSM-Weg. Nicht auf Brücken, in Tunneln, auf dem Hockenheimring, auf Zufahrten (service).
Je 2-km-Block build/fahrbahndetails/fahrbahndetails_<E>_<N>.kn5, 200-m-Zellen, Sichtweite 160 m.

    python fahrbahndetails.py                 alle Blöcke
    python fahrbahndetails.py 473 5474        nur dieser Block (Test)

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR, tiles_2km
from zaeune import Netz, _ac, block

AUSGABE = BUILD / "fahrbahndetails"
LOD = 160.0
ZELLE = 200.0
LIFT = 0.036                 # über der Fahrbahn; Markierungen liegen auf 0,03 (build.MARK_LIFT)
HOCKENHEIMRING = shapely.box(467500, 5462500, 470500, 5465500)
INNERORTS = ("residential", "living_street", "tertiary", "secondary", "primary", "unclassified", "tertiary_link",
             "secondary_link", "primary_link")
AUTOBAHN = ("motorway", "motorway_link", "trunk", "trunk_link")
# Atlas 512×256, Kacheln 128 px
KACHEL = {"deckel": (0, 0), "gully": (1, 0), "dunkel": (2, 0), "mittel": (3, 0), "hell": (0, 1), "bitumen": (1, 1)}
FUGE = 5 / 128               # Bitumenfuge am Kachelrand (Anteil)


def _uv(name, u, v):
    kx, ky = KACHEL[name]
    return (kx * 128 + 1.5 + np.asarray(u) * 125) / 512, (ky * 128 + 1.5 + np.asarray(v) * 125) / 256


def atlas():
    import textures
    from dds import dds_bc1
    from PIL import Image
    from scipy import ndimage
    A = np.zeros((256, 512, 3), np.float32)

    def setze(name, img):
        kx, ky = KACHEL[name]
        A[ky * 128:ky * 128 + 128, kx * 128:kx * 128 + 128] = img
    gy, gx = np.mgrid[0:128, 0:128].astype(np.float32)
    d = np.hypot(gx - 63.5, gy - 63.5)
    # Kanaldeckel: Betonkranz, Gussrahmen, Deckel mit Waffelmuster und Mittelring
    n = textures._noise(128, [(0.7, 6), (5, 4)], 81)
    g = np.full((128, 128), 70.0) + n
    g[d < 62] = 112 + n[d < 62]                                   # Betonkranz
    g[d < 54] = 44 + n[d < 54] * 0.5                              # Rahmen
    innen = d < 49
    waffel = ((gx.astype(int) // 6 + gy.astype(int) // 6) % 2) * 14.0
    g[innen] = (62 + waffel + n * 0.6)[innen]
    g[(d > 47) & (d < 50)] = 30
    g[(d > 18) & (d < 21)] = 38
    g[d < 4] = 30
    for a in (0.6, 3.74):                                         # zwei Aushebelöcher
        g[np.hypot(gx - 63.5 - 38 * np.cos(a), gy - 63.5 - 38 * np.sin(a)) < 3.2] = 18
    setze("deckel", np.stack([g * 1.02, g * 0.98, g * 0.94], -1))
    # Gully: Rahmen und Schlitze (Kachel wird auf 50 × 30 cm gestreckt)
    g = np.full((128, 128), 58.0) + n * 0.6
    g[:7] = g[-7:] = 40; g[:, :5] = g[:, -5:] = 40
    for x in range(12, 118, 13):
        g[12:60, x:x + 7] = 14
        g[68:116, x:x + 7] = 14
    setze("gully", np.stack([g, g * 0.98, g * 0.95], -1))
    # Flicken: Asphalt in drei Altersstufen, ringsum Bitumenfuge
    for name, hell, korn, seed in (("dunkel", 56, 0.7, 82), ("mittel", 70, 1.0, 83), ("hell", 97, 1.3, 84)):
        nn = textures._noise(128, [(0.6, 9 * korn), (2.5, 4), (20, 4)], seed)
        r = np.random.default_rng(seed)
        st = ndimage.gaussian_filter((r.random((128, 128)) > 0.975) * r.uniform(15, 35, (128, 128)), 0.5) * 3 * korn
        v = np.clip(hell + nn + st, 20, 170)
        b = int(round(FUGE * 128))
        v[:b] = v[-b:] = 24 + nn[:b] * 0.3
        v[:, :b] = v[:, -b:] = 24 + nn[:, :b] * 0.3
        setze(name, np.stack([v, v, v * 1.03], -1))
    v = 22 + textures._noise(128, [(1, 3), (8, 3)], 85)
    setze("bitumen", np.stack([v, v, v * 1.04], -1))
    return dds_bc1(Image.fromarray(np.clip(A, 0, 255).astype(np.uint8)))


# ---------------------------------------------------------------- Auflagen (UTM, ohne Höhe)
def _deckel(p, w):
    a = w + np.radians(np.arange(0, 360, 30))
    V = np.vstack([p, p + 0.31 * np.column_stack([np.cos(a), np.sin(a)])])
    u, v = _uv("deckel", np.r_[0.5, 0.5 + 0.5 * np.cos(a - w)], np.r_[0.5, 0.5 - 0.5 * np.sin(a - w)])
    T = [(0, 1 + i, 1 + (i + 1) % 12) for i in range(12)]
    return V, np.column_stack([u, v]), T


def _rechteck(p, t, lang, breit, name):
    q = np.array([-t[1], t[0]])
    V = np.array([p + t * a * lang / 2 + q * b * breit / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    u, v = _uv(name, np.array([0, 1, 1, 0.0]), np.array([1, 1, 0, 0.0]))
    return V, np.column_stack([u, v]), [(0, 1, 2), (0, 2, 3)]


def _band(mitte, breit, name, fuge=True):
    """Band entlang der Punktfolge `mitte` (n,2): Stützstellen ~1,5 m, an den Enden je eine Fugenreihe.
    UV: quer 0..1 über die Breite, längs je Abschnitt hin und zurück durch die Kachelmitte (nahtlos gespiegelt)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mitte, axis=0), axis=1))]
    L = d[-1]
    e = 0.07 if fuge else 0.0
    if L < 2 * e + 0.2:
        return None
    n = max(int(np.ceil((L - 2 * e) / 1.5)), 1)
    s = np.linspace(e, L - e, n + 1)
    vv = np.where(np.arange(n + 1) % 2 == 0, FUGE, 1 - FUGE)
    if fuge:
        s, vv = np.r_[0, s, L], np.r_[0.0, vv, 1.0 if vv[-1] > 0.5 else 0.0]
    P = np.column_stack([np.interp(s, d, mitte[:, 0]), np.interp(s, d, mitte[:, 1])])
    tg = np.gradient(P, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    q = np.column_stack([-tg[:, 1], tg[:, 0]])
    spalten = [0.0, 0.5, 1.0] if breit > 1.6 else [0.0, 1.0]         # breite Flicken quer einmal teilen (Dachprofil)
    k = len(spalten)
    V = np.vstack([P + q * (c - 0.5) * breit for c in spalten])       # (k*m, 2), spaltenweise
    m = len(s)
    u, v = _uv(name, np.repeat(spalten, m), np.tile(vv, k))
    T = []
    for c in range(k - 1):
        for i in range(m - 1):
            a, b = c * m + i, (c + 1) * m + i
            T += [(a, a + 1, b + 1), (a, b + 1, b)]
    return V, np.column_stack([u, v]), T


def planen(roads, speed):
    """-> {Block: [(Art, V (n,2), UV, T)]} aller Auflagen."""
    je = collections.defaultdict(list)
    zaehl = collections.Counter()

    def dazu(art, teil):
        if teil is None:
            return
        V, UV, T = teil
        je[block(*V.mean(0))].append((art, V, UV, T))
        zaehl[art] += 1
    for r in roads:
        hw = r["hw"]
        if r["bridge"] or r["tunnel"] or hw == "service" or r["len"] < 25 or r["line"].intersects(HOCKENHEIMRING):
            continue
        ln, w = r["line"], float(r["w"])
        rng = np.random.default_rng(abs(int(r["id"])) % (2 ** 32))
        ms = speed.get(r["id"])
        ms = [x for x in (ms or ()) if isinstance(x, (int, float)) and x > 0]
        tempo = max(ms) if ms else (50 if hw in ("residential", "living_street") else 100)
        innerorts = hw in INNERORTS and tempo <= 50
        halb = w / 2

        def stelle(s):
            a, b = np.array(ln.interpolate(max(s - 0.5, 0)).coords[0][:2]), np.array(ln.interpolate(min(s + 0.5, ln.length)).coords[0][:2])
            t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            return np.array(ln.interpolate(s).coords[0][:2]), t, np.array([-t[1], t[0]])
        if innerorts:
            s = rng.uniform(8, 40)
            while s < ln.length - 8:                                 # Kanaldeckel
                p, t, q = stelle(s)
                seite = rng.choice([-1, 1]) * rng.uniform(0.7, max(min(halb - 0.9, 1.7), 0.75))
                dazu("Kanaldeckel", _deckel(p + q * seite, rng.uniform(0, 6.28)))
                s += rng.uniform(38, 75)
            if halb >= 2.2 and hw != "living_street":
                for sg in (1, -1):                                   # Gullys an beiden Rändern
                    s = rng.uniform(6, 30)
                    while s < ln.length - 6:
                        p, t, q = stelle(s)
                        dazu("Gully", _rechteck(p + q * sg * (halb - 0.24), t, 0.5, 0.3, "gully"))
                        s += rng.uniform(28, 45)
        rate = 1 / 90 if innerorts else (1 / 900 if hw in AUTOBAHN else 1 / 350)
        s = rng.exponential(1 / rate) * 0.6
        while s < ln.length - 6:
            p, t, q = stelle(s)
            art = rng.choice(["flick", "quer", "laengs", "riss"], p=[0.5, 0.17, 0.15, 0.18] if innerorts else [0.45, 0, 0, 0.55])
            farbe = str(rng.choice(["dunkel", "mittel", "hell"], p=[0.35, 0.4, 0.25]))
            if art == "flick":
                lang, breit = rng.uniform(1.2, 6.5), rng.uniform(0.8, min(2.8, max(halb - 0.5, 0.9)))
                seite = rng.uniform(-1, 1) * max(halb - breit / 2 - 0.35, 0)
                dazu("Flicken", _band(np.array([p + q * seite - t * lang / 2, p + q * seite + t * lang / 2]), breit, farbe))
            elif art == "quer":                                       # Leitungsgraben quer über die Fahrbahn
                br = rng.uniform(0.55, 1.0)
                dazu("Graben quer", _band(np.array([p - q * (halb - 0.3), p + q * (halb - 0.3)]), br, farbe))
            else:
                lang = rng.uniform(12, 38) if art == "laengs" else rng.uniform(4, 16)
                lang = min(lang, ln.length - s - 2)
                if lang < 3:
                    break
                ss = np.arange(s, s + lang + 0.01, 1.5)
                seite = rng.uniform(-1, 1) * max(halb - 0.9, 0)
                M = np.array([stelle(x)[0] + stelle(x)[2] * seite for x in ss])
                if art == "laengs":
                    dazu("Graben längs", _band(M, rng.uniform(0.55, 0.9), farbe))
                else:                                                 # Rissverguss: schmal, leicht geschlängelt
                    M = M + np.array([stelle(x)[2] for x in ss]) * np.cumsum(rng.normal(0, 0.05, len(ss)))[:, None]
                    dazu("Rissverguss", _band(M, rng.uniform(0.035, 0.06), "bitumen", fuge=False))
                s += lang
            s += rng.exponential(1 / rate) + 4
    return je, zaehl


# ---------------------------------------------------------------- Höhe aus der gebauten Fahrbahn
def _fahrbahn(be, bn):
    """-> (Dreiecke (n,3,3) UTM, STRtree) der Fahrbahn des Blocks oder None."""
    import kn5_read
    src = BUILD / "kn5" / f"block_{be}_{bn}.kn5"
    if not src.exists():
        return None
    teile = []
    for m in kn5_read.read(src)[2]:
        if m["name"].startswith("1ROAD_block_"):
            v = m["v"][:, :3][m["i"]].astype(np.float64)
            teile.append(np.stack([v[:, :, 0] + ORIGIN_E, ORIGIN_N - v[:, :, 2], v[:, :, 1] + 100.0], 2))
    if not teile:
        return None
    T = np.vstack(teile)
    TP = shapely.polygons(T[:, :, :2])
    ok = shapely.is_valid(TP) & (shapely.area(TP) > 1e-5)
    return T[ok], shapely.STRtree(TP[ok])


def _hoehe(T, baum, P):
    """Höhe der Punkte P (n,2) auf der Fahrbahn; NaN = nicht auf der Fahrbahn."""
    z = np.full(len(P), np.nan)
    pi, ti = baum.query(shapely.points(P), predicate="intersects")
    if not len(pi):
        return z
    _, erst = np.unique(pi, return_index=True)
    pi, ti = pi[erst], ti[erst]
    a, b, c = T[ti, 0], T[ti, 1], T[ti, 2]
    n = np.cross(b - a, c - a)
    gut = np.abs(n[:, 2]) > 1e-9
    zz = a[:, 2] - (n[:, 0] * (P[pi, 0] - a[:, 0]) + n[:, 1] * (P[pi, 1] - a[:, 1])) / np.where(gut, n[:, 2], 1)
    z[pi[gut]] = zz[gut]
    return z


def bau_block(arg):
    from kn5 import KN5
    (be, bn), teile = arg
    zaehl = collections.Counter()
    ziel = AUSGABE / f"fahrbahndetails_{be}_{bn}.kn5"
    fb = _fahrbahn(be, bn)
    if fb is None or not teile:
        ziel.unlink(missing_ok=True)                           # nur eigene Ausgabe
        return zaehl
    T, baum = fb
    alle = np.vstack([V for _, V, _, _ in teile])
    z = _hoehe(T, baum, alle)
    M, o = Netz(), 0
    for art, V, UV, Tt in teile:
        zz = z[o:o + len(V)]
        o += len(V)
        if not np.all(np.isfinite(zz)):
            zaehl["nicht ganz auf der Fahrbahn"] += 1
            continue
        P3 = np.column_stack([V, zz + LIFT])
        tri = P3[np.asarray(Tt)]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        Tt = np.asarray(Tt)
        Tt = np.where((fn[:, 2] < 0)[:, None], Tt[:, ::-1], Tt)       # Vorderseite nach oben
        M.add(_ac(V[:, 0], V[:, 1], zz + LIFT), np.tile([0.0, 1.0, 0.0], (len(V), 1)), Tt, UV)
        zaehl[art] += 1
    if not M.V:
        ziel.unlink(missing_ok=True)
        return zaehl
    k = KN5(f"fahrbahndetails_{be}_{bn}")
    k.add_texture("fd_atlas.dds", atlas())
    k.add_material("fd_auflage", "ksPerPixel", {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.06,
                                                 "ksSpecularEXP": 20.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": "fd_atlas.dds"})
    V, N, Tt, UV = M.mesh()
    k.add_mesh("fd_auflage", V, Tt, "fd_auflage", normals=N, uv=UV, cast_shadows=False, lod_out=LOD, group="fd_auflage")
    k.flush_groups(cell=ZELLE)
    k.write(ziel)
    zaehl["Dreiecke"] += len(Tt)
    return zaehl


def build(nur=None, prozesse=6):
    from multiprocessing import Pool
    from roads import load_roads
    speed = pickle.load(open(OSM_DIR / "maxspeed.pkl", "rb")) if (OSM_DIR / "maxspeed.pkl").exists() else {}
    je, geplant = planen(load_roads(), speed)
    AUSGABE.mkdir(parents=True, exist_ok=True)
    ges = collections.Counter()
    if nur:
        erg = [bau_block((nur, je.get(nur, [])))]
    else:
        auftraege = [(b, je.get(b, [])) for b in sorted(set(tiles_2km()))]
        with Pool(prozesse) as p:
            erg = p.map(bau_block, auftraege, chunksize=2)
    for zz in erg:
        ges.update(zz)
    print(f"{len(list(AUSGABE.glob('fahrbahndetails_*.kn5')))} Blockdateien in {AUSGABE}; geplant {sum(geplant.values()):,}")
    for k_, v in ges.most_common():
        print(f"  {k_:28s} {v:,}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("-")]
    build((int(a[0]), int(a[1])) if len(a) == 2 else None,
          prozesse=int(next((x[2:] for x in sys.argv[1:] if x.startswith("-p")), 6)))
