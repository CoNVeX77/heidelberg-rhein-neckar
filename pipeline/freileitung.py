"""Freileitungsmasten und Leiterseile.

Vorher: Das amtliche LoD2 führt jeden Freileitungsmast (Bauwerk 51002_1251) als Zylinder von 4,9 m Durchmesser in voller
Masthöhe (bis 100 m); build.add_buildings baute daraus verputzte Säulen mit Dach (2.299 Stück).
Jetzt: Optik dieser Körper entfällt (build.py: Kategorie „hidden“, die unsichtbare Kollision nahe Straßen bleibt), hier
entstehen Gittermasten: Lage und Höhe aus LoD2, Ausrichtung, Mastbild und Leitungsverlauf aus OSM (data/osm/freileitung.pkl).
Gitter als Alphatextur (wenige Dreiecke), Traversen nach Mastbild (OSM design, sonst nach Höhe), Leiterseile mit 3 %
Durchhang nur zwischen Masten, die beide gebaut sind. Keine Physiknetze. Maße der Mastbilder sind geschätzt.

    python freileitung.py osm      Masten/Leitungen aus den OSM-Auszügen -> data/osm/freileitung.pkl
    python freileitung.py          -> build/freileitung.kn5
Daten: LoD2 LGL (dl-de/by-2-0), (c) OpenStreetMap-Mitwirkende (ODbL)"""
import collections
import pickle
import sys
from pathlib import Path

import numpy as np

from config import BUILD, OSM_DIR

AKTIV = True
FUNC = "51002_1251"
FUNK = "51002_1260"             # Funkmasten (90 Stück, dieselben 4,9-m-Zylinder): schlanke Rohr-, ab 45 m Gittermasten
FILE = OSM_DIR / "freileitung.pkl"
AUSGABE = BUILD / "freileitung.kn5"
FANG = 15.0                    # m: LoD2-Mast gehört zum OSM-Mast
SICHT_MAST, SICHT_SEIL = 3500.0, 900.0
DURCHHANG = 0.03
FREI = 7.0                     # m Bodenabstand der untersten Seile
# Mastbild: Traversen (Höhe als Anteil, halbe Länge als Anteil der größten), Seile (Traverse, Anteil der Länge)
BILD = {
    "donau": ([(0.70, 1.0), (0.84, 0.68)], [(0, 0.97), (0, 0.5), (1, 0.97)]),
    "one-level": ([(0.80, 1.0)], [(0, 0.97), (0, 0.66), (0, 0.35)]),
    "two-level": ([(0.70, 1.0), (0.85, 0.8)], [(0, 0.97), (0, 0.5), (1, 0.97)]),
    "three-level": ([(0.64, 0.85), (0.76, 1.0), (0.88, 0.7)], [(0, 0.97), (1, 0.97), (2, 0.97)]),
    "four-level": ([(0.52, 1.0), (0.64, 0.85), (0.76, 1.0), (0.88, 0.7)], [(0, 0.97), (1, 0.97), (2, 0.97), (3, 0.97)]),
}
BILD["barrel"] = BILD["three-level"]


def lod2_mask(b):
    """build.add_buildings: LoD2-Körper der Masten -> „hidden“ (nur Kollision)."""
    f = np.asarray(b["func"]).astype(str)
    return np.isin(f, [FUNC, FUNK]) if AKTIV else np.zeros(len(f), bool)


def _fuss(h):
    return 0.12 * h + 0.9


def halb(h, funk):
    """Sichtbarer Halbmesser des Mastfußes (für die Kollision; LoD2-Zylinder 2,45 m)."""
    return float(min(0.5 * (0.024 * h + 0.44) if funk and h < 45 else 0.03 * h + 0.4 if funk else 0.6 * _fuss(h), 2.45))


def kollision(b, W):
    """build.add_buildings: Wände der Masten waagrecht auf den sichtbaren Fuß verkleinern (W = Kopie von b["walls"])."""
    f, bid = np.asarray(b["func"]).astype(str), b["wall_bid"]
    for i in np.flatnonzero(lod2_mask(b)):
        s = bid == i
        if s.any():
            p = W[s]
            m = (p[:, :, :2].min((0, 1)) + p[:, :, :2].max((0, 1))) / 2
            p[:, :, :2] = m + (p[:, :, :2] - m) * halb(np.ptp(p[:, :, 2]), f[i] == FUNK) / 2.45
            W[s] = p
    return W


def osm():
    import osmium
    from pyproj import Transformer
    T = Transformer.from_crs(4326, 25832, always_xy=True)
    tw, wy = {}, {}

    class H(osmium.SimpleHandler):
        def node(self, n):
            if n.tags.get("power") in ("tower", "pole", "portal"):
                tw[n.id] = (*T.transform(n.location.lon, n.location.lat), dict(n.tags))

        def way(self, w):
            if w.tags.get("power") in ("line", "minor_line"):
                wy[w.id] = ([(n.ref, *T.transform(n.lon, n.lat)) for n in w.nodes if n.location.valid()], dict(w.tags))
    for f in (OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "ost2/hessen.osm.pbf"):
        H().apply_file(str(f), locations=True)

    def drin(e, n):
        return 455000 < e < 510500 and 5450000 < n < 5500500
    tw = {i: t for i, t in tw.items() if drin(*t[:2])}
    wy = {i: w for i, w in wy.items() if any(drin(e, n) for _, e, n in w[0])}
    pickle.dump(dict(masten=tw, leitungen=wy), open(FILE, "wb"))
    print(f"{len(tw)} Masten, {len(wy)} Leitungen -> {FILE}")


def masten():
    """-> [(E, N, Oberkante, 1 = Funkmast)] aus LoD2, nur Kartenfläche, ohne die Bauwerke aus tuerme.py."""
    import lod2
    import tuerme
    from config import in_map, tiles_2km
    out, seen = [], set()
    tu = np.array(list(tuerme._utm().values()), float)[:, :2]
    for e2, n2 in tiles_2km():
        for ke, kn in ((e2, n2), (e2 + 1, n2), (e2, n2 + 1), (e2 + 1, n2 + 1)):
            b = lod2.parse(ke, kn)
            if "func" not in b or not len(b["centers"]):
                continue
            for i in np.flatnonzero(np.isin(np.asarray(b["func"]).astype(str), [FUNC, FUNK])):
                r = b["roofs"][b["roof_bid"] == i]
                r = r if len(r) else b["walls"][b["wall_bid"] == i]
                if not len(r):
                    continue
                q = r[:, :, :2].reshape(-1, 2)                     # Mitte des Umrisses (centers liegt bis 0,6 m daneben)
                x, y = (q.min(0) + q.max(0)) / 2
                if not in_map(x, y) or (round(x), round(y)) in seen or np.hypot(*(tu - [x, y]).T).min() < 8:
                    continue
                seen.add((round(x), round(y)))
                out.append((x, y, float(r[:, :, 2].max()), float(str(b["func"][i]) == FUNK)))
    return np.array(out)


class Netz:
    def __init__(self):
        self.V, self.N, self.UV, self.T = [], [], [], []

    def viereck(self, p, uv):
        """p: 4 Punkte (UTM, z) umlaufend, beidseitig sichtbar."""
        p = np.asarray(p, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            n = np.cross(p[2] - p[0], p[3] - p[0])
        n = n / max(np.linalg.norm(n), 1e-9)
        for s in (1, -1):
            i = len(self.V)
            self.V += list(p); self.N += [n * s] * 4; self.UV += list(uv)
            self.T += [(i, i + 1, i + 2), (i, i + 2, i + 3)] if s == 1 else [(i, i + 2, i + 1), (i, i + 3, i + 2)]


def gitter_tex():
    """Winkelstahl-Fachwerk: Eckstiele, Kreuzstreben, Riegel (Alphatest); rechte Hälfte voll (Isolatoren, Spitzen)."""
    S = 128
    yy, xx = np.mgrid[0:S, 0:S]
    m = (xx < 9) | (xx > S - 10) | (np.abs(xx - yy) < 5) | (np.abs(xx + yy - S) < 5) | (yy < 5)
    a = np.zeros((S, 2 * S, 4), np.uint8)
    a[:, :S, :3] = (112, 118, 118)
    a[:, :S, 3] = np.where(m, 255, 0)
    a[:, S:, :3] = (74, 64, 58)
    a[:S // 2, S:, :3] = (158, 162, 163)          # oben rechts: verzinktes Rohr, Antennen
    a[:, S:, 3] = 255
    return _dds(a)


def _dds(a, stufen=5):
    """A8R8G8B8 mit nur 5 Mip-Stufen (bis 16 x 8) und gleichbleibendem Deckungsgrad je Stufe: mit der Kette aus zaeune.py
    würden die Gitterfelder ab etwa 1 km zu vollen Flächen."""
    import struct
    from PIL import Image
    h, w = a.shape[:2]
    voll = (a[:, :w // 2, 3] > 0).mean()
    out, img = [], Image.fromarray(a, "RGBA")
    for k in range(stufen):
        x = np.asarray(img, np.uint8).copy()
        if k:
            al = x[:, :x.shape[1] // 2, 3].astype(float)
            n = max(1, int(round(voll * al.size)))
            x[:, :x.shape[1] // 2, 3] = np.where(al >= max(np.sort(al.ravel())[-n], 1.0), 255, 0)
        out.append(x[..., [2, 1, 0, 3]].tobytes())
        img = img.resize((img.width // 2, img.height // 2), Image.BOX)
    return struct.pack("<4sIIIIIII44xIIIIIIIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000, h, w, w * 4,
                       0, stufen, 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
                       0x1000 | 0x400000 | 0x8, 0, 0, 0, 0) + b"".join(out)


VOLL = [(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)]
HELL = [(0.6, 0.1), (0.9, 0.1), (0.9, 0.4), (0.6, 0.4)]


def mast(M, c, u, zg, h, bild, lang, platz=99.0):
    """Mast um c (UTM), Traverse längs u (Einheitsvektor), Fuß zg, Höhe h -> Aufhängepunkte je Seite [(links…), (rechts…)], Spitze."""
    u = np.array([u[0], u[1], 0.0])
    w = np.array([-u[1], u[0], 0.0])
    c = np.array([c[0], c[1], 0.0])
    arme, seile = BILD[bild]
    kopf = 0.9 + 0.008 * h
    fuss = min(_fuss(h), max(1.41 * platz, kopf))        # platz: Abstand zur nächsten Fahrbahnkante
    zt = arme[0][0] * h

    def breite(z):
        return fuss + (kopf - fuss) * min(z / zt, 1.0) if z <= zt else kopf + (0.35 - kopf) * (z - zt) / max(h - zt, 1e-6)
    z = -0.6
    while z < h - 0.05:
        b0 = breite(max(z, 0.0))
        z1 = min(z + max(1.15 * b0, 1.6), h)
        if h - z1 < 1.0:
            z1 = h
        b1 = breite(z1)
        e0 = [c + (a * u + b * w) * b0 / 2 + [0, 0, zg + z] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        e1 = [c + (a * u + b * w) * b1 / 2 + [0, 0, zg + z1] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            j = (i + 1) % 4
            M.viereck([e0[i], e0[j], e1[j], e1[i]], [(0, 1), (0.5, 1), (0.5, 0), (0, 0)])
        z = z1
    iso = float(np.clip(0.045 * h, 0.9, 3.6))
    punkte = {}
    for s in (-1, 1):
        for k, (f, l) in enumerate(arme):
            za, L, d = zg + f * h, l * lang, breite(f * h)
            hoch = 0.03 * h + 0.4
            n = max(2, int(round(L / 2.2)))
            for q in (-1, 1):
                for i in range(n):
                    t0, t1 = i / n, (i + 1) / n
                    pu = [c + s * u * (d / 2 + (L - d / 2) * t) + q * w * d / 2 * (1 - 0.9 * t) + [0, 0, za] for t in (t0, t1)]
                    po = [p + [0, 0, hoch * (1 - 0.9 * t)] for p, t in zip(pu, (t0, t1))]
                    M.viereck([pu[0], pu[1], po[1], po[0]], [(0, 1), (0.5, 1), (0.5, 0), (0, 0)])
        for j, (k, a) in enumerate(seile):
            p = c + s * u * arme[k][1] * lang * a + [0, 0, zg + arme[k][0] * h]
            for r in (u, w):
                M.viereck([p - 0.09 * r - [0, 0, iso], p + 0.09 * r - [0, 0, iso], p + 0.09 * r, p - 0.09 * r], VOLL)
            punkte[(s, j)] = p - [0, 0, iso]
    punkte["spitze"] = c + [0, 0, zg + h]
    return punkte


def funkmast(M, c, zg, h, dreh):
    """Funkmast: achteckiges Rohr (unter 45 m) bzw. schlanker Gittermast, oben drei Antennentafeln auf Auslegern."""
    c = np.array([c[0], c[1], 0.0])

    def ring(r, z, n):
        w = dreh + np.arange(n) * 2 * np.pi / n
        return c + np.column_stack([np.cos(w) * r, np.sin(w) * r, np.full(n, zg + z)])
    if h < 45:
        n, r0, r1 = 8, 0.012 * h + 0.22, 0.16
        zs = np.array([-0.6, h])
    else:
        n, r0, r1 = 4, 0.03 * h + 0.4, 0.55
        zs = [-0.6]
        while zs[-1] < h - 0.05:
            r = r0 + (r1 - r0) * max(zs[-1], 0) / h
            zs.append(h if h - zs[-1] < 2.6 * r else zs[-1] + 1.7 * r)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        A, B = (ring(r0 + (r1 - r0) * max(z, 0) / h, z, n) for z in (z0, z1))
        for i in range(n):
            j = (i + 1) % n
            M.viereck([A[i], A[j], B[j], B[i]], HELL if n == 8 else [(0, 1), (0.5, 1), (0.5, 0), (0, 0)])
    for zk in ((h - 1.4,) if h < 20 else (h - 1.4, h - 4.2)):
        for i in range(3):
            w = dreh + i * 2 * np.pi / 3
            d, q = np.array([np.cos(w), np.sin(w), 0.0]), np.array([-np.sin(w), np.cos(w), 0.0])
            m = c + d * (r1 + 0.45) + [0, 0, zg + zk]
            for nrm, seite, b in ((d, q, 0.14), (q, d, 0.06)):
                for s in (-1, 1):
                    f = m + nrm * s * (0.06 if b > 0.1 else 0.14)
                    M.viereck([f - seite * b - [0, 0, 1.0], f + seite * b - [0, 0, 1.0], f + seite * b + [0, 0, 1.0],
                               f - seite * b + [0, 0, 1.0]], HELL)
            a = c + [0, 0, zg + zk]
            M.viereck([a - [0, 0, .04], m - [0, 0, .04], m + [0, 0, .04], a + [0, 0, .04]], HELL)


def seil(M, a, b, r=0.035, hang=DURCHHANG):
    """Leiterseil als dreikantiges Band mit Durchhang (Parabel)."""
    L = np.linalg.norm(b - a)
    n = int(np.clip(round(L / 40), 4, 12))
    t = np.linspace(0, 1, n + 1)
    P = a + (b - a) * t[:, None]
    P[:, 2] -= 4 * hang * L * t * (1 - t)
    q = np.array([-(b - a)[1], (b - a)[0], 0.0]); q /= max(np.linalg.norm(q), 1e-9)
    ecken = [q * r + [0, 0, -r / 2], -q * r + [0, 0, -r / 2], np.array([0, 0, r])]
    i0 = len(M.V)
    for p in P:
        for e in ecken:
            M.V.append(p + e); M.N.append(e / np.linalg.norm(e)); M.UV.append((0.75, 0.75))
    for k in range(n):
        for i in range(3):
            j = (i + 1) % 3
            A, B, C, D = i0 + 3 * k + i, i0 + 3 * k + j, i0 + 3 * k + 3 + j, i0 + 3 * k + 3 + i
            f = [(A, B, C), (A, C, D)]
            nrm = np.cross(M.V[B] - M.V[A], M.V[C] - M.V[A])
            M.T += f if nrm @ (ecken[i] + ecken[j]) > 0 else [x[::-1] for x in f]


def build(aus=AUSGABE):
    from scipy.spatial import cKDTree
    from build import to_ac
    from geo import sample
    from kn5 import KN5
    R = masten()
    O = pickle.load(open(FILE, "rb"))
    ids = [i for i, t in O["masten"].items() if t[2]["power"] != "pole"]
    D, J = cKDTree(np.array([O["masten"][i][:2] for i in ids])).query(R[:, :2])
    von = {}                                          # OSM-Knoten -> Mast (nur der nächste)
    for m in np.argsort(D):
        if D[m] < FANG and not R[m, 3] and ids[J[m]] not in von:
            von[ids[J[m]]] = int(m)
    paare, nachbar, volt = [], collections.defaultdict(list), collections.defaultdict(int)
    for p, g in O["leitungen"].values():
        tw = [(r, e, n) for r, e, n in p if r in O["masten"]]
        v = max([int(x) for x in str(g.get("voltage", "")).split(";") if x.isdigit()] or [0])
        for k, (r, e, n) in enumerate(tw):
            if r not in von:
                continue
            m = von[r]
            volt[m] = max(volt[m], v)
            for q in (k - 1, k + 1):
                if 0 <= q < len(tw):
                    d = np.array([tw[q][1] - R[m, 0], tw[q][2] - R[m, 1]])
                    if np.linalg.norm(d) > 5:
                        nachbar[m].append(d / np.linalg.norm(d))
            if k + 1 < len(tw) and tw[k + 1][0] in von:
                a, b = sorted((m, von[tw[k + 1][0]]))
                if a != b and np.hypot(*(R[a, :2] - R[b, :2])) < 700:
                    paare.append((a, b))
    paare = sorted(set(paare))
    tree = cKDTree(R[:, :2])
    zg = np.asarray(sample(R[:, 0], R[:, 1]), float)
    nach_osm = {m: O["masten"][i][2] for i, m in von.items()}
    je = collections.defaultdict(Netz)
    import shapely
    from roads import load_roads
    rs = [r for r in load_roads() if not r["tunnel"] and not r["bridge"]]
    rt = shapely.STRtree([r["line"] for r in rs])
    haenge, zaehl = [], collections.Counter()
    for m in range(len(R)):
        if R[m, 3]:
            funkmast(je[("mast", int(R[m, 0] // 2000), int(R[m, 1] // 2000))], R[m, :2], zg[m],
                     float(np.clip(R[m, 2] - zg[m], 8.0, 105.0)), (R[m, 0] * 7 + R[m, 1]) % 6.28)
            zaehl["Funkmast"] += 1
            haenge.append(None)
            continue
        ds = nachbar.get(m)
        if not ds:                                    # ohne Leitung in OSM: quer zum nächsten Nachbarmast
            _, j = tree.query(R[m, :2], k=2)
            d = R[j[1], :2] - R[m, :2]
            ds = [d / max(np.linalg.norm(d), 1e-9)]
            zaehl["ohne OSM-Leitung"] += 1
        A = sum(np.outer(d, d) for d in ds)           # mittlere Leitungsachse (Vorzeichen egal)
        # an Winkelmasten: Winkelhalbierende der beiden Richtungen
        w = np.linalg.eigh(A)[1][:, -1]
        u = np.array([w[1], -w[0]])
        h = float(np.clip(R[m, 2] - zg[m], 8.0, 105.0))
        bild = str(nach_osm.get(m, {}).get("design", "")).split(";")[0]
        if bild not in BILD:
            bild = "donau" if h >= 27 else "one-level"
        lang = {380000: 14.0, 220000: 11.0, 110000: 7.5}.get(volt.get(m, 0), 7.5 if h < 45 else 11.0)
        lang = min(lang, 0.27 * h + 0.8)
        zaehl[bild] += 1
        pk = shapely.Point(R[m, :2])
        platz = min([rs[i]["line"].distance(pk) - rs[i]["w"] / 2 for i in rt.query(pk, predicate="dwithin", distance=25.0)] or [99.0])
        zaehl["Fuß an Straße verkleinert"] += 1.41 * (platz - 0.3) < 0.12 * h + 0.9
        zaehl["Mastmitte < 1 m an/in Fahrbahn"] += platz < 1.0
        haenge.append((u, mast(je[("mast", int(R[m, 0] // 2000), int(R[m, 1] // 2000))], R[m, :2], u, zg[m], h, bild, lang, platz - 0.3)))
    for a, b in paare:
        (ua, pa), (ub, pb) = haenge[a], haenge[b]
        s = 1 if ua @ ub >= 0 else -1
        mi = (R[a, :2] + R[b, :2]) / 2
        M = je[("seil", int(mi[0] // 1000), int(mi[1] // 1000))]
        na, nb = (max(k[1] for k in p if k != "spitze") + 1 for p in (pa, pb))
        # Durchhang so weit verringern, dass die untersten Seile FREI m über dem Gelände bleiben (Hanglagen)
        t = np.linspace(0, 1, 25)[1:-1]
        za, zb = (min(q[2] for k_, q in p.items() if k_ != "spitze") for p in (pa, pb))
        gl = np.asarray(sample(R[a, 0] + (R[b, 0] - R[a, 0]) * t, R[a, 1] + (R[b, 1] - R[a, 1]) * t), float)
        luft = za + (zb - za) * t - gl - min(FREI, za - zg[a], zb - zg[b])
        L_ = float(np.hypot(*(R[a, :2] - R[b, :2])))
        hang = float(np.clip(np.nanmin(luft / (4 * L_ * t * (1 - t))), 0.004, DURCHHANG))
        zaehl["Durchhang verringert"] += hang < DURCHHANG
        tief = np.nanmin(za + (zb - za) * t - gl - 4 * hang * L_ * t * (1 - t)) < 4
        for j in range(0 if tief else min(na, nb)):
            for t_ in (-1, 1):
                seil(M, pa[(t_, j)], pb[(t_ * s, j)], hang=hang)
        if tief:
            zaehl["Spannfeld ohne Seile (zu nah am Boden)"] += 1
            print("  ohne Seile:", np.round(R[a, :2]), np.round(R[b, :2]))
            continue
        seil(M, pa["spitze"], pb["spitze"], 0.025, hang=hang)
    k = KN5("freileitung")
    k.add_texture("fl_gitter.dds", gitter_tex())
    pr = {"ksAmbient": 0.42, "ksDiffuse": 0.42, "ksSpecular": 0.08, "ksSpecularEXP": 14.0, "ksEmissive": (0.0, 0.0, 0.0)}
    k.add_material("fl_gitter", "ksPerPixelAT", dict(pr, ksAlphaRef=0.5), {"txDiffuse": "fl_gitter.dds"}, alpha_tested=True)
    k.add_material("fl_seil", "ksPerPixel", dict(pr, ksAlphaRef=0.0), {"txDiffuse": "fl_gitter.dds"})
    nt = collections.Counter()
    for (art, x, y), M in sorted(je.items()):
        V, N = np.array(M.V), np.array(M.N)
        k.add_mesh(f"fl_{art}_{x}_{y}", to_ac(V[:, 0], V[:, 1], V[:, 2]), np.array(M.T),
                   "fl_gitter" if art == "mast" else "fl_seil", normals=np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32),
                   uv=np.array(M.UV, np.float32), cast_shadows=False, lod_out=SICHT_MAST if art == "mast" else SICHT_SEIL)
        nt[art] += len(M.T)
    k.write(Path(aus))
    print(f"{len(R)} Masten {dict(zaehl)}, {len(paare)} Spannfelder, Dreiecke {dict(nt)}, {len(je)} Netze -> {aus}")
    return R


if __name__ == "__main__":
    osm() if sys.argv[1:] == ["osm"] else build()
