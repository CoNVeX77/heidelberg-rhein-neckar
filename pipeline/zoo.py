"""Zoo Heidelberg (zoo.kn5).

Grundlage: OSM-Daten des Zoogeländes (build/zoo/scan.py -> build/zoo/osm.pkl; © OpenStreetMap-Mitwirkende, ODbL):
Umriss, Besucherwege, Gehege (attraction=animal), Zäune, Teiche, Sandflächen. Die Häuser bleiben die amtlichen
LoD2-Körper des Blocks 475_5472. Dazu kommen
  - Wege, Wasser und Sand als Flächen auf dem gebauten Gelände (Höhen aus dem Block-KN5),
  - Maschendrahtzäune um Gehege und Gelände,
  - einfache Tierfiguren in den benannten Gehegen (Elefanten, Zebras, Kamele, Löwen, Tiger …),
  - im Afrika-Gehege eine 38 m hohe, dicke Riesenechse (EIGENER Entwurf, keine Nachbildung einer Filmfigur),
    die über Bäume und Häuser hinweg von außen zu sehen ist. Kollision: Echse und Außenzaun.
Keine Schriftzüge, keine Logos.

    python zoo.py     -> build/zoo.kn5
"""
import pickle

import numpy as np

from config import BUILD

BLOCK = (475, 5472)
OSM = BUILD / "zoo" / "osm.pkl"
LOD_KLEIN, LOD_ECHSE = 900.0, 8000.0
ECHSE = (475431.0, 5473707.0)               # Mitte Afrika-Gehege
ECHSE_KURS = -35.0                          # Blickrichtung (Grad gegen Ost, gegen den Uhrzeigersinn): zum Eingang/Berliner Straße
WEG_B = {"footway": 2.6, "path": 2.0, "service": 3.6, "steps": 2.0}
ZAUN_H, AUSSEN_H = 1.5, 2.2

# Gehege -> (Tierart, Anzahl)
TIERE = {"Elefanten": ("elefant", 3), "Afrika-Gehege": ("zebra", 5), "Löwe": ("loewe", 2), "Tiger": ("tiger", 2), "Kamele": ("kamel", 3),
         "Alpaka": ("alpaka", 3), "Esel": ("esel", 4), "Kängurus": ("kaenguru", 5), "Riesenschildkröten": ("schildkroete", 3),
         "Mähnenrobbe": ("robbe", 2), "Schwein": ("schwein", 2), "Streichelzoo": ("ziege", 5)}
# Art -> (Rumpflänge, Schulterhöhe, Breite, Halslänge, Kopflänge, Material)
ARTEN = {"elefant": (4.4, 3.0, 1.9, 0.3, 1.3, "zoo_grau"), "zebra": (2.2, 1.3, 0.6, 0.7, 0.6, "zoo_zebra"), "kudu": (2.0, 1.4, 0.55, 0.8, 0.5, "zoo_braun"),
         "loewe": (2.0, 1.0, 0.6, 0.3, 0.5, "zoo_sand"), "tiger": (2.2, 1.0, 0.6, 0.3, 0.5, "zoo_tiger"), "kamel": (2.6, 1.9, 0.8, 1.1, 0.6, "zoo_sand"),
         "alpaka": (1.3, 0.95, 0.5, 0.8, 0.35, "zoo_weiss"), "esel": (1.6, 1.1, 0.5, 0.5, 0.5, "zoo_grau"), "schwein": (1.3, 0.6, 0.5, 0.05, 0.4, "zoo_rosa"),
         "ziege": (1.0, 0.6, 0.35, 0.3, 0.3, "zoo_weiss")}


class Netz:
    """Sammelt Dreiecke je (Name, Material) mit eigenen Normalen; jede Fläche in beiden Drehrichtungen."""

    def __init__(self):
        self.parts = {}

    def add(self, name, mat, P, N, U, T):
        Pl, Nl, Ul, Tl, n = self.parts.setdefault((name, mat), ([], [], [], [], [0]))
        P, T = np.asarray(P, float).reshape(-1, 3), np.asarray(T, int).reshape(-1, 3)
        Pl.append(P)
        Nl.append(np.broadcast_to(np.asarray(N, float), P.shape))
        Ul.append(np.asarray(U, float).reshape(-1, 2))
        Tl.append(np.vstack([T, T[:, ::-1]]) + n[0])
        n[0] += len(P)


class Boden:
    """Höhe der gebauten Geländefläche (1GRASS/1ROAD des Block-KN5) an beliebigen Punkten."""

    def __init__(self, bounds, block=None):               # block: anderer Block (sportzentrum.py)
        import shapely
        from kn5_read import read
        block = block or BLOCK
        f = BUILD / "kn5" / f"block_{block[0]}_{block[1]}.kn5"
        _, _, meshes, _ = read(f)
        x0, y0, x1, y1 = bounds
        T = []
        for m in meshes:
            if not (m["name"].startswith("1GRASS") or m["name"].startswith("1ROAD")) or "far" in m["name"] or "_br_" in m["name"]:
                continue
            v = np.asarray(m["v"])[:, :3]
            t = v[np.asarray(m["i"]).reshape(-1, 3)]
            t = np.stack([t[:, :, 0] + 476000, 5469000 - t[:, :, 2], t[:, :, 1] + 100], 2)
            k = (t[:, :, 0].max(1) > x0) & (t[:, :, 0].min(1) < x1) & (t[:, :, 1].max(1) > y0) & (t[:, :, 1].min(1) < y1)
            T.append(t[k])
        self.T = np.concatenate(T)
        self.tree = shapely.STRtree(shapely.polygons(self.T[:, :, :2]))
        self.shapely = shapely

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        idx = self.tree.nearest(self.shapely.points(xy))
        t = self.T[idx]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        n = np.cross(b - a, c - a)
        n[np.abs(n[:, 2]) < 1e-9, 2] = 1e-9
        return a[:, 2] - (n[:, 0] * (xy[:, 0] - a[:, 0]) + n[:, 1] * (xy[:, 1] - a[:, 1])) / n[:, 2]


def daten():
    """OSM-Objekte im Zoo -> dict(zoo=Polygon, wege, flaechen, zaeune, gehege, wasser, sand)."""
    import shapely
    g = pickle.load(open(OSM, "rb"))
    zoo = shapely.Polygon([o for o in g if o["tags"].get("tourism") == "zoo"][0]["xy"])
    d = dict(zoo=zoo, wege=[], plaetze=[], zaeune=[], gehege=[], wasser=[], sand=[], haeuser=[])
    for o in g:
        t = o["tags"]
        if o.get("node") or len(o["xy"]) < 2:
            continue
        ln = shapely.LineString(o["xy"])
        if not ln.intersects(zoo):
            continue
        pg = shapely.Polygon(o["xy"]) if o.get("closed") and len(o["xy"]) >= 4 else None
        if pg is not None and not pg.is_valid:
            pg = pg.buffer(0)
        hw = t.get("highway")
        if hw in WEG_B and pg is None:
            d["wege"].append((ln, WEG_B[hw]))
        elif hw == "pedestrian" and pg is not None:
            d["plaetze"].append(pg)
        if t.get("barrier") in ("fence", "wall"):
            d["zaeune"].append(ln)
        if t.get("attraction") in ("animal", "petting_zoo") and pg is not None:
            d["gehege"].append((t.get("name", ""), pg))
            if t.get("barrier") != "fence":
                d["zaeune"].append(ln)
        if t.get("natural") == "water" and pg is not None:
            d["wasser"].append(pg)
        if t.get("natural") == "sand" and pg is not None:
            d["sand"].append(pg)
        if "building" in t and pg is not None:
            d["haeuser"].append(pg)
    return d


def _drape(m, name, mat, flaeche, boden, dz, tw, raster=3.0):
    """Fläche (shapely) als Dreiecksnetz auf das Gelände legen."""
    import shapely
    for pg in getattr(flaeche, "geoms", [flaeche]):
        if pg.is_empty or pg.geom_type != "Polygon" or pg.area < 1.0:
            continue
        x0, y0, x1, y1 = pg.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1 + raster, raster), np.arange(y0, y1 + raster, raster))
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        pts = pts[shapely.contains_xy(pg.buffer(-0.4), pts[:, 0], pts[:, 1])]
        rand = [np.asarray(shapely.segmentize(r, raster).coords) for r in [pg.exterior, *pg.interiors]]
        alle = shapely.MultiPoint(np.vstack([pts, *rand]))
        tri = shapely.delaunay_triangles(alle)
        T = np.array([np.asarray(t.exterior.coords)[:3] for t in tri.geoms])
        if not len(T):
            continue
        c = T.mean(1)
        T = T[shapely.contains_xy(pg, c[:, 0], c[:, 1])]
        P = T.reshape(-1, 2)
        z = boden(P) + dz
        m.add(name, mat, np.column_stack([P, z]), (0, 0, 1.0), P / tw, np.arange(len(P)).reshape(-1, 3))


def _zaun(m, name, linie, boden, h, mat="zoo_zaun"):
    import shapely
    xy = np.asarray(shapely.segmentize(linie, 3.0).coords)
    z = boden(xy)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    for i in range(len(xy) - 1):
        P = [(*xy[i], z[i] - 0.1), (*xy[i + 1], z[i + 1] - 0.1), (*xy[i + 1], z[i + 1] + h), (*xy[i], z[i] + h)]
        U = [(s[i] / 2.0, 0), (s[i + 1] / 2.0, 0), (s[i + 1] / 2.0, -h / 2.0), (s[i] / 2.0, -h / 2.0)]
        m.add(name, mat, P, (0, 1.0, 0) if False else (0, 0, 1.0), U, [[0, 1, 2], [0, 2, 3]])


class Figur:
    """Körper in eigenen Koordinaten (x vorn, y links, z oben), an Ort o mit Kurs (Grad) in die Welt gesetzt."""

    def __init__(self, m, name, o, kurs, mass=1.0):
        self.m, self.name, self.o, self.s = m, name, np.asarray(o, float), mass
        w = np.radians(kurs)
        self.R = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1.0]])

    def welt(self, L):
        return (np.asarray(L, float) * self.s) @ self.R.T + self.o

    def quader(self, mat, c, g, tw=1.0):
        c, g = np.asarray(c, float), np.asarray(g, float) / 2
        for ax in range(3):
            for sg in (-1, 1):
                a1, a2 = (ax + 1) % 3, (ax + 2) % 3
                e = []
                for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = c.copy()
                    p[ax] += sg * g[ax]
                    p[a1] += u * g[a1]
                    p[a2] += v * g[a2]
                    e.append(p)
                n = np.zeros(3)
                n[ax] = sg
                uv = [(0, 0), (2 * g[a1] / tw, 0), (2 * g[a1] / tw, -2 * g[a2] / tw), (0, -2 * g[a2] / tw)]
                self.m.add(self.name, mat, self.welt(e), n @ self.R.T, uv, [[0, 1, 2], [0, 2, 3]])

    def ellipsoid(self, mat, c, r, neigung=0.0, nu=16, nv=10, tw=4.0):
        """Ellipsoid um c mit Halbachsen r, um die Querachse geneigt (Grad, positiv = Nase nach unten)."""
        lon, lat = np.meshgrid(np.linspace(0, 2 * np.pi, nu + 1), np.linspace(-np.pi / 2, np.pi / 2, nv + 1))
        e = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).reshape(-1, 3)
        r = np.asarray(r, float)
        k = np.radians(neigung)
        Q = np.array([[np.cos(k), 0, np.sin(k)], [0, 1, 0], [-np.sin(k), 0, np.cos(k)]])
        P = (e * r) @ Q.T + np.asarray(c, float)
        N = (e / r) @ Q.T
        N /= np.linalg.norm(N, axis=1)[:, None]
        i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
        a = (i * (nu + 1) + j).ravel()
        T = np.vstack([np.stack([a, a + 1, a + nu + 2], 1), np.stack([a, a + nu + 2, a + nu + 1], 1)])
        uv = np.stack([lon.ravel() / (2 * np.pi) * max(1, round(2 * np.pi * r[:2].mean() * self.s / tw)), -lat.ravel() / np.pi * max(1, round(np.pi * r[2] * self.s / tw))], 1)
        self.m.add(self.name, mat, self.welt(P), N @ self.R.T, uv, T)

    def schlauch(self, mat, achse, radien, nu=14, tw=4.0):
        """Verjüngter Schlauch entlang einer Mittellinie (Schwanz)."""
        A, rad = np.asarray(achse, float), np.asarray(radien, float)
        t = np.gradient(A, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        P, N, U = [], [], []
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        for q, d, r_, si in zip(A, t, rad, s):
            b1 = np.cross(d, [0, 0, 1.0])
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(b1, d)
            w = np.linspace(0, 2 * np.pi, nu + 1)
            n = np.cos(w)[:, None] * b1 + np.sin(w)[:, None] * b2
            P.append(q + n * r_)
            N.append(n)
            U.append(np.column_stack([w / (2 * np.pi) * 3, np.full(nu + 1, -si / tw)]))
        nv = len(A) - 1
        i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
        a = (i * (nu + 1) + j).ravel()
        T = np.vstack([np.stack([a, a + 1, a + nu + 2], 1), np.stack([a, a + nu + 2, a + nu + 1], 1)])
        N = np.vstack(N)
        self.m.add(self.name, mat, self.welt(np.vstack(P)), N @ self.R.T, np.vstack(U), T)

    def platte(self, mat, pts):
        """Flaches Vieleck (Fächer um den ersten Punkt), z. B. Rückenplatte."""
        P = np.asarray(pts, float)
        T = [[0, i, i + 1] for i in range(1, len(P) - 1)]
        self.m.add(self.name, mat, self.welt(P), (0, 0, 1.0), P[:, [0, 2]] / 3.0, T)


def riesenechse(m, o, kurs):
    """Dicke aufrechte Riesenechse, rund 38 m hoch (eigener Entwurf)."""
    f = Figur(m, "1WALL_zoo_echse", o, kurs)
    H = "zoo_echse"
    f.ellipsoid(H, (0, 0, 13.5), (9.5, 10.2, 11.5), nu=20, nv=12)             # Bauch
    f.ellipsoid(H, (3.0, 0, 24.5), (7.0, 7.6, 7.5), nu=18, nv=10)             # Brust
    f.ellipsoid(H, (5.5, 0, 30.5), (4.6, 5.0, 4.6))                           # Hals
    f.ellipsoid(H, (8.5, 0, 34.6), (5.2, 3.7, 3.2), neigung=8)                # Schädel
    f.ellipsoid(H, (12.6, 0, 34.0), (3.7, 2.8, 2.1), neigung=10)              # Schnauze
    f.ellipsoid(H, (11.6, 0, 31.6), (3.8, 2.5, 1.0), neigung=28)              # Unterkiefer, Maul offen
    f.ellipsoid("zoo_maul", (10.8, 0, 32.7), (3.0, 2.0, 0.9), neigung=18, nu=10, nv=6)
    for sy in (-1, 1):
        f.ellipsoid("zoo_auge", (10.6, sy * 2.75, 36.0), (0.75, 0.5, 0.6), nu=8, nv=6)
        f.ellipsoid(H, (10.2, sy * 2.6, 36.9), (1.5, 0.9, 0.5), neigung=15, nu=8, nv=5)          # Brauenwulst
        f.ellipsoid(H, (1.0, sy * 8.2, 7.2), (5.2, 4.6, 8.0))                                    # Oberschenkel
        f.ellipsoid(H, (4.5, sy * 8.6, 1.5), (6.0, 3.7, 2.0))                                    # Fuß
        for dy in (-2.0, 0.0, 2.0):
            f.ellipsoid("zoo_kralle", (10.3, sy * 8.6 + dy, 0.7), (1.7, 0.7, 0.8), nu=8, nv=5)
        f.ellipsoid(H, (8.3, sy * 7.4, 24.0), (3.4, 1.7, 1.7), neigung=35, nu=10, nv=6)          # kurzer Arm
        f.ellipsoid(H, (11.2, sy * 7.2, 21.6), (1.5, 1.3, 1.3), nu=8, nv=6)
        for dy in (-0.7, 0.0, 0.7):
            f.ellipsoid("zoo_kralle", (12.4, sy * 7.2 + dy, 21.0), (0.9, 0.25, 0.3), neigung=30, nu=6, nv=4)
        for i in range(5):                                                                        # Zähne
            f.ellipsoid("zoo_kralle", (10.2 + i * 1.15, sy * (2.2 - i * 0.28), 32.9), (0.28, 0.28, 0.75), nu=6, nv=4)
    schw = np.array([(-6, 0, 11), (-12, 0, 7.5), (-18, 0.6, 5.2), (-24, 2.4, 3.6), (-30, 6.0, 2.5), (-35, 11, 1.7), (-38.5, 17, 1.0), (-40, 23, 0.5)])
    f.schlauch(H, schw, [8.0, 6.3, 4.9, 3.7, 2.7, 1.8, 1.0, 0.25])
    # Rückenplatten: vom Hinterkopf über den Rücken bis auf den Schwanz
    kamm = [((5.0, 0, 37.2), 2.2), ((1.8, 0, 34.8), 3.0), ((-2.2, 0, 31.2), 4.0), ((-6.0, 0, 26.6), 4.6), ((-9.0, 0, 21.0), 4.4),
            ((-11.8, 0, 15.8), 3.8), ((-15.5, 0.3, 11.2), 3.0), ((-21, 1.5, 7.6), 2.3), ((-27, 4.2, 5.4), 1.7), ((-32.5, 8.5, 3.9), 1.2)]
    for i, (p, h) in enumerate(kamm):
        p = np.array(p)
        q = np.array(kamm[i + 1][0]) if i + 1 < len(kamm) else p + (p - np.array(kamm[i - 1][0]))
        d = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-d[2], 0, d[0]])
        nrm = -nrm if nrm[2] < 0 and abs(d[2]) < 0.5 else nrm
        if nrm @ np.array([-1.0, 0, 0.6]) < 0:
            nrm = -nrm
        b = h * 0.42
        innen = p - nrm * h * 0.5
        f.platte("zoo_platte", [innen - d * b, innen + d * b, p + d * b * 0.8 + nrm * h * 0.45, p + d * 0.1 * b + nrm * h, p - d * b * 0.9 + nrm * h * 0.5])
    return f


def _vierbeiner(m, o, kurs, art):
    L, Hh, W, nl, hl, mat = ARTEN[art]
    f = Figur(m, "zoo_tiere", o, kurs)
    f.quader(mat, (0, 0, Hh * 0.74), (L, W, Hh * 0.44))
    for sx in (-1, 1):
        for sy in (-1, 1):
            f.quader(mat, (sx * L * 0.38, sy * W * 0.32, Hh * 0.27), (L * 0.13, W * 0.3, Hh * 0.54))
    hx = L * 0.5 + nl * 0.25
    f.quader(mat, (hx, 0, Hh * 0.86 + nl * 0.4), (max(L * 0.15, 0.2), W * 0.5, nl + Hh * 0.2))
    f.quader(mat, (hx + hl * 0.45, 0, Hh * 0.95 + nl * 0.85), (hl, W * 0.56, hl * 0.55))
    if art == "elefant":
        f.quader(mat, (hx + hl * 0.95, 0, Hh * 0.55), (0.34, 0.34, Hh * 0.75))                    # Rüssel
        for sy in (-1, 1):
            f.quader(mat, (hx + 0.1, sy * (W * 0.3 + 0.55), Hh * 0.98), (0.12, 1.1, 1.3))          # Ohren
            f.quader("zoo_weiss", (hx + hl * 0.9, sy * 0.35, Hh * 0.72), (0.9, 0.09, 0.09))        # Stoßzähne
    if art == "kamel":
        f.quader(mat, (-L * 0.05, 0, Hh * 1.06), (L * 0.4, W * 0.6, Hh * 0.22))                    # Höcker
    if art == "loewe":
        f.quader("zoo_braun", (hx - 0.05, 0, Hh * 0.95 + nl * 0.6), (0.45, W * 0.95, 0.75))        # Mähne
    f.quader(mat, (-L * 0.56, 0, Hh * 0.7), (L * 0.12, 0.08, 0.08))                                # Schwanz


def _sonderfigur(m, o, kurs, art):
    f = Figur(m, "zoo_tiere", o, kurs)
    if art == "kaenguru":
        f.quader("zoo_rotbraun", (0, 0, 0.75), (0.5, 0.42, 0.9))
        f.quader("zoo_rotbraun", (0.2, 0, 1.35), (0.3, 0.25, 0.35))
        f.quader("zoo_rotbraun", (-0.65, 0, 0.3), (1.0, 0.16, 0.16))
        for sy in (-1, 1):
            f.quader("zoo_rotbraun", (0.1, sy * 0.2, 0.15), (0.55, 0.14, 0.3))
    elif art == "schildkroete":
        f.quader("zoo_braun", (0, 0, 0.3), (1.1, 0.85, 0.45))
        f.quader("zoo_grau", (0.7, 0, 0.3), (0.35, 0.2, 0.18))
    elif art == "robbe":
        f.quader("zoo_dunkel", (0, 0, 0.35), (2.0, 0.7, 0.6))
        f.quader("zoo_dunkel", (1.1, 0, 0.75), (0.5, 0.4, 0.7))
    elif art == "flamingo":
        f.quader("zoo_pink", (0, 0, 0.42), (0.05, 0.05, 0.85))
        f.quader("zoo_pink", (0, 0, 0.98), (0.5, 0.24, 0.3))
        f.quader("zoo_pink", (0.28, 0, 1.4), (0.07, 0.07, 0.6))
        f.quader("zoo_pink", (0.36, 0, 1.68), (0.2, 0.09, 0.1))


def _punkte_in(pg, n, r, sperre):
    """n zufällige Punkte in pg (2 m vom Rand, nicht in sperre)."""
    import shapely
    innen = pg.buffer(-2.0)
    if innen.is_empty:
        innen = pg.buffer(-0.5)
    innen = innen.difference(sperre)
    out = []
    x0, y0, x1, y1 = innen.bounds if not innen.is_empty else (0, 0, 0, 0)
    for _ in range(4000):
        if len(out) >= n or innen.is_empty:
            break
        p = np.array([r.uniform(x0, x1), r.uniform(y0, y1)])
        if shapely.contains_xy(innen, *p) and all(np.linalg.norm(p - q) > 4.0 for q in out):
            out.append(p)
    return out


def modell():
    import shapely
    d = daten()
    zoo = d["zoo"]
    boden = Boden(zoo.buffer(30).bounds)
    m = Netz()
    haeuser = shapely.union_all(d["haeuser"]) if d["haeuser"] else shapely.Polygon()
    wasser = shapely.union_all(d["wasser"]).intersection(zoo) if d["wasser"] else shapely.Polygon()
    sand = shapely.union_all(d["sand"]).intersection(zoo).difference(wasser) if d["sand"] else shapely.Polygon()
    wege = shapely.union_all([ln.buffer(w / 2, cap_style="round") for ln, w in d["wege"]] + d["plaetze"])
    wege = wege.intersection(zoo.buffer(4)).difference(haeuser.buffer(0.3)).difference(wasser)
    _drape(m, "zoo_wege", "zoo_weg", wege, boden, 0.07, 3.0)
    _drape(m, "zoo_sand", "zoo_sandflaeche", sand.difference(wege).difference(haeuser), boden, 0.05, 4.0)
    _drape(m, "zoo_wasser", "zoo_wasser", wasser, boden, 0.10, 6.0)
    for ln in d["zaeune"]:
        teil = ln.difference(haeuser.buffer(0.2))
        for g in getattr(teil, "geoms", [teil]):
            if g.geom_type == "LineString" and g.length > 1.0:
                _zaun(m, "zoo_zaun", g, boden, ZAUN_H)
    _zaun(m, "1WALL_zoo_aussenzaun", zoo.exterior, boden, AUSSEN_H)
    # Tiere
    r = np.random.default_rng(7)
    sperre = shapely.union_all([haeuser.buffer(1.5), wasser.buffer(0.5), shapely.Point(ECHSE).buffer(46)])
    ntier = 0
    for name, pg in d["gehege"]:
        if name not in TIERE:
            continue
        art, n = TIERE[name]
        frei = sperre if art != "robbe" else haeuser.buffer(1.0)
        for i, p in enumerate(_punkte_in(pg, n, r, frei)):
            z = float(boden(p)[0])
            a = "kudu" if art == "zebra" and i >= 3 else art
            (_vierbeiner if a in ARTEN else _sonderfigur)(m, (*p, z - 0.03), r.uniform(0, 360), a)
            ntier += 1
    if d["wasser"]:
        teich = max(d["wasser"], key=lambda g: g.area)
        for p in _punkte_in(teich.buffer(3.0), 12, r, haeuser.buffer(1.0))[:12]:
            _sonderfigur(m, (*p, float(boden(p)[0]) + 0.05), r.uniform(0, 360), "flamingo")
            ntier += 1
    ze = float(boden(ECHSE)[0])
    riesenechse(m, (*ECHSE, ze - 0.4), ECHSE_KURS)
    info = dict(wege_m2=round(wege.area), wasser_m2=round(wasser.area), zaun_m=round(sum(l.length for l in d["zaeune"]) + zoo.exterior.length),
                gehege=len(d["gehege"]), tiere=ntier, echse_fuss=round(ze, 1))
    return m, info


def _tex_rausch(farbe, S=256, amp=14, seed=1, fleck=0.0):
    from scipy import ndimage
    r = np.random.default_rng(seed)
    img = np.empty((S, S, 3), np.float32)
    img[:] = farbe
    img += r.normal(0, amp, (S, S, 1))
    if fleck:
        gro = ndimage.gaussian_filter(r.normal(0, 1, (S, S)), 10, mode="wrap")
        img *= (1 + fleck * gro / np.abs(gro).max())[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_haut(S=256):
    """Schuppenhaut der Echse: dunkles Graugrün mit Wabenlinien."""
    img = _tex_rausch((54, 68, 56), S, 9, 5, 0.35).astype(np.float32)
    y, x = np.mgrid[0:S, 0:S]
    waben = (np.abs(((x + (y // 16 % 2) * 8) % 16) - 8) < 1.2) | (y % 16 < 1.5)
    img[waben] *= 0.72
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_streifen(hell, dunkel, S=64):
    img = np.empty((S, S, 3), np.uint8)
    img[:] = hell
    img[:, (np.arange(S) // 5) % 2 == 0] = dunkel
    return img


def build():
    import parks_build
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("zoo")
    bilder = {"zoo_echse": _tex_haut, "zoo_weg": lambda: _tex_rausch((186, 172, 148), amp=10, seed=2, fleck=0.12),
              "zoo_sandflaeche": lambda: _tex_rausch((206, 186, 140), amp=9, seed=3, fleck=0.15),
              "zoo_wasser": lambda: _tex_rausch((58, 92, 96), amp=4, seed=4, fleck=0.2),
              "zoo_zebra": lambda: _tex_streifen((236, 236, 232), (34, 34, 36)), "zoo_tiger": lambda: _tex_streifen((214, 126, 44), (40, 30, 24)),
              "zoo_platte": lambda: _tex_rausch((132, 146, 140), amp=10, seed=6, fleck=0.3)}
    flach = {"zoo_grau": (128, 126, 124), "zoo_sand": (196, 164, 110), "zoo_braun": (112, 82, 56), "zoo_weiss": (232, 228, 218), "zoo_rosa": (226, 170, 160),
             "zoo_rotbraun": (160, 100, 66), "zoo_dunkel": (60, 54, 50), "zoo_pink": (240, 130, 140), "zoo_auge": (236, 200, 40), "zoo_kralle": (226, 220, 200),
             "zoo_maul": (150, 40, 44)}
    glanz = {"zoo_wasser": 0.6, "zoo_echse": 0.12, "zoo_auge": 0.5, "zoo_kralle": 0.2}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        if mat == "zoo_zaun":
            k.add_texture("zoo_zaun.dds", parks_build._fence_dds())
            k.add_material(mat, "ksPerPixelAT", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                                 "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5}, {"txDiffuse": "zoo_zaun.dds"}, alpha_tested=True)
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.36, "ksDiffuse": 0.46, "ksSpecular": glanz.get(mat, 0.03), "ksSpecularEXP": 30.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, N, Uv, T, _) in sorted(m.parts.items()):
        P, N = np.vstack(P), np.vstack(N)
        echse = "echse" in name
        k.add_mesh(f"{name}_{mat}", to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, normals=np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32),
                   uv=np.vstack(Uv).astype(np.float32), lod_out=LOD_ECHSE if echse else LOD_KLEIN, cast_shadows=echse or "tiere" in name)
        ntri += len(np.vstack(T))
    out = BUILD / "zoo.kn5"
    k.write(out)
    print(f"Zoo: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
