"""Park-Ausstattung aus data/osm/parks.pkl -> build/parks.kn5.

Einfache, frei gestaltete Modelle (keine Vorlage kopiert): Schaukel, Rutsche, Federwippe, Kletterturm, Spielhaus, Wippe,
Karussell, Reck, Sandkasten, Brunnen, Denkmal, Papierkorb, Parkleuchte (mit Licht), Zaun, Hecke, Mauer.
Rein sichtbar, keine Kollision; Höhe aus dem Geländemodell (Füße reichen 0,3 m in den Boden).
"""
import pickle

import numpy as np
import shapely

import theodor_heuss as TH
from alte_bruecke import Soup
from config import BUILD, ORIGIN_E, ORIGIN_N
from geo import sample
from kn5 import KN5
from parks import BASE_H, FILE

LOD_SMALL, LOD_BIG = 160.0, 320.0
WOOD, METAL, RED, YELLOW, BLUE, GREEN, STONE, SAND, WATER, HEDGE, RUBBER, HEAD, LIGHT, SANDST = (
    "pk_holz", "pk_metall", "pk_rot", "pk_gelb", "pk_blau", "pk_gruen", "pk_stein", "pk_sand", "pk_wasser", "pk_hecke",
    "pk_gummi", "pk_kopf", "park_light", "pk_sandstein")
COLORS = (RED, YELLOW, BLUE, GREEN)
FIG = [(0.30, 0.0), (0.26, 0.9), (0.32, 1.4), (0.19, 1.75), (0.17, 1.85), (0.22, 2.05), (0.14, 2.25), (0.0, 2.32)]


class CSoup(Soup):
    """zählt die Dreiecke mit (für die Statistik je Objektart)"""
    n = 0

    def add(self, mat, tris, out):
        CSoup.n += len(np.asarray(tris, float).reshape(-1, 3, 3))
        super().add(mat, tris, out)


class Frame:
    """lokales Achsenkreuz: a nach vorn (Winkel ang gegen Osten), b nach links, c nach oben"""

    def __init__(self, x, y, z, ang):
        c, s = np.cos(ang), np.sin(ang)
        self.o = np.array([x, y, z], float)
        self.u, self.v, self.w = np.array([c, s, 0.0]), np.array([-s, c, 0.0]), np.array([0.0, 0.0, 1.0])

    def p(self, a, b, c):
        return self.o + a * self.u + b * self.v + c * self.w

    def d(self, a, b, c):
        return a * self.u + b * self.v + c * self.w


def box(S, mat, f, lo, hi, faces="xXyYZ"):
    (a0, b0, c0), (a1, b1, c1) = lo, hi
    F = {"x": ([a0, b0, c0], [a0, b1, c0], [a0, b1, c1], [a0, b0, c1], (-1, 0, 0)),
         "X": ([a1, b0, c0], [a1, b1, c0], [a1, b1, c1], [a1, b0, c1], (1, 0, 0)),
         "y": ([a0, b0, c0], [a1, b0, c0], [a1, b0, c1], [a0, b0, c1], (0, -1, 0)),
         "Y": ([a0, b1, c0], [a1, b1, c0], [a1, b1, c1], [a0, b1, c1], (0, 1, 0)),
         "z": ([a0, b0, c0], [a1, b0, c0], [a1, b1, c0], [a0, b1, c0], (0, 0, -1)),
         "Z": ([a0, b0, c1], [a1, b0, c1], [a1, b1, c1], [a0, b1, c1], (0, 0, 1))}
    for key in faces:
        q = F[key]
        S.quad(mat, *(f.p(*c) for c in q[:4]), f.d(*q[4]))


def bar(S, mat, f, p0, p1, w, h=None):
    TH._bar(S, mat, f.p(*p0), f.p(*p1), w, h or w)


def cyl(S, mat, f, a, b, prof, n=8):
    c = f.p(a, b, 0.0)
    S.lathe(mat, c[0], c[1], [(r, c[2] + h) for r, h in prof], n=n)


def swing(S, f, i):
    for a in (-1.6, 1.6):
        bar(S, WOOD, f, (a, -0.9, -0.3), (a, 0, 2.25), 0.11)
        bar(S, WOOD, f, (a, 0.9, -0.3), (a, 0, 2.25), 0.11)
    bar(S, WOOD, f, (-1.7, 0, 2.25), (1.7, 0, 2.25), 0.12)
    for a in (-0.65, 0.65):
        for da in (-0.22, 0.22):
            bar(S, METAL, f, (a + da, 0, 2.2), (a + da, 0, 0.5), 0.025)
        box(S, RUBBER, f, (a - 0.25, -0.09, 0.46), (a + 0.25, 0.09, 0.51), "xXyYzZ")


def slide(S, f, i):
    for a in (-0.5, 0.5):
        for b in (-0.5, 0.5):
            bar(S, WOOD, f, (a, b, -0.3), (a, b, 2.3), 0.1)
    box(S, WOOD, f, (-0.55, -0.55, 1.32), (0.55, 0.55, 1.42), "xXyYzZ")
    for b in (-0.5, 0.5):
        bar(S, WOOD, f, (-0.5, b, 2.2), (0.5, b, 2.2), 0.07)
        bar(S, COLORS[i % 4], f, (0.55, b * 0.7, 1.55), (3.1, b * 0.7, 0.3), 0.05, 0.22)
    S.quad(METAL, f.p(0.55, -0.33, 1.42), f.p(0.55, 0.33, 1.42), f.p(3.1, 0.33, 0.18), f.p(3.1, -0.33, 0.18), (0, 0, 1))
    S.quad(METAL, f.p(0.55, -0.33, 1.40), f.p(0.55, 0.33, 1.40), f.p(3.1, 0.33, 0.16), f.p(3.1, -0.33, 0.16), (0, 0, -1))
    for b in (-0.3, 0.3):
        bar(S, WOOD, f, (-0.55, b, 1.4), (-1.3, b, -0.1), 0.06)
    for k in range(1, 5):
        bar(S, WOOD, f, (-0.55 - 0.15 * k, -0.3, 1.4 - 0.3 * k), (-0.55 - 0.15 * k, 0.3, 1.4 - 0.3 * k), 0.04)


def springy(S, f, i):
    cyl(S, METAL, f, 0, 0, [(0.06, -0.2), (0.06, 0.42)], n=6)
    box(S, COLORS[i % 4], f, (-0.38, -0.11, 0.42), (0.38, 0.11, 0.78), "xXyYzZ")
    box(S, COLORS[i % 4], f, (0.2, -0.11, 0.78), (0.42, 0.11, 1.0), "xXyYZ")
    bar(S, METAL, f, (0.18, -0.25, 0.88), (0.18, 0.25, 0.88), 0.03)


def tower(S, f, i):
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            bar(S, WOOD, f, (a, b, -0.3), (a, b, 2.7), 0.13)
    box(S, WOOD, f, (-1.1, -1.1, 1.4), (1.1, 1.1, 1.52), "xXyYzZ")
    for a0, b0, a1, b1 in ((-1, -1, 1, -1), (1, -1, 1, 1), (-1, 1, -1, -1)):
        bar(S, WOOD, f, (a0, b0, 2.3), (a1, b1, 2.3), 0.07)
        bar(S, WOOD, f, (a0, b0, 1.9), (a1, b1, 1.9), 0.05)
    ap = f.p(0, 0, 3.7)
    c = [f.p(-1.3, -1.3, 2.7), f.p(1.3, -1.3, 2.7), f.p(1.3, 1.3, 2.7), f.p(-1.3, 1.3, 2.7)]
    for k in range(4):
        m = (c[k] + c[(k + 1) % 4]) / 2 - f.o
        S.add(COLORS[(i + 1) % 4], [[c[k], c[(k + 1) % 4], ap]], (m[0], m[1], 2.0))
    S.quad(WOOD, f.p(-1.0, -0.45, 1.5), f.p(-1.0, 0.45, 1.5), f.p(-3.0, 0.45, 0.0), f.p(-3.0, -0.45, 0.0), (0, 0, 1))
    S.quad(WOOD, f.p(-1.0, -0.45, 1.45), f.p(-1.0, 0.45, 1.45), f.p(-3.0, 0.45, -0.05), f.p(-3.0, -0.45, -0.05), (0, 0, -1))
    slide_f = Frame(*f.p(1.1, 0, 0.1), np.arctan2(f.u[1], f.u[0]))
    S.quad(METAL, slide_f.p(0, -0.33, 1.4), slide_f.p(0, 0.33, 1.4), slide_f.p(2.6, 0.33, 0.1), slide_f.p(2.6, -0.33, 0.1), (0, 0, 1))
    S.quad(METAL, slide_f.p(0, -0.33, 1.38), slide_f.p(0, 0.33, 1.38), slide_f.p(2.6, 0.33, 0.08), slide_f.p(2.6, -0.33, 0.08),
           (0, 0, -1))
    for b in (-0.36, 0.36):
        bar(S, COLORS[i % 4], slide_f, (0, b, 1.5), (2.6, b, 0.2), 0.05, 0.2)


def playhouse(S, f, i):
    box(S, WOOD, f, (-0.85, -0.85, -0.2), (0.85, 0.85, 1.35), "xXyY")
    r0, r1 = f.p(-0.95, 0, 2.05), f.p(0.95, 0, 2.05)
    for sb in (-1, 1):
        S.quad(COLORS[i % 4], f.p(-0.95, sb * 1.0, 1.3), f.p(0.95, sb * 1.0, 1.3), r1, r0, f.d(0, sb, 1))
    for sa in (-1, 1):
        S.add(WOOD, [[f.p(sa * 0.85, -0.85, 1.35), f.p(sa * 0.85, 0.85, 1.35), f.p(sa * 0.85, 0, 2.0)]], f.d(sa, 0, 0))


def hbar(S, f, i):
    for a in (-0.75, 0.75):
        bar(S, WOOD, f, (a, 0, -0.3), (a, 0, 1.55), 0.1)
    bar(S, METAL, f, (-0.75, 0, 1.45), (0.75, 0, 1.45), 0.035)


def seesaw(S, f, i):
    box(S, WOOD, f, (-0.12, -0.2, -0.2), (0.12, 0.2, 0.55), "xXyYZ")
    bar(S, COLORS[i % 4], f, (-1.6, 0, 0.82), (1.6, 0, 0.42), 0.2, 0.06)
    for a, c in ((-1.25, 0.98), (1.25, 0.58)):
        bar(S, METAL, f, (a, -0.18, c), (a, 0.18, c), 0.03)


def roundabout(S, f, i):
    cyl(S, COLORS[i % 4], f, 0, 0, [(1.1, 0.22), (1.1, 0.3), (0.0, 0.3)], n=12)
    cyl(S, METAL, f, 0, 0, [(0.06, -0.2), (0.06, 1.0)], n=6)
    for k in range(3):
        a = k * 2.094
        bar(S, METAL, f, (0, 0, 0.95), (0.95 * np.cos(a), 0.95 * np.sin(a), 0.3), 0.03)


def beam(S, f, i):
    for a in (-1.4, 1.4):
        box(S, WOOD, f, (a - 0.08, -0.08, -0.2), (a + 0.08, 0.08, 0.3), "xXyYZ")
    bar(S, WOOD, f, (-1.6, 0, 0.36), (1.6, 0, 0.36), 0.14)


def sandpit(S, poly, z):
    """Sandfläche mit Holzrand; poly in UTM, z = Geländehöhe (höchster Punkt am Rand)."""
    top, rim = z + 0.10, z + 0.22
    for t in shapely.delaunay_triangles(poly).geoms:
        if poly.contains(t.representative_point()):
            c = np.asarray(t.exterior.coords)[:3]
            S.add(SAND, [[(*c[0], top), (*c[1], top), (*c[2], top)]], (0, 0, 1))
    ring = np.asarray(poly.exterior.coords)
    inner = np.asarray(poly.buffer(-0.15, join_style="mitre").exterior.coords) if poly.area > 3 else None
    cen = np.asarray(poly.centroid.coords[0])

    def out(c):
        o = c - [cen[0], cen[1], 0]
        o[:, 2] = 0
        return o
    A = np.column_stack([ring, np.full(len(ring), z - 0.4)])
    B = np.column_stack([ring, np.full(len(ring), rim)])
    S.strip(WOOD, A, B, out)
    if inner is not None and len(inner) > 3:
        Ai = np.column_stack([inner, np.full(len(inner), top)])
        Bi = np.column_stack([inner, np.full(len(inner), rim)])
        S.strip(WOOD, Ai, Bi, lambda c: -out(c))
        for t in shapely.delaunay_triangles(poly.difference(poly.buffer(-0.15, join_style="mitre"))).geoms:
            if poly.contains(t.representative_point()) and not poly.buffer(-0.16, join_style="mitre").contains(t.representative_point()):
                c = np.asarray(t.exterior.coords)[:3]
                S.add(WOOD, [[(*c[0], rim), (*c[1], rim), (*c[2], rim)]], (0, 0, 1))


def fountain(S, x, y, z, R, drinking=False):
    if drinking:
        S.lathe(STONE, x, y, [(0.22, z - 0.2), (0.18, z + 0.85), (0.3, z + 0.9), (0.3, z + 1.0), (0.0, z + 1.0)], n=8)
        return
    S.lathe(STONE, x, y, [(R + 0.1, z - 0.3), (R + 0.1, z + 0.12), (R, z + 0.12), (R, z + 0.5), (R - 0.28, z + 0.5), (R - 0.28, z + 0.32)],
            n=20)
    S.lathe(WATER, x, y, [(R - 0.28, z + 0.34), (0.0, z + 0.34)], n=20)
    S.lathe(STONE, x, y, [(0.28, z + 0.3), (0.2, z + 1.25), (0.62, z + 1.4), (0.62, z + 1.5), (0.1, z + 1.5), (0.08, z + 1.9),
                          (0.0, z + 1.95)], n=10)


def memorial(S, f, t, i):
    kind = t.get("memorial", "")
    if kind in ("plaque", "stolperstein", "blue_plaque", "ghost_bike", "bench", "tree"):
        return False
    box(S, SANDST, f, (-0.6, -0.6, -0.3), (0.6, 0.6, 0.3), "xXyYZ")
    if kind in ("statue", "bust", "sculpture"):
        box(S, SANDST, f, (-0.42, -0.42, 0.3), (0.42, 0.42, 1.3), "xXyYZ")
        c = f.p(0, 0, 1.3)
        S.lathe(STONE, c[0], c[1], [(r, c[2] + h * (0.45 if kind == "bust" else 0.85)) for r, h in FIG], n=8)
    elif kind in ("obelisk", "column"):
        c = f.p(0, 0, 0.3)
        S.lathe(SANDST, c[0], c[1], [(0.42, c[2]), (0.22, c[2] + 3.6), (0.0, c[2] + 3.9)], n=4)
    else:
        box(S, SANDST, f, (-0.4, -0.2, 0.3), (0.4, 0.2, 1.75), "xXyYZ")
    return True


def waste_basket(S, f, i):
    cyl(S, HEAD, f, 0, 0, [(0.035, -0.3), (0.035, 0.95)], n=5)
    cyl(S, GREEN, f, 0.2, 0, [(0.15, 0.35), (0.19, 0.9), (0.0, 0.9)], n=8)


def lamp(S, f, i):
    cyl(S, HEAD, f, 0, 0, [(0.075, -0.3), (0.05, 3.7), (0.12, 3.8)], n=6)
    cyl(S, LIGHT, f, 0, 0, [(0.14, 3.8), (0.24, 4.22)], n=6)
    cyl(S, HEAD, f, 0, 0, [(0.3, 4.22), (0.1, 4.42), (0.0, 4.48)], n=6)


def line_points(xy, step):
    ls = shapely.LineString(xy)
    n = max(1, int(round(ls.length / step)))
    pts = np.array([ls.interpolate(d).coords[0] for d in np.linspace(0, ls.length, n + 1)])
    return pts, sample(pts[:, 0], pts[:, 1])


FENCE = dict(P=[], UV=[], n=0)


def fence(S, xy, h):
    """Stabgitterzaun als eine beidseitige Fläche je Abschnitt (Alpha-Textur mit Pfosten alle 2,5 m)."""
    pts, z = line_points(xy, 4.0)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]) / 2.5
    for i in range(len(pts) - 1):
        (xa, ya), (xb, yb) = pts[i], pts[i + 1]
        FENCE["P"] += [(xa, ya, z[i] - 0.05), (xb, yb, z[i + 1] - 0.05), (xb, yb, z[i + 1] + h), (xa, ya, z[i] + h)]
        FENCE["UV"] += [(d[i], 1.0), (d[i + 1], 1.0), (d[i + 1], 0.0), (d[i], 0.0)]
        FENCE["n"] += 1
        CSoup.n += 4


def _fence_dds():
    import textures
    W, H = 128, 64
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (44, 84, 56)
    a = np.zeros((H, W), bool)
    a[:, ::8] = True                    # Stäbe
    a[:, 1::8] = True
    a[3:6] = True                       # Holme
    a[30:33] = True
    a[56:59] = True
    a[:, :5] = True                     # Pfosten
    rgba[..., 3] = np.where(a, 255, 0)
    return textures.dds_rgba(rgba)


def wall_like(S, mat, xy, h, w):
    pts, z = line_points(xy, 3.0)
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]]) * (w / 2)
    L, R = pts + n, pts - n
    lo, hi = z - 0.4, z + h
    S.strip(mat, np.column_stack([L, lo]), np.column_stack([L, hi]), lambda c: _side(c, pts, 1))
    S.strip(mat, np.column_stack([R, lo]), np.column_stack([R, hi]), lambda c: _side(c, pts, 1))
    S.strip(mat, np.column_stack([L, hi]), np.column_stack([R, hi]), (0, 0, 1))
    for k in (0, -1):
        S.quad(mat, (*L[k], lo[k]), (*R[k], lo[k]), (*R[k], hi[k]), (*L[k], hi[k]), (*(t[k] * (-1 if k == 0 else 1)), 0.0))


def _side(c, pts, sign):
    """nach außen = weg von der Mittellinie"""
    from scipy.spatial import cKDTree
    i = cKDTree(pts).query(c[:, :2])[1]
    o = c[:, :2] - pts[i]
    return np.column_stack([o * sign, np.zeros(len(o))])


def build():
    D = pickle.load(open(FILE, "rb"))
    parks = {p["id"]: shapely.from_wkb(p["wkb"]) for p in D["parks"]}
    Sm, Bg = CSoup(), CSoup()
    cnt, tri = {}, {}
    last = [0]

    def add(k_):
        cnt[k_] = cnt.get(k_, 0) + 1
        tri[k_] = tri.get(k_, 0) + CSoup.n - last[0]
        last[0] = CSoup.n

    EQUIP = {"swing": swing, "basketswing": swing, "slide": slide, "springy": springy, "rocker": springy, "climbingframe": tower,
             "structure": tower, "multi_play": tower, "playhouse": playhouse, "teenshelter": playhouse, "horizontal_bar": hbar,
             "seesaw": seesaw, "balanceseesaw": seesaw, "roundabout": roundabout, "spinning_disc": roundabout,
             "balancebeam": beam, "balance pole": beam}
    nodes = list(D["nodes"])
    for r in D["polys"]:                                  # Flächenobjekte: Sandkasten als Fläche, Rest am Schwerpunkt
        g = shapely.from_wkb(r["wkb"])
        t = r["tags"]
        kind = t.get("playground")
        polys = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1.0]
        if kind in ("sandpit", "sand") or (t.get("amenity") == "fountain" and False):
            for p in polys:
                if p.area > 1500:
                    continue
                b = np.asarray(p.exterior.coords)
                sandpit(Sm, p.simplify(0.1), float(np.max(sample(b[:, 0], b[:, 1]))))
                add("Sandkasten")
        elif t.get("amenity") == "fountain":
            c = g.centroid
            nodes.append(dict(id=r["id"], xy=(c.x, c.y), tags=dict(t, _radius=float(np.sqrt(g.area / np.pi)))))
        elif kind in EQUIP:
            c = g.centroid
            nodes.append(dict(id=r["id"], xy=(c.x, c.y), tags=t))
    seen = set()
    for n in nodes:
        t = n["tags"]
        x, y = n["xy"]
        key = (round(x, 1), round(y, 1), t.get("playground") or t.get("amenity") or t.get("historic") or t.get("highway"))
        if key in seen:
            continue
        seen.add(key)
        z = float(sample(np.array([x]), np.array([y]))[0])
        if not np.isfinite(z):
            continue
        i = int(n["id"])
        try:
            ang = np.radians(90.0 - float(t.get("direction", "")))
        except ValueError:
            ang = (i * 0.6180339887 % 1.0) * 2 * np.pi
        f = Frame(x, y, z, ang)
        pg = t.get("playground", "")
        done = False
        for part in pg.split(";"):
            fn = EQUIP.get(part.strip())
            if fn is not None:
                fn(Sm, f, i)
                add(fn.__name__)
                done = True
                break
        if done:
            continue
        if pg in ("sandpit", "sand"):
            sandpit(Sm, shapely.box(x - 2, y - 2, x + 2, y + 2), z)
            add("Sandkasten")
        elif t.get("amenity") == "fountain":
            drinking = t.get("fountain") in ("drinking", "bubbler", "bottle_refill") or t.get("drinking_water") == "yes" and \
                "_radius" not in t
            fountain(Bg, x, y, z, float(np.clip(t.get("_radius", 1.6), 0.9, 6.0)), drinking)
            add("Trinkbrunnen" if drinking else "Brunnen")
        elif t.get("historic") == "memorial":
            if memorial(Bg, f, t, i):
                add("Denkmal")
        elif t.get("amenity") == "waste_basket":
            waste_basket(Sm, f, i)
            add("Papierkorb")
        elif t.get("highway") == "street_lamp":
            pk = parks.get(n.get("park"))
            if pk is not None and pk.buffer(-2.0).contains(shapely.Point(x, y)):
                lamp(Bg, f, i)
                add("Parkleuchte")
    # Zäune, Hecken und Mauern liefen quer über
    # Fahrbahnen (Schwetzinger Schlossgarten, Ladenburg) – an jeder ebenerdigen Fahrbahn unterbrechen.
    from roads import load_roads
    _rs = [w for w in load_roads() if not w["tunnel"] and not w["bridge"]]
    _rt = shapely.STRtree([w["line"].buffer(w["w"] / 2 + 0.3) for w in _rs])       # runde Enden: keine Keile an Wegstößen
    n_cut = [0]

    def frei(xy):
        if len(xy) < 2:
            return [xy]
        ln = shapely.LineString(np.asarray(xy, float)[:, :2])
        idx = _rt.query(ln, predicate="intersects")
        if not len(idx):
            return [xy]
        rest = ln.difference(shapely.union_all(_rt.geometries[idx]))
        n_cut[0] += 1
        return [np.asarray(g.coords) for g in getattr(rest, "geoms", [rest]) if g.geom_type == "LineString" and g.length >= 1.5]
    for r in D["lines"]:
        t = r["tags"]
        for xy in (q for xy0 in r["xy"] for q in frei(xy0)):
            if len(xy) < 2 or shapely.LineString(xy).length < 1.5:
                continue
            try:
                h = float(str(t.get("height", "")).replace(",", ".").replace("m", "").strip())
            except ValueError:
                h = None
            b = t.get("barrier")
            if b == "fence":
                fence(Sm, xy, float(np.clip(h or 1.1, 0.6, 2.0)))
                add("Zaun")
            elif b == "hedge":
                wall_like(Bg, HEDGE, xy, float(np.clip(h or 1.3, 0.5, 3.0)), 0.9)
                add("Hecke")
            elif b in ("wall", "retaining_wall"):
                wall_like(Bg, SANDST, xy, float(np.clip(h or 1.0, 0.4, 2.5)), 0.4)
                add("Mauer")
    k = KN5("parks")
    spec = {WOOD: ((124, 90, 58), 8, 0.03), METAL: ((158, 160, 164), 3, 0.4), RED: ((186, 48, 40), 3, 0.15),
            YELLOW: ((222, 180, 42), 3, 0.15), BLUE: ((48, 92, 172), 3, 0.15), GREEN: ((44, 84, 56), 3, 0.15),
            STONE: ((170, 164, 152), 8, 0.05), SAND: ((206, 186, 142), 6, 0.0), WATER: ((70, 108, 118), 2, 0.6),
            HEDGE: ((52, 88, 44), 14, 0.0), RUBBER: ((38, 38, 40), 2, 0.05), HEAD: ((52, 54, 58), 2, 0.25),
            LIGHT: ((250, 238, 214), 1, 0.05), SANDST: ((172, 124, 98), 10, 0.03)}
    for j, (name, (col, amp, sp)) in enumerate(spec.items()):
        k.add_texture(f"{name}.dds", TH._tex(col, amp, 500 + j))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": sp, "ksSpecularEXP": 25.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})

    def to_ac(x, y, z):
        return np.column_stack([np.asarray(x) - ORIGIN_E, np.asarray(z) - BASE_H, ORIGIN_N - np.asarray(y)]).astype(np.float32)
    if FENCE["n"]:
        k.add_texture("pk_zaun.dds", _fence_dds())
        k.add_material("pk_zaun", "ksPerPixelAT", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                                  "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5},
                       {"txDiffuse": "pk_zaun.dds"}, alpha_tested=True)
        Pf = np.asarray(FENCE["P"], float)
        q = np.arange(FENCE["n"])[:, None] * 4
        T = np.concatenate([q + [0, 1, 2], q + [0, 2, 3], q + [0, 2, 1], q + [0, 3, 2]])
        k.add_mesh("park_zaun", to_ac(Pf[:, 0], Pf[:, 1], Pf[:, 2]), T, "pk_zaun",
                   normals=np.tile(np.float32([0, 1, 0]), (len(Pf), 1)), uv=np.asarray(FENCE["UV"], np.float32),
                   cast_shadows=False, lod_out=LOD_SMALL, group="park_zaun")
    Sm.emit(k, ORIGIN_E, ORIGIN_N, to_ac, "park_klein", lod_out=LOD_SMALL)
    Bg.emit(k, ORIGIN_E, ORIGIN_N, to_ac, "park_gross", lod_out=LOD_BIG)
    out = BUILD / "parks.kn5"
    k.write(out)
    ntri = sum(len(np.vstack(v)) for s_ in (Sm, Bg) for v in s_.d.values()) + 4 * FENCE["n"]
    print(f"{out}: {ntri} Dreiecke, {out.stat().st_size / 1e6:.1f} MB")
    print(dict(sorted(cnt.items(), key=lambda kv: -kv[1])))
    print(f"an Fahrbahnen unterbrochen: {n_cut[0]} Zaun-/Hecken-/Mauerlinien")
    print("Dreiecke je Art:", dict(sorted(tri.items(), key=lambda kv: -kv[1])))
    (BUILD / "parks_stats.txt").write_text(f"{ntri} Dreiecke\n{cnt}\n", encoding="utf-8")


def ext_config():
    return """
[LIGHT_SERIES_...]
ACTIVE = 1
DESCRIPTION = Parkleuchten (parks_build.py)
MATERIALS = park_light
OFFSET = 0, 0, 0
CLUSTER_THRESHOLD = 1.5
DIRECTION = 0, -1, 0
SPOT = 170
SPOT_SHARPNESS = 0.2
RANGE = 12
RANGE_GRADIENT_OFFSET = 0.2
FADE_AT = 160
FADE_SMOOTH = 30
COLOR = 1, 0.86, 0.66, 5
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH

[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Parkleuchten nachts
MATERIALS = park_light
KEY_0 = ksEmissive
VALUE_0 = 255, 222, 180, 0.06
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""
