"""Neckarsteinach: die vier Burgen.

Muster Tiefburg (build.building_styles) und burgen.py (Strahlenburg/Schauenburg): amtliche LoD2-Geometrie (HVBG,
Funktion 31001_3038 Burg, 31001_3031 Schloss, 51001_1012 Turm, 51009_1610 Mauer) behalten und
  * alle Burgkörper (auch die bewohnten Bauten der Mittel- und Vorderburg und die Bergfriede) -> Fassadentyp "nsburg":
    Bruchsteinmauerwerk aus Odenwälder Buntsandstein, gedeckt rötlich-grau, ohne Fensterraster (Textur selbst gezeichnet,
    burgen._tex_bruchstein)
  * geneigte Burgdächer (Zeltdächer der Bergfriede, Satteldächer) dunkel (daecher "ziegel_anthrazit")
  * flache Flächen: erhöht = Mauerkrone (Bruchstein), auf Geländehöhe = Burghof/Terrasse (Flachfläche aus Luftbildfarbe)
  * Zinnenkranz auf flach abgedeckten Türmen (Hinterburg-Bergfried) und auf dem Mauerring von Schadeck
  * Schadeck (Schwalbennest): hohe Schildmauer mit zwei Rundtürmen an der Bergseite – Lage und Höhe aus dem DOM1
    (Kamm 223–224 m ü. NHN über dem LoD2-Mauerring mit 212 m), Rundtürme mit Zinnen
  * alle Burgkörper mit Kollision, Burgflächen baumfrei (data/osm/ns_burgen_frei.wkb, build_trees)
  * Luftbild der drei Burg-Kacheln 2048 statt 1024 px (0,5 m/px, vorhandenes data/dop)
Nur aktiv mit dem Neckarsteinach-Schalter (orte_roads.NS_AKTIV); ohne ihn bleibt jeder Block unverändert.
OSM (Hessen-Extrakt) führt die vier Burgen nur als Umriss (historic=castle) und zwei kurze Mauerstücke an Schadeck –
die Körper selbst kommen aus LoD2, die Schildmauer aus dem DOM.
"""
from pathlib import Path

import numpy as np

# Name: (E, N, Radius m) – Mitte der LoD2-Burgkörper
BURGEN = {"schadeck": (487264.0, 5472709.0, 32.0),
          "hinterburg": (487492.0, 5472995.0, 58.0),
          "mittelburg": (487878.0, 5472975.0, 48.0),
          "vorderburg": (488056.0, 5472938.0, 32.0)}
FUNK = ("31001_3038", "31001_3031", "51001_1012", "51009_1610", "51007_1400")
FLACH_GRAD = 8.0                       # Dachneigung (Median) darunter = offene Mauerkrone / Plattform
DOP_2048 = {(487, 5472), (487, 5473), (488, 5472)}
BODEN_DZ = 1.5                         # m: flache Burgfläche so nah am Gelände = Hof/Terrasse, keine Mauerkrone
KAT = "nsburg"
FREI = Path(__file__).resolve().parent.parent / "data" / "osm" / "ns_burgen_frei.wkb"

# Schadeck: Schildmauer an der Bergseite (Achse aus dem DOM-Kamm) und zwei Rundtürme an ihren Enden
SCHILD = [(487255.5, 5472720.0), (487253.8, 5472706.5)]
SCHILD_D, SCHILD_Z = 2.6, 221.6        # Stärke, Krone ü. NHN (DOM 223–224 inkl. Zinnen)
TUERME = [((487256.0, 5472720.5), 2.7, 223.2), ((487253.6, 5472706.0), 2.7, 223.2)]   # Mitte, Radius, Plattform
ZINNE_H, ZINNE_D, ZINNE_L = 0.9, 0.5, 0.75

# Odenwälder Buntsandstein, gedeckt rötlich-grau
STEIN = [(134, 108, 98), (122, 100, 94), (144, 118, 106), (112, 94, 90), (130, 112, 104), (148, 126, 114),
         (118, 102, 98), (138, 110, 96)]
FUGE = (156, 144, 132)


def aktiv():
    import orte_roads
    return orte_roads.NS_AKTIV


def textur():
    """Fassadentextur "nsburg" (facades._tex): 4 x 4 m Bruchstein, kachelbar."""
    import burgen
    from PIL import Image
    img = burgen._tex_bruchstein(STEIN, FUGE, 47, S=512, reihen=13, moos=0.03)
    return np.asarray(Image.fromarray(img).resize((256, 256), Image.LANCZOS))


def zone(c):
    """-> Name der Burg je Punkt (leer = keine)."""
    c = np.asarray(c, float).reshape(-1, 2)
    out = np.full(len(c), "", dtype="U12")
    for name, (e, n, r) in BURGEN.items():
        out[np.hypot(c[:, 0] - e, c[:, 1] - n) < r] = name
    return out


def _neigung(b, nb):
    """Median-Dachneigung (Grad) je Gebäude; ohne Dach 0."""
    out = np.zeros(nb)
    R, rb = b["roofs"], b["roof_bid"]
    if not len(R):
        return out
    n = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])
    a = np.degrees(np.arccos(np.clip(np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-12), 0, 1)))
    for i in np.unique(rb):
        out[i] = np.median(a[rb == i])
    return out


def burg_ids(b):
    """bool je Gebäude: Burgkörper (Funktion Burg/Schloss/Turm/Mauer in einer Burgzone)."""
    c = np.asarray(b["centers"])
    if not len(c):
        return np.zeros(0, bool)
    return (zone(c) != "") & np.isin(b["func"].astype(str), FUNK)


def styles(ke, kn, b, cats, colors, gf):
    """Aufruf aus build.building_styles (nach den Schloss-/Burg-Farben)."""
    if not aktiv():
        return
    m = burg_ids(b)
    cats[m], colors[m], gf[m] = KAT, 13, False


def dach(ke, kn, b, cats, roof_cat):
    """Aufruf aus build.add_buildings vor daecher: Burgdächer einteilen. Flach + erhöht = Mauerkrone ("nsburg"),
    flach auf Geländehöhe (Burghof, Zwinger, Terrasse) und geneigt -> "aerial" (daecher; geneigte danach dunkel)."""
    if not aktiv() or not len(b["roofs"]):
        return
    import geo
    sel = np.where(cats[b["roof_bid"]] == KAT)[0]
    if not len(sel):
        return
    R = b["roofs"][sel]
    c = R.mean(1)
    n = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])
    steil = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-12) < np.cos(np.radians(FLACH_GRAD))
    boden = c[:, 2] - geo.sample(c[:, 0], c[:, 1]) < BODEN_DZ
    roof_cat[sel] = KAT
    roof_cat[sel[steil | boden]] = "aerial"


def dach_farbe(Rf, roof_cat):
    """Aufruf aus build.add_buildings nach daecher: geneigte Burgdächer dunkel (Schiefer-/Biberton)."""
    if not aktiv() or not len(Rf):
        return
    z = zone(np.asarray(Rf).mean(1)[:, :2]) != ""
    zi = np.char.startswith(roof_cat.astype(str), "ziegel_")
    roof_cat[z & zi] = "ziegel_anthrazit"


def kollision(c):
    """Aufruf aus build.add_buildings: Burgkörper bekommen Kollision (1WALL) auch fern der Straßen. -> bool je Gebäude."""
    if not aktiv() or not len(c):
        return np.zeros(len(c), bool)
    return zone(np.asarray(c)[:, :2]) != ""


def dop_2048(ke, kn):
    return (ke, kn) in DOP_2048 and aktiv()


# ---------------------------------------------------------------- Zusatzkörper (Zinnen, Schildmauer, Rundtürme)
class _Soup:
    def __init__(self):
        self.P, self.U = [], []

    def tri(self, p, uv):
        self.P.append(np.asarray(p, float))
        self.U.append(np.asarray(uv, float))

    def quad(self, a, b, c, d):
        """Fläche a-b-c-d, beidseitig; Wände UV entlang/Höhe, waagrechte Flächen UV aus x/y (je 4 m)."""
        pts = np.array([a, b, c, d], float)
        h = np.linalg.norm(pts[1][:2] - pts[0][:2])
        if h > 1e-6 and abs(pts[3][2] - pts[0][2]) > 1e-6:
            uv = np.c_[np.array([0, h, h, 0]) / 4.0, -pts[:, 2] / 4.0]
        else:
            uv = pts[:, :2] / 4.0
        for t in ((0, 1, 2), (0, 2, 3)):
            self.tri(pts[list(t)], uv[list(t)])
            self.tri(pts[list(t)][::-1], uv[list(t)][::-1])


def _quader(s, fuss, z0, z1):
    """Prisma über einem 4-Punkte-Grundriss (x, y) von z0 bis z1 inkl. Deckel."""
    f = [np.asarray(p, float) for p in fuss]
    for i in range(4):
        a, b = f[i], f[(i + 1) % 4]
        s.quad([*a, z0], [*b, z0], [*b, z1], [*a, z1])
    s.quad(*[[*p, z1] for p in f])


def _zinnen(s, ring, z, innen):
    """Zinnen entlang eines Linienzugs (n,2) auf Höhe z; innen = Punkt auf der Innenseite (Richtung der Stärke)."""
    ring = np.asarray(ring, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    if L[-1] < 2:
        return 0
    n = 0
    for s0 in np.arange(0.2, L[-1] - ZINNE_L, 2 * ZINNE_L):
        a = np.array([np.interp(s0, L, ring[:, 0]), np.interp(s0, L, ring[:, 1])])
        b = np.array([np.interp(s0 + ZINNE_L, L, ring[:, 0]), np.interp(s0 + ZINNE_L, L, ring[:, 1])])
        t = b - a
        if np.linalg.norm(t) < 0.2:
            continue
        nv = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        if np.dot(nv, np.asarray(innen, float) - a) < 0:
            nv = -nv
        _quader(s, [a, b, b + nv * ZINNE_D, a + nv * ZINNE_D], z - 0.05, z + ZINNE_H)
        n += 1
    return n


def _rundturm(s, mitte, r, zp, n=24):
    import geo
    cx, cy = mitte
    w = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.c_[cx + r * np.cos(w), cy + r * np.sin(w)]
    zb = geo.sample(ring[:, 0], ring[:, 1]) - 1.0
    for i in range(n):
        s.quad([*ring[i], zb[i]], [*ring[i + 1], zb[i + 1]], [*ring[i + 1], zp], [*ring[i], zp])
    for i in range(n):
        p = np.array([[cx, cy, zp], [*ring[i], zp], [*ring[i + 1], zp]])
        s.tri(p, p[:, :2] / 4)
        s.tri(p[::-1], p[::-1, :2] / 4)
    _zinnen(s, ring, zp, (cx, cy))


def _schildmauer(s):
    import geo
    import shapely
    g = shapely.LineString(SCHILD).buffer(SCHILD_D / 2, cap_style="flat")
    ring = np.array(g.exterior.coords)
    zb = geo.sample(ring[:, 0], ring[:, 1]) - 1.0
    for i in range(len(ring) - 1):
        s.quad([*ring[i], zb[i]], [*ring[i + 1], zb[i + 1]], [*ring[i + 1], SCHILD_Z], [*ring[i], SCHILD_Z])
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        c = np.array(t.exterior.coords[:3])
        p = np.c_[c, np.full(3, SCHILD_Z)]
        s.tri(p, c / 4)
        s.tri(p[::-1], c[::-1] / 4)
    a, b = np.array(SCHILD)                                   # Zinnen nur auf der Bergseite (Westen)
    t = (b - a) / np.linalg.norm(b - a)
    nv = np.array([-t[1], t[0]])
    if nv[0] > 0:
        nv = -nv
    _zinnen(s, np.array([a + nv * SCHILD_D / 2, b + nv * SCHILD_D / 2]), SCHILD_Z, (a + b) / 2)


def _ring_zinnen(s, b, ids):
    """Zinnen auf den flachen Kronen der Körper ids (Außenring der Krone)."""
    import shapely
    n = 0
    for i in ids:
        R = b["roofs"][b["roof_bid"] == i]
        polys = [shapely.Polygon(t[:, :2]) for t in R]
        polys = [p for p in polys if p.is_valid and p.area > 1e-4]
        if not polys:
            continue
        g = shapely.union_all(polys).buffer(0.01)
        z = float(np.median(R[:, :, 2]))
        for p in getattr(g, "geoms", [g]):
            if p.area < 2:
                continue
            n += _zinnen(s, np.array(p.exterior.coords), z, np.array(p.representative_point().coords[0]))
    return n


def extra(k, ke, kn, b, to_ac, flat_normals, lod, blk):
    """Aufruf aus build.add_buildings (je 1-km-LoD2-Kachel): Zinnen, Schildmauer, Rundtürme als eigenes Netz mit
    Fassadenmaterial "nsburg" und Kollision. -> Anzahl Dreiecke (einseitig gezählt x2, da beidseitig)."""
    if not aktiv():
        return 0
    import facades
    s = _Soup()
    nb = len(b["centers"])
    if nb:
        ids = np.where(burg_ids(b))[0]
        flach = _neigung(b, nb) < FLACH_GRAD
        z = zone(b["centers"])
        f = b["func"].astype(str)
        _ring_zinnen(s, b, [i for i in ids if flach[i] and (f[i].startswith("51001") or z[i] == "schadeck")])
    e0, n0 = ke * 1000, kn * 1000
    sx, sy = np.mean(SCHILD, axis=0)
    if e0 <= sx < e0 + 1000 and n0 <= sy < n0 + 1000:
        _schildmauer(s)
        for m, r, zp in TUERME:
            _rundturm(s, m, r, zp)
    if not s.P:
        return 0
    P = np.vstack(s.P)
    U = np.vstack(s.U).astype(np.float32)
    A = to_ac(P[:, 0], P[:, 1], P[:, 2])
    T = np.arange(len(A)).reshape(-1, 3)
    mat = facades.ensure_material(k, KAT, 13)
    k.add_mesh(f"nsburg_{ke}_{kn}", A, T, mat, normals=flat_normals(A), uv=U, lod_out=lod, cast_shadows=True,
               group=f"nsburg_{blk}")
    k.add_mesh("1WALL", A, T, "concrete", normals=flat_normals(A), cast_shadows=False, visible=True, renderable=False,
               group=f"1WALL_{blk}")
    return len(T)


def frei():
    """Baumfreie Fläche: Burgkörper-Grundrisse + 3 m, Schildmauer und Rundtürme -> FREI (für build_trees)."""
    import shapely
    import lod2
    parts = []
    for ke, kn in sorted({(int(e // 1000), int(n // 1000)) for e, n, _ in BURGEN.values()} | DOP_2048):
        b = lod2.parse(ke, kn)
        for i in np.where(burg_ids(b))[0]:
            W = b["walls"][b["wall_bid"] == i]
            if len(W):
                parts.append(shapely.MultiPoint(W.reshape(-1, 3)[:, :2]).convex_hull.buffer(3.0))
    parts.append(shapely.LineString(SCHILD).buffer(SCHILD_D / 2 + 3))
    parts += [shapely.Point(m).buffer(r + 3) for m, r, _ in TUERME]
    g = shapely.union_all(parts).buffer(0)
    FREI.write_bytes(shapely.to_wkb(g))
    return g


def frei_dateien():
    """Für build_trees: zusätzliche baumfreie Dateien nur mit Schalter."""
    return ("ns_burgen_frei.wkb",) if aktiv() else ()


if __name__ == "__main__":
    print(f"baumfrei {frei().area:.0f} m² -> {FREI}")


NS_KASTEN = (487000.0, 5470000.0, 491000.0, 5476000.0)    # die sechs Neckarsteinach-Blöcke


def wasser_frei(tb):
    """Für build_trees: im hessischen nDOM liegen über dem Neckar Höhen > 0 (Wasserspiegel gegen
    Flussbett) -> Bäume mitten im Fluss. Neckarfläche (OSM, 1,5 m eingerückt) baumfrei, nur in den sechs Blöcken und
    nur mit Schalter. -> Fläche (ggf. leer)."""
    import shapely
    if not aktiv() or not tb.intersects(shapely.box(*NS_KASTEN)):
        return shapely.Polygon()
    p = Path(__file__).resolve().parent.parent / "data" / "water" / "neckar_osm.wkb"
    return shapely.from_wkb(p.read_bytes()).intersection(shapely.box(*NS_KASTEN)).buffer(-1.5).intersection(tb)
