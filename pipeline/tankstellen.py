"""Tankstellen in ausgearbeiteter Form, von sites.py aufgerufen, wenn sites.SCHOEN = True.

Je Station:
  - Zapfinseln parallel zur Durchfahrt (service-Wege unter dem Dach), Reihen quer dazu; Insel mit runden Enden und
    Bordstein, je 2 Zapfsäulen (Sockel, Gehäuse, Kopf in Markenfarbe, dunkle Displayfelder, Zapfpistolen + Schlauch),
    Anfahrschutz-Bügel an beiden Enden, Mülleimer + Scheibenwasser-Eimer; Haltefelder als Bodenmarkierung
  - Dach: LoD2-Dach (Platte + Stützen aus build.py) bekommt Blende in Markenfarbe mit heller Lichtkante, Leuchtfelder an
    der Unterseite und verkleidete Stützen (nur Optik, die Kollision steht im Block); ohne LoD2 ein Standarddach, dessen
    Größe (1–2 Inselreihen × 1–2 Inseln) sich nach Fläche, Gebäuden und Straßen richtet, Stützen auf den Inseln
  - Umfeld: neutraler Preismast an der Zufahrt (Farbfelder, keine Ziffern), Luft-/Staubsauger-Säule, Füllschacht-Deckel;
    liegt unter dem Dach Gelände (1GRASS, z. B. Rastanlagen) -> Betonauflage ohne Physik
  - Autobahn-Tankstellen der Rastanlagen (Hardtwald, Hockenheimring, Kraichgau) kommen aus areas.pkl dazu (fuel_sites.pkl
    kennt sie nicht, weil paved.py Autobahnen als Anschluss ausschließt)
Kollision nur als einfache Quader in 1WALL_pump / 1WALL_fuelcol (unsichtbar). Feinteile je Station ein Netz (Atlas),
Höhen vom gebauten Boden (build/kn5/block_*.kn5), Bodenauflagen 3 cm darüber.
"""
import pickle
from functools import lru_cache

import numpy as np
import shapely
from PIL import Image

import lod2
from config import BUILD, OSM_DIR, in_map
from dds import dds_bc1
from geo import sample

# ---------------------------------------------------------------- Maße
ISL_L, ISL_W = 5.0, 1.3          # Zapfinsel (runde Enden)
ROW = 7.0                        # Abstand der Inselreihen quer zur Durchfahrt
PUMP_U = 1.15                    # Säulen bei ±PUMP_U längs der Insel
LOD_FEIN = 220.0                 # Kleinteile (kn5 hebt auf Ausdehnung + 300 m an)
LOD_DACH = 500.0
LOD_BLENDE = 900.0
LIFT = 0.045                     # Betonauflage über dem gebauten Boden (Markierungen 0,03, fahrbahndetails 0,036)
LIFT_DEC = 0.066                 # Haltefelder/Deckel ohne Betonauflage (3 cm über fahrbahndetails)
LIFT_DEC_AUF = 0.075             # Haltefelder/Deckel auf der Betonauflage (3 cm darüber)
SPUR_FREI = 2.1                  # Tankspur unter LoD2-Dach: frei bis so weit von der Achse (Auto 1,0 m + 1,1 m Luft)
TANKSPUR_AUSNAHME = False        # aus – jede Kollision bleibt außerhalb der vollen Fahrbahnbreite
GLOW = "255, 250, 238, 0.035"    # Leuchtfelder nachts (ksEmissive, wie fensterlicht.LICHT)

# ---------------------------------------------------------------- Atlas (8 × 8 Farbfelder à 32 px)
PAL = {"weiss": (236, 236, 233), "hellgrau": (196, 197, 196), "grau": (138, 140, 142), "dunkel": (58, 60, 64),
       "display": (16, 20, 26), "gelb": (238, 186, 22), "schwarz": (26, 26, 28), "rot": (196, 34, 30),
       "bord": (172, 172, 166), "farbe": (232, 232, 226), "deckel": (64, 66, 68), "ring": (118, 118, 116),
       "eimer": (66, 92, 78), "wasser": (36, 92, 150), "schlauch": (30, 30, 33), "stahl": (172, 176, 182),
       "feld": (214, 220, 226), "insel": (186, 184, 178), "glasdunkel": (40, 52, 64)}
_CELLS = {}


def _atlas(brands):
    names = list(PAL) + [f"b_{k}" for k in brands]
    img = np.zeros((256, 256, 3), np.uint8)
    for i, n in enumerate(names):
        col = PAL[n] if n in PAL else brands[n[2:]]
        cx, cy = i % 8, i // 8
        img[cy * 32:(cy + 1) * 32, cx * 32:(cx + 1) * 32] = col
        _CELLS[n] = ((cx + 0.5) / 8, (cy + 0.5) / 8)
    return dds_bc1(Image.fromarray(img))


class Part:
    """Dreiecke mit UV (Atlasfeld je Fläche); Flächen nach außen (Normale vom Schwerpunkt `inner` weg)."""

    def __init__(self):
        self.V, self.T, self.U, self.n = [], [], [], 0

    def quad(self, P, cell, inner=None, up=False, uv=None):
        P = np.asarray(P, float)
        T = np.array([(0, 1, 2), (0, 2, 3)])
        fn = np.cross(P[1] - P[0], P[2] - P[0])
        if up and fn[2] < 0 or (inner is not None and not up and fn @ (P.mean(0) - inner) < 0):
            T = T[:, ::-1]
        self.add(P, T, cell, uv)

    def add(self, P, T, cell, uv=None):
        P = np.asarray(P, float)
        self.V.append(P)
        self.T.append(np.asarray(T, int) + self.n)
        self.U.append(np.tile(_CELLS[cell], (len(P), 1)) if uv is None else np.asarray(uv, float))
        self.n += len(P)

    def flush(self, k, name, mat, to_ac, lod, group=None, **kw):
        if not self.V:
            return 0
        V, T, U = np.vstack(self.V), np.vstack(self.T), np.vstack(self.U)
        k.add_mesh(name, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, uv=U, lod_out=lod, group=group or name, **kw)
        return len(T)


class Frame:
    """lokales System: u längs d, v längs c (c = d um -90° gedreht), Ursprung o."""

    def __init__(self, o, d):
        self.o = np.asarray(o, float)
        self.d = np.asarray(d, float) / np.linalg.norm(d)
        self.c = np.array([self.d[1], -self.d[0]])

    def p(self, u, v):
        return self.o + self.d * u + self.c * v


def box(part, F, u0, u1, v0, v1, z0, z1, cell, top=True, cells=None):
    """Quader im lokalen System, Seiten einzeln (flache Normalen), ohne Boden. cells: Feld je Seite (u-,u+,v-,v+)."""
    c = [F.p(u0, v0), F.p(u1, v0), F.p(u1, v1), F.p(u0, v1)]
    mid = np.r_[F.p((u0 + u1) / 2, (v0 + v1) / 2), (z0 + z1) / 2]
    sides = [(3, 0), (1, 2), (0, 1), (2, 3)]          # u-, u+, v-, v+
    for s, (a, b) in enumerate(sides):
        part.quad([np.r_[c[a], z0], np.r_[c[b], z0], np.r_[c[b], z1], np.r_[c[a], z1]],
                  cells[s] if cells else cell, inner=mid)
    if top:
        part.quad([np.r_[q, z1] for q in c], cell, up=True)


def wall_box(acc, F, u0, u1, v0, v1, z0, z1):
    """Kollisionsquader (8 Ecken, 12 Dreiecke) für 1WALL-Netze."""
    c = [F.p(u0, v0), F.p(u1, v0), F.p(u1, v1), F.p(u0, v1)]
    P = np.array([np.r_[q, z] for z in (z0, z1) for q in c])
    T = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = (fn * (P[T].mean(1) - P.mean(0))).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    acc.add(P, T)


def stadium(F, L, W, nseg=4):
    """Umriss Insel mit halbrunden Enden (lokal u, v)."""
    r, h = W / 2, L / 2 - W / 2
    pts = []
    for s, a0 in ((1, -np.pi / 2), (-1, np.pi / 2)):
        for a in np.linspace(a0, a0 + np.pi, nseg + 1):
            pts.append((s * h + r * np.cos(a), r * np.sin(a)))
    return np.array(pts)


def prism(part, F, uv_pts, z0, z1, cell_top, cell_side):
    P2 = np.array([F.p(u, v) for u, v in uv_pts])
    n = len(P2)
    cen = np.r_[P2.mean(0), (z0 + z1) / 2]
    for i in range(n):
        j = (i + 1) % n
        part.quad([np.r_[P2[i], z0], np.r_[P2[j], z0], np.r_[P2[j], z1], np.r_[P2[i], z1]], cell_side, inner=cen)
    top = np.column_stack([P2, np.full(n, z1)])
    T = np.array([(0, i, i + 1) for i in range(1, n - 1)])
    fn = np.cross(top[T[0, 1]] - top[T[0, 0]], top[T[0, 2]] - top[T[0, 0]])
    if fn[2] < 0:
        T = T[:, ::-1]
    part.add(top, T, cell_top)


# ---------------------------------------------------------------- gebauter Boden aus den Blöcken
def _bname(x, y):
    return int((x / 1000 - 1) // 2) * 2 + 1, int(y // 2000) * 2


@lru_cache(6)
def _block(ke, kn):
    """Fahrbahn/Gelände/Feldweg-Dreiecke (1ROAD/1GRASS/1DIRT, mit Gras-Merker) + LoD2-Dachstützen eines Blocks (UTM)."""
    from kn5_read import read
    p = BUILD / "kn5" / f"block_{ke}_{kn}.kn5"
    if not p.exists():
        return None
    _, mats, meshes, _ = read(p)
    tris, gras, cols = [], [], []
    for m in meshes:
        nm = m["name"]
        V = m["v"][:, :3].astype(np.float64)
        U = np.column_stack([V[:, 0] + 476000.0, 5469000.0 - V[:, 2], V[:, 1] + 100.0])
        if nm.startswith(("1ROAD", "1GRASS", "1DIRT")) and not nm.startswith("1ROAD_br"):
            tris.append(U[m["i"].astype(np.int64)])
            gras.append(np.full(len(m["i"]), nm.startswith("1GRASS")))
        elif nm.startswith("1WALL_canopy"):
            for q in range(0, len(U) // 8 * 8, 8):
                b = U[q:q + 8]
                cols.append((b[:, 0].mean(), b[:, 1].mean(), b[:, 2].min(), b[:, 2].max(),
                             (b[:, 0].max() - b[:, 0].min()) / 2))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    gras = np.concatenate(gras) if gras else np.zeros(0, bool)
    return tris, tris.min(1), tris.max(1), gras, np.array(cols).reshape(-1, 5)


class Boden:
    """Höhe des gebauten Bodens in einem Ausschnitt (Station ± 45 m); Rückfall DGM."""

    def __init__(self, x0, y0, x1, y1):
        T, G, cols = [], [], []
        for ke, kn in {_bname(x, y) for x in (x0, x1) for y in (y0, y1)}:
            b = _block(ke, kn)
            if b is None:
                continue
            tris, lo, hi, gr, cc = b
            s = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
            T.append(tris[s])
            G.append(gr[s])
            cols.append(cc[(cc[:, 0] >= x0) & (cc[:, 0] <= x1) & (cc[:, 1] >= y0) & (cc[:, 1] <= y1)])
        self.T = np.concatenate(T) if T else np.zeros((0, 3, 3))
        self.G = np.concatenate(G) if G else np.zeros(0, bool)
        self.lo, self.hi = (self.T.min(1), self.T.max(1)) if len(self.T) else (None, None)
        self.cols = np.concatenate(cols) if cols else np.zeros((0, 5))
        self.n_dgm = 0
        self.n = 0

    def z(self, P, info=False):
        """oberste gebaute Fläche nahe dem DGM (±2,5 m); info -> (z, ist_gras)."""
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        dgm = np.asarray(sample(P[:, 0], P[:, 1]), float)
        out, gras = dgm.copy(), np.zeros(len(P), bool)
        self.n += len(P)
        if not len(self.T):
            self.n_dgm += len(P)
            return (out, gras) if info else out
        A, B, C = self.T[:, 0], self.T[:, 1], self.T[:, 2]
        for i, (x, y) in enumerate(P):
            s = np.where((self.lo[:, 0] <= x) & (self.hi[:, 0] >= x) & (self.lo[:, 1] <= y) & (self.hi[:, 1] >= y))[0]
            if not len(s):
                self.n_dgm += 1
                continue
            a, b, c = A[s], B[s], C[s]
            d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            d = np.where(np.abs(d) < 1e-12, np.nan, d)
            l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
            l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
            l3 = 1 - l1 - l2
            ok = (l1 >= -1e-7) & (l2 >= -1e-7) & (l3 >= -1e-7)
            zz = np.where(ok, l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2], np.nan)
            near = ok & (np.abs(zz - dgm[i]) < 2.5)
            if not near.any():
                self.n_dgm += 1
                continue
            j = int(np.nanargmax(np.where(near, zz, -1e9)))
            out[i] = zz[j]
            gras[i] = self.G[s[j]]
        return (out, gras) if info else out


# ---------------------------------------------------------------- Umfeld: Gebäude, Straßen, Durchfahrten
@lru_cache(64)
def _lod2(ke, kn):
    return lod2.parse(ke, kn)


def gebaeude(x0, y0, x1, y1):
    """Grundrisse der LoD2-Gebäude (ohne Überdachungen) im Ausschnitt."""
    out = []
    for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
            b = _lod2(ke, kn)
            if len(b["centers"]) == 0:
                continue
            fu = b["func"].astype(str)
            c = b["centers"]
            for i in np.where((c[:, 0] > x0 - 40) & (c[:, 0] < x1 + 40) & (c[:, 1] > y0 - 40) & (c[:, 1] < y1 + 40)
                              & (fu != "51009_1610"))[0]:
                rr = b["roofs"][b["roof_bid"] == i]
                if len(rr):
                    out.append(shapely.union_all([shapely.Polygon(t[:, :2]).buffer(0.05) for t in rr]))
    return shapely.union_all(out) if out else shapely.GeometryCollection()


def canopy_info(g):
    """wie sites._canopy_from_lod2, zusätzlich Dachdreiecke und Grundriss: dict oder None."""
    x0, y0, x1, y1 = g.bounds
    best = None
    area_g = g.buffer(6)
    area_w = g.buffer(30)
    x0, y0, x1, y1 = area_w.bounds
    for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
            b = _lod2(ke, kn)
            if len(b["centers"]) == 0:
                continue
            fu = b["func"].astype(str)
            for i in np.where(fu == "51009_1610")[0]:
                innen = shapely.contains_xy(area_g, b["centers"][i, 0], b["centers"][i, 1])
                if not innen and not shapely.contains_xy(area_w, b["centers"][i, 0], b["centers"][i, 1]):
                    continue
                rr = b["roofs"][b["roof_bid"] == i]
                if len(rr) == 0:
                    continue
                fp = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(0.05) for t in rr])
                if fp.area < 30 or (not innen and (fp.area < 80 or fp.distance(g) > 6.0)):
                    continue                                  # Dach knapp neben der OSM-Fläche zählt mit
                if best is None or (innen, fp.area) > (best["innen"], best["area"]):
                    wz = b["walls"][b["wall_bid"] == i][:, :, 2]
                    ground = float(wz.min()) if len(wz) else float(rr[:, :, 2].min()) - 5.0
                    best = dict(area=fp.area, rect=np.array(fp.minimum_rotated_rectangle.exterior.coords)[:4],
                                zlo=float(rr[:, :, 2].min()), zhi=float(rr[:, :, 2].max()), ground=ground, rr=rr, fp=fp, innen=innen)
    return best


def roof_z(rr, x, y):
    """Höhe der (unteren) LoD2-Dachfläche über (x, y) oder None."""
    a, b, c = rr[:, 0], rr[:, 1], rr[:, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = np.where(np.abs(d) < 1e-12, np.nan, d)
    l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
    l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
    ok = (l1 >= -1e-6) & (l2 >= -1e-6) & (1 - l1 - l2 >= -1e-6)
    if not ok.any():
        return None
    return float(np.min((l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2])[ok]))


@lru_cache(1)
def _service_lines():
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    L = [shapely.LineString(np.asarray(w["xy"], float)) for w in A["service"] if len(w["xy"]) > 1]
    return L, shapely.STRtree(L)


def durchfahrt(rect, roads_service):
    """Richtung der Durchfahrt unter dem Dach (Einheitsvektor) oder None."""
    # nur der innere Teil des Dachs zählt: Zufahrten, die nur eine Dachecke/-kante streifen, sind keine Durchfahrt
    cen = rect.mean(0)
    rp = shapely.Polygon(cen + (rect - cen) * 0.6)
    L, tree = _service_lines()
    lines = [L[i] for i in tree.query(rp, predicate="intersects")] + roads_service(rp)
    vs, ws = [], []
    for ln in lines:
        seg = ln.intersection(rp.buffer(0.5))
        for q in ([seg] if seg.geom_type == "LineString" else [s for s in getattr(seg, "geoms", []) if s.geom_type == "LineString"]):
            if q.length < 3:
                continue
            xy = np.array(q.coords)
            v = xy[-1] - xy[0]
            v = v / np.linalg.norm(v)
            if vs and v @ vs[0] < 0:
                v = -v
            vs.append(v)
            ws.append(q.length)
    if not vs:
        return None
    m = (np.array(vs) * np.array(ws)[:, None]).sum(0)
    return m / np.linalg.norm(m)


def autobahn_tankstellen(sites, roads):
    """Tankstellen an Autobahn-Rastanlagen aus areas.pkl, die fuel_sites.pkl nicht kennt (mit LoD2-Dach)."""
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    have = {s["id"] for s in sites}
    mw = shapely.STRtree([r["line"] for r in roads if r["hw"] == "motorway"])
    rast = [r["line"] for r in roads if r["hw"] == "service"]
    rt = shapely.STRtree(rast)
    svc_roads = [r for r in roads if r["hw"] == "service" and not r["tunnel"]]
    st = shapely.STRtree([r["line"] for r in svc_roads])
    out = []
    try:
        rast_ids = {int(w["id"]) for w in pickle.load(open(OSM_DIR / "rast_wege.pkl", "rb"))}
    except FileNotFoundError:
        rast_ids = set()
    for f in A["fuel"]:
        if f["id"] in have:
            continue
        xy = np.asarray(f["xy"], float).reshape(-1, 2).mean(0)
        if not in_map(*xy):
            continue
        pt = shapely.Point(*xy)
        g = shapely.from_wkb(f["wkb"]).buffer(1.5) if f["kind"] == "area" else pt.buffer(14.0)
        d_mw = float(shapely.distance(mw.geometries[mw.nearest(pt)], pt))
        near = [svc_roads[i] for i in st.query(pt, predicate="dwithin", distance=40.0)]
        an_rast = any(int(r["id"]) in rast_ids for r in near)
        if not (d_mw < 80 or an_rast) or not near:
            continue
        near.sort(key=lambda r: r["line"].distance(pt))
        out.append(dict(id=f["id"], xy=tuple(xy), brand=f["brand"] or f["name"], name=f["name"],
                        wkb=shapely.to_wkb(g), road=int(near[0]["id"]), bab=True))
    del rt
    return out


# ---------------------------------------------------------------- Bauteile
def zapfsaeule(P, F, u, ztop, bcell):
    """Zapfsäule bei u (lokal) auf der Insel, Oberkante Insel ztop."""
    box(P, F, u - 0.46, u + 0.46, -0.3, 0.3, ztop, ztop + 0.12, "dunkel")                       # Sockel
    box(P, F, u - 0.40, u + 0.40, -0.22, 0.22, ztop + 0.12, ztop + 1.56, "weiss",
        cells=["hellgrau", "hellgrau", "weiss", "weiss"])                                        # Gehäuse
    box(P, F, u - 0.43, u + 0.43, -0.25, 0.25, ztop + 1.56, ztop + 1.94, bcell)                # Kopf Markenfarbe
    for s in (-1, 1):
        v0 = s * 0.22
        box(P, F, u - 0.27, u + 0.27, min(v0, v0 + s * 0.012), max(v0, v0 + s * 0.012), ztop + 1.10, ztop + 1.46,
            "display", top=False)                                                                # Displayfeld
        box(P, F, u - 0.20, u + 0.20, min(v0, v0 + s * 0.01), max(v0, v0 + s * 0.01), ztop + 0.40, ztop + 0.95,
            "hellgrau", top=False)                                                               # Bedienfeld unten
        box(P, F, u - 0.35, u - 0.25, min(v0, v0 + s * 0.11), max(v0, v0 + s * 0.11),
            ztop + 0.98, ztop + 1.10, "schwarz", top=False)                                      # Zapfpistole
        box(P, F, u - 0.32, u - 0.28, s * 0.27 - 0.02, s * 0.27 + 0.02, ztop + 0.45, ztop + 1.0, "schlauch",
            top=False)                                                                           # Schlauch


def buegel(P, W, F, u, ztop, s, zb=None):
    """Anfahrschutz-Bügel quer am Inselende (u), s = Richtung nach außen."""
    for v in (-0.42, 0.42):
        box(P, F, u - 0.045, u + 0.045, v - 0.045, v + 0.045, ztop, ztop + 0.86, "gelb")
    box(P, F, u - 0.045, u + 0.045, -0.465, 0.465, ztop + 0.86, ztop + 0.95, "gelb")
    box(P, F, u - 0.047, u + 0.047, -0.467, 0.467, ztop + 0.45, ztop + 0.55, "schwarz", top=False)
    if W is not None:
        wall_box(W, F, u - 0.06, u + 0.06, -0.47, 0.47, (ztop if zb is None else zb) - 0.3, ztop + 0.95)


def insel(P, D, W, F, zb, ztop, bcell, saeule_mitte=False):
    """Zapfinsel (Frame F in der Inselmitte); zb = Boden unten, ztop = Oberkante."""
    prism(P, F, stadium(F, ISL_L, ISL_W), zb - 0.25, ztop, "insel", "bord")
    for s in (-1, 1):
        zapfsaeule(P, F, s * PUMP_U, ztop, bcell)
        buegel(P, None, F, s * (ISL_L / 2 - 0.32), ztop, s, zb)
    # Kollision: EIN Quader je Insel über Säulen und Bügel
    wall_box(W, F, -(ISL_L / 2 - 0.25), ISL_L / 2 - 0.25, -0.47, 0.47, zb - 0.3, ztop + 1.96)
    # Mülleimer + Scheibenwasser-Eimer zwischen den Säulen (neben einer Dachstütze in der Mitte)
    off = 0.42 if saeule_mitte else 0.24
    box(P, F, -off - 0.13, -off + 0.13, -0.16, 0.16, ztop, ztop + 0.82, "eimer")
    box(P, F, -off - 0.14, -off + 0.14, -0.17, 0.17, ztop + 0.82, ztop + 0.87, "dunkel")
    box(P, F, off - 0.02, off + 0.02, -0.02, 0.02, ztop, ztop + 0.75, "stahl", top=False)
    box(P, F, off - 0.12, off + 0.12, -0.14, 0.14, ztop + 0.75, ztop + 1.0, "wasser")


def haltefelder(D, F, boden, lift):
    """weiße Haltefeld-Umrisse beidseits der Insel (Bodenauflage)."""
    for s in (-1, 1):
        v0, v1 = s * (ISL_W / 2 + 0.35), s * (ISL_W / 2 + 2.95)
        haltefeld_rechteck(D, F, -3.1, 3.1, v0, v1, boden, lift)


def haltefeld_rechteck(D, F, u0, u1, v0, v1, boden, lift):
    """ein weißer Haltefeld-Umriss (Rahmen F) – Baustein von haltefelder."""
    if True:
        for (a, b) in (((u0, v0), (u1, v0)), ((u1, v0), (u1, v1)), ((u1, v1), (u0, v1)), ((u0, v1), (u0, v0))):
            a, b = np.array(a), np.array(b)
            t = (b - a) / np.linalg.norm(b - a)
            n = np.array([-t[1], t[0]]) * 0.06
            Q = [a - n - t * 0.06, b - n + t * 0.06, b + n + t * 0.06, a + n - t * 0.06]
            if abs(t[0]) > 0.5:                              # längs: in 1,5-m-Stücke (Höhe folgt dem Boden)
                k = max(1, int(np.ceil(np.linalg.norm(b - a) / 1.5)))
                for i in range(k):
                    f0, f1 = i / k, (i + 1) / k
                    q = [Q[0] + (Q[1] - Q[0]) * f0, Q[0] + (Q[1] - Q[0]) * f1, Q[3] + (Q[2] - Q[3]) * f1,
                         Q[3] + (Q[2] - Q[3]) * f0]
                    _auflage(D, F, q, boden, lift, "farbe")
            else:
                _auflage(D, F, Q, boden, lift, "farbe")


def _auflage(D, F, q_uv, boden, lift, cell):
    P2 = np.array([F.p(u, v) for u, v in q_uv])
    z = boden.z(P2) + lift
    D.quad(np.column_stack([P2, z]), cell, up=True)


def deckel(D, F, u, v, boden, lift):
    """Füllschacht-Deckel (Achteck mit Ring) als Bodenauflage, Höhe je Ecke vom Boden."""
    c = F.p(u, v)
    a = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
    for r, cell, dz in ((0.42, "ring", 0.0), (0.34, "deckel", 0.006)):
        ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
        z = boden.z(np.vstack([c, ring])) + lift + dz
        P = np.column_stack([np.vstack([c, ring]), z])
        T = np.array([(0, i + 1, (i + 1) % 8 + 1) for i in range(8)])
        D.add(P, T, cell)


def preismast(P, W, F, zb, bcell):
    """neutraler Preismast (Totem): Breite längs v, schmal längs u; Felder ohne Ziffern."""
    box(P, F, -0.35, 0.35, -1.0, 1.0, zb - 0.2, zb + 0.45, "grau")                    # Sockel
    box(P, F, -0.22, 0.22, -0.82, 0.82, zb + 0.45, zb + 5.2, "dunkel")                 # Schaft
    box(P, F, -0.25, 0.25, -0.88, 0.88, zb + 5.2, zb + 6.4, bcell)                     # Kopf in Markenfarbe
    box(P, F, -0.26, 0.26, -0.9, 0.9, zb + 6.4, zb + 6.48, "weiss")
    for s in (-1, 1):                                                                   # Preisfelder (leer)
        for i, z0 in enumerate((zb + 1.6, zb + 2.75, zb + 3.9)):
            box(P, F, min(s * 0.22, s * 0.235), max(s * 0.22, s * 0.235), -0.66, 0.66, z0, z0 + 0.85, "feld",
                top=False)
    wall_box(W, F, -0.35, 0.35, -1.0, 1.0, zb - 0.3, zb + 6.4)


def luftsaeule(P, W, F, zb):
    box(P, F, -0.3, 0.3, -0.25, 0.25, zb - 0.1, zb + 0.08, "grau")
    box(P, F, -0.24, 0.24, -0.2, 0.2, zb + 0.08, zb + 1.45, "wasser", cells=["wasser", "wasser", "weiss", "weiss"])
    box(P, F, -0.26, 0.26, -0.22, 0.22, zb + 1.45, zb + 1.75, "dunkel")
    box(P, F, -0.15, 0.15, 0.2, 0.215, zb + 1.0, zb + 1.3, "display", top=False)
    box(P, F, -0.03, 0.03, -0.24, -0.2, zb + 0.4, zb + 1.2, "schlauch", top=False)
    wall_box(W, F, -0.3, 0.3, -0.25, 0.25, zb - 0.3, zb + 1.75)


# ---------------------------------------------------------------- Hauptteil
HW_PROT = []                     # Hardtwald-Inseln (id, Art, xy, Abstand Kollision–Spurrand, Hindernis)
HW_BODEN = {}                    # Grasanteil im Hardtwald-Vorfeld je Station
HW_BLOCK_PRUEFEN = True          # Hardtwald-Inseln nur auf neu gebautem Block (Vorfeld befestigt)
HW_GRAS_MAX = 0.05               # alter Block: West 12 %, Ost 20 % Gras im Vorfeld; neuer Block ~0


def _hardtwald(rect):
    """Station-ID aus rastanlagen.HARDTWALD, wenn das Dach eine der beiden Hardtwald-Stationen ist und der Schalter an."""
    import rastanlagen as RA
    if not RA.HARDTWALD_TANKFLAECHE:
        return None
    m = np.asarray(rect, float).mean(0)
    for sid, h in RA.HARDTWALD.items():
        if np.hypot(*(m - np.asarray(h["o"]))) < 3.0:
            return sid
    return None


GRUND, WEG, PROTO = {}, [], []   # Diagnose: warum Dach/Insel nicht passte; je Station (id, Name, Art, Inseln)
def bauen(k, sites, roads_by_id, to_ac, fahr, brand_color, brands, add_brand_material):
    """baut alle Tankstellen in die KN5 k. fahr: STRtree der Fahrbahnflächen (Ebene 0) aus sites.platform_clearance."""
    roads = list(roads_by_id.values())
    k.add_texture("site_atlas.dds", _atlas(brands))
    props = {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.12, "ksSpecularEXP": 20.0,
             "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    k.add_material("site_detail", "ksPerPixel", props, {"txDiffuse": "site_atlas.dds"})
    k.add_material("site_marking", "ksPerPixel", dict(props, ksSpecular=0.05), {"txDiffuse": "site_atlas.dds"})
    k.add_texture("site_glow.dds", textures_flat((250, 250, 244)))
    k.add_material("site_glow", "ksPerPixel", dict(props, ksAmbient=0.6, ksDiffuse=0.6), {"txDiffuse": "site_glow.dds"})
    k.add_material("site_ground", "ksPerPixel", dict(props, ksSpecular=0.05), {"txDiffuse": "concrete.dds"})

    # alle Fahrbahnen (alle Ebenen, ohne Tunnel) mit halber Breite – für Prüfungen
    alle_fp = [r["line"].buffer(r["w"] / 2, quad_segs=3) for r in roads if not r["tunnel"]]
    alle_hw = [r["hw"] for r in roads if not r["tunnel"]]
    tree_alle = shapely.STRtree(alle_fp)
    svc_lines = [r["line"] for r in roads if r["hw"] == "service" and not r["tunnel"]]
    svc_tree = shapely.STRtree(svc_lines)

    def roads_service(poly):
        return [svc_lines[i] for i in svc_tree.query(poly, predicate="intersects")]

    def oeffentlich(poly):
        """schneidet eine öffentliche Fahrbahn (nicht service)?"""
        return any(alle_hw[i] != "service" for i in tree_alle.query(poly, predicate="intersects"))

    # Fahrbahnen (wie sites.platform_clearance: Achse ± w/2 + 0,12 m), mit Zuordnung zur Straße
    r0 = [r for r in roads if not r["tunnel"]]          # alle Ebenen (auch layer -1 ohne tunnel, z. B. Waschstraßen-Rampen)
    tree0 = shapely.STRtree([r["line"].buffer(r["w"] / 2 + 0.12, quad_segs=4) for r in r0])
    SPUR = {"dach": None}           # Tankspuren unter dem LoD2-Dach der aktuellen Station

    def auf_fahrbahn(poly):
        """True, wenn poly eine Fahrbahn berührt. Ausnahme: service-Wege, die als Tankspur unter einem
        LoD2-Dach durchlaufen (Rastanlagen: rastanlagen.py gibt jeder Fahrgasse 6,5 m, die Spuren liegen 7–8 m
        auseinander, die Inseln dazwischen) – dort zählt nur ein Fahrschlauch von SPUR_FREI m um die Achse."""
        for i in tree0.query(poly, predicate="intersects"):
            r = r0[i]
            if TANKSPUR_AUSNAHME and SPUR["dach"] is not None and r["hw"] == "service" and r["line"].intersects(SPUR["dach"]):
                if r["line"].distance(poly) < SPUR_FREI:
                    return True
                continue
            return True
        return False

    pump_w, col_w = Acc3(), Acc3()
    roof, glow, fascia = Part(), Part(), {}
    stat = dict(lod2=0, standard=0, bab=0, inseln=0, inseln_weg=0, doppelt=0, ohne_dach=0, auflage=0, mast=0,
                mast_weg=0, luft=0, stuetzen_verkleidet=0, glow=0, standard_fallback=0, deckel=0)
    belegt_rects = []
    # LoD2-Dach zuerst bestimmen (Doppel erkennen)
    plan = []
    for s in sites:
        g = shapely.from_wkb(s["wkb"])
        ci = canopy_info(g)
        plan.append((s, g, ci))
    # LoD2-Dach zuerst; bei Doppeln gewinnt der Eintrag mit Marke (z. B. „Eni Hardtwald West“ statt namenlosem Punkt)
    plan.sort(key=lambda p: (p[2] is None, not p[0].get("bab", False), brand_color(p[0]["brand"] or p[0].get("name", ""))[0] == "neutral"))
    for s, g, ci in plan:
        key, col = brand_color(s["brand"] or s.get("name", ""))
        if key not in fascia:
            fascia[key] = Part()
            add_brand_material(key, col)
        bcell = f"b_{key}"
        c0 = np.array(s["xy"], float)
        # Doppel: gleiche Überdachung oder Punkt in einer schon gebauten Station
        cen_try = ci["rect"].mean(0) if ci else c0
        if any(r.buffer(8 if ci is None else 1).contains(shapely.Point(*cen_try)) for r in belegt_rects):
            stat["doppelt"] += 1
            continue
        SPUR["dach"] = None
        x0, y0, x1, y1 = g.buffer(45).bounds
        bd = Boden(x0, y0, x1, y1)
        geb = gebaeude(x0, y0, x1, y1)
        P, D, G = Part(), Part(), Part()
        cols_here = bd.cols
        hindernis = [shapely.Point(c[0], c[1]).buffer(c[4] + 0.25, quad_segs=2) for c in cols_here]
        hind = shapely.union_all(hindernis + [geb]) if hindernis else geb

        if ci is not None and not ci["innen"] and not s.get("bab"):
            # Dach knapp außerhalb der OSM-Fläche nur mit Tankstellen-Lichthöhe (3,8–7 m) und ebenem Boden darunter
            r_ = ci["rect"]
            gr_ = [r_.mean(0) + (p_ - r_.mean(0)) * f_ for p_ in r_ for f_ in (0.3, 0.7)] + [r_.mean(0)]
            zg_ = bd.z(gr_)
            licht = ci["zlo"] - float(np.median(zg_))
            if not (3.8 <= licht <= 7.0) or zg_.max() - zg_.min() > 1.0:
                ci = None
                stat["dach_verworfen"] = stat.get("dach_verworfen", 0) + 1
        # Winklige LoD2-Dächer: die Blende lief um das umschließende
        # Rechteck, hing also frei in der Luft und steckte im Nachbarhaus. eckig = echte Grundrissteile, sonst None.
        eckig = None
        if ci is not None and ci["fp"].area < 0.93 * shapely.Polygon(ci["rect"]).area:
            eckig = [q_.simplify(0.25) for q_ in getattr(ci["fp"], "geoms", [ci["fp"]]) if q_.area > 8]
        if ci is not None:
            rect, zlo, zhi = ci["rect"], ci["zlo"], ci["zhi"]
            SPUR["dach"] = shapely.Polygon(rect).buffer(-1.0)
            stat["lod2"] += 1
            stat["bab"] += bool(s.get("bab"))
            e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
            lang = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
            d = durchfahrt(rect, roads_service)
            if d is None:
                d = lang / np.linalg.norm(lang)
            else:                                            # auf Rechteckachse einrasten
                cand = [e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)]
                d = max(cand, key=lambda a: abs(a @ d))
            F = Frame(rect.mean(0), d)
            Ld = abs((rect - F.o) @ F.d).max() * 2
            Lc = abs((rect - F.o) @ F.c).max() * 2
            n_c = int(np.clip(round(Lc / ROW), 1, 4))
            n_d = int(np.clip(np.floor((Ld - 1.0) / 7.5), 1, 3))
            stuetzen_insel = False
            # verkleidete LoD2-Stützen (nur Optik; Kollision im Block)
            for cx, cy, cz0, cz1, half in cols_here:
                if not shapely.Polygon(rect).buffer(0.6).contains(shapely.Point(cx, cy)):
                    continue
                if geb.distance(shapely.Point(cx, cy)) < 0.25:      # Stütze steckt in einer Hauswand
                    stat["stuetze_in_wand"] = stat.get("stuetze_in_wand", 0) + 1
                    continue
                Fc = Frame((cx, cy), d)
                zb = float(bd.z([(cx, cy)])[0])
                box(P, Fc, -0.19, 0.19, -0.19, 0.19, zb - 0.05, cz1 - 0.02, "weiss",
                    cells=["hellgrau", "hellgrau", "weiss", "weiss"])
                stat["stuetzen_verkleidet"] += 1
            # Leuchtfelder unter der LoD2-Platte
            rr = ci["rr"]
            nu, nv = max(1, int(Ld // 3.6)), max(1, int(Lc // 3.6))
            for i in range(nu):
                for j in range(nv):
                    u = (i - (nu - 1) / 2) * Ld / nu
                    v = (j - (nv - 1) / 2) * Lc / nv
                    q = F.p(u, v)
                    rz = roof_z(rr, *q)
                    if rz is None:
                        continue
                    z = rz - 0.06 - 0.03
                    Q = [np.r_[F.p(u + a, v + b), z] for a, b in ((-0.7, -0.22), (0.7, -0.22), (0.7, 0.22), (-0.7, 0.22))]
                    T = np.array([(0, 1, 2), (0, 2, 3)])
                    fn = np.cross(Q[1] - Q[0], Q[2] - Q[0])
                    if fn[2] > 0:
                        T = T[:, ::-1]                       # nach unten sichtbar
                    glow.add(Q, T, "weiss")
                    stat["glow"] += 1
        else:
            # Standarddach: längs zur Straße, Reihen quer; Größe nach Fläche/Gebäuden/Straßen
            r = roads_by_id.get(s["road"])
            if r is not None:
                sp = r["line"].project(shapely.Point(*c0))
                a, b = r["line"].interpolate(max(0, sp - 2)), r["line"].interpolate(min(r["line"].length, sp + 2))
                t = np.array([b.x - a.x, b.y - a.y])
                t /= max(np.linalg.norm(t), 1e-9)
                nearp = r["line"].interpolate(sp)
                away = c0 - np.array([nearp.x, nearp.y])
            else:
                t, away = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            q = np.array([t[1], -t[0]])
            if q @ away < 0:
                q = -q
            # Fläche: echte Polygone (kind=area, nicht 14-m-Kreis) -> größer möglich
            kreis = abs(g.area - np.pi * 14 ** 2) < 25
            groessen = [(2, 2), (2, 1), (1, 2), (1, 1)] if (not kreis and g.area > 1100) else [(2, 1), (1, 2), (1, 1)]
            wahl = None
            gp = g.buffer(1.0)
            offs = sorted(((dq, dt) for dq in np.arange(-8, 14.1, 2.0) for dt in np.arange(-10, 10.1, 2.0)),
                          key=lambda o: np.hypot(*o) - 0.3 * o[0])
            for n_c, n_d in groessen:
                W_, L_ = n_c * ROW, n_d * 6.5 + 3.5
                for dq, dt in offs:
                    cc = c0 + q * dq + t * dt
                    Fs = Frame(cc, t)
                    rp = shapely.Polygon([Fs.p(a * L_ / 2, b * W_ / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    if rp.intersection(gp).area < 0.6 * rp.area:
                        continue
                    gr = ("geb" if rp.buffer(0.3).intersects(geb) else "oeff" if oeffentlich(rp.buffer(0.3)) else
                          "andere" if any(rp.intersects(o) for o in belegt_rects) else None)
                    if gr:
                        GRUND[f"dach_{gr}"] = GRUND.get(f"dach_{gr}", 0) + 1
                        continue
                    if np.mean(bd.z([Fs.p(0, 0), Fs.p(L_ / 3, 0), Fs.p(-L_ / 3, 0)], info=True)[1]) > 0.5:
                        GRUND["dach_gras"] = GRUND.get("dach_gras", 0) + 1
                        continue
                    wahl = (n_c, n_d, Fs, L_, W_)
                    break
                if wahl:
                    break
            if wahl is None:                                  # kein freier Platz für ein Dach: Station ohne Neubau
                stat["standard_fallback"] += 1
                WEG.append((s["id"], tuple(np.round(c0, 1)), "kein_dach"))
                PROTO.append((s["id"], s.get("name") or s["brand"], "kein_platz", 0, [round(float(v), 1) for v in c0]))
                continue
            n_c, n_d, F, Ld, Lc = wahl
            d = F.d
            rect = np.array([F.p(a * Ld / 2, b * Lc / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            gz = float(bd.z([F.o])[0])
            zlo, zhi = gz + 4.8, gz + 5.5
            stat["standard"] += 1
            stuetzen_insel = True
            # Dachplatte (Ober- + Unterseite)
            V = np.vstack([np.column_stack([rect, np.full(4, zhi)]), np.column_stack([rect, np.full(4, zlo)])])
            roof.add(V, [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0), (4, 6, 5), (4, 7, 6), (5, 6, 4), (6, 7, 4)], "weiss")
            nu, nv = max(1, int(Ld // 3.4)), max(1, int(Lc // 3.4))
            for i in range(nu):
                for j in range(nv):
                    u = (i - (nu - 1) / 2) * Ld / nu
                    v = (j - (nv - 1) / 2) * Lc / nv
                    z = zlo - 0.02
                    Q = [np.r_[F.p(u + a, v + b), z] for a, b in ((-0.7, -0.22), (0.7, -0.22), (0.7, 0.22), (-0.7, 0.22))]
                    T = np.array([(0, 1, 2), (0, 2, 3)])
                    if np.cross(Q[1] - Q[0], Q[2] - Q[0])[2] > 0:
                        T = T[:, ::-1]
                    glow.add(Q, T, "weiss")
                    stat["glow"] += 1
        belegt_rects.append(shapely.Polygon(rect))
        # Blende in Markenfarbe + Lichtkante
        cen = rect.mean(0)
        ring = np.array([p + (p - cen) / max(np.linalg.norm(p - cen), 1e-6) * 0.08 for p in rect])
        ring2 = np.array([p + (p - cen) / max(np.linalg.norm(p - cen), 1e-6) * 0.11 for p in rect])
        ringe = [(ring, ring2)]
        if eckig is not None:                                # Blende am echten Dachrand
            ringe = [tuple(np.array(q_.buffer(o_, join_style="mitre").exterior.coords)[:-1] for o_ in (0.06, 0.09))
                     for q_ in eckig]
            stat["blende_grundriss"] = stat.get("blende_grundriss", 0) + 1
        ztop_b = max(zhi, zlo + 0.75) + 0.1
        for ring, ring2 in ringe:
            _band(fascia[key], ring, zlo - 0.05, ztop_b, bcell)
            _band(glow, ring2, zlo - 0.22, zlo - 0.05, "weiss")             # Lichtkante unter der Blende
            _band(fascia[key], ring, ztop_b, ztop_b + 0.06, "weiss")        # helle Abdeckung oben

        grid = [F.p(u, v) for u in np.linspace(-Ld / 2 + 1, Ld / 2 - 1, 5) for v in np.linspace(-Lc / 2 + 1, Lc / 2 - 1, 4)]
        auflage_vorab = float(np.mean(bd.z(grid, info=True)[1])) > 0.3
        # Zapfinseln
        nlocal = 0
        nur_dach = [True]

        def frei(Fi):
            fp = shapely.Polygon([Fi.p(a * (ISL_L / 2 + 0.25), b * (ISL_W / 2 + 0.3))
                                  for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if eckig is not None and nur_dach[0] and not any(q_.buffer(0.05).contains(fp) for q_ in eckig):
                return "dachrand"                            # Insel nur unter dem wirklichen Dach
            return ("fahrbahn" if auf_fahrbahn(fp) else "hind" if fp.intersects(hind) else
                    "oeff" if oeffentlich(fp.buffer(0.5)) else None)

        plaetze = []
        for i in range(n_c if stuetzen_insel else 0):
            v = (i - (n_c - 1) / 2) * Lc / n_c
            if stuetzen_insel:                                # Standarddach: feste Plätze (Dach ist danach bemessen)
                for j in range(n_d):
                    u = (j - (n_d - 1) / 2) * Ld / n_d
                    ok, letzt = None, None
                    for dv, du in sorted(((a_, b_) for a_ in np.arange(-2.5, 2.6, 0.5) for b_ in (0.0, 1.0, -1.0, 2.0, -2.0)),
                                         key=lambda o: abs(o[0]) + 0.8 * abs(o[1])):
                        Fi = Frame(F.p(u + du, v + dv), d)
                        letzt = frei(Fi)
                        if letzt is None:
                            ok = Fi
                            break
                    if ok is None:
                        GRUND[f"insel_{letzt}_std"] = GRUND.get(f"insel_{letzt}_std", 0) + 1
                        WEG.append((s["id"], tuple(np.round(F.p(u, v), 1)), letzt))
                        stat["inseln_weg"] += 1
                    else:
                        plaetze.append(ok)
        # Hardtwald West/Ost mit eigenen Tankspuren (rastanlagen.HARDTWALD_TANKFLAECHE) – Inseln an festen Plätzen zwischen den Spuren
        hw = _hardtwald(rect) if ci is not None else None
        if hw is not None:
            stuetzen_insel_hw = True
            sid_hw = hw
            import rastanlagen as RA
            # Boden im Vorfeld: im neuen Block befestigt (1ROAD). Liegt dort noch Gras, ist der Block alt (alte Gassen
            # stehen dann, wo jetzt Inseln wären) -> mit HW_BLOCK_PRUEFEN keine Inseln setzen.
            vf = RA.hardtwald_flaeche(sid_hw).buffer(-0.5)
            gx, gy = np.meshgrid(np.arange(vf.bounds[0], vf.bounds[2], 1.5), np.arange(vf.bounds[1], vf.bounds[3], 1.5))
            gp = np.column_stack([gx.ravel(), gy.ravel()])
            gp = gp[shapely.contains_xy(vf, gp[:, 0], gp[:, 1])]
            gras_hw = float(np.mean(bd.z(gp, info=True)[1]))
            auflage_vorab = gras_hw > HW_GRAS_MAX                 # Betonauflage nur, solange das Vorfeld Gras ist
            HW_BODEN[sid_hw] = round(gras_hw, 3)
        hw_inseln = [] if hw is None else RA.hardtwald_inseln(sid_hw)
        if hw is not None and HW_BLOCK_PRUEFEN and gras_hw > HW_GRAS_MAX:
            WEG.append((s["id"], tuple(np.round(F.o, 1)), f"hardtwald: Block alt (Gras {gras_hw:.0%}) - erst Block bauen"))
            stat["inseln_weg"] += len(hw_inseln)
            hw_inseln = []
        if hw is not None:
            for p_, d_, art_ in hw_inseln:
                Fi = Frame(p_, F.d)
                koll = shapely.Polygon([Fi.p(a * (ISL_L / 2 - 0.25), b * 0.47) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                ab = min([r_["line"].buffer(r_["w"] / 2, quad_segs=8).distance(koll) for r_ in r0
                          if r_["line"].distance(koll) < 15] + [99.0])
                HW_PROT.append((s["id"], art_, [round(float(q), 2) for q in p_], round(float(ab), 3),
                                bool(koll.buffer(0.3).intersects(hind))))
                if ab < RA.HW_ABSTAND - 1e-3 or koll.buffer(0.3).intersects(hind):
                    stat["inseln_weg"] += 1
                    WEG.append((s["id"], tuple(np.round(p_, 1)), f"hardtwald abstand {ab:.2f}"))
                    continue
                plaetze.append(Fi)
        else:
            stuetzen_insel_hw = False
        if not stuetzen_insel and not stuetzen_insel_hw:
            # LoD2-Dach: Reihen dort, wo zwischen den Tankspuren Platz ist (Abtastung quer alle 0,25 m), je Reihe
            # freie Plätze längs (symmetrische Plätze zuerst, dann von der Mitte nach außen)
            um = max(0.0, Ld / 2 - ISL_L / 2 - 0.5)
            slots = [float(np.clip((j - (n_d - 1) / 2) * Ld / n_d, -um, um)) for j in range(n_d)]
            cand_u = slots + sorted(np.arange(-um, um + 0.01, 1.0), key=abs)
            for nur_dach[0] in (True, False):                 # zweiter Lauf nur, wenn unter dem Dach nichts passt
                reihen = []
                vm = max(0.0, Lc / 2 - ISL_W / 2 - 1.0)
                for v in np.arange(-vm, vm + 0.01, 0.25):
                    gesetzt, fr = [], []
                    for u in cand_u:
                        if len(gesetzt) >= n_d:
                            break
                        if any(abs(u - g_) < ISL_L + 1.8 for g_ in gesetzt):
                            continue
                        Fi = Frame(F.p(u, v), d)
                        if frei(Fi) is None:
                            gesetzt.append(u)
                            fr.append(Fi)
                    if fr:
                        mitte = -abs(v)
                        if eckig is not None:                    # Reihe möglichst mittig unter dem echten Dach
                            mitte = min(max(q_.exterior.distance(shapely.Point(*f_.o)) for q_ in eckig
                                            if q_.contains(shapely.Point(*f_.o))) for f_ in fr) if nur_dach[0] else mitte
                        reihen.append((len(fr), mitte, v, fr))
                n_max = int(np.clip(np.floor(Lc / 6.0) + 1, 1, 6))
                gew = []
                for cnt, _, v, fr in sorted(reihen, key=lambda r: (r[0], r[1]), reverse=True):
                    if len(gew) >= n_max:
                        break
                    if all(abs(v - w) >= 6.0 for w in gew):
                        gew.append(v)
                        plaetze.extend(fr)
                if plaetze or eckig is None:
                    break
            soll = n_c * n_d
            if len(plaetze) < soll:
                stat["inseln_weg"] += soll - len(plaetze)
                WEG.append((s["id"], tuple(np.round(F.o, 1)), f"lod2 {len(plaetze)}/{soll}"))
        for Fi in plaetze:
            if True:
                foot = np.array([Fi.p(a * ISL_L / 2, b * ISL_W / 2) for a in (-1, 0, 1) for b in (-1, 1)])
                zf = bd.z(foot)
                if zf.max() - zf.min() > 0.5:                  # Hang/Böschung statt Tankplatz: keine Insel
                    stat["inseln_hang"] = stat.get("inseln_hang", 0) + 1
                    continue
                ztop = float(zf.max()) + 0.15
                pre = P.n
                insel(P, D, pump_w, Fi, float(zf.min()), ztop, bcell, saeule_mitte=stuetzen_insel)
                if stuetzen_insel:                            # Standarddach: Stütze in der Inselmitte
                    box(P, Fi, -0.2, 0.2, -0.2, 0.2, ztop, zlo, "weiss", top=False,
                        cells=["hellgrau", "hellgrau", "weiss", "weiss"])
                    wall_box(col_w, Fi, -0.14, 0.14, -0.14, 0.14, ztop - 0.3, zlo)
                hp = shapely.Polygon([Fi.p(a * 3.2, b * (ISL_W / 2 + 3.0)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                hz = [Fi.p(a * 3.0, b * (ISL_W / 2 + 2.8)) for a in (-1, 1) for b in (-1, 1)]
                frei = auflage_vorab or not bd.z(hz, info=True)[1].any()       # nicht auf Wiese malen
                if stuetzen_insel_hw:
                    pass                                      # Hardtwald: Haltefelder je Tankspur (unten)
                elif frei and not oeffentlich(hp) and not hp.intersects(geb):
                    haltefelder(D, Fi, bd, LIFT_DEC_AUF if auflage_vorab else LIFT_DEC)
                nlocal += 1
                stat["inseln"] += 1
        if stuetzen_insel_hw:                                 # Hardtwald – ein Haltefeld je Tankspur
            import rastanlagen as RA
            lift_h = LIFT_DEC_AUF if auflage_vorab else LIFT_DEC
            for art_, spuren_, _ in RA.hardtwald_spuren(sid_hw):
                for vc_, bw_ in spuren_:
                    Fl = Frame(RA._hw_p(sid_hw, 0.0, vc_), F.d)
                    haltefeld_rechteck(D, Fl, -3.1, 3.1, -(bw_ / 2 - 0.3), bw_ / 2 - 0.3, bd, lift_h)
                    stat["hw_haltefelder"] = stat.get("hw_haltefelder", 0) + 1
        if stuetzen_insel and nlocal == 0:                    # Standarddach ohne Insel: Eckstützen wie bisher
            for p in rect:
                dd = F.o - p
                for ein in (0.8, 1.6, 2.4):
                    pc = p + dd / np.linalg.norm(dd) * ein
                    sq = shapely.Point(*pc).buffer(0.35)
                    if not auf_fahrbahn(sq) and not sq.intersects(geb):
                        Fc = Frame(pc, d)
                        zb = float(bd.z([pc])[0])
                        box(P, Fc, -0.2, 0.2, -0.2, 0.2, zb - 0.05, zlo, "weiss", top=False)
                        wall_box(col_w, Fc, -0.14, 0.14, -0.14, 0.14, zb - 0.5, zlo)
                        break
            stat["ohne_dach"] += 1

        # Betonauflage, wo unter dem Dach Gelände liegt (Rastanlagen)
        auflage = auflage_vorab
        if auflage:
            flaeche = shapely.Polygon(rect).buffer(2.0, join_style="mitre").difference(geb.buffer(0.3))
            pub = [alle_fp[i] for i in tree_alle.query(flaeche, predicate="intersects") if alle_hw[i] != "service"]
            if pub:
                flaeche = flaeche.difference(shapely.union_all(pub).buffer(0.3))
            _flaeche(G, flaeche, bd)
            stat["auflage"] += 1
        lift_dec = LIFT_DEC_AUF if auflage else LIFT_DEC

        # Füllschacht-Deckel: unter dem Dach am freien Ende, zwischen den Inselreihen (Fahrgasse)
        if stuetzen_insel_hw:                                 # Hardtwald – in der shopnahen PKW-Spur
            import rastanlagen as RA
            sp_ = [sp for art_, sps_, _ in RA.hardtwald_spuren(sid_hw) if art_ == "pkw" for sp in sps_]
            vc_ = min(sp_, key=lambda q: abs(q[0]))[0]
            for su in (1, -1):
                pd_ = RA._hw_p(sid_hw, su * (Ld / 2 - 1.3), vc_)
                fp = shapely.Point(*pd_).buffer(2.0)
                if not oeffentlich(fp.buffer(0.3)) and not fp.intersects(hind):
                    for dv in (-1.2, 0.0, 1.2):
                        deckel(D, Frame(pd_, F.d), 0.0, dv, bd, lift_dec)
                        stat["deckel"] += 1
                    break
        for su in ((1, -1) if not stuetzen_insel_hw else ()):
            uu = su * (Ld / 2 - 1.3)
            vv = 0.0 if n_c % 2 == 0 else Lc / (2 * n_c)
            fp = shapely.Polygon([F.p(uu + a * 0.6, vv + b * 2.0) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if not oeffentlich(fp.buffer(0.3)) and not fp.intersects(hind):
                for dv in (-1.2, 0.0, 1.2):
                    deckel(D, F, uu, vv + dv, bd, lift_dec)
                    stat["deckel"] += 1
                break
        # Luft-/Staubsauger-Säule: an einer Dachecke außen, frei von Fahrbahn und Gebäuden
        ecken = [F.p(su * (Ld / 2 + 1.5), sv * (Lc / 2 - 1.0)) for su, sv in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        if stuetzen_insel_hw:                                 # Hardtwald – am Shop unter dem Dach
            import rastanlagen as RA
            ecken = [RA._hw_p(sid_hw, *RA.HARDTWALD[sid_hw]["luft"])]
        # erst Plätze auf Grün neben dem Dach (nicht mitten in der Zufahrt), dann die Ecken wie bisher
        def gruen(pc, hu, hv, t_):
            n_ = np.array([t_[1], -t_[0]])
            return bool(bd.z([pc + t_ * a * hu + n_ * b * hv for a in (-1, 0, 1) for b in (-1, 0, 1)], info=True)[1].all())

        dach = shapely.union_all(eckig) if eckig is not None else shapely.Polygon(rect)
        if not stuetzen_insel_hw:
            ringpkt = [np.array(dach.buffer(o_).exterior.interpolate(t_, normalized=True).coords[0])
                       for o_ in (1.5, 2.5, 3.5) for t_ in np.arange(0, 1, 0.02)]
            ecken = [q_ for q_ in ringpkt if gruen(q_, 0.5, 0.5, d)] + ecken
        luft_pc = None
        for pc in ecken:
            sq = shapely.Point(*pc).buffer(1.2 if luft_pc is None and not gruen(pc, 0.5, 0.5, d) else 0.6)
            if auf_fahrbahn(sq) or sq.intersects(hind) or oeffentlich(sq):
                continue
            zb = float(bd.z([pc])[0])
            luftsaeule(P, col_w, Frame(pc, d), zb)
            luft_pc = pc
            stat["luft"] += 1
            break
        # Preismast an der Zufahrt (nicht an der Autobahn)
        r = roads_by_id.get(s["road"])
        if r is not None and not s.get("bab") and r["hw"] != "service":
            sp = r["line"].project(shapely.Point(*rect.mean(0)))
            ok = False
            # zuerst Grünflächen am Straßenrand (seitlicher Abstand 1,4–6 m), sonst wie bisher 2,6 m
            plan_m = [(ds, ab, True) for ab in (1.8, 1.4, 2.6, 3.5, 4.5, 6.0) for ds in (0, 3, -3, 6, -6, 9, -9, 12, -12, 15, -15, 18, -18)]
            plan_m += [(ds, 2.6, False) for ds in (0, 6, -6, 12, -12, 18, -18)]
            for ds, ab, nur_gruen in plan_m:
                pp = r["line"].interpolate(min(max(sp + ds, 0), r["line"].length))
                a_ = r["line"].interpolate(max(0, sp + ds - 2))
                b_ = r["line"].interpolate(min(r["line"].length, sp + ds + 2))
                tt = np.array([b_.x - a_.x, b_.y - a_.y])
                if np.linalg.norm(tt) < 1e-6:
                    continue
                tt /= np.linalg.norm(tt)
                nn = np.array([tt[1], -tt[0]])
                if nn @ (rect.mean(0) - np.array([pp.x, pp.y])) < 0:
                    nn = -nn
                pc = np.array([pp.x, pp.y]) + nn * (r["w"] / 2 + ab)
                hu_, hv_ = (0.5, 1.15) if nur_gruen else (0.9, 1.6)
                sq = shapely.Polygon([pc + tt * a * hu_ + nn * b * hv_ for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                if auf_fahrbahn(sq) or sq.intersects(hind) or oeffentlich(sq) or (dach if nur_gruen else shapely.Polygon(rect)).buffer(1).intersects(sq):
                    continue
                if luft_pc is not None and sq.distance(shapely.Point(*luft_pc)) < 1.5:
                    continue
                if nur_gruen and not gruen(pc, hu_, hv_, tt):
                    continue
                stat["mast_gruen"] = stat.get("mast_gruen", 0) + nur_gruen
                zb = float(bd.z([pc])[0])
                preismast(P, col_w, Frame(pc, tt), zb, bcell)
                stat["mast"] += 1
                ok = True
                break
            if not ok:
                stat["mast_weg"] += 1
        PROTO.append((s["id"], s.get("name") or s["brand"], "bab" if s.get("bab") else ("lod2" if ci else "std"),
                      nlocal, [round(float(v), 1) for v in F.o]))
        P.flush(k, f"site_detail_{s['id']}", "site_detail", to_ac, LOD_FEIN, cast_shadows=True)
        D.flush(k, f"site_marking_{s['id']}", "site_marking", to_ac, LOD_FEIN, cast_shadows=False)
        G.flush(k, f"site_ground_{s['id']}", "site_ground", to_ac, LOD_DACH, cast_shadows=False)
    tri = {}
    tri["site_roof"] = roof.flush(k, "site_roof", "site_roof", to_ac, LOD_DACH, cast_shadows=True)
    tri["site_glow"] = glow.flush(k, "site_glow", "site_glow", to_ac, LOD_DACH, cast_shadows=False)
    for key, part in fascia.items():
        tri[f"site_fascia_{key}"] = part.flush(k, f"site_fascia_{key}", f"site_brand_{key}", to_ac, LOD_BLENDE,
                                               cast_shadows=False)
    tri["1WALL_pump"] = pump_w.flush(k, "1WALL_pump", "site_pump", to_ac, cast_shadows=False, renderable=False)
    tri["1WALL_fuelcol"] = col_w.flush(k, "1WALL_fuelcol", "site_concrete", to_ac, cast_shadows=False,
                                       renderable=False)
    stat["tri"] = tri
    return stat


def textures_flat(col):
    import textures
    return textures.flat_dds(col)


class Acc3:
    """einfache Sammelstelle für Kollisionsquader (ohne UV)."""

    def __init__(self):
        self.V, self.T, self.n = [], [], 0

    def add(self, V, T):
        self.V.append(np.asarray(V, float))
        self.T.append(np.asarray(T, int) + self.n)
        self.n += len(V)

    def flush(self, k, name, mat, to_ac, **kw):
        if not self.V:
            return 0
        V, T = np.vstack(self.V), np.vstack(self.T)
        k.add_mesh(name, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, lod_out=0.0, group=name, **kw)
        return len(T)


def _band(part, ring, z0, z1, cell):
    """senkrechtes Band um einen geschlossenen Ring, beidseitig."""
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        Q = [np.r_[ring[i], z0], np.r_[ring[j], z0], np.r_[ring[j], z1], np.r_[ring[i], z1]]
        part.add(Q, [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)], cell)


def _flaeche(G, poly, bd):
    """Betonauflage (ohne Physik) auf dem gebauten Boden, Dreiecke <= 2 m², UV = Weltmeter / 4 (concrete.dds)."""
    import triangle as tr
    for pg in getattr(poly, "geoms", [poly]):
        if pg.geom_type != "Polygon" or pg.area < 4:
            continue
        pg = shapely.segmentize(pg.simplify(0.05), 1.5)
        rings = [np.array(pg.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in pg.interiors]
        pts, segs, off = [], [], 0
        for r in rings:
            n = len(r)
            pts.append(r)
            segs.append(np.column_stack([np.arange(n), (np.arange(n) + 1) % n]) + off)
            off += n
        d = {"vertices": np.vstack(pts), "segments": np.vstack(segs)}
        holes = [np.array(shapely.Polygon(r).representative_point().coords[0]) for r in rings[1:]]
        if holes:
            d["holes"] = np.array(holes)
        t = tr.triangulate(d, "pq25a2.0")
        V, T = t["vertices"], t["triangles"]
        c = V[T].mean(1)
        T = T[shapely.contains_xy(pg, c[:, 0], c[:, 1])]
        if not len(T):
            continue
        P3 = np.column_stack([V, bd.z(V) + LIFT])
        fn = np.cross(P3[T[:, 1]] - P3[T[:, 0]], P3[T[:, 2]] - P3[T[:, 0]])
        T = np.where((fn[:, 2] < 0)[:, None], T[:, ::-1], T)
        G.add(P3, T, None, uv=(V - V.min(0)) / 4.0)


def ext_config():
    """CSP: Leuchtfelder/Lichtkante der Tankstellendächer nachts hell (wie fensterlicht.ext_config)."""
    return f"""
[MATERIAL_ADJUSTMENT_...]
; Leuchtfelder unter den Tankstellendächern (sites.py/tankstellen.py); Abschnitt MUSS auf _... enden
ACTIVE = 1
DESCRIPTION = Tankstellen-Leuchtfelder nachts
MATERIALS = site_glow
KEY_0 = ksEmissive
VALUE_0 = {GLOW}
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""
