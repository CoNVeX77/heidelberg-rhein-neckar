"""Kirchtürme, Turmhelme und Kuppeln aus OSM-3D-Teilen.

Die amtlichen LoD2-Gebäude schneiden schlanke Spitzen ab (Heiliggeistkirche LoD2 33 m, echt 82 m). OpenStreetMap hat
für viele Kirchen, Rathäuser und Türme „Simple 3D Buildings“ (building:part mit height/min_height, roof:shape,
roof:height, Farben, Materialien). Dieses Modul baut die Teile, die über das LoD2-Dach hinausragen, als eigene Körper
auf den LoD2-Bestand: Turmschaft ab LoD2-Dachhöhe, darüber Helm (pyramidal/cone), Kuppel (dome), Zwiebel (onion),
Sattel- oder Walmdach. Jedes Bauwerk ist gegen das Oberflächenmodell (DOM1, LGL) geprüft: Spitze und Traufe müssen im
DOM wiederzufinden sein, sonst entfällt das Bauwerk (Liste mit Grund im Bericht).

Ausgabe build/turmhelme/turmhelme_<E>_<N>.kn5 je 2-km-Block (make_track lädt die Dateien der Blöcke im Layout,
kein Blockneubau).
Nicht angefasst: Orte mit eigenem Modell (lod2_mask der Module, LAD-Scans, tuerme.py).

    python turmhelme.py teile       OSM-Teile aus dem PBF -> data/osm/gebaeudeteile.pkl
    python turmhelme.py liste       Auswahl + DOM-Prüfung, Bericht build/perf/turmhelme.txt
    python turmhelme.py             Auswahl + build/turmhelme/*.kn5

Daten: (c) OpenStreetMap-Mitwirkende, ODbL; DOM/DGM/LoD2 (c) LGL BW, dl-de/by-2-0.
"""
import collections
import pickle
import re
import sys

import numpy as np
import shapely
from PIL import ImageColor
from shapely import STRtree

from config import BUILD, DATA, OSM_DIR

TEILE = DATA / "osm" / "gebaeudeteile.pkl"
BERICHT = BUILD / "perf" / "turmhelme.txt"
SICHT = 7000.0
UEBER = 3.0          # m: so weit muss ein Teil über das LoD2-Dach ragen
WANDTEX = 4.0        # m je Texturkachel (Wand)
DACHTEX = 3.0

WAND_STD = {"stone": (172, 104, 88), "sandstone": (172, 104, 88), "brick": (152, 84, 64), "plaster": (226, 220, 206),
            "concrete": (175, 175, 170), "metal": (150, 152, 156), "glass": (110, 130, 145), "wood": (128, 95, 70)}
DACH_STD = {"copper": (96, 150, 130), "slate": (66, 70, 78), "roof_tiles": (150, 84, 62), "tile": (150, 84, 62),
            "metal": (118, 122, 128), "tar_paper": (70, 70, 72), "concrete": (160, 160, 156), "glass": (100, 120, 135),
            "stone": (150, 120, 105), "gold": (200, 165, 70), "zinc": (130, 134, 138), "lead": (112, 116, 122)}
ALIAS = {"grey": "gray", "lightgrey": "lightgray", "darkgrey": "darkgray", "cream": "#ede1c2", "sandstone": "#aa6656",
         "brick": "#984e3a", "anthracite": "#55585c", "ochre": "#d6ac69", "copper": "#609682", "verdigris": "#609682"}
HELM = {"pyramidal", "cone", "dome", "onion", "round", "pyramidal_diagonal", "crosspitched", "many", "spherical"}
KIRCHE = {"church", "cathedral", "chapel", "mosque", "synagogue", "temple", "religious", "bell_tower", "tower"}


def num(s):
    m = re.match(r"\s*(-?[0-9]+(?:[.,][0-9]+)?)", str(s)) if s is not None else None
    return float(m.group(1).replace(",", ".")) if m else None


def farbe(s):
    if not s:
        return None
    s = s.strip().lower().replace(" ", "").split(";")[0]
    try:
        return ImageColor.getrgb(ALIAS.get(s, s))[:3]
    except ValueError:
        return None


# ---------------------------------------------------------------- Daten
def teile_lesen():
    """building:part und Gebäude mit roof:shape aus dem PBF (Kartengebiet) -> TEILE."""
    import osmium
    from pyproj import Transformer
    from config import E_MIN, E_MAX, N_MIN, N_MAX
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    wkb = osmium.geom.WKBFactory()
    out = []

    class H(osmium.SimpleHandler):
        def area(self, a):
            t = a.tags
            if "building:part" not in t and not ("building" in t and ("roof:shape" in t or "height" in t or "name" in t)):
                return
            try:
                g = shapely.from_wkb(bytes.fromhex(wkb.create_multipolygon(a)))
            except Exception:
                return
            g = shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
            c = g.centroid
            if not (E_MIN * 1000 <= c.x <= E_MAX * 1000 and N_MIN * 1000 <= c.y <= N_MAX * 1000):
                return
            out.append(dict(g=g.wkb, tags=dict(t), osm=("w" if a.from_way() else "r") + str(a.orig_id()),
                            teil="building:part" in t))

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True, idx="flex_mem")
    pickle.dump(out, open(TEILE, "wb"))
    print(f"-> {TEILE}: {sum(o['teil'] for o in out)} Teile, {sum(not o['teil'] for o in out)} Gebäude mit 3D-Angaben")


_LOD = {}


def _lod2(ke, kn):
    """LoD2-Kachel: Dachpunkte (xyz), Zentren, Maske „hat eigenes Modell“."""
    if (ke, kn) in _LOD:
        return _LOD[(ke, kn)]
    import lod2
    try:
        b = lod2.parse(ke, kn)
    except Exception:
        b = None
    if b is None or len(b["centers"]) == 0:
        _LOD[(ke, kn)] = None
        return None
    c = np.asarray(b["centers"])
    own = np.zeros(len(c), bool)
    import alte_bruecke, feuerwache, tuerme, hauptbahnhof, sandsteinbau, schloss_mannheim, wasserturm, sap_arena
    import steinsberg, burgen, feldparkplatz, pforte
    for mod in (alte_bruecke, feuerwache, tuerme, hauptbahnhof, sandsteinbau, schloss_mannheim, wasserturm, sap_arena,
                steinsberg, burgen, feldparkplatz, pforte):
        try:
            own |= np.asarray(mod.lod2_mask(ke, kn, c), bool)
        except Exception as e:                                    # Modul ohne Daten für diese Kachel
            pass
    R = b["roofs"].reshape(-1, 3)
    W = b["walls"]
    zmin = np.full(len(c), 1e9)
    np.minimum.at(zmin, b["wall_bid"], W[:, :, 2].min(1))
    T = b["roofs"]
    d = dict(T=T, tbid=b["roof_bid"], c=c, own=own, zmin=zmin, tree=STRtree(shapely.polygons(T[:, :, :2])))
    _LOD[(ke, kn)] = d
    return d


_HIDE = None


def _versteckt():
    """Flächen der LAD-Scans (Schlösser, Klöster), dort baut landmarks.py."""
    global _HIDE
    if _HIDE is None:
        gs = [shapely.from_wkb(p.read_bytes()) for p in (DATA / "landmarks").glob("*_hide.wkb")]
        _HIDE = shapely.union_all(gs) if gs else shapely.Polygon()
    return _HIDE


def _dach_auf(L, X, Y):
    """LoD2-Dachhöhe an den Punkten (X, Y): Dreieck unter dem Punkt, baryzentrisch -> (z, bid) der Treffer."""
    pi, ti = L["tree"].query(shapely.points(X, Y), predicate="within")
    if len(pi) == 0:
        return np.zeros(0), np.zeros(0, int)
    T = L["T"][ti]
    P = np.column_stack([X[pi], Y[pi]])
    a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
    v0, v1, v2 = b - a, c - a, P - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-9
    l1 = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, den, 1), 0)
    l2 = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, den, 1), 0)
    z = T[:, 0, 2] + l1 * (T[:, 1, 2] - T[:, 0, 2]) + l2 * (T[:, 2, 2] - T[:, 0, 2])
    return z[ok], L["tbid"][ti][ok]


def _gitter(poly, schritt=1.0):
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(x0 + schritt / 2, x1, schritt), np.arange(y0 + schritt / 2, y1, schritt))
    X, Y = X.ravel(), Y.ravel()
    m = shapely.contains_xy(poly, X, Y)
    if m.sum() < 3:                                               # sehr schlank: Mittelpunkt + Ecken
        c = poly.representative_point()
        P = np.vstack([[c.x, c.y], np.asarray(poly.exterior.coords)[:-1]])
        return P[:, 0], P[:, 1]
    return X[m], Y[m]


def _dachhoehe(shape, h_wand_bis, breite, tags):
    rh = num(tags.get("roof:height"))
    if rh is None and num(tags.get("roof:levels")):
        rh = num(tags.get("roof:levels")) * 3.0
    if rh is not None:
        return max(0.0, min(rh, h_wand_bis))
    if shape in ("flat", "", None):
        return 0.0
    if shape in ("pyramidal", "cone"):
        return min(h_wand_bis * 0.9, max(3.0, 2.2 * breite))
    if shape == "onion":
        return min(h_wand_bis * 0.9, 1.4 * breite)
    if shape in ("dome", "round"):
        return min(h_wand_bis * 0.9, 0.5 * breite)
    if shape == "skillion":
        return min(h_wand_bis * 0.5, 0.25 * breite)
    return min(h_wand_bis * 0.6, 0.45 * breite)


def auswahl(bericht=True):
    """-> Liste Bauwerke [dict(teile=[...], name, grund)] (nur die geprüften)."""
    from geo import sample
    roh = pickle.load(open(TEILE, "rb"))
    parts = []
    for r in roh:
        if not r["teil"]:
            continue
        g = shapely.from_wkb(r["g"])
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or g.area < 1e-4:
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        t = r["tags"]
        h = num(t.get("height"))
        if h is None and num(t.get("building:levels")):
            h = num(t.get("building:levels")) * 3.2 + (num(t.get("roof:height")) or 0)
        if not h or h < 3 or h > 200:
            continue
        mh = num(t.get("min_height"))
        if mh is None and num(t.get("building:min_level")):
            mh = num(t.get("building:min_level")) * 3.2
        parts.append(dict(g=g, t=t, h=h, mh=max(0.0, mh or 0.0), osm=r["osm"]))
    # Namen/Gebäudeart aus den Umrissen (benannte Gebäude im selben PBF-Auszug)
    umr = [(shapely.from_wkb(r["g"]), r["tags"]) for r in roh if not r["teil"]]
    utree = STRtree([g for g, _ in umr]) if umr else None
    hide = _versteckt()
    import tuerme
    tu = np.array(list(tuerme._utm().values()))

    kand = []
    for p in parts:
        g = p["g"]
        c = g.centroid
        if hide.contains(c) or (len(tu) and np.hypot(tu[:, 0] - c.x, tu[:, 1] - c.y).min() < 25):
            continue
        L = _lod2(int(c.x // 1000), int(c.y // 1000))
        X, Y = _gitter(g)
        zg = float(np.min(np.asarray(sample(X, Y), float)))
        dach, eigen = 0.0, False
        if L is not None:
            z, bid = _dach_auf(L, X, Y)
            if len(bid):
                eigen = bool(L["own"][np.unique(bid)].any())
                dach = float(z.max()) - zg
        p["zg"], p["lod2"], p["eigen"] = zg, dach, eigen
        p["raus"] = p["h"] > dach + UEBER
        kand.append(p)
    # Bauwerke: alle Teile, die sich berühren oder überlappen (auch die unter dem LoD2-Dach, für die DOM-Prüfung)
    gs = [p["g"] for p in kand]
    tree = STRtree(gs)
    a, b = tree.query([g.buffer(0.6) for g in gs], predicate="intersects")
    par = list(range(len(gs)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, j in zip(a, b):
        ri, rj = f(i), f(j)
        if ri != rj:
            par[ri] = rj
    gr = collections.defaultdict(list)
    for i in range(len(gs)):
        gr[f(i)].append(kand[i])
    gr = {k: v for k, v in gr.items() if any(p["raus"] for p in v) and not any(p["eigen"] for p in v)}

    bauten, verworfen, verworfen_teile = [], [], []
    for alle in gr.values():
        ps = [p for p in alle if p["raus"]]
        U = shapely.union_all([p["g"] for p in alle])
        c = U.centroid
        name, art = "", ""
        if utree is not None:
            for j in utree.query(U, predicate="intersects"):
                g2, t2 = umr[j]
                if g2.intersection(U).area > 0.3 * U.area:
                    name = name or t2.get("name", "")
                    art = art or t2.get("building", "")
        art = art or ps[0]["t"].get("building:part", "")
        zg = min(p["zg"] for p in ps)
        formen = {(p["t"].get("roof:shape") or "flat").lower() for p in ps}
        if not (formen & HELM or art in KIRCHE):
            continue
        # DOM-Prüfung je Teil: Spitze (Maximum) und Traufe (Median am Rand)
        ok, gruende = True, []
        hmax = max(p["h"] for p in alle)
        for p in alle:
            X, Y = _gitter(p["g"].buffer(0.5), 0.5)
            d = np.asarray(sample(X, Y, src="dom", nan=True), float) - p["zg"]
            d = d[np.isfinite(d)]
            p["dom"] = float(d.max()) if len(d) else -99.0
            p["dom95"] = float(np.percentile(d, 95)) if len(d) else -99.0
            breite = 2 * np.sqrt(p["g"].area / np.pi)
            p["shape"] = (p["t"].get("roof:shape") or "flat").lower()
            p["rh"] = _dachhoehe(p["shape"], p["h"] - p["mh"], breite, p["t"])
        top = max(alle, key=lambda p: p["h"])
        dmax = max(p["dom"] for p in alle)
        if dmax < 0:
            ok = False; gruende.append("kein DOM")
        # Schlanke Spitzen sind im 1-m-DOM zu niedrig (Spitze trifft kaum ein Rasterfeld): Toleranz nach Spitzenform
        unten = 0.68 if top["shape"] in ("pyramidal", "cone", "onion") else 0.85
        if dmax < unten * hmax - 1.0:
            ok = False; gruende.append(f"DOM {dmax:.0f} m < {unten:.2f}·{hmax:.0f} m")
        if dmax > 1.15 * hmax + 3.0:
            ok = False; gruende.append(f"DOM {dmax:.0f} m > OSM {hmax:.0f} m")
        dach = max(p["lod2"] for p in alle)
        if dmax < dach + UEBER:
            ok = False; gruende.append(f"DOM {dmax:.0f} m nicht über LoD2 {dach:.0f} m")
        # Teil für Teil: breite Teile (Schiff, Anbauten) nur, wenn das DOM auf ihrer Fläche wirklich höher ist als LoD2
        ps2 = []
        for p in ps:
            helm = p["shape"] in HELM                             # Spitze: Maximum zählt, sonst 95-%-Wert der Fläche
            dmess = p["dom"] if helm else p["dom95"]
            if p["g"].area >= 30 and dmess < p["lod2"] + (0.6 if helm else 0.5) * (p["h"] - p["lod2"]):
                gruende_teil = f"Teil {p['osm']} ({p['shape']}): DOM {'max' if helm else '95'} {dmess:.0f} m, LoD2 {p['lod2']:.0f} m, OSM {p['h']:.0f} m"
                rec_w = verworfen_teile.append((name, gruende_teil))
                continue
            ps2.append(p)
        ps = ps2
        if ok and not ps:
            ok = False; gruende.append("kein Teil ragt laut DOM über LoD2")
        rec = dict(teile=ps, name=name, art=art, E=c.x, N=c.y, zg=zg, h=hmax, dom=dmax, lod2=dach,
                   osm=sorted(p["osm"] for p in ps), formen=collections.Counter(p["shape"] for p in ps))
        (bauten if ok else verworfen).append((rec, gruende))
    bauten = [r for r, _ in bauten]
    if bericht:
        BERICHT.parent.mkdir(parents=True, exist_ok=True)
        with open(BERICHT, "w", encoding="utf-8") as fh:
            fh.write(f"Turmhelme {len(bauten)} Bauwerke, verworfen {len(verworfen)}\n\n")
            for r in sorted(bauten, key=lambda r: -r["h"]):
                fh.write(f"OK  {r['name'] or r['art']:40s} E{r['E']:.0f} N{r['N']:.0f}  OSM {r['h']:5.1f}  DOM {r['dom']:5.1f}"
                         f"  LoD2 {r['lod2']:5.1f}  {len(r['teile'])} Teile {dict(r['formen'])}\n")
            fh.write("\n")
            for nm_, g_ in verworfen_teile:
                fh.write(f"TEIL weg  {nm_:40s} {g_}\n")
            fh.write("\n")
            for r, gr_ in sorted(verworfen, key=lambda x: -x[0]["h"]):
                fh.write(f"NEIN {r['name'] or r['art']:40s} E{r['E']:.0f} N{r['N']:.0f}  OSM {r['h']:5.1f}  LoD2 {r['lod2']:5.1f}"
                         f"  {'; '.join(gr_)}\n")
        print(f"{len(bauten)} Bauwerke, {len(verworfen)} verworfen -> {BERICHT}")
    return bauten


# ---------------------------------------------------------------- Geometrie
def _ring(poly, maxv=40):
    if poly.area < 0.8:                                           # Nadel/Kreuz: als dünner Achteck-Stab (r 0,3 m)
        c = poly.centroid
        w = np.linspace(0, 2 * np.pi, 9)[:-1]
        return np.column_stack([c.x + 0.3 * np.cos(w), c.y + 0.3 * np.sin(w)])
    poly = poly.simplify(min(0.15, np.sqrt(poly.area) / 12))
    if poly.geom_type != "Polygon" or poly.is_empty:
        return None
    r = np.asarray(poly.exterior.coords)[:-1, :2]
    if len(r) < 3:
        return None
    a = 0.5 * np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])
    if a < 0:
        r = r[::-1]
    if len(r) > maxv:
        poly2 = poly.simplify(0.5)
        r2 = np.asarray(poly2.exterior.coords)[:-1, :2]
        if len(r2) >= 3:
            r = r2 if 0.5 * np.sum(r2[:, 0] * np.roll(r2[:, 1], -1) - np.roll(r2[:, 0], -1) * r2[:, 1]) > 0 else r2[::-1]
    return r


class Netz:
    """Flach schattierte Dreiecke je Material (unindiziert)."""

    def __init__(self):
        self.d = collections.defaultdict(lambda: [[], []])

    def tri(self, mat, A, B, C, uv):
        self.d[mat][0].append(np.array([A, B, C], float))
        self.d[mat][1].append(np.asarray(uv, float))

    def quad(self, mat, A, B, C, D, uv):
        self.tri(mat, A, B, C, uv[[0, 1, 2]])
        self.tri(mat, A, C, D, uv[[0, 2, 3]])


def _wand(N, mat, r, z0, z1, u0=0.0):
    u = u0
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        L = float(np.hypot(*(b - a)))
        if L < 0.05 or z1 - z0 < 0.05:
            u += L
            continue
        uv = np.array([[u, -z0], [u + L, -z0], [u + L, -z1], [u, -z1]]) / WANDTEX
        N.quad(mat, (*a, z0), (*b, z0), (*b, z1), (*a, z1), uv)
        u += L


def _flach(N, mat, r, z, oben=True):
    import mapbox_earcut as earcut
    tri = earcut.triangulate_float64(r.astype(np.float64), np.array([len(r)], np.uint32)).reshape(-1, 3)
    for t in tri:
        P = r[t]
        cr = (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0])
        if (cr < 0) == oben:
            P = P[::-1]
        N.tri(mat, *[(x, y, z) for x, y in P], P / DACHTEX)


def _rotation(N, mat, r, z0, profil, mitte):
    """Drehkörperartig über dem Grundriss: profil = [(Skalierung, dz)], letzte Skalierung 0 = Spitze."""
    c = np.asarray(mitte)
    ringe = [(c + (r - c) * s, z0 + dz) for s, dz in profil]
    for (ra, za), (rb, zb) in zip(ringe[:-1], ringe[1:]):
        u = 0.0
        for i in range(len(r)):
            j = (i + 1) % len(r)
            A, B, C, D = (*ra[i], za), (*ra[j], za), (*rb[j], zb), (*rb[i], zb)
            L = float(np.hypot(*(r[j] - r[i])))
            sl = float(np.hypot(np.hypot(*(ra[i] - rb[i])), zb - za))
            uv = np.array([[u, 0], [u + L, 0], [u + L, sl], [u, sl]]) / DACHTEX
            if np.allclose(rb[i], rb[j]):
                N.tri(mat, A, B, C, uv[[0, 1, 2]])
            else:
                N.quad(mat, A, B, C, D, uv)
            u += L


def _mitte(poly):
    c = poly.centroid
    if poly.contains(c):
        return (c.x, c.y)
    p = poly.representative_point()
    return (p.x, p.y)


def _satteldach(N, mwand, mdach, poly, z0, rh, walm=False):
    """Satteldach/Walmdach über dem kleinsten umschließenden Rechteck (First entlang der Längsseite)."""
    R = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e = [np.hypot(*(R[(i + 1) % 4] - R[i])) for i in range(4)]
    k = 0 if e[0] >= e[1] else 1                                  # R[k]->R[k+1] Längsseite
    R = np.roll(R, -k, axis=0)
    a, b, c, d = R                                                # a-b lang, b-c kurz
    if 0.5 * np.sum(R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1]) < 0:
        a, b, c, d = a, d, c, b
        if np.hypot(*(b - a)) < np.hypot(*(c - b)):
            a, b, c, d = b, c, d, a
    m1, m2 = (a + d) / 2, (b + c) / 2                            # Firstenden über den Schmalseiten
    if walm:
        v = (m2 - m1) / max(np.hypot(*(m2 - m1)), 1e-6)
        ein = min(np.hypot(*(c - b)) / 2, np.hypot(*(m2 - m1)) / 2 * 0.9)
        f1, f2 = m1 + v * ein, m2 - v * ein
    else:
        f1, f2 = m1, m2
    zt = z0 + rh
    P = lambda q, z: (q[0], q[1], z)
    L = float(np.hypot(*(b - a)))
    sl = float(np.hypot(np.hypot(*(c - b)) / 2, rh))
    uv = np.array([[0, 0], [L, 0], [L, sl], [0, sl]]) / DACHTEX
    N.quad(mdach, P(a, z0), P(b, z0), P(f2, zt), P(f1, zt), uv)
    N.quad(mdach, P(c, z0), P(d, z0), P(f1, zt), P(f2, zt), uv)
    w = float(np.hypot(*(c - b)))
    if walm:
        N.tri(mdach, P(b, z0), P(c, z0), P(f2, zt), np.array([[0, 0], [w, 0], [w / 2, sl]]) / DACHTEX)
        N.tri(mdach, P(d, z0), P(a, z0), P(f1, zt), np.array([[0, 0], [w, 0], [w / 2, sl]]) / DACHTEX)
    else:                                                         # Giebeldreiecke in Wandmaterial
        N.tri(mwand, P(b, z0), P(c, z0), P(f2, zt), np.array([[0, -z0], [w, -z0], [w / 2, -zt]]) / WANDTEX)
        N.tri(mwand, P(d, z0), P(a, z0), P(f1, zt), np.array([[0, -z0], [w, -z0], [w / 2, -zt]]) / WANDTEX)
    # Traufe: Deckel des Rechtecks unter dem Dach, falls der Grundriss kleiner ist (verdeckt Lücken)
    return R


def _profil(shape, rh):
    if shape in ("pyramidal", "cone"):
        return [(1.0, 0.0), (0.0, rh)]
    if shape in ("dome", "round"):
        w = np.linspace(0, np.pi / 2, 7)
        return [(float(np.cos(x)), float(rh * np.sin(x))) for x in w]
    if shape == "onion":
        return [(1.0, 0.0), (1.12, 0.12 * rh), (1.15, 0.25 * rh), (1.02, 0.40 * rh), (0.72, 0.55 * rh), (0.38, 0.68 * rh),
                (0.16, 0.80 * rh), (0.06, 0.90 * rh), (0.0, rh)]
    return None


_ORTE = None


def _ort(e, n):
    """Eintrag aus altstadt.ORTE (recherchierte Wand-/Dachart), wenn das Bauwerk dort liegt."""
    global _ORTE
    if _ORTE is None:
        import altstadt
        from pyproj import Transformer
        tr = Transformer.from_crs(4326, 25832, always_xy=True)
        _ORTE = [(*tr.transform(o["pos"][1], o["pos"][0]), o) for o in altstadt.ORTE.values()]
    for x, y, o in _ORTE:
        if np.hypot(x - e, y - n) < o["r"]:
            return o
    return None


ORT_DACH = {"schiefer": "slate", "ziegel": "roof_tiles", "kupfer": "copper", "stein": "stone"}


def _materialien(p, art, ort=None):
    """Wand wie der LoD2-Körper darunter (Kirchen: roter Sandstein wie facades „church“, Wahrzeichen: altstadt.ORTE),
    sonst OSM-Farbe/-Material. Dach: OSM roof:colour/-material, sonst Ortseintrag, sonst Schiefer bzw. Ziegel."""
    t = p["t"]
    kirche = art in KIRCHE or t.get("building:part") in KIRCHE or t.get("building") in KIRCHE
    wm = (t.get("building:material") or "").lower()
    if ort is not None:
        wf = ort["rgb"]
        wm = "plaster" if ort["wand"].startswith("putz") or ort["wand"] == "glas" else "sandstone"
    elif kirche:
        import facades
        wf, wm = tuple(int(v) for v in facades.PALETTE[13]), "sandstone"
    else:
        wf = farbe(t.get("building:colour")) or WAND_STD.get(wm) or WAND_STD["plaster"]
    rm = (t.get("roof:material") or "").lower()
    rf = farbe(t.get("roof:colour")) or DACH_STD.get(rm)
    if rf is None and ort is not None and ORT_DACH.get(ort["dach"]):
        rm = ORT_DACH[ort["dach"]]
        rf = DACH_STD[rm]
    if rf is None:
        rf = DACH_STD["slate"] if p["shape"] in ("pyramidal", "cone", "onion", "dome") or kirche else DACH_STD["roof_tiles"]
    stein = wm in ("stone", "sandstone", "brick")
    def q(c):                                                     # kein reines Schwarz/Weiß, auf 16er-Stufen
        c = np.clip(np.asarray(c, float), 48, 236)
        return tuple(int(round(v / 16.0) * 16) for v in c)
    return ("w", "stein" if stein else "putz", q(wf)), ("d", rm or "std", q(rf))


def bauwerk(N, rec):
    """Alle Teile eines Bauwerks in das Netz N (Koordinaten UTM + Höhe NN)."""
    ort = _ort(rec["E"], rec["N"])
    for p in sorted(rec["teile"], key=lambda p: p["mh"]):
        r = _ring(p["g"])
        if r is None:
            continue
        mw, md = _materialien(p, rec["art"], ort)
        zg = p["zg"]
        # Unterkante: nicht tiefer als 0,5 m unter das LoD2-Dach (darunter steht der LoD2-Körper)
        z0 = max(p["mh"], p["lod2"] - 0.5 if p["lod2"] > 0.5 else 0.0)
        zw = p["h"] - p["rh"]
        if zw < z0:                                               # nur der Dachteil ragt heraus
            zw = max(p["mh"], min(zw, z0))
            z0 = zw
        _wand(N, mw, r, zg + z0, zg + zw)
        shape, rh = p["shape"], p["h"] - zw
        prof = _profil(shape, rh)
        if rh < 0.3 or shape in ("flat", "skillion"):
            _flach(N, md, r, zg + zw)
        elif prof is not None:
            _rotation(N, md, r, zg + zw, prof, _mitte(p["g"]))
        elif shape in ("gabled", "hipped", "half-hipped", "side_hipped", "mansard", "gambrel", "saltbox"):
            g = shapely.Polygon(r)
            if g.area / max(g.minimum_rotated_rectangle.area, 1e-6) > 0.8:
                _satteldach(N, mw, md, g, zg + zw, rh, walm=shape != "gabled")
            else:
                _rotation(N, md, r, zg + zw, [(1.0, 0.0), (0.0, rh)], _mitte(p["g"]))
        else:                                                     # many, crosspitched, … -> Helm
            _rotation(N, md, r, zg + zw, [(1.0, 0.0), (0.0, rh)], _mitte(p["g"]))
        if z0 > 0.5:                                              # Unterseite schließen (Überstände sichtbar von unten)
            _flach(N, mw, r, zg + z0, oben=False)


# ---------------------------------------------------------------- Texturen
def _tex(kind, art, rgb, seed):
    from PIL import Image
    from dds import dds_bc1
    rng = np.random.default_rng(seed)
    S = 256
    if kind == "w" and art == "stein":
        import sandsteinbau
        img = sandsteinbau._quader(S, S, np.array(rgb, np.float32), WANDTEX / S, seed)
    elif kind == "w":
        img = np.empty((S, S, 3), np.float32); img[:] = rgb
        img += rng.normal(0, 3, (S, S, 1))
    else:
        img = np.empty((S, S, 3), np.float32); img[:] = rgb
        z = 10 if art in ("slate", "roof_tiles", "tile", "std") else 0      # Deckungsreihen alle 0,3 m
        if z:
            n = int(DACHTEX / 0.3)
            for i in range(n):
                y = int(i * S / n)
                img[y:y + 2] *= 0.82
                img[y:y + int(S / n)] *= rng.uniform(0.93, 1.05)
        else:                                                     # Kupfer/Blech: Stehfalze
            for x in range(0, S, S // 6):
                img[:, x:x + 2] *= 0.85
        img += rng.normal(0, 4, (S, S, 1))
    return dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def block(e, n):
    """2-km-Baublock (E ungerade, N gerade) wie make_track/sandsteinbau.bloecke."""
    ke, kn = int(e // 1000), int(n // 1000)
    return (ke if ke % 2 else ke - 1, kn // 2 * 2)


def _kn5(name, bauten):
    from build import to_ac
    from kn5 import KN5
    k = KN5(name)
    pr = {"ksAmbient": 0.4, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    mats, ntri = {}, 0
    for rec in bauten:
        N = Netz()
        bauwerk(N, rec)
        bi = rec["osm"][0]
        for key, (T, UV) in N.d.items():
            if key not in mats:
                nm = f"th_{key[0]}_{key[1]}_{'%02x%02x%02x' % key[2]}"
                k.add_texture(nm + ".dds", _tex(key[0], key[1], key[2], sum(key[2]) + len(key[1])))
                p2 = dict(pr)
                if key[0] == "d" and key[1] in ("copper", "metal", "zinc", "gold", "lead"):
                    p2.update(ksSpecular=0.18, ksSpecularEXP=30.0)
                k.add_material(nm, "ksPerPixel", p2, {"txDiffuse": nm + ".dds"})
                mats[key] = nm
            T = np.stack(T)                                       # (n,3,3)
            UV = np.stack(UV).reshape(-1, 2)
            nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            ln = np.linalg.norm(nrm, axis=1)
            keep = ln > 1e-6
            T, nrm, UV = T[keep], nrm[keep] / ln[keep, None], UV.reshape(-1, 3, 2)[keep].reshape(-1, 2)
            P = T.reshape(-1, 3)
            A = to_ac(P[:, 0], P[:, 1], P[:, 2])
            NN = np.repeat(nrm, 3, axis=0)
            NA = np.stack([NN[:, 0], NN[:, 2], -NN[:, 1]], 1).astype(np.float32)
            I = np.arange(len(P)).reshape(-1, 3)
            # beidseitig wie feuerwache.Netz (Spiegelung UTM -> AC kehrt die Wicklung um)
            k.add_mesh(f"th_{bi}_{mats[key]}", A, np.vstack([I, I[:, ::-1]]), mats[key], normals=NA,
                       uv=UV.astype(np.float32), cast_shadows=True, lod_out=SICHT, group=f"th_{mats[key]}")
            ntri += len(I)
    return k, ntri, len(mats)


AUSGABE = BUILD / "turmhelme"


def build(bauten=None):
    """Je 2-km-Block eine Datei build/turmhelme/turmhelme_E_N.kn5 (make_track lädt nur die Blöcke des Layouts,
    weil die Helme auf den LoD2-Körpern des Blocks sitzen)."""
    bauten = bauten if bauten is not None else auswahl()
    AUSGABE.mkdir(parents=True, exist_ok=True)
    for alt in AUSGABE.glob("turmhelme_*.kn5"):
        alt.unlink()                                              # nur eigene Ausgabe, wird gleich neu geschrieben
    je = collections.defaultdict(list)
    for r in bauten:
        je[block(r["E"], r["N"])].append(r)
    gesamt = 0
    for (be, bn), rs in sorted(je.items()):
        k, ntri, nm = _kn5(f"turmhelme_{be}_{bn}", rs)
        out = AUSGABE / f"turmhelme_{be}_{bn}.kn5"
        k.write(out)
        gesamt += ntri
        print(f"  {out.name}: {len(rs)} Bauwerke, {ntri} Dreiecke, {nm} Materialien, {out.stat().st_size / 1e3:.0f} kB")
    print(f"-> {AUSGABE}: {len(je)} Blöcke, {len(bauten)} Bauwerke, {gesamt} Dreiecke")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["teile"]:
        teile_lesen()
    elif a == ["liste"]:
        auswahl()
    else:
        build()
