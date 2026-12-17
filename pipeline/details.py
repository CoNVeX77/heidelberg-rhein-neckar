"""Kleine Details am Straßenrand aus OpenStreetMap.
-> gewählt: Haltestellen, Straßenmöbel, Technik am Straßenrand, Schranken und Tore.

  Haltestellen   highway=bus_stop / railway=tram_stop: Mast mit Haltestellenschild (gelbe Scheibe, grüner Rand, OHNE
                 Buchstaben), bei shelter=yes Wartehäuschen (Dach, Glasrückwand, Seitenwände)
  Straßenmöbel   Mülleimer, Poller, Fahrradständer (Bügel, Anzahl aus capacity), Briefkästen, Litfaßsäulen
  Technik        Hydranten (Überflur: rote Säule; sonst Hinweisschild auf Pfosten), Verteilerkästen,
                 Wertstoffcontainer (3 Stück), Ladesäulen
  Schranken/Tore barrier=lift_gate (Schranke OFFEN, Baum senkrecht), barrier=gate (Flügel offen, parallel zum Weg)

Keine Logos, Schriftzüge, Hausnummern oder Markenfarben. Rein visuell, keine Kollision.
Punktobjekte in einer gebauten Fahrbahn werden quer an den Rand gesetzt (wie benches.py), keins näher als 3,5 m an
einer Gleisachse. Ein Material (Farbatlas), Netze in 200-m-Zellen, Sichtweite 220 m (große Objekte 400 m);
je 2-km-Block eine Datei build/details/details_<E>_<N>.kn5 (make_track lädt nur die Blöcke des Layouts).

    python details.py scan     OSM -> data/osm/details.pkl
    python details.py          -> build/details/details_*.kn5

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, E_MIN, E_MAX, N_MIN, N_MAX, ORIGIN_E, ORIGIN_N, OSM_DIR

FILE = OSM_DIR / "details.pkl"
AUSGABE = BUILD / "details"
import os as _os                                      # Probebau in anderen Ordner (DETAILS_AUSGABE=...)
if _os.environ.get("DETAILS_AUSGABE"):
    from pathlib import Path as _P
    AUSGABE = _P(_os.environ["DETAILS_AUSGABE"])
BASE_H = 100.0
LOD_KLEIN, LOD_GROSS = 220.0, 400.0
ZELLE = 200.0
RAIL_CLEAR = 3.5

# Farbatlas: 16 x 16 Felder je 16 px
FARBEN = {
    "mast": (140, 144, 148), "dunkel": (58, 60, 64), "eimer": (58, 82, 64), "poller": (120, 122, 124),
    "post": (226, 184, 32), "saeule": (214, 206, 186), "kappe": (40, 70, 52), "weiss": (236, 236, 232),
    "rot": (190, 32, 30), "kasten": (176, 178, 172), "glas_gruen": (44, 104, 62), "glas_braun": (110, 72, 40),
    "glas_weiss": (200, 200, 196), "lader": (226, 228, 230), "lader_dunkel": (52, 64, 84), "hs_gelb": (240, 200, 20),
    "hs_gruen": (30, 120, 70), "glas": (150, 172, 182), "rahmen": (92, 96, 100), "tor": (78, 84, 80),
    "holz": (120, 86, 58), "hydrant": (176, 36, 30), "buegel": (150, 154, 158),
}
FELD = {n: i for i, n in enumerate(FARBEN)}

TYPEN = [("highway", "bus_stop", "halt"), ("railway", "tram_stop", "halt"), ("amenity", "waste_basket", "eimer"),
         ("barrier", "bollard", "poller"), ("amenity", "bicycle_parking", "rad"), ("amenity", "post_box", "post"),
         ("advertising", "column", "litfass"), ("emergency", "fire_hydrant", "hydrant"),
         ("man_made", "street_cabinet", "kasten"), ("amenity", "recycling", "wertstoff"),
         ("amenity", "charging_station", "lader"), ("barrier", "lift_gate", "schranke"), ("barrier", "gate", "tor")]
GROSS = {"litfass", "wertstoff"}
BREITE_STD = {"track": 3.0, "service": 3.5, "footway": 1.5, "path": 1.5, "cycleway": 2.0, "bridleway": 2.0}


# ---------------------------------------------------------------- Daten
def scan():
    import osmium
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    out, tore = [], {}

    class H(osmium.SimpleHandler):
        def node(self, n):
            t = n.tags
            art = next((a for k, v, a in TYPEN if t.get(k) == v), None)
            if art is None:
                return
            x, y = tr.transform(n.location.lon, n.location.lat)
            if not (E_MIN * 1000 <= x <= E_MAX * 1000 and N_MIN * 1000 <= y <= N_MAX * 1000):
                return
            o = dict(id=n.id, art=art, xy=(x, y), shelter=t.get("shelter", ""), cap=t.get("capacity", ""),
                     htyp=t.get("fire_hydrant:type", ""), access=t.get("access", ""))
            out.append(o)
            if art in ("schranke", "tor"):
                tore[n.id] = o

        def way(self, w):
            t = w.tags
            hw, bar = t.get("highway"), t.get("barrier")
            if not hw and not bar:
                return
            ids = [nd.ref for nd in w.nodes]
            for i, ref in enumerate(ids):
                o = tore.get(ref)
                if o is None or (o.get("weg") == "highway" and not hw):
                    continue
                try:
                    a = w.nodes[max(i - 1, 0)].location
                    b = w.nodes[min(i + 1, len(ids) - 1)].location
                    pa, pb = tr.transform(a.lon, a.lat), tr.transform(b.lon, b.lat)
                except Exception:
                    continue
                d = np.array(pb) - np.array(pa)
                if np.linalg.norm(d) < 1e-3:
                    continue
                o["richtung"] = tuple(d / np.linalg.norm(d))
                o["weg"] = "highway" if hw else "barrier"
                o["hw"] = hw or ""
                o["wid"] = w.id
                o["bruecke"] = t.get("bridge", "no") not in ("no", "") or t.get("man_made") in ("weir", "dam") \
                    or t.get("waterway") is not None or t.get("layer", "0") not in ("0", "")

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True, idx="flex_mem")
    pickle.dump(out, open(FILE, "wb"))
    print(len(out), "Objekte ->", FILE, dict(collections.Counter(o["art"] for o in out)))


# ---------------------------------------------------------------- Geometrie
_BOX_T = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                   [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


class Teile:
    def __init__(self):
        self.V, self.N, self.T, self.UV = [], [], [], []
        self.n = 0

    def box(self, c, ex, ey, ez, fwd, farbe):
        """Quader (8 Ecken). c: Mitte (AC), ex halbe Länge entlang fwd (AC x/z), ey halbe Höhe, ez halbe Tiefe quer."""
        f = np.array([fwd[0], 0.0, fwd[1]])
        s_ = np.array([-f[2], 0.0, f[0]])
        up = np.array([0.0, 1.0, 0.0])
        V, N = [], []
        for sy in (-1, 1):
            for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                V.append(np.asarray(c) + f * ex * sx + up * ey * sy + s_ * ez * sz)
                n = f * sx + up * sy + s_ * sz
                N.append(n / np.linalg.norm(n))
        V, T = np.array(V), _BOX_T.copy()
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        flip = (fn * (V[T].mean(1) - np.asarray(c))).sum(1) < 0
        T[flip] = T[flip][:, ::-1]
        i = FELD[farbe]
        uv = (((i % 16) + 0.5) / 16, ((i // 16) + 0.5) / 16)
        self.V.append(V); self.N.append(np.array(N)); self.T.append(T + self.n)
        self.UV.append(np.tile(uv, (8, 1)))
        self.n += 8

    def saeule(self, b, h, r, farbe, seiten=8):
        """Prisma (Litfaßsäule, Hydrant): b Fußpunkt AC, h Höhe, r Radius."""
        a = np.linspace(0, 2 * np.pi, seiten, endpoint=False)
        ring = np.column_stack([np.cos(a) * r, np.zeros(seiten), np.sin(a) * r])
        unten, oben = b + ring + [0, -0.2, 0], b + ring + [0, h, 0]
        V = np.vstack([unten, oben, [b + [0, h, 0]]])
        N = np.vstack([ring / r, ring / r * 0.7 + [0, 0.7, 0], [[0, 1, 0]]])
        T = []
        for k in range(seiten):
            j = (k + 1) % seiten
            T += [[k, seiten + k, seiten + j], [k, seiten + j, j], [seiten + k, 2 * seiten, seiten + j]]
        T = np.array(T)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        flip = (fn * (V[T].mean(1) - (b + [0, h / 2, 0]))).sum(1) < 0
        T[flip] = T[flip][:, ::-1]
        i = FELD[farbe]
        self.V.append(V); self.N.append(N); self.T.append(T + self.n)
        self.UV.append(np.tile((((i % 16) + 0.5) / 16, ((i // 16) + 0.5) / 16), (len(V), 1)))
        self.n += len(V)

    def mesh(self):
        return (np.vstack(self.V).astype(np.float32), np.vstack(self.N).astype(np.float32),
                np.vstack(self.T), np.vstack(self.UV).astype(np.float32))


def _pfosten(P, b, h, farbe="mast", r=0.035):
    P.box(b + [0, (h - 0.3) / 2, 0], r, (h + 0.3) / 2, r, (1, 0), farbe)


def objekt(P, o, b, f, rng):
    """b: Fußpunkt (AC), f: Blickrichtung zur Straße (AC x/z, Einheitsvektor)."""
    f = np.asarray(f, float)
    s3 = np.array([-f[1], 0.0, f[0]])                 # quer (entlang der Straße)
    f3 = np.array([f[0], 0.0, f[1]])
    side = (s3[0], s3[2])
    art = o["art"]
    if art == "halt":
        if o["shelter"] == "yes":
            c = b - f3 * 1.2                           # Häuschen etwas von der Kante weg
            P.box(c + [0, 2.45, 0], 1.75, 0.06, 0.85, side, "rahmen")              # Dach
            P.box(c + [0, 1.25, 0] - f3 * 0.8, 1.7, 1.0, 0.012, side, "glas")       # Rückwand (Glas, 0,25–2,25 m)
            P.box(c + [0, 2.32, 0] - f3 * 0.8, 1.72, 0.06, 0.03, side, "rahmen")    # Rahmen oben/unten
            P.box(c + [0, 0.2, 0] - f3 * 0.8, 1.72, 0.05, 0.03, side, "rahmen")
            for sg in (-1, 1):
                P.box(c + [0, 1.25, 0] + s3 * sg * 1.7 - f3 * 0.35, 0.45, 1.0, 0.012, (f[0], f[1]), "glas")
                P.box(c + [0, 1.15, 0] + s3 * sg * 1.72 - f3 * 0.8, 0.04, 1.3, 0.04, side, "rahmen")
            P.box(c + [0, 0.45, 0] - f3 * 0.55, 1.1, 0.03, 0.18, side, "holz")     # Bank
            b = b + s3 * 2.3
        _pfosten(P, b, 2.7)
        P.box(b + [0, 2.45, 0], 0.25, 0.25, 0.012, side, "hs_gruen")              # Schild: grüner Rand,
        for sg in (-1, 1):                                                          # beidseitig gelbe Fläche, ohne Buchstaben
            P.box(b + [0, 2.45, 0] + f3 * sg * 0.016, 0.2, 0.2, 0.006, side, "hs_gelb")
    elif art == "eimer":
        _pfosten(P, b, 0.9, "dunkel")
        P.box(b + [0, 0.75, 0] + f3 * 0.12, 0.2, 0.25, 0.17, side, "eimer")
    elif art == "poller":
        P.box(b + [0, 0.3, 0], 0.07, 0.6, 0.07, side, "poller")
        P.box(b + [0, 0.82, 0], 0.075, 0.03, 0.075, side, "weiss")
    elif art == "rad":
        try:
            n = int(float(o["cap"]) // 2)
        except ValueError:
            n = 3
        n = int(np.clip(n, 1, 8))
        for k in range(n):
            c = b + s3 * (k - (n - 1) / 2) * 1.0
            for sg in (-1, 1):
                P.box(c + f3 * sg * 0.35 + [0, 0.3, 0], 0.025, 0.6, 0.025, side, "buegel")
            P.box(c + [0, 0.88, 0], 0.025, 0.025, 0.38, side, "buegel")
    elif art == "post":
        _pfosten(P, b, 0.75, "dunkel", 0.05)
        P.box(b + [0, 1.05, 0], 0.22, 0.32, 0.17, side, "post")
    elif art == "litfass":
        P.saeule(b, 3.0, 0.62, "saeule")
        P.saeule(b + [0, 3.0, 0], 0.35, 0.7, "kappe")
    elif art == "hydrant":
        if o["htyp"] == "pillar":
            P.saeule(b, 0.85, 0.12, "hydrant", 6)
            P.saeule(b + [0, 0.85, 0], 0.12, 0.15, "hydrant", 6)
        else:                                          # Hinweisschild: weiße Fläche mit rotem Rand
            _pfosten(P, b, 1.6)
            P.box(b + [0, 1.42, 0], 0.125, 0.105, 0.01, side, "rot")
            P.box(b + [0, 1.42, 0] + f3 * 0.012, 0.105, 0.085, 0.01, side, "weiss")
    elif art == "kasten":
        P.box(b + [0, 0.5, 0], 0.45, 0.65, 0.18, side, "kasten")
    elif art == "wertstoff":
        for k, farbe in enumerate(("glas_weiss", "glas_braun", "glas_gruen")):
            c = b - f3 * 0.9 + s3 * (k - 1) * 1.7
            P.box(c + [0, 0.7, 0], 0.75, 0.9, 0.75, side, farbe)
            P.box(c + [0, 1.65, 0], 0.15, 0.06, 0.15, side, "dunkel")
    elif art == "lader":
        P.box(b + [0, 0.65, 0], 0.25, 0.95, 0.15, side, "lader")
        P.box(b + [0, 1.25, 0] + f3 * 0.15, 0.17, 0.18, 0.01, side, "lader_dunkel")


def tor(P, o, b, d, halb, schranke):
    """d: Wegrichtung (AC x/z), halb: halbe Durchfahrtsbreite. Pfosten beiderseits, Flügel bzw. Baum offen."""
    d = np.asarray(d, float)
    q3 = np.array([-d[1], 0.0, d[0]])                 # quer zum Weg
    d3 = np.array([d[0], 0.0, d[1]])
    dd = (d[0], d[1])
    if schranke:
        p = b + q3 * (halb + 0.35)
        P.box(p + [0, 0.45, 0], 0.18, 0.75, 0.18, dd, "weiss")                     # Antriebssäule
        lang = 2 * halb + 0.5
        for k in range(4):                                                         # Baum senkrecht, rot-weiß
            P.box(p + [0, 1.2 + (k + 0.5) * lang / 4, 0] - q3 * 0.05, 0.04, lang / 8, 0.04, dd,
                  "rot" if k % 2 == 0 else "weiss")
        return
    for sg in (-1, 1):
        p = b + q3 * sg * (halb + 0.12)
        P.box(p + [0, 0.55, 0], 0.07, 0.85, 0.07, dd, "tor")
        # offener Flügel: vom Pfosten weg parallel zum Weg (nach innen aufgeschlagen)
        P.box(p + d3 * (halb / 2 + 0.05) + [0, 0.7, 0] + q3 * sg * 0.05, halb / 2, 0.5, 0.02, dd, "tor")


# ---------------------------------------------------------------- Bau
def _atlas():
    from PIL import Image
    from dds import dds_bc1
    img = np.zeros((256, 256, 3), np.uint8)
    for n, i in FELD.items():
        x, y = (i % 16) * 16, (i // 16) * 16
        img[y:y + 16, x:x + 16] = FARBEN[n]
    return dds_bc1(Image.fromarray(img))


def block(e, n):
    ke, kn = int(e // 1000), int(n // 1000)
    return (ke if ke % 2 else ke - 1, kn // 2 * 2)


TORE_WEG = []


def build():
    import shapely.ops
    import gehweg_dz
    from geo import sample
    from kn5 import KN5
    from roads import load_roads
    import ausstattung_ost                          # Ost-Erweiterung HINTER den Altbestand (Reihenfolge/Zufall
    O = pickle.load(open(FILE, "rb")) + ausstattung_ost.laden_ost("details")   # im Altgebiet unverändert)
    import ausstattung_nord                         # Nord + hessischer Rand, ganz hinten (ausstattung_nord.py)
    O = O + ausstattung_nord.laden_nord("details")
    roads = [r for r in load_roads() if not r["tunnel"]]
    tree = shapely.STRtree([r["line"] for r in roads])
    knoten = {}
    for r in roads:
        for nd in r["nodes"]:
            knoten.setdefault(nd, r)
    xs = np.array([o["xy"][0] for o in O]); ys = np.array([o["xy"][1] for o in O])
    punkt = np.array([o["art"] not in ("schranke", "tor") for o in O])
    # Punktobjekte aus gebauten Fahrbahnen an den Rand (wie benches.py)
    n_raus = 0
    for j in np.nonzero(punkt)[0]:
        moved = False
        for _ in range(2):
            p = shapely.Point(xs[j], ys[j])
            hit = None
            for i in tree.query(p, predicate="dwithin", distance=12.0):
                r = roads[i]
                if not r["bridge"] and r["line"].distance(p) < r["w"] / 2 + 0.3:
                    hit = r
                    break
            if hit is None:
                break
            q = shapely.ops.nearest_points(hit["line"], p)[0]
            v = np.array([xs[j] - q.x, ys[j] - q.y])
            if np.linalg.norm(v) < 0.05:
                s_ = hit["line"].project(p)
                a_, b_ = hit["line"].interpolate(max(s_ - 1, 0)), hit["line"].interpolate(min(s_ + 1, hit["line"].length))
                v = np.array([-(b_.y - a_.y), b_.x - a_.x])
            v = v / max(np.linalg.norm(v), 1e-9)
            xs[j], ys[j] = q.x + v[0] * (hit["w"] / 2 + 0.5), q.y + v[1] * (hit["w"] / 2 + 0.5)
            moved = True
        n_raus += moved
    # nach zwei Randversuchen noch in einer Fahrbahn (Ecke zwischen zwei Wegen, schmale Gasse) -> weglassen statt
    # mitten auf der Straße; Wartehäuschen nur, wenn ihr Grundriss frei von Fahrbahn ist (sonst nur Mast + Schild).
    def in_fahrbahn(x, y, rand=0.3):
        p = shapely.Point(x, y)
        return any(not roads[i]["bridge"] and roads[i]["line"].distance(p) < roads[i]["w"] / 2 + rand
                   for i in tree.query(p, predicate="dwithin", distance=12.0))
    def quer_auf_strasse(xy, d, halb, eigen, fluegel=0.0):
        """Tor/Schranke
        (quer zu d, ±halb) ragt in die Fahrbahn eines ANDEREN, öffentlichen Wegs, der nicht die Fortsetzung des eigenen ist."""
        q = np.array([-d[1], d[0]])
        linie = shapely.MultiPoint([xy + q * a_ * (halb + 0.12) + d * f_ for a_ in (1, -1) for f_ in (0.0, fluegel)]).convex_hull
        for i in tree.query(linie, predicate="dwithin", distance=12.0):
            r2 = roads[i]
            if r2 is eigen or r2["bridge"] or r2["hw"] in ("service", "track"):
                continue
            if r2["line"].distance(linie) > r2["w"] / 2 - 0.2:
                continue
            s_ = r2["line"].project(shapely.Point(xy))
            a_, b_ = r2["line"].interpolate(max(s_ - 2, 0)), r2["line"].interpolate(min(s_ + 2, r2["line"].length))
            t = np.array([b_.x - a_.x, b_.y - a_.y])
            if abs(t @ d) < 0.85 * max(np.linalg.norm(t), 1e-9) * np.linalg.norm(d):
                return True
        return False
    rl = pickle.load(open(OSM_DIR / "rail.pkl", "rb"))["rails"]
    rt = shapely.STRtree([shapely.LineString(np.asarray(q["xy"])[:, :2]) for q in rl if len(q["xy"]) >= 2])
    ri, rd = rt.query_nearest(shapely.points(np.column_stack([xs, ys])), return_distance=True, all_matches=False)
    rail_d = np.full(len(O), 1e9); rail_d[ri[0]] = rd
    z = np.asarray(sample(xs, ys, nan=True), float) + gehweg_dz.lookup(xs, ys)
    z = ausstattung_nord.hoehe("details", xs, ys, z)
    rng = np.random.default_rng(12122026)
    je = collections.defaultdict(lambda: {"klein": Teile(), "gross": Teile()})
    zaehl = collections.Counter()
    ohne = collections.Counter()
    for j, o in enumerate(O):
        if not np.isfinite(z[j]):
            ohne["ohne Gelände"] += 1
            continue
        if o["art"] not in ("schranke", "tor") and rail_d[j] < RAIL_CLEAR:
            ohne["Gleisbereich"] += 1
            continue
        b = np.array([xs[j] - ORIGIN_E, z[j] - BASE_H, -(ys[j] - ORIGIN_N)])
        P = je[block(xs[j], ys[j])]["gross" if o["art"] in GROSS else "klein"]
        if o["art"] in ("schranke", "tor"):
            if "richtung" not in o:
                ohne["Tor ohne Weg"] += 1
                continue
            if o.get("bruecke"):                       # Tor/Schranke auf Brücke, Wehrsteg o. Ä. (Testbild: Tor im Neckar)
                ohne["Tor auf Brücke/Wehr"] += 1
                continue
            d = np.array(o["richtung"])
            r = knoten.get(o["id"])
            if r is not None and not r["bridge"]:
                halb = r["w"] / 2 + 0.3
            elif o.get("weg") == "highway":
                halb = BREITE_STD.get(o.get("hw"), 2.5) / 2
            else:                                      # Tor in Zaun/Mauer: Öffnung entlang des Zauns
                d = np.array([-d[1], d[0]])
                halb = 0.6
            if quer_auf_strasse(np.array([xs[j], ys[j]]), d, halb, r, halb if o["art"] == "tor" else 0.0):
                ohne["Tor/Schranke auf anderer Straße"] += 1
                TORE_WEG.append((o["id"], o["art"], round(xs[j]), round(ys[j]), o.get("hw")))
                continue
            tor(P, o, b, (d[0], -d[1]), halb, o["art"] == "schranke")
        else:
            if in_fahrbahn(xs[j], ys[j]):              # siehe in_fahrbahn
                ohne["in Fahrbahn"] += 1
                continue
            p = shapely.Point(xs[j], ys[j])
            i = tree.nearest(p)
            q = shapely.ops.nearest_points(roads[i]["line"], p)[0]
            v = np.array([q.x - xs[j], q.y - ys[j]])
            L = np.linalg.norm(v)
            if 0.3 < L < 40:
                f = v / L
            else:
                a = (o["id"] * 2654435761 % 360) * np.pi / 180
                f = np.array([np.sin(a), np.cos(a)])
            if o["art"] == "halt" and o["shelter"] == "yes":    # Häuschen-Grundriss (objekt: 1,2 + 0,8 m
                q_ = np.array([-f[1], f[0]])                        # hinter dem Mast, 1,75 m seitlich) frei von Fahrbahn?
                ecken = [np.array([xs[j], ys[j]]) - f * t_ + q_ * s_ for t_ in (0.35, 2.1) for s_ in (-1.75, 1.75)]
                if any(in_fahrbahn(*e_, rand=0.0) for e_ in ecken):
                    o = dict(o, shelter="")
                    ohne["Häuschen in Fahrbahn (nur Mast)"] += 1
            objekt(P, o, b, (f[0], -f[1]), rng)
        zaehl[o["art"]] += 1
    AUSGABE.mkdir(parents=True, exist_ok=True)
    for alt in AUSGABE.glob("details_*.kn5"):
        alt.unlink()                                   # nur eigene Ausgabe, wird neu geschrieben
    atlas = _atlas()
    pr = {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.08, "ksSpecularEXP": 14.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    ntri = 0
    for (be, bn), tt in sorted(je.items()):
        k = KN5(f"details_{be}_{bn}")
        k.add_texture("details_atlas.dds", atlas)
        k.add_material("details", "ksPerPixel", pr, {"txDiffuse": "details_atlas.dds"})
        for groesse, P in tt.items():
            if not P.V:
                continue
            V, N, T, UV = P.mesh()
            k.add_mesh(f"details_{groesse}", V, T, "details", normals=N, uv=UV, cast_shadows=False,
                       lod_out=LOD_GROSS if groesse == "gross" else LOD_KLEIN, group=f"details_{groesse}")
            ntri += len(T)
        k.flush_groups(cell=ZELLE)
        k.write(AUSGABE / f"details_{be}_{bn}.kn5")
    print(f"{n_raus} Objekte aus einer Fahrbahn an den Rand gesetzt; weggelassen: {dict(ohne)}")
    print(f"{sum(zaehl.values())} Objekte {dict(zaehl)} -> {AUSGABE} ({len(je)} Blöcke, {ntri} Dreiecke)")


if __name__ == "__main__":
    if sys.argv[1:] == ["scan"]:
        scan()
    else:
        build()
