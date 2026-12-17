"""Nebenstraßen in Ladenburg, Pfaffengrund, Plankstadt, Schwetzingen und Oftersheim.

In den Orten (dazu Eppelheim) waren nur die Durchgangsstraßen gebaut (Nebenstraßen gibt es sonst nur im Kern
und 350 m beiderseits der B 3); im OSM-Extrakt fehlten ~2.070 Wege / ~204 km.

    python orte_roads.py          # Gebiet bilden, OSM-Extrakt lesen -> data/osm/orte_roads.pkl, Übersicht
    python orte_roads.py liste    # nur Übersicht

Verfahren wie kirchheim_roads.py (gleicher Wegfilter, DLM-Breiten, Anpassung an die LoD2-Bebauung `_fit`). Gebiet je Ort:
LoD2-Gebäude im 5-m-Raster, um GEB_PUFFER m aufgeweitet (= bebaute Fläche), geschnitten mit einem Kreis um den
Ortsmittelpunkt (places.pkl). Ein Weg wird übernommen, wenn mindestens MIN_ANTEIL seiner Länge im Gebiet liegt
(keine Feldwege, die nur am Ortsrand beginnen).
Einbindung: roads.load_roads() ruft extra_roads(roads) auf (nach kirchheim_roads). roads_dlm.pkl bleibt unberührt.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import os
import pickle
import sys

import numpy as np
import shapely

from config import OSM_DIR

FILE = OSM_DIR / "orte_roads.pkl"
GEBIET = OSM_DIR / "orte_gebiet.pkl"
# Ort -> Radius in m um den Ortsmittelpunkt aus places.pkl
ORTE = {"Ladenburg": 1500, "Pfaffengrund": 1000, "Plankstadt": 1000, "Schwetzingen": 1900, "Oftersheim": 1100,
        "Eppelheim": 1000}
# Orte am Hang – gleiche Auswahl, aber eigene Dateien und OHNE
# MAX_STEIGUNG (dort sind steile Straßen echt). Schlierbach: nur südlich des Neckars (Kreis reicht sonst nach Ziegelhausen).
ORTE_STEIL = {"Schlierbach": 1700,
              "Horrenberg": 1000,       # Kraichgau-Hügel
              "Strahlenburg": 550,      # Strahlenberger Straße, Burgweg am Hang
              "Neckarsteinach": 1800,   # Hessen, Hang + Altstadt
              "Darsberg": 600}          # Ortsteil von Neckarsteinach auf der Höhe (dieselben Blöcke)
# Mittelpunkte, die nicht in places.pkl stehen (UTM 32)
MITTE_EXTRA = {"Strahlenburg": (476045.0, 5480280.0)}    # Bergfried (OSM Weg 161823654)
FILE_STEIL = OSM_DIR / "orte_steil_roads.pkl"
GEBIET_STEIL = OSM_DIR / "orte_steil_gebiet.pkl"
ENTWURF_STEIL = OSM_DIR / "orte_steil_roads_entwurf.pkl"
SUED_VON = {"Schlierbach": [(479900, 5473640), (480600, 5473760), (481100, 5473890), (481600, 5473960), (482100, 5473900),
                            (482700, 5473730), (483300, 5473560)]}       # grobe Linie in Flussmitte (West -> Ost)
# Neckarsteinach/Darsberg nur NÖRDLICH des Neckars (der Kreis reicht sonst auf die Dilsberg-Halbinsel und
# den Campingplatz am Südufer); Linie = Neckarachse data/water/neckar_axis.wkb, West -> Ost, E steigt monoton
_NECKAR_NS = [(485747, 5471275), (486734, 5471107), (487257, 5471751), (487409, 5472539), (487669, 5472815),
              (488078, 5472727), (488411, 5472330), (488518, 5471920), (488778, 5471600), (489140, 5471421),
              (489565, 5471659), (490130, 5472233), (490649, 5473115), (491733, 5473909)]
NORD_VON = {"Neckarsteinach": _NECKAR_NS, "Darsberg": _NECKAR_NS}
# Probebau-Schalter wie AC_OST2 – die gefilterten Neckarsteinach-Wege (build/neckarsteinach/filter.py) liegen
# in einer EIGENEN Datei und zählen nur mit Umgebungsvariable AC_NECKARSTEINACH=1. Übernahme: NS_FEST = True (dann
# gemeinsames prepare/Abhängiges wie im Bericht build/neckarsteinach), Rückweg: NS_FEST = False.
FILE_NS = OSM_DIR / "orte_steil_neckarsteinach.pkl"
NS_FEST = True                                    # übernommen (Auftrag Hauptsitzung)
NS_AKTIV = NS_FEST or os.environ.get("AC_NECKARSTEINACH") == "1"
_STEIL = set()
GEB_PUFFER = 60.0
MIN_ANTEIL = 0.5
ZELLE = 5
# nach dem Nachmessen: Die Orte liegen in der Rheinebene; Steigungen > 12 % auf den neuen Wegen kamen nur aus
# DGM-Stellen, die älter sind als die Bebauung (Grube am Ende der Leonie-Wild-Straße 5 m tief, Erdhügel am
# Eugen-Pfaff-Ring 4 m hoch). MAX_STEIGUNG begrenzt das Längsprofil der neuen Wege: Festpunkte = alle Knoten, an denen ein anderer
# Weg anschließt (gemeinsame Knotenhöhe roads.node_z); zu steiles Stück zwischen zwei Festpunkten -> gerade Verbindung,
# freie Enden schrittweise auf MAX_STEIGUNG begrenzt. Wege ohne steilere Stelle bleiben unverändert.
MAX_STEIGUNG = 0.12
KLEINBRUECKE = 10.0     # m; kürzere „Brücken“ (Stege über Gräben, Rampenstücke) werden normale Fahrbahn
_IDS = None
_NETZ = None
_KNOTEN = None
_WEG = {}


def _mittel():
    m = {n: (e, nn) for n, _, e, nn in pickle.load(open(OSM_DIR / "places.pkl", "rb")) if n in ORTE}
    m.update({n: c for n, c in MITTE_EXTRA.items() if n in ORTE})
    return m


def gebiet():
    """{Ort: Polygon} bebaute Fläche im Kreis; zwischengespeichert in GEBIET."""
    if GEBIET.exists():
        return pickle.load(open(GEBIET, "rb"))
    import rasterio.transform as rtf
    from rasterio import features
    from scipy import ndimage

    import stuetzmauern
    out = {}
    for n, (e0, n0) in _mittel().items():
        R = ORTE[n] + GEB_PUFFER
        kreis = shapely.Point(e0, n0).buffer(ORTE[n], quad_segs=32)
        ex0, ex1 = int((e0 - R) // 1000), int((e0 + R) // 1000)
        ny0, ny1 = int((n0 - R) // 1000), int((n0 + R) // 1000)
        W, H = (ex1 - ex0 + 1) * 1000, (ny1 - ny0 + 1) * 1000
        # Gebäude-Raster (1 m) der betroffenen km-Kacheln zusammensetzen, auf ZELLE m vergröbern
        big = np.zeros((H, W), bool)
        for ex in range(ex0, ex1 + 1):
            for ny in range(ny0, ny1 + 1):
                stuetzmauern._in_building(np.array([ex * 1000 + 0.5]), np.array([ny * 1000 + 0.5]))   # füllt den Cache
                bm = stuetzmauern._CACHE[("lod2", ex, ny)]
                r0 = (ny1 - ny) * 1000
                c0 = (ex - ex0) * 1000
                big[r0:r0 + 1000, c0:c0 + 1000] = bm
        g = big.reshape(H // ZELLE, ZELLE, W // ZELLE, ZELLE).any(axis=(1, 3))
        k = int(GEB_PUFFER / ZELLE)
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        g = ndimage.binary_dilation(g, structure=(xx ** 2 + yy ** 2) <= k * k)
        tf = rtf.from_origin(ex0 * 1000, (ny1 + 1) * 1000, ZELLE, ZELLE)
        polys = [shapely.geometry.shape(s) for s, v in features.shapes(g.astype(np.uint8), mask=g, transform=tf) if v == 1]
        out[n] = shapely.union_all(polys).intersection(kreis).buffer(0)
        print(f"  {n}: bebaute Fläche im Kreis {out[n].area / 1e6:.2f} km² (Kreis {kreis.area / 1e6:.2f} km²)")
    pickle.dump(out, open(GEBIET, "wb"))
    return out


def scan():
    import kirchheim_roads
    geb = gebiet()
    kirchheim_roads.scan(area=shapely.union_all(list(geb.values())), file=FILE, ids=set(), min_share=MIN_ANTEIL)


def scan_steil(nur=None):
    """Hangorte (ORTE_STEIL) in eigene Dateien scannen; die Dateien der Ebene bleiben unberührt.
    nur: nur diesen einen Ort -> orte_steil_<ort>_gebiet.pkl / orte_steil_<ort>_entwurf.pkl, die Dateien
    der anderen Hangorte bleiben unberührt. Nach dem Sichten an orte_steil_roads.pkl anhängen."""
    global ORTE, GEBIET
    import kirchheim_roads
    alt = ORTE, GEBIET
    ORTE, GEBIET = ORTE_STEIL, GEBIET_STEIL
    entwurf = ENTWURF_STEIL
    if nur:
        ORTE = {nur: ORTE_STEIL[nur]}
        GEBIET = OSM_DIR / f"orte_steil_{nur.lower()}_gebiet.pkl"
        entwurf = OSM_DIR / f"orte_steil_{nur.lower()}_entwurf.pkl"
    try:
        if GEBIET.exists():
            GEBIET.unlink()
        geb = gebiet()
        for o, linie in SUED_VON.items():
            if o in geb:
                sued = shapely.Polygon(linie + [(linie[-1][0] + 3000, linie[-1][1]), (linie[-1][0] + 3000, linie[-1][1] - 6000),
                                                (linie[0][0] - 3000, linie[0][1] - 6000), (linie[0][0] - 3000, linie[0][1])])
                geb[o] = geb[o].intersection(sued).buffer(0)
        for o, linie in NORD_VON.items():         # Gegenstück zu SUED_VON
            if o in geb:
                nord = shapely.Polygon(linie + [(linie[-1][0] + 3000, linie[-1][1]), (linie[-1][0] + 3000, linie[-1][1] + 6000),
                                                (linie[0][0] - 3000, linie[0][1] + 6000), (linie[0][0] - 3000, linie[0][1])])
                geb[o] = geb[o].intersection(nord).buffer(0)
        pickle.dump(geb, open(GEBIET, "wb"))
        # Entwurf: erst nach dem Umbenennen in FILE_STEIL sieht roads.load_roads() die Wege (dann alles Abhängige neu bauen)
        kirchheim_roads.scan(area=shapely.union_all(list(geb.values())), file=entwurf, ids=set(), min_share=MIN_ANTEIL)
    finally:
        ORTE, GEBIET = alt


def _load():
    global _STEIL
    a = pickle.load(open(FILE, "rb")) if FILE.exists() else []
    b = pickle.load(open(FILE_STEIL, "rb")) if FILE_STEIL.exists() else []
    if NS_AKTIV and FILE_NS.exists():             # Neckarsteinach (Hangort, ohne Steigungsgrenze)
        hb = {r["id"] for r in b}
        b = b + [r for r in pickle.load(open(FILE_NS, "rb")) if r["id"] not in hb]
    _STEIL = {r["id"] for r in b}
    return a + [r for r in b if r["id"] not in {q["id"] for q in a}]


def extra_roads(existing):
    """Wege für roads.load_roads(): alles aus der eigenen Datei, was das Netz noch nicht kennt.
    existing ist die Liste aus roads.load_roads – sie wird gemerkt (Knotenanschlüsse für steigung())."""
    global _IDS, _NETZ, _KNOTEN
    have = {r["id"] for r in existing}
    out = []
    for r in _load():
        if r["id"] in have:
            continue
        r = dict(r)
        if r["bridge"] and shapely.LineString(r["xy"]).length < KLEINBRUECKE:
            r["bridge"], r["layer"] = False, 0
        out.append(r)
    _IDS = {r["id"] for r in out}
    _NETZ, _KNOTEN = existing, None
    return out


def ist_neu(key):
    return _IDS is not None and key in _IDS


def steigung(key, xy, z):
    """Längsprofil eines neuen Wegs auf MAX_STEIGUNG begrenzen: zwischen zwei Anschlussknoten gerade Verbindung, wenn das
    Stück irgendwo steiler ist; freie Enden schrittweise vom äußersten Anschlussknoten aus."""
    global _KNOTEN
    import roads as RD
    if _KNOTEN is None:
        _KNOTEN = {}
        for w in _NETZ:
            for nd in set(w["nodes"]):
                _KNOTEN[nd] = _KNOTEN.get(nd, 0) + 1
            if w["id"] in _IDS:
                _WEG[w["id"]] = w
    w = _WEG.get(key)
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    if key in _STEIL:                                 # Hangorte: Gelände gilt, keine Begrenzung
        return xy, z
    if w is None or len(z) < 2:
        return xy, z
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1))]
    if len(z) >= 2 and np.all(np.abs(np.diff(z)) <= MAX_STEIGUNG * np.maximum(np.diff(s), 1e-9) + 1e-6):
        return xy, z
    line = shapely.LineString(xy[:, :2])
    anc = []
    for k, nd in enumerate(w["nodes"]):
        if _KNOTEN.get(nd, 0) > 1:
            p = np.asarray(w["xy"][k], float)[:2]
            anc.append((line.project(shapely.Point(p)), RD.node_z(nd, p, w["w"])))
    if not anc:                                   # ohne Anschluss: an der mittleren Höhe festhalten
        j = int(np.argsort(z)[len(z) // 2])
        anc = [(s[j], z[j])]
    anc.sort()
    sa = np.array([a for a, _ in anc]); za = np.array([b for _, b in anc])
    g = MAX_STEIGUNG
    out = z.copy()
    # zwischen zwei Anschlussknoten: ist das Stück irgendwo zu steil -> gerade von Knoten zu Knoten (Rheinebene)
    for a in range(len(sa) - 1):
        m = (s >= sa[a]) & (s <= sa[a + 1])
        if m.sum() >= 2 and (np.abs(np.diff(z[m])) > g * np.maximum(np.diff(s[m]), 1e-9) + 1e-6).any():
            out[m] = np.interp(s[m], [sa[a], sa[a + 1]], [za[a], za[a + 1]])
    # freie Enden: vom äußersten Anschlussknoten nach außen schrittweise begrenzen
    j0 = int(np.searchsorted(s, sa[0]))
    prev_s, prev_z = sa[0], za[0]
    for k in range(min(j0, len(s) - 1), -1, -1):
        if s[k] > sa[0]:
            continue
        d = g * (prev_s - s[k])
        out[k] = np.clip(z[k], prev_z - d, prev_z + d)
        prev_s, prev_z = s[k], out[k]
    j1 = int(np.searchsorted(s, sa[-1]))
    prev_s, prev_z = sa[-1], za[-1]
    for k in range(max(j1 - 1, 0), len(s)):
        if s[k] < sa[-1]:
            continue
        d = g * (s[k] - prev_s)
        out[k] = np.clip(z[k], prev_z - d, prev_z + d)
        prev_s, prev_z = s[k], out[k]
    return xy, out


# Kleinbauten (Garagen, Schuppen) und veraltete LoD2-Körper, die in
# einer neuen Fahrbahn stehen. build._wall_push schiebt Hauswände nur bis WALL_PUSH_MAX aus der Fahrbahn; tiefer stehende
# Kleinbauten sperrten Eduard-Mörike-Weg (Eppelheim) und zwei Zufahrten. Sie entfallen ganz (Wand, Dach, Kollision).
KLEINBAU_M2 = 60.0        # Grundfläche (konvexe Hülle der Wandpunkte) bis hier gilt als Kleinbau
KLEINBAU_H = 4.5          # und höchstens so hoch
KLEINBAU_TIEF = 1.5       # entfällt, wenn tiefer als das in der Fahrbahn (= build.WALL_PUSH_MAX)
KLEINBAU_ANTEIL = 0.7     # oder zu diesem Anteil seiner Wandpunkte darin (= build.WALL_PUSH_SHARE)
# einzelne LoD2-Körper (Ost, Nord des Mittelpunkts, Radius): Wohnhaus 68 m² auf dem Deckel des B-535-Tunnels mitten in der
# Paul-Bönner-Straße (Plankstadt) – im Luftbild steht dort nichts mehr
GEBAEUDE_WEG = [(470096.0, 5470650.0, 10.0)]
_FAHRBAHN = None


def gebaeude_weg(ke, kn, b):
    """bool je LoD2-Gebäude der Kachel: True = nicht bauen (steht in einer neuen Fahrbahn)."""
    global _FAHRBAHN
    c = np.asarray(b["centers"], float)
    out = np.zeros(len(c), bool)
    if _IDS is None or not len(c) or not len(b["walls"]):
        return out
    for e, n, rad in GEBAEUDE_WEG:
        out |= np.hypot(c[:, 0] - e, c[:, 1] - n) < rad
    if _FAHRBAHN is None:
        rs = [w for w in _NETZ if w["id"] in _IDS and not w["bridge"] and not w.get("tunnel")]
        _FAHRBAHN = shapely.STRtree([w["line"].buffer(w["w"] / 2, cap_style="flat") for w in rs])
    W, bid = b["walls"], b["wall_bid"]
    x, y, vb = W[:, :, 0].ravel(), W[:, :, 1].ravel(), np.repeat(bid, 3)
    vi, pi = _FAHRBAHN.query(shapely.points(x, y), predicate="within")
    if not len(vi):
        return out
    d = shapely.distance(shapely.boundary(_FAHRBAHN.geometries[pi]), shapely.points(x[vi], y[vi]))
    for g in np.unique(vb[vi]):
        m = vb[vi] == g
        alle = vb == g
        hoch = float(W[bid == g][:, :, 2].max() - W[bid == g][:, :, 2].min())
        if hoch > KLEINBAU_H or shapely.MultiPoint(np.column_stack([x[alle], y[alle]])).convex_hull.area > KLEINBAU_M2:
            continue
        tief, anteil = float(d[m].max()), len(set(vi[m].tolist())) / alle.sum()
        if tief > KLEINBAU_TIEF or (anteil >= KLEINBAU_ANTEIL and tief > 0.4):
            out[g] = True
    return out


def liste():
    rs = _load()
    geb = gebiet() if GEBIET.exists() else {}
    per = {}
    for r in rs:
        ln = shapely.LineString(r["xy"])
        ort = max(geb, key=lambda o: geb[o].intersection(ln).length) if geb else "?"
        a = per.setdefault(ort, {"n": 0, "km": 0.0, "ohne_gehweg": 0})
        a["n"] += 1
        a["km"] += ln.length / 1000
        a["ohne_gehweg"] += r.get("hw_osm") not in (None, "service") and r["hw"] == "service"
    print(f"{len(rs)} Wege, {sum(a['km'] for a in per.values()):.1f} km")
    for o, a in per.items():
        print(f"  {o:13s} {a['n']:4d} Wege {a['km']:5.1f} km, davon {a['ohne_gehweg']} ohne Gehweg")
    # auch Blöcke, an deren Kante ein Weg näher als RAND m liegt (Gehweg/Geländeanschluss reichen hinüber)
    RAND = 15
    blk = set()                                   # über die Linie, nicht nur die Stützpunkte (lange Stücke kreuzen Blöcke)
    for r in rs:
        g = shapely.LineString(r["xy"]).buffer(RAND)
        x0, y0, x1, y1 = g.bounds
        for e in range(int((x0 - 457000) // 2000), int((x1 - 457000) // 2000) + 1):
            for n in range(int((y0 - 5450000) // 2000), int((y1 - 5450000) // 2000) + 1):
                E, N = 457000 + 2000 * e, 5450000 + 2000 * n
                if g.intersects(shapely.box(E, N, E + 2000, N + 2000)):
                    blk.add((E // 1000, N // 1000))
    blk = sorted(blk)
    print("Blöcke:", " ".join(f"{a}_{b}" for a, b in blk))


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if sys.argv[1:2] == ["steil"]:
        scan_steil(*sys.argv[2:3])
        sys.exit()
    if len(sys.argv) < 2 or sys.argv[1] != "liste":
        scan()
    liste()
