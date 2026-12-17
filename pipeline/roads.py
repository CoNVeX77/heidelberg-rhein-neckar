"""Straßen: Breiten, Höhen (inkl. Brücken), Polygone pro Kachel."""
import pickle

import numpy as np
import shapely
from shapely.geometry import LineString

from config import DATA, OSM_DIR

BASE_W = {
    "motorway": 3.75, "trunk": 3.5, "primary": 3.4, "secondary": 3.25, "tertiary": 3.1,
    "unclassified": 2.9, "residential": 2.8, "living_street": 2.6, "service": 3.2, "road": 2.8,
}
DEFAULT_LANES = {"motorway": 2, "trunk": 2, "primary": 2, "secondary": 2, "tertiary": 2,
                 "unclassified": 2, "residential": 2, "living_street": 2, "service": 1, "road": 2}
LONG_TUNNEL = 120.0   # m; längere Tunnel werden (vorerst) ausgelassen


ONEWAY_FULL_BRF = False      # True = altes Verhalten (amtliche Gesamtbreite/-spurzahl auch je Richtungsfahrbahn)
ONEWAY_MIN_W = 4.5           # m: schmaler wird eine Richtungsfahrbahn durch diese Regel nicht
MEDIAN_CLAMP = True          # Breite getrennter Richtungsfahrbahnen aus dem Abstand zur Gegenfahrbahn (median_width.py)


def _oneway_half_width(r, base, link):
    """Breite EINER Richtungsfahrbahn. Amtliche Breite (brf) und Spurzahl (fsz) des Basis-DLM gelten
    für die ganze Straße; bei getrennten Richtungsfahrbahnen (zwei OSM-Einbahnwege) bekam sonst jede Hälfte alles
    (B 37 Neckargemünd 20 m, B 38 Mannheim 14 m je Richtung -> Häuser/Lärmschutzwände im Asphalt).
    Greift nur bei klarem Fall: amtliche Breite >= 3,5 m über der Spurbreite der Richtung, oder (ohne amtliche
    Breite) DLM-Spurzahl >= 4. Dann Spurzahl der Richtung x Spurbreite + Rand, mindestens ONEWAY_MIN_W. None = kein Fall."""
    if ONEWAY_FULL_BRF or r["oneway"] not in ("yes", "1", "-1") or base in ("motorway", "service") \
            or r["junction"] == "roundabout":
        return None

    def num(key):
        try:
            return max(0, int(str(r.get(key) or 0).split(";")[0]))
        except ValueError:
            return 0
    n_osm, n_dlm = num("lanes"), num("fsz")
    # OSM-Spurzahl der Richtung; die halbe DLM-Spurzahl als Untergrenze (OSM-Angabe fehlt oder ist zu klein, z. B.
    # Hafenbahnstraße Mannheim: lanes=1, im Luftbild zwei Spuren je Richtung)
    n = max(n_osm, (n_dlm + 1) // 2 if n_dlm >= 4 else 0) or n_dlm or (1 if link else 2)
    wl = max(ONEWAY_MIN_W, n * BASE_W.get(base, 3.0) + (0.8 if base in ("trunk", "primary") else 0.0))
    if r.get("brf"):
        full = float(np.clip(r["brf"], 3.0, 20.0))
        return wl + 1.0 if full - wl >= 3.5 else None
    if r.get("width"):
        return None
    return wl if n_dlm >= 4 and n_dlm > n else None


def road_width(r):
    hw = r["hw"]
    base = hw.replace("_link", "")
    link = hw.endswith("_link")
    half = _oneway_half_width(r, base, link)
    if half is not None:
        return half
    if r.get("brf"):                       # amtliche Fahrbahnbreite (Basis-DLM)
        return float(np.clip(r["brf"], 3.0, 20.0))
    if r.get("width"):
        try:
            return max(3.0, float(str(r["width"]).split()[0].replace(",", ".")))
        except ValueError:
            pass
    lanes = DEFAULT_LANES.get(base, 2)
    if link:
        lanes = 1
    if r.get("fsz"):
        lanes = r["fsz"]
    elif r.get("lanes"):
        try:
            lanes = max(1, int(str(r["lanes"]).split(";")[0]))
        except ValueError:
            pass
    oneway = r["oneway"] in ("yes", "1", "-1") or base == "motorway" or r["junction"] == "roundabout"
    if not oneway and lanes == 1 and base != "service":
        lanes = 2
    w = lanes * BASE_W.get(base, 3.0)
    if base == "motorway":
        w += 3.0 if not link else 1.5      # Standstreifen + Bankett
    elif base in ("trunk", "primary"):
        w += 0.8
    return w


def load_ortslage():
    p = DATA / "bdlm" / "ortslage.wkb"
    g = shapely.from_wkb(p.read_bytes()) if p.exists() else shapely.Polygon()
    shapely.prepare(g)
    return lambda x, y: bool(shapely.contains_xy(g, x, y))


# Weg-ID -> ("start" | "end", Meter): totes Ende an der Datengrenze kürzen (siehe load_roads)
TRIM_ENDS = {
    4996528: ("end", 30.0),      # A 61 Richtung Speyer, endet über der K 2 (E460978 N5466381)
    26286399: ("start", 30.0),   # A 61 Gegenrichtung, beginnt über der K 2 (E460972 N5466369)
}


# Tiefgaragen-Durchfahrten, die als offene 9,5-m-Straße obenauf im Park lagen. Der Tunnel UNTER dem Park entfällt
# (Zufahrt P4 Sofienquartier, tunnel=yes, layer=-1, lichte Höhe 1,9 m); die Rampen davor/dahinter bleiben.
DROP_WAYS = {131478148}
# 51-m-Unterführung (tunnel=yes, unclassified) unter der
# B 292 bei Aglasterhausen (E498125 N5464187). Ihre Fahrbahn lag 4 m unter der B 292 im selben Netz -> steile Dreiecke
# als 1WALL_level, 2,5 m Lücke in der B 292 und 5,5 m in der Unterführung. Unterführung entfällt.
DROP_WAYS.add(360148881)
# Wege, denen dlm.py die amtliche Breite der Nachbarstraße zugeordnet hat -> feste Breite (m)
WIDTH_FIX = {1493876019: 3.5}       # Garagenausfahrt zur Bismarckstraße (hatte brf 9,5 der Bismarckstraße)
WIDTH_FIX[29030674] = 11.0          # L 523 Ludwigshafen unter der Rampe (14,4 m stieß an die
#                                     hochliegende Rampe -> hochgezogenes Dreieck quer über die Fahrbahn, E459832 N5481655)
WIDTH_FIX.update({24272223: 3.5, 25240443: 3.5, 572930188: 3.5})   # Ein-/Ausfahrt Kirschnerstraße, Insel
#                                     mit dem Pförtnerhäuschen bleibt frei (pforte.py)
# A 6 Sinsheim-Steinsfurt E 492,3–496,1 hat im DLM brf 7,5 / fsz 2
# (Stand vor dem 6-streifigen Ausbau), OSM lanes 3–4; die kartierten Randleitplanken stehen 5–7 m neben dem Asphalt.
# -> 3 Fahrstreifen + Standstreifen wie die Nachbarabschnitte (14,0 m). Aus: A6_STEINSFURT_FIX = False.
A6_STEINSFURT_FIX = True
A6_STEINSFURT_W = 14.0
A6_STEINSFURT_IDS = (4078710, 24623945, 26798573, 26798574, 31799759, 31799760, 31799762, 59273740, 61102389, 61102444,
                     61102445, 61102448, 144291995, 205585764, 205585765, 205585766, 205585768, 205585769, 205585770,
                     205585771, 256373290, 256596327, 434868394, 434869354, 1454869349, 1454869350, 1454869351)
if A6_STEINSFURT_FIX:
    WIDTH_FIX.update({_i: A6_STEINSFURT_W for _i in A6_STEINSFURT_IDS})
# Hochhäuser Straße (6,0 m) läuft 4,5 m neben der 8 m höher
# liegenden B-292-Auffahrt 146717229 (5,0 m) – die Fahrbahnen überlappten -> 4 m Wandstück (1WALL_level) quer auf der
# Hochhäuser Straße. Beide schmaler (wie L 523 Ludwigshafen).
WIDTH_FIX.update({237926487: 4.5, 146717229: 4.0})
WIDTH_FIX[42412856] = 7.0           # Brücke der Auffahrt Relaisstraße zur
#                                     B 36 Mannheim-Rheinau war 5,5 m, die Zufahrt 291621487 7,0 m -> Geländer begann in der Spur


# Wege, die in OSM nur layer=1 tragen, im Oberflächenmodell aber auf ganzer Länge 5–15 m über dem
# Gelände liegen (Bauwerk). Ohne den Eintrag folgt die Fahrbahn dem Gelände UNTER der Brücke: B 37/B 45 bei
# Hirschhorn lag auf Höhe des Neckars (116,5 m statt 130 m). Gefunden mit dem Vergleich DOM − DGM über alle 57 Wege
# mit layer >= 1 ohne bridge; die übrigen sind Dämme oder Parkdecks.
BRIDGE_FIX = {144573691, 144573701, 1234931443, 1445461014, 147205266, 144573693,   # Neckarbrücke West + Rampe
              144573696, 384947045,                                                 # Neckarbrücke Ost
              147205279, 147205277, 147205275}                                      # Rampenbrücken am Südanschluss


def load_roads():
    p = OSM_DIR / "roads_dlm.pkl"
    if not p.exists():
        p = OSM_DIR / "roads.pkl"
    with open(p, "rb") as f:
        roads = pickle.load(f)
    # Wege der Nord-Erweiterung Weinheim–Laudenbach (nord_roads.py) zählen nur mit
    # AC_NORD=1 – sonst bekämen lamps/signs/guardrails/blitzer/motorway_details Ausstattung nördlich N 5486 ohne Gelände.
    from config import NORD_ACTIVE
    _nf = OSM_DIR / "nord_road_ids.json"
    if not NORD_ACTIVE and _nf.exists():
        import json
        _nord = set(json.loads(_nf.read_text()))
        roads = [r for r in roads if r["id"] not in _nord]
    # Wege der Ost-Erweiterung Neckartal/Eberbach (ost_roads.py) zählen nur mit AC_OST=1
    from config import OST_ACTIVE
    _of = OSM_DIR / "ost_road_ids.json"
    if not OST_ACTIVE and _of.exists():
        import json
        _ost = set(json.loads(_of.read_text()))
        roads = [r for r in roads if r["id"] not in _ost]
    # Wege der Ost-Stufe 2 (ost2_roads.py) zählen nur mit AC_OST2=1
    from config import OST2_ACTIVE
    _o2 = OSM_DIR / "ost2_road_ids.json"
    if not OST2_ACTIVE and _o2.exists():
        import json
        _ost2 = set(json.loads(_o2.read_text()))
        roads = [r for r in roads if r["id"] not in _ost2]
    if OST2_ACTIVE:                              # Genauigkeitsgrenze E 508 768 (ost2_grenze.py), nur mit AC_OST2=1
        import json
        import ost2_grenze
        roads = ost2_grenze.kappen(roads, set(json.loads(_o2.read_text())) if _o2.exists() else set())
    roads = [r for r in roads if r["id"] not in DROP_WAYS]
    for r in roads:                              # Brücken ohne bridge-Merkmal in OSM (nur layer=1)
        if r["id"] in BRIDGE_FIX:
            r["bridge"] = True
    for r in roads:
        if r["id"] in WIDTH_FIX:
            r["brf"], r["width"] = None, WIDTH_FIX[r["id"]]
        if A6_STEINSFURT_FIX and r["id"] in A6_STEINSFURT_IDS:     # Markierung/KI lesen fsz
            r["fsz"] = 3
    import parkhaus                              # Tiefgarage Bismarckgarten (Rampen + bedeckte Stücke)
    roads = parkhaus.road_changes(roads)
    import parkdecks                             # Parkdecks/Busdecks (Deckwege = Brücke auf der Deckebene)
    roads = parkdecks.road_changes(roads)
    # Astra: lokale Ringzufahrt inklusive Continentalbrücke und Fahrerlager.
    from hockenheim_access import extra_roads
    extra = extra_roads(roads)
    no_round = {r["id"] for r in extra}       # Ringzufahrt bleibt, wie vermessen
    roads.extend(extra)
    # Haager Straße Haag <-> Schönbrunn
    import rundkurs_roads
    roads.extend(rundkurs_roads.extra_roads(roads))
    import extra_wege                            # einzelne Lückenschlüsse (Philippsburg, Skalstraße)
    roads.extend(extra_wege.extra_roads(roads))
    import weisser_stein                         # Lückenschluss/Breite Bergstraße, Schalter AKTIV
    roads.extend(weisser_stein.road_changes(roads))
    import rastanlagen                           # Fahrgassen der Autobahn-Rastanlagen (rastanlagen.py)
    roads.extend(rastanlagen.extra_roads(roads))
    import feldparkplatz                         # Durchstich Wiesenweg – L 531 (feldparkplatz.py)
    roads.extend(feldparkplatz.extra_roads(roads))
    import feldwege                              # befestigte Wege im Handschuhsheimer/Dossenheimer Feld
    roads.extend(feldwege.extra_roads(roads))
    # Nebenstraßen am Kirchheimer Rathaus aus eigener Datei
    import kirchheim_roads
    roads.extend(kirchheim_roads.extra_roads(roads))
    # Nebenstraßen Ladenburg, Pfaffengrund, Plankstadt, Schwetzingen, Oftersheim
    import orte_roads
    roads.extend(orte_roads.extra_roads(roads))
    # Nachbarpunkte an den Wegenden -> Rundung ohne Knick am Übergang zum Folgeweg
    ends = {}
    for i, r in enumerate(roads):
        if len(r["xy"]) >= 2 and r["hw"] in SMOOTH_CURVE_HW:
            xy0 = np.asarray(r["xy"], float)
            ends.setdefault(r["nodes"][0], []).append((i, 0, xy0[1][:2]))
            ends.setdefault(r["nodes"][-1], []).append((i, 1, xy0[-2][:2]))

    def neighbour(i, which, node_xy, own_adjacent):
        """Nachbarpunkt des geradesten Anschlusswegs am Knoten (oder None)."""
        v1 = node_xy - own_adjacent
        best = None
        for j, w, adj in ends.get(roads[i]["nodes"][0 if which == 0 else -1], []):
            if j == i and w == which:
                continue
            v2 = adj - node_xy
            n = np.linalg.norm(v1) * np.linalg.norm(v2)
            if n < 1e-9:
                continue
            ang = np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1)))
            if ang <= CURVE_MAX_TURN and (best is None or ang < best[0]):
                best = (ang, adj)
        return None if best is None else best[1]
    # Wege, die an der Datengrenze (Landesgrenze) mitten über einer anderen Straße
    # enden, am toten Ende kürzen – sonst liegt ihr Stummel im echten Gelände als Buckel auf der unteren Fahrbahn.
    for r in roads:
        t = TRIM_ENDS.get(r["id"])
        if t and len(r["xy"]) >= 2:
            xy0 = np.asarray(r["xy"], float)
            rev = t[0] == "start"
            a = xy0[::-1] if rev else xy0
            nd = list(r["nodes"])[::-1] if rev else list(r["nodes"])
            d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1))])
            keep = d[-1] - t[1]
            if keep > 5:
                k = int(np.searchsorted(d, keep))                      # erster Punkt hinter der Schnittstelle
                f = (keep - d[k - 1]) / max(d[k] - d[k - 1], 1e-9)
                a = np.vstack([a[:k], a[k - 1] + f * (a[k] - a[k - 1])])
                nd = nd[:k] + [-(10 ** 12) - abs(int(r["id"]))]        # künstlicher Endknoten
                r["xy"] = a[::-1] if rev else a
                r["nodes"] = nd[::-1] if rev else nd
    out = []
    for idx, r in enumerate(roads):
        xy = r["xy"]
        if len(xy) < 2:
            continue
        L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        if r["tunnel"] and L > LONG_TUNNEL and r["hw"] in ("service", "track"):
            continue                     # lange Tiefgaragen-/Wirtschaftstunnel weglassen; Straßentunnel: tunnels.py
        # Autobahnkurven runden; 30.11.: auch Bundes-/Land-/Kreisstraßen
        # Tunnel und Ringzufahrt bleiben unverändert
        if r["hw"] in SMOOTH_CURVE_HW and not r["tunnel"] and r["id"] not in no_round and not CURVE_OFF:
            raw = np.asarray(xy, float)[:, :2]
            r["xy"], r["nodes"] = _round_curve(xy, r["nodes"], neighbour(idx, 0, raw[0], raw[1]),
                                               neighbour(idx, 1, raw[-1], raw[-2]),
                                               adaptive=r["hw"] not in CURVE_FULL_HW)
            xy = r["xy"]
            L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        r["len"] = L
        r["w"] = road_width(r)
        r["line"] = LineString(xy)
        out.append(r)
    if MEDIAN_CLAMP:                             # B 36/B 39/B 535 … je Richtung 10–11 m statt ~8 m
        import median_width
        median_width.clamp(out)
    _widen_narrow_bridges(out)
    import median_width                          # gegenläufige Autobahn-Fahrbahnen >= 1,5 m auseinander
    median_width.separate(out)                   # (Schalter median_width.MW_SEPARATE)
    return out


def _widen_narrow_bridges(roads):
    """Die 12-m-Brücke 172271718 trägt
    wie ihre Anschlüsse width=7.5, bekam aber als Brücke keinen Standstreifen-Zuschlag (7,5 statt 11,5 m). Neben dem Deck
    blieb eine Geländesenke, danach eine 0,6-m-Stufe. Brücke, die an BEIDEN Enden an breitere Nicht-Brücken derselben
    Klasse anschließt -> Breite = schmalere der beiden Anschlussbreiten. Aufspaltungen/Einmündungen bleiben unberührt."""
    by = {}
    for r in roads:
        for nid in (r["nodes"][0], r["nodes"][-1]):
            by.setdefault(nid, []).append(r)
    for r in roads:
        if not r["bridge"]:
            continue
        side = []
        for nid in (r["nodes"][0], r["nodes"][-1]):
            q = [x["w"] for x in by.get(nid, []) if x is not r and not x["bridge"] and x["hw"] == r["hw"]]
            side.append(max(q) if q else None)
        if None in side:
            continue
        target = min(side)
        if target - r["w"] > 1.0:
            r["w"] = target


CURVE_FULL_HW = {"motorway", "motorway_link", "trunk", "trunk_link"}      # feste Schrittweite CURVE_STEP
SMOOTH_CURVE_HW = CURVE_FULL_HW | {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}
CURVE_OFF = False         # True = keine Rundung (Stand vor dem 29.11.)
CURVE_STEP = 4.0          # m: Zwischenpunkte so dicht, dass kein Knick > ~0,5° bleibt
CURVE_MAX_TURN = 45.0     # °: schärfere Ecken (Abbiegen, Spitzkehre am Einzelknoten) bleiben Ecken
CURVE_STEP_DEG = 1.5      # ° Richtungsänderung je Teilstück bei den übrigen Klassen (weniger Punkte als CURVE_STEP)
_SYN = [-10 ** 15]        # künstliche Knoten-IDs (nur innerhalb eines Wegs, nie Kreuzung)


def _round_curve(xy, nodes, before=None, after=None, adaptive=False):
    """Zentripetaler Catmull-Rom-Spline DURCH alle OSM-Punkte (Kreuzungsknoten bleiben exakt erhalten).
    Zwischenpunkte nur auf Abschnitten > CURVE_STEP, an deren Enden die Richtung um > 0,3° wechselt.
    before/after: Nachbarpunkt des Anschlusswegs (sonst gespiegelt = Weg läuft gerade aus). Ecken über
    CURVE_MAX_TURN bleiben Ecken. adaptive: Teilung nach Richtungsänderung statt fester Schrittweite."""
    xy = np.asarray(xy, float)
    n = len(xy)
    if n < 3 and before is None and after is None:
        return xy, list(nodes)
    if xy.shape[1] > 2:
        before = None if before is None else np.r_[before, xy[0, 2:]]
        after = None if after is None else np.r_[after, xy[-1, 2:]]
    P = np.vstack([2 * xy[0] - xy[1] if before is None else before, xy,
                   2 * xy[-1] - xy[-2] if after is None else after])     # Randpunkte: Nachbar oder gespiegelt
    dP = np.diff(P, axis=0)
    uP = dP / np.maximum(np.linalg.norm(dP, axis=1)[:, None], 1e-9)
    turn = np.degrees(np.arccos(np.clip((uP[:-1] * uP[1:]).sum(1), -1, 1)))       # Richtungswechsel an jedem Punkt
    d = np.diff(xy, axis=0)
    L = np.linalg.norm(d, axis=1)
    out_xy, out_nodes = [xy[0]], [nodes[0]]
    for i in range(n - 1):
        ta = turn[i] if turn[i] <= CURVE_MAX_TURN else 0.0
        tb = turn[i + 1] if turn[i + 1] <= CURVE_MAX_TURN else 0.0
        m = int(np.ceil(L[i] / CURVE_STEP))
        if adaptive:
            m = min(m, max(2, int(np.ceil(max(ta, tb) / CURVE_STEP_DEG))))
        if m > 1 and max(ta, tb) > 0.3 and L[i] > 1.0:
            p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
            if turn[i] > CURVE_MAX_TURN:                                  # scharfe Ecke: dort gerade ansetzen
                p0 = 2 * p1 - p2
            if turn[i + 1] > CURVE_MAX_TURN:
                p3 = 2 * p2 - p1
            t0 = 0.0
            t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
            t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
            t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
            for t in np.linspace(t1, t2, m + 1)[1:-1]:
                a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
                a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
                a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
                b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
                b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
                out_xy.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
                _SYN[0] -= 1
                out_nodes.append(_SYN[0])
        out_xy.append(xy[i + 1])
        out_nodes.append(nodes[i + 1])
    return np.array(out_xy), out_nodes


LEVEL_TOL = 2.0       # m; make_road_z mischt nur Profile innerhalb dieser Höhendifferenz
# Liegt ein Punkt in seiner Richtungsfahrbahn
# (Autobahn), zählt das Profil der GEGENläufigen Fahrbahn nicht mehr mit. Vorher zog es über zpad (1,5 m)
# den linken Rand hoch/runter: Querrampe im linken Fahrstreifen bis 18 %, Welligkeit p99 41 mm statt 4 mm.
# Nur Autobahnen und nur zusammen mit median_width.MW_SEPARATE (sonst Stufe in überlappenden Fahrbahnen; trunk wird
# nicht versetzt, 1,7 km B-Straßen überlappen weiter -> bleiben beim alten Mischen). Aus: NO_OPPOSITE_MIX = False.
NO_OPPOSITE_MIX = True
CARRIAGEWAY_HW = {"motorway"}
TUNNEL_COVER = {}     # Weg-ID -> bedeckte Teilstücke (MultiLineString), gesetzt von tunnels.init
SMOOTH_M = {"motorway": 30.0, "trunk": 25.0, "primary": 16.0, "secondary": 14.0, "tertiary": 12.0}
_PROFILES = {}
_NODEZ = {}


# Portal der kurzen Röhre 29419860 am Ende
# der Friedrich-Ebert-Anlage – das DGM springt auf den letzten 3 m von 122,94 auf 123,39 m, die Röhre fällt danach mit
# 2,2 % -> Kuppe, das Auto flog bei 153 km/h 1,5 m hoch. Portal auf 123,0 m, Zufahrt 35010600 gerade (_NODE_FIX).
NODEZ_PRESET = {324240620: 123.0,
                # Portalknoten, deren Höhe aus dem
                # Deckel/Portalbauwerk im Geländemodell kam statt von der Fahrbahn.
                # Westtangente Weinheim, Nordende des Tunnels 101320652: Knoten lag auf dem Deckel (104,73 m), die
                # Fahrbahn stieg im Tunnel mit 4,3 % dorthin (nur 20 m galten als bedeckt -> Gelände in der Röhre) und fiel
                # dahinter mit 14 % in den Trog (98,4 m). Jetzt Troghöhe, Tunnel 97,27 -> 98,2 m (0,5 %).
                10993461: 98.2,
                # Schlossbergtunnel 155222655, Westportal: 125,69 m, Straße davor und Nachbarröhre 123,0-123,5 m
                # (18 % auf 12 m); die ersten 80 m galten deshalb als offen.
                267797906: 123.5,
                # Branichtunnel 47378570, Westportal: 122,23 m, Zufahrt läuft mit 2,6 % auf 120,55 m zu (12 % auf 12 m).
                603160607: 120.55}


def node_z(nid, xy, w):
    """Gemeinsame Höhe eines Knotens: Median des DGM in einer kleinen Scheibe (ohne Bordsteine)."""
    if nid in _NODEZ:
        return _NODEZ[nid]
    if nid in NODEZ_PRESET:
        _NODEZ[nid] = NODEZ_PRESET[nid]
        return _NODEZ[nid]
    import bridges
    import chains
    import geo
    if nid in chains.NODEH:                  # Knoten eines Streckenzugs: gemeinsame Höhe
        _NODEZ[nid] = chains.NODEH[nid]
        return _NODEZ[nid]
    ze = bridges.end_height(nid)
    if ze is not None:                       # Brückenende: Deckhöhe ist maßgeblich
        _NODEZ[nid] = ze
        return ze
    rr = max(1.0, 0.3 * w)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    pts = np.vstack([[xy], xy + np.column_stack([np.cos(a), np.sin(a)]) * rr,
                     xy + np.column_stack([np.cos(a), np.sin(a)]) * rr / 2])
    v = geo.sample(pts[:, 0], pts[:, 1])     # Lücken = globales Ersatzgelände (geo.fill_at)
    _NODEZ[nid] = float(np.median(v))
    return _NODEZ[nid]


def _nearest_dgm(xy):
    """Nächste gültige DGM-Höhe (Ringsuche bis 3 km), sonst geo.FALLBACK_H."""
    import geo
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for rad in (5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560):
        P = np.asarray(xy) + np.column_stack([np.cos(a), np.sin(a)]) * rad
        v = geo.sample(P[:, 0], P[:, 1], nan=True)
        if (~np.isnan(v)).any():
            return float(np.nanmedian(v))
    return geo.FALLBACK_H


def _bridge_gaps(s, z, dom, za_fix, zb_fix, max_len=150.0):
    """Abschnitte, in denen die Oberfläche (DOM) über dem Gelände liegt UND das Gelände unter der
    Verbindungslinie absackt (= Brücke/Durchlass ohne OSM-Tag oder Brückenende zu früh),
    werden linear überbrückt. Bäume über der Straße erzeugen keine Geländesenke -> bleiben unberührt."""
    n = len(z)
    z = z.copy()
    gap = np.nan_to_num(dom - z, nan=0.0) > 1.0
    # Brückenende am Wegende: Senke bis zum ersten festen Punkt einbeziehen
    if za_fix is not None and za_fix - z[0] > 1.0:
        gap[0] = True
    if zb_fix is not None and zb_fix - z[-1] > 1.0:
        gap[-1] = True
    i = 0
    while i < n:
        if not gap[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and gap[j + 1]:
            j += 1
        if s[j] - s[i] <= max_len:
            if i > 0:
                left, sl = z[i - 1], s[i - 1]
            else:
                left, sl = za_fix, s[0]
            if j < n - 1:
                right, sr = z[j + 1], s[j + 1]
            else:
                right, sr = zb_fix, s[-1]
            if left is not None and right is not None and sr > sl:
                lin = left + (right - left) * (s[i:j + 1] - sl) / (sr - sl)
                if (lin - z[i:j + 1]).max() > 0.8:
                    z[i:j + 1] = lin
        i = j + 1
    return z


def raw_profile(r, step=2.0):
    """Ungeglättetes Profil (s, xy, z): DGM-Median im Fahrbahninneren, Senken/Brückenenden überbrückt."""
    import geo
    L = r["line"]
    n = max(2, int(np.ceil(L.length / step)) + 1)
    s = np.linspace(0, L.length, n)
    xy = np.array([L.interpolate(v).coords[0] for v in s])
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    offs = np.array([-0.3, -0.15, 0.0, 0.15, 0.3]) * r["w"]       # nur Fahrbahninneres, ohne Bordstein
    samples = np.stack([geo.sample(*(xy + nrm * o).T) for o in offs])   # Lücken = Ersatzgelände
    z = np.median(samples, axis=0)
    # Brückenenden und Geländesenken unter der Fahrbahn überbrücken
    import bridges
    za_fix = bridges.end_height(r["nodes"][0])
    zb_fix = bridges.end_height(r["nodes"][-1])
    dsamp = np.stack([geo.sample(*(xy + nrm * o).T, src="dom", nan=True) for o in offs[1:4]])
    with np.errstate(all="ignore"):
        dom = np.nanpercentile(dsamp, 25, axis=0)
    z = _bridge_gaps(s, z, dom, za_fix, zb_fix)
    return s, xy, z


# Knotenfehler im Profil (Weg endete 1,3 bzw. 2,2 m neben der Höhe der Nachbarn am selben Knoten ->
# Buckel auf der L 597 bei Seckenheim und der L 637). Weg: (Höhe Anfang, Höhe Ende, Angleichlänge in m; 0 = ganzer
# Weg linear zwischen den Endhöhen). Gefunden mit der Knotenprüfung (build/knoten_spruenge.json).
# Die L 597 läuft dort laut
# Oberflächenmodell gleichmäßig auf 109,4 -> 109,0 m über zwei Brücken; das Nordende der Brücke 25357725 sackte auf
# 106,4 m (Widerlagerloch im Gelände), dazwischen eine 3-m-Wanne. Jetzt Deck (bridges.DECK_FIX) und Zwischenstücke
# nach DOM; die frühere Angleichung auf 108,30 m ist damit ersetzt.
_NODE_FIX = {390159494: (109.26, 109.24, 0.0), 63405697: (109.24, 109.09, 0.0), 203976631: (109.09, 109.05, 0.0),
             1155344468: (109.05, 109.0, 0.0), 27751543: (109.09, None, 0.0), 25357723: (109.24, None, 0.0),
             27751951: (None, 109.05, 12.0),
             # Knoten
             # 566586337 lag auf 103,0 m (Gelände), Nachbarn und DOM 103,5–103,8 m -> 0,65 m Senke vor der Brücke.
             27323743: (None, 103.65, 0.0), 786359301: (103.65, 103.72, 0.0), 43287796: (103.65, None, 0.0),
             386555301: (None, 103.65, 0.0),
             # Knoten 299936661/7352475033/7352475034 lagen
             # auf 103,84 m, DOM 103,70 -> auf 103,72 m, Brückendecks 786357821/786357822 in bridges.DECK_FIX.
             204083718: (103.72, 103.72, 0.0), 386550037: (103.72, 103.72, 0.0), 51560241: (None, 103.72, 20.0),
             48740711: (113.98, 114.51, 0.0),
             # Anschlüsse der BBC-Behelfsbrücke (B 38 Mannheim, bridges.DECK_FIX) – das Geländemodell
             # zeigt dort die Baugrube bzw. die Dammflanke, die Fahrbahn tauchte um 3 bis 5,5 m ab.
             1475998087: (104.6, None, 0.0), 1475998088: (None, 104.6, 0.0),
             1475998081: (None, 105.9, 0.0), 1475998082: (105.9, 105.4, 0.0), 24908805: (105.4, None, 0.0),
             # Busausfahrt vom Deck Wiesloch-Walldorf (parkdecks.py) zur Walldorfer Straße – gerade von
             # der Deckkante (117,45 m) auf die Fahrbahn (116,80 m); das Gelände dazwischen ist das Loch unter dem
             # Widerlager.
             200414474: (117.45, 117.58, 0.0), 606154833: (117.58, 117.70, 0.0),
             # Walldorfer Straße hinter der Bahnbrücke (bridges.DECK_FIX[5078579]) – 117,9 m am
             # Brückenende, 117,7 m an der Einmündung der Busausfahrt (Oberflächenmodell)
             622579677: (117.9, 117.7, 0.0), 184235652: (117.7, None, 14.0),
             # Weinheim, L 3408 – Anschluss hinter der Bahnbrücke 5074066 begann 3,8 m unter
             # dem Deck (Geländeloch am Widerlager); das Auto fiel dort durch die Fahrbahn.
             61951139: (114.2, None, 0.0),
             # Heidelberg, Römerstraße – die Zufahrten sackten
             # vor der Brücke um 2–3 m ab (113,1 -> 111,1 m), das Deck liegt auf 113,9 m.
             43126311: (None, 113.9, 0.0), 121672177: (None, 113.9, 0.0), 79368601: (113.9, 113.9, 0.0),
             # Neckargemünd hinter der Brücke 384801067 – auf 3 m sprang das Profil von 120,0/120,3 auf 120,9 m.
             199833196: (120.3, 120.47, 0.0), 343509071: (120.47, 120.55, 0.0), 343799784: (120.55, None, 0.0),
             343508209: (120.47, None, 10.0), 343508217: (None, 120.55, 8.0),
             # Zufahrt der Relaisstraße-Brücke, siehe bridges.DECK_FIX[42412856]
             291621487: (None, 109.55, 0.0),
             # Anschluss an die B-3-Brücke 24900903 (bridges.DECK_FIX) nach DOM
             61513844: (110.85, 110.89, 0.0), 454044919: (110.10, 110.85, 0.0), 156623053: (None, 110.85, 0.0),
             # A-5-Rampen vor der Bahnbrücke 143862038 (E473402 N5473701)
             # – der Zusammenfluss lag 0,7 m tief (115,2 m, Geländeloch am Widerlager) zwischen 115,9 und 116,1 m
             143862043: (None, 116.0, -25.0), 193141896: (None, 116.0, -25.0), 1166311327: (116.0, 116.0, 0.0),
             # Zufahrten auf den Messplatz Kirchheim enden genau auf der Platzebene (flat_areas)
             26709318: (None, 107.868, 0.0), 26709322: (None, 106.606, 0.0), 26709334: (None, 106.477, 0.0),
             # Zufahrt zum Portal 324240620 (NODEZ_PRESET) gerade statt durch die DGM-Senke
             35010600: (123.0, None, 0.0),
             # Anschlüsse der drei Tunnelportale aus NODEZ_PRESET (siehe dort) – gerade auf die neue
             # Portalhöhe statt über die alte Kuppe: Westtangente Nord (Trog, die ersten 80 m), Zufahrt Schlossbergtunnel
             # (19 m, ganz), Zufahrt Branichtunnel (die letzten 30 m vor dem Portal).
             159995438: (98.2, None, -80.0), 24635980: (123.5, None, 0.0), 450333730: (None, 120.55, -30.0),
             # Zufahrt durchs Brückentor stieg erst mit
             # 6 %, auf den letzten 7 m mit 16 % zum Deck (112,90 m) -> gleichmäßig 10,6 % über beide Wegstücke.
             14328813: (None, 111.92, 0.0), 541333757: (111.92, None, 0.0)}


def _node_fix(key, xy, z):
    a, b, length = _NODE_FIX[key]
    z = np.asarray(z, float).copy()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    za, zb = (z[0] if a is None else a), (z[-1] if b is None else b)
    if length == 0:
        return xy, za + (zb - za) * s / max(s[-1], 1e-6)
    if length < 0:
        # negative Länge = nur die letzten |length| m an einem festen Ende gerade auf die Zielhöhe
        # (statt Überblendung, die bei einer Senke am Ende einen Buckel erzeugt)
        n = min(-length, s[-1] / 2)
        if a is not None:
            k = s < n
            z0 = np.interp(n, s, z)
            z[k] = a + (z0 - a) * s[k] / n
        if b is not None:
            k = s > s[-1] - n
            z1 = np.interp(s[-1] - n, s, z)
            z[k] = z1 + (b - z1) * (s[k] - (s[-1] - n)) / n
        return xy, z
    u = np.clip(1 - s / length, 0, 1)
    v = np.clip(1 - (s[-1] - s) / length, 0, 1)
    return xy, z + (za - z[0]) * u * u * (3 - 2 * u) + (zb - z[-1]) * v * v * (3 - 2 * v)


# Die
# Zufahrt fiel auf den letzten 6 m mit 12 % auf die Portalhöhe, der Tunnel läuft mit -0,35 % weiter (Tunnelwege laufen
# nicht durch chains). Weg: (Steigung am Anfang, Steigung am Ende) -> ganzes Profil als kubische Ausrundung zwischen
# den eigenen Endhöhen.
_HERMITE = {150851808: (0.005, -0.0035)}


def _hermite(key, xy, z):
    g0, g1 = _HERMITE[key]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    L = max(s[-1], 1e-6)
    t = s / L
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return xy, h00 * z[0] + h10 * L * g0 + h01 * z[-1] + h11 * L * g1


def _local_profile_corrections(key, xy, z):
    import orte_roads                           # Steigungsgrenze der neuen Ortsstraßen (Rheinebene)
    if orte_roads.ist_neu(key):
        xy, z = orte_roads.steigung(key, xy, z)
    if key in _HERMITE:
        return _hermite(key, xy, np.asarray(z, float))
    import underbridge_humps                    # Buckel unter Brücken (data/underbridge_humps.json)
    if underbridge_humps.has(key):
        xy, z = underbridge_humps.apply(key, xy, z)
    if key in _NODE_FIX:
        return _node_fix(key, xy, z)
    if key != 254017729:
        return xy, z
    # DGM-Kuppe durch das Brückenbauwerk auf der tieferen Neckarstaden-Fahrbahn.
    left, right = 477680.0, 477750.0
    order = np.argsort(xy[:, 0])
    baseline = np.interp(xy[:, 0], [left, right],
                         np.interp([left, right], xy[order, 0], z[order]))
    edge = np.clip(np.minimum(xy[:, 0] - left, right - xy[:, 0]) / 10.0, 0, 1)
    weight = edge * edge * (3 - 2 * edge)
    return xy, z * (1 - weight) + baseline * weight


def road_profile(r, step=2.0):
    """Geglättetes Längsprofil (Stationen xy, z) einer ebenerdigen Straße – deterministisch je Weg."""
    key = r["id"]
    if key in _PROFILES:
        return _local_profile_corrections(key, *_PROFILES[key])
    from scipy import ndimage
    if r.get("tunnel"):
        # Unterführung/Tunnel: Gelände darüber ist der Damm -> Fahrbahn gerade von Portal zu Portal
        L = r["line"]
        n = max(2, int(np.ceil(L.length / step)) + 1)
        s = np.linspace(0, L.length, n)
        xy = np.array([L.interpolate(v).coords[0] for v in s])
        za = node_z(r["nodes"][0], r["xy"][0], r["w"])
        zb = node_z(r["nodes"][-1], r["xy"][-1], r["w"])
        _PROFILES[key] = (xy, za + (zb - za) * s / max(s[-1], 1e-6))
        # auch beim ersten Abruf mit Korrekturen (vorher nur ab dem zweiten – Durchfahrt Brückentor)
        return _local_profile_corrections(key, *_PROFILES[key])
    s, xy, z = raw_profile(r, step)
    n = len(s)
    if n >= 5:
        z = ndimage.median_filter(z, size=7, mode="nearest")
        sigma = SMOOTH_M.get(r["hw"].replace("_link", ""), 10.0) / step / 2
        if r["hw"].endswith("_link"):
            sigma = min(sigma, 12.0 / step / 2)
        # Glättung längs; Enden linear fortgesetzt, damit kein Gefälle "abgeflacht" wird
        pad = int(3 * sigma) + 1
        k0 = (z[min(4, n - 1)] - z[0]) / min(4, n - 1)
        k1 = (z[-1] - z[max(-5, -n)]) / min(4, n - 1)
        zp = np.concatenate([z[0] - k0 * np.arange(pad, 0, -1), z, z[-1] + k1 * np.arange(1, pad + 1)])
        z = ndimage.gaussian_filter1d(zp, sigma, mode="nearest")[pad:pad + n]
    else:
        sigma = 2.0
    if True:
        # Enden weich auf die gemeinsame Knotenhöhe ziehen (stetige Übergänge an Kreuzungen)
        za = node_z(r["nodes"][0], r["xy"][0], r["w"])
        zb = node_z(r["nodes"][-1], r["xy"][-1], r["w"])
        span = max(4 * sigma * step, 8.0)
        wa = np.clip(1 - s / span, 0, 1) ** 2
        wb = np.clip(1 - (s[-1] - s) / span, 0, 1) ** 2
        wa, wb = (3 - 2 * np.sqrt(wa)) * wa, (3 - 2 * np.sqrt(wb)) * wb      # weiche Rampe
        z = z + (za - z[0]) * wa + (zb - z[-1]) * wb
    _PROFILES[key] = (xy, z)
    return _local_profile_corrections(key, xy, z)


ROADZ_LINEAR = True     # Stationshöhen längs linear interpolieren (False = alter Stand, nur zum Vergleich)


def _station_z(pts, idx, st, zz, nxt, prv, rid):
    """Höhe je (Punkt, Station): auf dem Profilstück Station->Nachfolger bzw. Vorgänger->Station, das dem Punkt
    näher liegt, am Fußpunkt linear interpoliert; alle Stationen eines Wegs übernehmen den Wert seiner dem Punkt
    nächsten Station (deren Nachbarstück enthält den Fußpunkt, weiter entfernte Stationen lägen am Stückende)."""
    P = pts[:, None, :]
    A, za = st[idx], zz[idx]

    def seg(j):
        B, zb = st[j], zz[j]
        v = B - A
        L2 = (v * v).sum(2)
        t = np.clip(((P - A) * v).sum(2) / np.maximum(L2, 1e-12), 0.0, 1.0)
        t = np.where(L2 > 1e-12, t, 0.0)
        q = A + v * t[..., None]
        return za + (zb - za) * t, ((P - q) ** 2).sum(2)

    zn, dn = seg(nxt[idx])
    zp, dp = seg(prv[idx])
    zs = np.where(dn <= dp, zn, zp)
    rw = rid[idx]                                   # idx je Zeile nach Abstand sortiert (cKDTree.query)
    out = zs.copy()
    rows = np.arange(len(idx))
    for j in range(1, idx.shape[1]):
        first = np.argmax(rw[:, :j + 1] == rw[:, j:j + 1], axis=1)
        out[:, j] = zs[rows, first]
    return out


def _mw_separate():
    import median_width
    return median_width.MW_SEPARATE


def make_road_z(cand, fallback):
    """Höhenfunktion der Fahrbahn: gewichtete Mischung der Längsprofile benachbarter Straßen."""
    from scipy.spatial import cKDTree
    import bridges
    st, zz, half = [], [], []
    nxt, prv, rid = [], [], []           # Nachbarstation desselben Wegs (lineare Interpolation längs)
    cw, hdg, wh = [], [], []             # Richtungsfahrbahn?, Fahrtrichtung, halbe Breite je Station
    ends, outs = [], []                  # je Station bis zu zwei Brückenenden des eigenen Wegs (Punkt, Richtung)
    capzs = []                           # Höhe des Wegs an diesen Brückenenden (NaN = kein Brückenende)
    for r in cand:
        if r["bridge"]:
            continue
        xy, z = road_profile(r)
        cap = np.zeros((2, 2, 2))        # [Ende 0/1][Punkt/Richtung]
        capz = np.full(2, np.nan)
        for k, (nid, a, b) in enumerate(((r["nodes"][0], 0, 1), (r["nodes"][-1], -1, -2))):
            if len(xy) > 1 and bridges.end_height(nid) is not None:
                o = np.asarray(xy[a], float) - np.asarray(xy[b], float)
                cap[k, 0], cap[k, 1] = xy[a], o / max(np.linalg.norm(o), 1e-9)
                capz[k] = float(z[a])
        if r["id"] in TUNNEL_COVER:      # bedeckte Tunnelstücke: Röhre hat eigene Höhe (tunnels.py)
            keep = shapely.distance(TUNNEL_COVER[r["id"]], shapely.points(xy)) > 0.5
            xy, z = xy[keep], z[keep]
            if len(z) == 0:
                continue
        o0 = sum(len(a) for a in st)
        ii = np.arange(len(z)) + o0
        nxt.append(np.minimum(ii + 1, o0 + len(z) - 1))
        prv.append(np.maximum(ii - 1, o0))
        rid.append(np.full(len(z), len(st)))
        st.append(xy)
        zz.append(z)
        # zpad: Reichweite des Profils über den Fahrbahnrand hinaus (Garagenrampe direkt neben der Sofienstraße)
        half.append(np.full(len(z), r["w"] / 2 + r.get("zpad", 1.5)))
        is_cw = (r["hw"] in CARRIAGEWAY_HW and (r["oneway"] in ("yes", "1", "-1") or r["hw"] == "motorway")
                 and r.get("junction") != "roundabout")
        cw.append(np.full(len(z), is_cw))
        wh.append(np.full(len(z), r["w"] / 2))
        if len(xy) > 1:
            tg = np.gradient(np.asarray(xy, float)[:, :2], axis=0) * (-1.0 if r["oneway"] == "-1" else 1.0)
            tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        else:
            tg = np.zeros((len(z), 2))
        hdg.append(tg)
        ends.append(np.tile(cap[:, 0].reshape(1, 4), (len(z), 1)))
        outs.append(np.tile(cap[:, 1].reshape(1, 4), (len(z), 1)))
        capzs.append(np.tile(capz.reshape(1, 2), (len(z), 1)))
    if not st:
        return fallback
    st, zz, half = np.vstack(st), np.concatenate(zz), np.concatenate(half)
    nxt, prv, rid = np.concatenate(nxt), np.concatenate(prv), np.concatenate(rid)
    cw, hdg, wh = np.concatenate(cw), np.vstack(hdg), np.concatenate(wh)
    ends, outs, capzs = np.vstack(ends), np.vstack(outs), np.vstack(capzs)
    kd = cKDTree(st)

    def f(x, y):
        pts = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        out = np.asarray(fallback(pts[:, 0], pts[:, 1]), float)
        if len(pts) == 0:
            return out
        d, idx = kd.query(pts, k=12, distance_upper_bound=12.0)
        valid = np.isfinite(d)
        idx = np.where(valid, idx, 0)
        valid &= d <= half[idx]
        # Ein Weg, der an einer Brücke endet, bestimmt die Höhe nicht über sein Ende hinaus. Sonst zog
        # die Brückenzufahrt den Rand der Straße UNTER der Brücke hoch (steile Dreiecke -> Stützwand + Loch in der
        # unteren Fahrbahn: L 538 unter A 6, Mallaustraße unter B 36).
        inrange = valid.copy()
        beyond_z = np.full(len(pts), np.inf)
        for c in (0, 2):
            along = ((pts[:, None, :] - ends[idx][:, :, c:c + 2]) * outs[idx][:, :, c:c + 2]).sum(2)
            valid &= along <= 0.75
            cz = capzs[idx][:, :, c // 2]
            hit = inrange & (along > 0.75) & np.isfinite(cz)
            beyond_z = np.minimum(beyond_z, np.where(hit, cz, np.inf).min(1))
        # Nur Straßen derselben Höhenebene mischen (Autobahnkreuze: Rampe neben Damm/Brückenende).
        # Maßgeblich ist die relativ nächste Straße; Abweichung > LEVEL_TOL -> andere Ebene, nicht mischen.
        # Bisher ging die Höhe JEDER Station
        # unverändert in das gewichtete Mittel ein – am Hang zieht das jeden Punkt zur nächsten Station (Treppe im
        # 2-m-Takt der Profilstationen); das 3-m-Fahrbahnnetz tastete sie als 6–8-m-Wellen ab (K 9710 10 %: ±1,8 cm,
        # gebaut 26 mm rau gegen 5 mm im Flachen). Jetzt liefert jede Station die Höhe ihres Profilstücks am
        # Fußpunkt des Punkts (Stück zur Nachbarstation, das näher liegt) – exakt linear längs, Mischung wie bisher.
        zst = _station_z(pts, idx, st, zz, nxt, prv, rid) if ROADZ_LINEAR else zz[idx]
        rel = np.where(valid, d / half[idx], np.inf)
        jref = np.argmin(rel, 1)
        zref = zst[np.arange(len(idx)), jref]
        valid &= np.abs(zst - zref[:, None]) < LEVEL_TOL
        if NO_OPPOSITE_MIX and _mw_separate():
            rows_ = np.arange(len(idx))
            kref = idx[rows_, jref]
            inside = np.isfinite(rel[rows_, jref]) & cw[kref] & (d[rows_, jref] <= wh[kref])
            opp = cw[idx] & ((hdg[idx] * hdg[kref][:, None, :]).sum(2) < -0.5)
            valid &= ~(inside[:, None] & opp)
        w = np.where(valid, 1.0 / (d + 0.5) ** 2, 0.0)
        ws = w.sum(1)
        zm = (w * zst).sum(1) / np.maximum(ws, 1e-12)
        result = np.where(ws > 0, zm, out)
        # Hinter dem
        # Brückenende fiel die Fläche auf das Gelände zurück; am Tunnelportal/Hang liegt das bis 2 m ÜBER dem Deck und
        # ragte als Buckel durch die Brückenfahrbahn. Dort höchstens die Höhe des Wegs am Brückenende (das Deck trägt).
        lid = (ws == 0) & np.isfinite(beyond_z) & (out > beyond_z - 0.03)
        result = np.where(lid, beyond_z - 0.03, result)
        # Die höherliegende Brückenzufahrt liegt in der Draufsicht direkt
        # neben der Unterführung und darf deren Fahrbahn nicht hochziehen.
        target = next((r for r in cand if r['id'] == 254017729), None)
        if target is not None:
            xy, z = road_profile(target)
            local = (pts[:, 0] >= 477680) & (pts[:, 0] <= 477750) & (pts[:, 1] >= 5473235) & (pts[:, 1] <= 5473275)
            if local.any():
                dist, nearest = cKDTree(xy).query(pts[local])
                weight = np.clip((8.0 - dist) / 3.0, 0, 1)
                weight = weight * weight * (3 - 2 * weight)
                edge = np.clip(np.minimum(pts[local, 0] - 477680, 477750 - pts[local, 0]) / 8.0, 0, 1)
                weight *= edge * edge * (3 - 2 * edge)
                result[local] = result[local] * (1 - weight) + z[nearest] * weight
        return result
    return f


def bridge_heights(r, ground):
    """Höhen entlang einer Brücke: linear zwischen den Endpunkten (+ leichte Kuppe)."""
    xy = r["xy"]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    z0, z1 = ground(xy[[0, -1], 0], xy[[0, -1], 1])
    t = d / max(d[-1], 1e-6)
    hump = 0.004 * d[-1] * 4 * t * (1 - t)       # 0,4 % der Länge Scheitelhöhe
    return z0 + (z1 - z0) * t + hump


def densify(xy, z, step=4.0):
    pts, zs = [xy[0]], [z[0]]
    for i in range(len(xy) - 1):
        a, b = xy[i], xy[i + 1]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for k in range(1, n + 1):
            t = k / n
            pts.append(a + (b - a) * t)
            zs.append(z[i] + (z[i + 1] - z[i]) * t)
    return np.array(pts), np.array(zs)


def ribbon(xy, z, w):
    """Band um Polylinie -> (Vertices Nx3 [x,y,z], Dreiecke, v-Koordinate entlang)."""
    d = np.diff(xy, axis=0)
    seg = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    tan = np.zeros_like(xy)
    tan[:-1] += seg
    tan[1:] += seg
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    # Gehrungsfaktor begrenzen
    cosang = np.ones(len(xy))
    cosang[1:-1] = np.clip((seg[:-1] * seg[1:]).sum(1), -1, 1)
    miter = 1 / np.maximum(np.sqrt((1 + cosang) / 2), 0.5)
    off = nrm * (w / 2 * miter)[:, None]
    left, right = xy + off, xy - off
    n = len(xy)
    v = np.zeros((2 * n, 3))
    v[0::2, :2], v[1::2, :2] = left, right
    v[0::2, 2] = v[1::2, 2] = z
    tri = []
    for i in range(n - 1):
        a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        tri += [(a, b, e), (a, e, c)]   # CCW bei Linkskante links der Fahrtrichtung
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return v, np.array(tri), np.repeat(along, 2)


# 3 m kurze Zufahrtsstücke der Mannheimer Straße
# zwischen Kreuzung (104,3 m) und Brückenanfang, 7 m neben der Trogachse. Ihre runde Endkappe (Radius 4,9 m) reichte
# bis 2,1 m an die Achse der Westtangente (98,5 m) -> schräge Stützwand 1,2 m im linken Fahrstreifen. Hier gerade
# Enden; die Brücke schließt bündig an.
FLAT_CAP_WAYS = {99893405, 362163238}


def ground_polygon(roads_in_tile, quad_segs=3):
    """Vereinigte Fläche aller ebenerdigen Straßen."""
    geoms = [shapely.buffer(r["line"], r["w"] / 2, quad_segs=quad_segs, join_style="round",
                            cap_style="flat" if r["id"] in FLAT_CAP_WAYS else "round")
             for r in roads_in_tile if not r["bridge"]]
    if not geoms:
        return shapely.Polygon()
    return shapely.union_all(geoms)
