"""Straßennetz Boxberg und Emmertsgrund.

Gebaut war nur die Durchgangsstraße, es fehlten
rund 16 km Wohnstraßen, Zufahrten und Parkgassen. Die Wege stehen in pipeline/emmertsgrund/wege.pkl (eigene Datei, die gemeinsamen
Straßendaten bleiben unverändert) und zählen nur in Prozessen, die einbau() aufrufen (emmertsgrund_bau.py).

    python emmertsgrund_netz.py OSM.pkl       wege.pkl und flaechen.wkb aus einem OSM-Auszug erzeugen

Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely

ORDNER = Path(__file__).resolve().parent / "emmertsgrund"
WEGE, FLAECHEN = ORDNER / "wege.pkl", ORDNER / "flaechen.wkb"
BLOECKE = [(477, 5466), (477, 5468)]
BOX = (478150.0, 5467230.0, 479000.0, 5469900.0)            # Siedlung ohne die Waldwege im Osten
ARTEN = {"residential", "living_street", "unclassified", "service", "tertiary", "road"}
DURCHFAHRT = {347963546, 347963548}                         # Jellinekstraße, Otto-Hahn-Straße unter Hochhäusern
BRUECKEN = {32973638, 217294378, 352689033, 352774129}      # Im Emmertsgrund über den Fußwegen, Deck aus dem Oberflächenmodell
FUSSGAENGER = {235049202, 354708579, 805541080, 808523306}  # Mombertplatz, Emmertsgrundpassage, Boxberg: Flächen
OHNE = set()
# 25.12.2026, Am Götzenberg: Anschluss neuer Wege an die vorhandene Straße (anbinden()). Vorher hob die Zufahrt 805536794 mit ihrer
# Geländehöhe die Hauptfahrbahn um bis zu 0,4 m an.
#   alt     Wege des alten Netzes, die ihr Profil vor dem Ausbau behalten: bis halten[0] m um den Knoten ganz, bis halten[1] m auslaufend
#   neu     einmündender Weg, er endet am Knoten. Seine Stationen näher als rand m an der alten Achse zählen nicht: dort gilt allein die
#           alte Straße. Die letzten verlauf m laufen durch die Stützpunkte (m vor dem Knoten, m über der alten Fahrbahn am Knoten).
#   saum    Reichweite des neuen Wegs über seinen Rand hinaus (roads.make_road_z, sonst 1,5 m)
#   quer    Querschnitt des neuen Wegs im Hof (querform()): bis quer[0] m neben der Achse Fahrstreifen, bis quer[1] m gerade auf das
#           Gelände auslaufend. Ohne das endete der abgesenkte Streifen als Kante von 1 m am Hang (Hof Nordost, 478292/5468725).
#   laengs  m vor dem Knoten: bis laengs[0] gilt quer ganz, bis laengs[1] läuft es aus
#   netz    Reihen im Fahrbahnnetz (feinnetz()): Schritt längs, Reihen neben der Achse, Mindestabstand (m)
#   bord    bis bord[0] m vor dem Bordstein ist der Belag quer eben, ab bord[1] m nicht mehr; nur näher als bord[2] m an der alten Achse
#   muendung  m neben der alten Achse: bis muendung[0] allein die alte Straße, ab muendung[1] der neue Weg,
#           ab muendung[2] volle Querneigung
#   mit     Nachbarweg neben dem neuen, wird mit abgesenkt: (Weg, ((m ab seinem Anfang, Höhenänderung), ...)), außerhalb unverändert.
#           Sonst stünde im Grünstreifen zwischen beiden eine Kante von 0,5 m.
#   alt_dz  kleine Korrektur der alten Straße um den Knoten: ((m vom Knoten, auf alt[0] negativ, Höhenänderung), ...), am Ende 0
#   gleich  (r, h): näher als r m am Knoten gilt ein Dreieck im Vergleich ohne/mit (emmertsgrund_unterschied.py) nur als unverändert, wenn
#           keine Ecke mehr als h m höher oder tiefer liegt. Sonst blieb an der Inselspitze 478277/5468675 ein Belagdreieck auf alter Höhe
#           stehen (Ecken -24/+11/+15 mm, Schwerpunkt nur 0,7 mm) und bildete eine Kante. Nur örtlich, damit anderswo alles bleibt.
# Nur diese zwei Knoten; alle anderen Einmündungen des Ausbaus bleiben, wie sie gebaut sind. Profile gesucht per Ausgleichsrechnung auf
# dem gebauten Netz.
ANBINDUNG = {
    25733491: dict(alt=(27615284, 325185560), halten=(30.0, 45.0), neu=805536794, rand=7.0, saum=1.5,
                   quer=(1.4, 5.0), laengs=(20.0, 30.0), muendung=(3.2, 5.5, 6.0), netz=(1.0, (0, .8, 1.5, 2.8, 4.1), .5), bord=(.68, 1.8, 6.3),
                   verlauf=((34, None), (30, 1.215), (26, 1.072), (22, .845), (18, .514), (15, .349), (12, .177), (9, .129), (6.5, -.003), (4.5, .161))),
    25733492: dict(alt=(354707785, 30606539), halten=(10.0, 17.0), neu=28143025, rand=2.5, saum=3.0,
                   laengs=(20.0, 30.0), muendung=(6.0, 7.0, 7.0), netz=(1.0, (0, .8, 1.5, 2.4), .5), gleich=(30.0, .008),
                   mit=(1574438418,((0,-0.023), (5,-0.078), (10,-0.225), (15,-0.298), (20,-0.328), (25,-0.303), (30,-0.244), (35,-0.166), (40,-0.076), (45,0.000))),
                   alt_dz=((-16,0.000), (-12,0.030), (-8,-0.027), (-5,-0.030), (-2,0.007), (1,0.006), (4,-0.005), (8,0.030), (12,-0.016), (16,0.000)),
                   verlauf=((50, None), (43,3.580), (37,3.000), (31,2.400), (26,1.898), (21,1.459), (16,1.083), (12,0.736), (8,0.456), (5,0.259), (2,0.257))),
}


def auswahl(osm):
    """OSM-Auszug (Wege, Knoten, Relationen) -> (Wegliste wie orte_roads, Fußgängerflächen)"""
    import bonfeld_roads
    import kirchheim_roads
    import roads
    W = pickle.load(open(osm, "rb"))[0]
    netz = {r["id"] for r in roads.load_roads()}
    box, wege, flaechen = shapely.box(*BOX), [], []
    for i, t, p, n in W:
        hw = t.get("highway")
        if i in FUSSGAENGER:
            flaechen.append(shapely.Polygon(p).buffer(0))
        if hw not in ARTEN or i in netz or i in OHNE or len(p) < 2:
            continue
        l = shapely.LineString(p)
        if l.intersection(box).length < .5 * l.length or t.get("area") == "yes" or t.get("access") == "no":
            continue
        if i not in DURCHFAHRT and (t.get("covered") == "yes" or t.get("tunnel", "no") != "no"):
            continue
        lay = t.get("layer", "0")
        gasse = t.get("service") in ("parking_aisle", "driveway")
        wege.append(dict(id=i, hw=hw, xy=np.array(p), nodes=list(n), name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"),
                         width=t.get("width") or (3.5 if t.get("service") == "driveway" else 5.0 if gasse else None),
                         oneway=t.get("oneway", "no"), bridge=t.get("bridge", "no") != "no", tunnel=False,
                         layer=int(lay) if lay.lstrip("-").isdigit() else 0, surface=t.get("surface", ""),
                         junction=t.get("junction", ""), fussgaenger=False, gasse=gasse))
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in wege]).buffer(50).bounds
    bonfeld_roads.attach_dlm(wege, bb)
    for r in wege:
        if r["gasse"]:
            r["brf"] = None
    fest = [r for r in wege if r["id"] in DURCHFAHRT | BRUECKEN]            # liegen im LoD2 unter bzw. auf einem Bauwerk
    rest, st = kirchheim_roads._fit([r for r in wege if r["id"] not in DURCHFAHRT | BRUECKEN])
    print("an die Bebauung angepasst:", st, "| entfallen:", sorted({r["id"] for r in wege} - {r["id"] for r in fest + rest}))
    return fest + rest, shapely.union_all(flaechen)


def wege():
    return pickle.load(open(WEGE, "rb"))


def hoehe_gleich(a, b):
    """Dreiecke a, b (n, 3, 3) in AC-Koordinaten, paarweise verglichen: False, wo nahe einem Knoten mit gleich=(r, h) eine Ecke mehr als h m
    neben der Höhe der nächsten Ecke des anderen Dreiecks liegt (ANBINDUNG)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.ones(len(a), bool)
    ende = {r["id"]: np.asarray(r["xy"], float)[-1, :2] for r in wege()} if len(a) else {}
    for k in ANBINDUNG.values():
        if "gleich" not in k or k["neu"] not in ende:
            continue
        (r, h), (e, n) = k["gleich"], ende[k["neu"]]
        i = np.flatnonzero(np.hypot(a[:, :, 0].mean(1) + 476000 - e, 5469000 - a[:, :, 2].mean(1) - n) < r)
        d = np.linalg.norm(a[i][:, :, None] - b[i][:, None], axis=3)
        dy = np.abs(a[i][:, :, None, 1] - b[i][:, None, :, 1])
        ok[i] = (np.take_along_axis(dy, d.argmin(2)[:, :, None], 2).max((1, 2)) <= h) & (np.take_along_axis(dy, d.argmin(1)[:, None], 1).max((1, 2)) <= h)
    return ok


NUR_DORT = 58.0           # m um die Knoten: weiter weg gilt die Höhenfunktion ohne die Regel
_BESTAND, _VORHER = {}, {}


_ACHSE, _BELAG = {}, {}


def _belag_um(neu, cand):
    """Befestigte Fläche (Straßen und Zusatzflächen) im Umkreis der Einmündung, wie build.build_tile sie baut"""
    import build
    import roads
    if neu not in _BELAG:
        ort = shapely.Point(_VORHER[neu][2]).buffer(60).envelope
        z = build._paved_extra_for(ort)
        f = roads.ground_polygon([r for r in cand if r["line"].distance(ort) < 10])
        _BELAG[neu] = shapely.union_all([g for g in (f, z) if g is not None]).intersection(ort)
        shapely.prepare(_BELAG[neu])
    return _BELAG[neu]


def bordeben(a, cand, x, y):
    """An den Bordsteinenden der Mündung nimmt der Belag bis bord[0] m vor dem Rand die Höhe der Bordkante, bis bord[1] m läuft das aus:
    die Rinne ist 0,65 m breit und liegt quer waagrecht, auf der Querneigung schwebte sie sonst."""
    p, (b0, b1, b2) = np.column_stack([x, y]), a["bord"]
    g = shapely.points(p)
    da = shapely.distance(_ACHSE[a["neu"]][0], g)
    hier = np.hypot(*(p - _ACHSE[a["neu"]][1][0]).T) < 20           # nicht am anderen Ende der alten Straße
    n = np.flatnonzero((da > 3.) & (da < b2) & hier)               # 3 m = Rand der alten Fahrbahn
    if len(n):
        r = shapely.get_coordinates(shapely.shortest_line(g[n], _belag_um(a["neu"], cand).boundary)).reshape(-1, 2, 2)[:, 1]
        w = np.clip((b1 - np.hypot(*(r - p[n]).T)) / (b1 - b0), 0, 1) * np.clip((b2 - da[n]) / .4, 0, 1)
        p[n] += (r - p[n]) * w[:, None]
    return p[:, 0], p[:, 1]


def querform(make_road_z, cand, neu, gelaende, a, x, y):
    """Fahrbahnhöhe an der Einmündung a: Fahrstreifen auf dem Längsprofil des neuen Wegs, quer dazu gerade auf das Gelände, zur alten Straße
    hin deren verlängerte Querebene. neu = Höhe ohne Querform, sie gilt auf der alten Fahrbahn und außerhalb des Bereichs."""
    alt, achse, z_achse = _ACHSE[a["neu"]]
    p = np.column_stack([x, y])
    d2 = ((p[:, None] - achse[None]) ** 2).sum(2)
    dm = d2.min(1)
    d, s = np.sqrt(dm), np.argmin(d2, 1) * .25                      # Abstand zur Achse, m vor dem Knoten
    w = np.exp(-(d2 - dm[:, None]) / 2)                             # innen am Knick der Achse kein Sprung zwischen zwei Fußpunkten
    p0 = (w * z_achse).sum(1) / w.sum(1)
    (r0, r1), (m0, m1, m2), (l0, l1) = a["quer"], a["muendung"], a["laengs"]
    da = shapely.distance(alt, shapely.points(p))
    q = np.clip((l1 - s) / (l1 - l0), 0, 1) * np.clip((r1 + .8 - d) / .8, 0, 1) * (da > m0)
    if not (q > 0).any():
        return neu
    strasse = make_road_z([dict(r, zpad=6.5) for r in cand if r["id"] in a["alt"]], gelaende)(x, y)
    k = np.clip((da - m0) / (m1 - m0), 0, 1)
    k = k * k * (3 - 2 * k)
    basis = strasse + (p0 - strasse) * k
    # Ende der Querneigung: Belagrand in Richtung von der Achse weg, höchstens r1 m neben der Achse; Höhe dort = Gelände
    fuss = achse[np.argmin(d2, 1)]
    r = (p - fuss) / np.maximum(d, 1e-6)[:, None]
    weit = np.arange(0, r1 + .11, .1)
    drin = shapely.contains_xy(_belag_um(a["neu"], cand), (p[:, None, 0] + r[:, None, 0] * weit).ravel(), (p[:, None, 1] + r[:, None, 1] * weit).ravel())
    drin = np.cumprod(drin.reshape(len(p), -1), 1).sum(1) * .1
    e = np.minimum(drin, np.maximum(r1 - d, 0))
    u, n = np.maximum(d - r0, 0), np.clip((da - m0) / (m2 - m0), 0, 1)
    t = np.where(u + e > .05, u / np.maximum(u + e, .05), 1.) * n * n * (3 - 2 * n)
    ziel = gelaende(p[:, 0] + r[:, 0] * e, p[:, 1] + r[:, 1] * e)
    return neu + (basis + (ziel - basis) * t - neu) * q


def nur_dort(make_road_z):
    """roads.make_road_z nimmt die 12 nächsten Stationen; fehlen Stationen, kippt die Reihenfolge gleich weit entfernter auch weit weg
    (gemessen: 9 mm in 580 m). Darum gilt die Fahrbahnhöhe mit der Regel nur im Umkreis NUR_DORT, sonst die ohne sie."""
    import roads

    def _road_z(cand, fallback):
        neu = make_road_z(cand, fallback)
        if not any(r["id"] in _VORHER for r in cand):
            return neu
        jetzt = {i: roads._PROFILES[i] for i in _VORHER}
        roads._PROFILES.update({i: v[0] for i, v in _VORHER.items()})
        try:
            alt = make_road_z([dict(r, zpad=_VORHER[r["id"]][1]) if r["id"] in _VORHER else r for r in cand], fallback)
        finally:
            roads._PROFILES.update(jetzt)
        orte = np.array([v[2] for v in _VORHER.values()])

        def f(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            z = np.array(neu(x, y), float)
            for a in ANBINDUNG.values():
                if "netz" in a:
                    _belag_um(a["neu"], cand)
                if "quer" in a and len(z):
                    n = np.hypot(*(np.column_stack([x, y]) - _VORHER[a["neu"]][2]).T) < 45
                    if n.any():
                        u, v = bordeben(a, cand, x[n], y[n])
                        z[n] = querform(make_road_z, cand, neu(u, v), fallback, a, u, v)
            fern = np.min([np.hypot(x - o[0], y - o[1]) for o in orte], axis=0) > NUR_DORT
            if fern.any():
                z[fern] = alt(x[fern], y[fern])
            return z
        return f
    return _road_z


def anbinden(alle):
    """Nach chains.build: an den Knoten aus ANBINDUNG das alte Netz auf seine Höhen vor dem Ausbau setzen und die neuen Wege daran anschließen."""
    import chains
    import roads
    from config import DATA
    from scipy.interpolate import CubicSpline
    vorher = pickle.load(open(DATA / "chain_profiles.pkl", "rb"))["ways"]
    je = {r["id"]: r for r in alle}
    for knoten, a in ANBINDUNG.items():
        if a["neu"] not in je:                              # Bau ohne diesen Weg (campus_bau.py lädt nur die Campus-Wege): nichts anzubinden
            print("anbinden: Weg", a["neu"], "nicht im Netz, Knoten", knoten, "bleibt ohne Anbindung")
            continue
        r = je[a["neu"]]
        if r["nodes"][-1] != knoten:
            raise ValueError(f"Weg {a['neu']} endet nicht am Knoten {knoten}")
        ort = np.asarray(r["xy"], float)[-1, :2]
        for i in (*a["alt"], a["neu"]):
            _VORHER.setdefault(i, (roads.road_profile(je[i]), je[i].get("zpad", 1.5), ort))
        r["zpad"] = a.get("saum", r.get("zpad", 1.5))
        hoehe, achsen, innen, aussen = [], [], *a["halten"]
        for i in a["alt"]:
            xy, z = (np.asarray(q, float) for q in roads._PROFILES[i])
            xa, za = (np.asarray(q, float) for q in vorher[i][1:3])
            if xa.shape != xy.shape or np.abs(xa - xy).max() > .01:
                raise ValueError(f"Weg {i}: Stationen weichen vom alten Profil ab")
            d = np.linalg.norm(xy[:, :2] - ort, axis=1)
            u = np.clip((aussen - d) / (aussen - innen), 0, 1)
            if (u > 0).any():
                z = np.where(u > 0, z + (za - z) * u * u * (3 - 2 * u), z)
                if "alt_dz" in a:                               # kleine Korrektur der alten Straße: m vom Knoten (alt[0] negativ), Höhe
                    m, h = np.array(a["alt_dz"], float).T
                    t = np.where(i == a["alt"][0], -d, d)
                    z = z + np.where((t > m[0]) & (t < m[-1]), CubicSpline(m, h, bc_type="clamped")(np.clip(t, m[0], m[-1])), 0)
                roads._PROFILES[i] = (roads._PROFILES[i][0], z)
            achsen.append(je[i]["line"])
            hoehe.append((d.min(), z, xy))
        _, z, xy = min(hoehe, key=lambda q: q[0])
        l = shapely.LineString(xy[:, :2])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1))]
        zk = float(np.interp(l.project(shapely.Point(ort)), s, z))
        if knoten in chains.NODEH:
            chains.NODEH[knoten] = roads._NODEZ[knoten] = zk
        xy, z = (np.asarray(q, float) for q in _BESTAND.setdefault(a["neu"], roads.road_profile(r)))      # auch bei zweimaligem Aufruf
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1))]
        m, h = np.array(a["verlauf"], float).T                      # m[0] = Anfang, Höhe und Gefälle dort wie im Bestand
        q = s[-1] - m
        z0, z1, z2 = np.interp([q[0], q[0] + .5, q[0] - 3.5], s, z)
        c = CubicSpline(q, np.r_[z0, zk + h[1:]], bc_type=((1, (z1 - z2) / 4), (2, 0)))
        z = np.where(s < q[0], z, c(np.clip(s, q[0], q[-1])))
        q = np.arange(0, 40, .25)
        _ACHSE[a["neu"]] = shapely.union_all(achsen), np.column_stack([np.interp(s[-1] - q, s, xy[:, i]) for i in (0, 1)]), np.interp(s[-1] - q, s, z)
        k = (shapely.distance(shapely.union_all(achsen), shapely.points(xy[:, :2])) >= a["rand"]) | (s < s[-1] - 20)
        roads._PROFILES[a["neu"]] = (xy[k], z[k])
        if "mit" in a:                                          # Nachbarweg, der ein Stück neben dem neuen herläuft, mit absenken
            i, stuetzen = a["mit"]
            _VORHER.setdefault(i, (roads.road_profile(je[i]), je[i].get("zpad", 1.5), ort))
            xa, za = (np.asarray(q, float) for q in _VORHER[i][0])
            m, h = np.array(stuetzen, float).T                  # m ab Anfang des Nachbarwegs, Höhenänderung; außerhalb 0
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xa[:, :2], axis=0), axis=1))]
            c = CubicSpline(m, h, bc_type=((2, 0), (1, 0)))
            roads._PROFILES[i] = (roads._PROFILES[i][0], za + np.where((t >= m[0]) & (t <= m[-1]), c(np.clip(t, m[0], m[-1])), 0))


def feinnetz(V, T):
    """Fahrbahnnetz an den Einmündungen örtlich neu vernetzen: Reihen längs des neuen Wegs statt der 3-m-Dreiecke des Hofs, die die
    Kante des Fahrstreifens überspannen (K 30 statt 14 cm). Alle anderen Dreiecke bleiben, wie sie sind; Zusatzpunkte im Gesamtnetz hätten
    die ganze Kachel neu vernetzt. -> (Ecken, Dreiecke) oder None"""
    import triangle
    from scipy.spatial import cKDTree
    ganz = None
    for a in ANBINDUNG.values():
        if "netz" not in a or a["neu"] not in _BELAG:
            continue
        alt, achse, _ = _ACHSE[a["neu"]]
        l, belag, (schritt, reihen, frei) = shapely.LineString(achse[:int(a["laengs"][1] * 4)]), _BELAG[a["neu"]], a["netz"]
        zone = l.buffer(max(reihen) + 1.2).difference(alt.buffer(a["muendung"][0])).intersection(belag)
        c = V[T].mean(1)
        n = np.flatnonzero(np.hypot(*(c - achse[0]).T) < 60)
        b0, _, b2 = a.get("bord", (.68, 0, 0))                  # ohne bord: keine Rinne zu treffen
        kante = belag.boundary.intersection(alt.buffer(b2 - .3).difference(alt.buffer(a["muendung"][0]))).intersection(shapely.Point(achse[0]).buffer(20)) if b2 else shapely.Point()
        am_bord = shapely.area(shapely.intersection(shapely.polygons(V[T[n]]), kante.buffer(b0 + .1).intersection(belag))) > .01
        n = n[shapely.contains_xy(zone, c[n, 0], c[n, 1]) | am_bord]
        if not len(n):
            continue
        k = np.sort(np.concatenate([T[n][:, [0, 1]], T[n][:, [1, 2]], T[n][:, [2, 0]]]), 1)
        k, z = np.unique(k, axis=0, return_counts=True)
        k = k[z == 1]                                           # Rand des Lochs, bleibt fest
        rand = np.unique(k)
        loch = shapely.union_all(shapely.polygons(V[T[n]]))
        q = [shapely.get_coordinates(shapely.segmentize(kante.buffer(b0 + .03).boundary, .7))]      # innere Kante der Rinne
        q.append(shapely.get_coordinates(shapely.segmentize(alt.buffer(2.7).boundary.intersection(kante.buffer(1.8)), .6)))       # alte Fahrbahn bleibt
        for r in reihen:
            for o in (l,) if r == 0 else (l.offset_curve(r, join_style="mitre"), l.offset_curve(-r, join_style="mitre")):
                q.append(shapely.get_coordinates(o.interpolate(np.arange(0, o.length, schritt))))
        q = np.concatenate(q)
        g = shapely.points(q)
        q = q[shapely.contains(loch, g) & (shapely.distance(loch.boundary, g) > .3) & (cKDTree(V[rand]).query(q)[0] > frei)
              & (shapely.distance(belag.boundary, g) > .5)]
        neu = []                                                # erst Rinne, dann von der Achse nach außen; zu nahe Punkte entfallen
        for i in q:
            if not neu or np.hypot(*(np.array(neu) - i).T).min() > frei:
                neu.append(i)
        neu = np.array(neu).reshape(-1, 2)
        innen = np.setdiff1d(np.unique(T[n]), rand)
        innen = innen[cKDTree(neu).query(V[innen])[0] > frei + .3] if len(neu) else innen
        nr = np.r_[rand, innen, len(V) + np.arange(len(neu))]
        platz = np.full(len(V), -1)
        platz[rand] = np.arange(len(rand))
        V = np.vstack([V, neu])
        t = triangle.triangulate(dict(vertices=V[nr], segments=platz[k]), "p")
        if len(t["vertices"]) != len(nr):
            raise ValueError("Feinnetz: Randkanten schneiden sich")
        c = t["vertices"][t["triangles"]].mean(1)
        t = nr[t["triangles"][shapely.contains_xy(loch, c[:, 0], c[:, 1])]]
        d = V[t]
        d = (d[:, 1, 0] - d[:, 0, 0]) * (d[:, 2, 1] - d[:, 0, 1]) - (d[:, 2, 0] - d[:, 0, 0]) * (d[:, 1, 1] - d[:, 0, 1])
        if abs(d.sum() / 2 - loch.area) > .001 or d.min() <= 0:
            raise ValueError("Feinnetz deckt das Loch nicht")
        T = np.vstack([np.delete(T, n, 0), t])
        ganz = V, T
        print("Feinnetz", a["neu"], len(n), "->", len(t), "Dreiecke")
    return ganz


def _hier(V):
    """Liegt eine Einmündung mit Feinnetz (ANBINDUNG) im Netz V einer Kachel? Sonst bleibt die Nachverdichtung dieser Kachel, wie sie ist;
    ohne das konnte jede später im selben Prozess gebaute Kachel mit drei vollen Durchgängen den Bau abbrechen."""
    V = np.asarray(V, float)[:, :2]
    lo, hi = V.min(0), V.max(0)
    return any("netz" in a and a["neu"] in _VORHER and bool(((lo <= _VORHER[a["neu"]][2]) & (_VORHER[a["neu"]][2] <= hi)).all())
               for a in ANBINDUNG.values())


def einbau(cache, dz, verdeckt=None, mit=True):
    """Nur für den laufenden Prozess: Profil-Cache und Gehwegablage in eigene Ordner lenken, mit=True hängt die neuen
    Wege an. verdeckt: {(ke, kn): [LoD2-Nummern]} ersetzte Gebäude."""
    import build
    import chains
    import orte_roads
    chains.CACHE = Path(cache)
    Path(dz).mkdir(parents=True, exist_ok=True)

    def dz_ablage(ke, kn, V, T, attr, d):
        s = ((attr == 0) | (attr == 2)) & (np.abs(d[T]) > 0.01).any(1)
        np.savez_compressed(Path(dz) / f"{ke}_{kn}.npz", xy=V[T[s]][:, :, :2].astype(np.float64), dz=d[T[s]].astype(np.float32))
    build._save_sidewalk_dz = dz_ablage
    if not mit:
        return
    lade = orte_roads._load

    def _load():
        a = lade()
        b = wege()
        orte_roads._STEIL |= {r["id"] for r in b}           # Hangort: Gelände gilt, keine Steigungsgrenze
        return a + b
    orte_roads._load = _load
    bauen = chains.build

    def _bauen(alle, use_cache=True):
        bauen(alle, use_cache)
        if use_cache:                                       # nicht im prepare-Lauf: profile.pkl bleibt das ungeänderte Profil
            anbinden(alle)
    chains.build = _bauen
    build.make_road_z = nur_dort(build.make_road_z)
    dichter, dreiecke, mal, fein = build._refine_dev, build.triangulate_robust, {}, []

    def _dichter(V, T, R, road_z):                          # letzter Durchgang der Nachverdichtung in build_tile: danach das Feinnetz
        if not _hier(V):                                    # Kachel ohne Einmündung mit Feinnetz: Nachverdichtung unverändert
            return dichter(V, T, R, road_z)
        ort = tuple(np.floor(V.mean(0) / 1000))
        mal[ort] = mal.get(ort, 0) + 1
        if mal[ort] < 0:
            return np.zeros((0, 2))
        p = dichter(V, T, R, road_z)
        if len(p):
            if mal[ort] == 3 and _BELAG:
                raise ValueError("kein Durchgang für das Feinnetz frei")
            return p
        n = feinnetz(V, T)
        if n is None:
            return p
        mal[ort] = -9
        fein.append(dict(vertices=n[0], triangles=n[1]))
        return np.zeros((1, 2))                             # ein Platzhalter, damit build_tile das nächste Netz holt

    def _dreiecke(*q):
        return fein.pop() if fein else dreiecke(*q)
    build.triangulate_robust = _dreiecke
    build._refine_dev = _dichter
    if FLAECHEN.exists():
        platz, belag = shapely.from_wkb(FLAECHEN.read_bytes()), build._paved_extra_for

        def _belag(area):
            g, p = belag(area), platz.intersection(area)
            return g if p.is_empty else p if g is None else shapely.union_all([g, p])
        build._paved_extra_for = _belag
    if verdeckt:
        weg = build._landmark_hidden
        build._landmark_hidden = lambda ke, kn: list(weg(ke, kn)) + list(verdeckt.get((ke, kn), []))
        # build lässt verdeckten Häusern ihre Kollision. Die bringt hier das neue Haus mit (sonst doppelt und quer in der Durchfahrt):
        # Wanddreiecke auf einen Punkt zusammenziehen, emmertsgrund_unterschied.netze() lässt sie weg.
        schub, jetzt = build._wall_push, {}
        haeuser = build.add_buildings

        def _haeuser(ke, kn, *a, **k):
            jetzt["n"] = np.array(verdeckt.get((ke, kn), []), int)
            return haeuser(ke, kn, *a, **k)

        def _schub(t, bb, s):
            t, m = schub(t, bb, s)
            w = np.isin(bb, jetzt["n"])
            if w.any():
                t = t.copy()
                t[w] = t[w][:, :1]
            return t, max(m, int(w.sum()))
        build.add_buildings, build._wall_push = _haeuser, _schub


if __name__ == "__main__":
    ORDNER.mkdir(exist_ok=True)
    w, f = auswahl(sys.argv[1])
    pickle.dump(w, open(WEGE, "wb"))
    FLAECHEN.write_bytes(shapely.to_wkb(shapely.set_precision(f, 0.01)))
    print(len(w), "Wege", round(sum(shapely.LineString(r["xy"]).length for r in w) / 1000, 2), "km, Flächen", round(f.area), "m²")
