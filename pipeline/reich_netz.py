"""Ortsstraßen Reichartshausen.

Gebaut waren nur die Landes- und Kreisstraßen, es fehlten 85 öffentliche Ortsstraßen (13,5 km).
Aufbau wie campus_netz.py: Die Wege stehen in pipeline/reichartshausen/wege.pkl und zählen nur in Prozessen, die einbau() aufrufen.

    python reich_netz.py ort/netz.pkl ort/fehlt.pkl       wege.pkl erzeugen (Auszug aus karlsruhe-regbez.osm.pbf, Liste der fehlenden Wege)

Kein prepare: Die Profile der vorhandenen Straßen bleiben (data/chain_profiles.pkl). Die Ortsstraßen beginnen an den Knoten auf der Höhe der
vorhandenen Straße; die Fahrbahnhöhe im Ort samt Einmündungen und Minikreisel kommt aus reich_feld.py (glatte Fläche).
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely

ORDNER = Path(__file__).resolve().parent / "reichartshausen"
WEGE, FLAECHEN = Path(os.environ.get("REICH_WEGE", ORDNER / "wege.pkl")), ORDNER / "flaechen.wkb"
SPUREN = ORDNER / "spuren.wkb"               # Fahrlinien des Verkehrsnetzes (v37) am Minikreisel, E und N
BLOECKE = [(495, 5466)]
KACHELN = [(495, 5466), (495, 5467), (496, 5466), (496, 5467)]
BOX = (495330.0, 5466180.0, 496700.0, 5467985.0)
KAPPEN = {189051168: 60.0}                  # Heldenhainstraße: führt ins Feld ohne gebauten Anschluss, am Ortsrand gekappt (m ab dem Ortsende)
OHNE = set()
# von Hand schmaler: Alte Helmstadter Straße und Rathausstraße laufen 6 bis 9 m nebeneinander (2 bis 3 m Höhenunterschied), sonst steht eine Hauswand am Rand
BREITE = {85286997: 3.4, 110321809: 3.6, 147670188: 4.8, 439868281: 4.9, 110321812: 4.9, 110316828: 2.8, 110746490: 3.6, 195593164: 3.4}
VERSATZ = {110746490: ((496061.1, 5467062.7), (-.4, -1.4))}      # Hintere Straße: Hausecke 1,5 m neben der OSM-Achse, Stützpunkt vom Haus weg

# Minikreisel K 4191: Kreisfläche als Ebene. Vorhanden waren 5,3 % Neigung mit Beulen von +13/-8 cm
KREISEL = dict(mitte=(495783.30, 5466844.01), r=11.33, rand=4.3, aus=8.0, neigung=.022, wege=(1203312798, 1203312799, 1203312800, 1203312801),
               arme=((147645032, -1), (188606623, 0), (1313264203, -1), (245703038, -1)))
# Hier darf sich auch die vorhandene Straße ändern (E, N, Radius, Bindung an den Bestand): 13 Einmündungen und die vier holprigen Knoten im Bestand
ZONEN = [(495797, 5467966, 45, .5), (496035, 5467069, 50, .3), (496060, 5467107, 35), (496110, 5467440, 40), (496062, 5467688, 40), (496179, 5466818, 45), (495890, 5466950, 45, .5),
         (496008, 5466970, 50), (496030, 5466980, 45), (496345, 5466732, 40, .4), (496266, 5467239, 40), (496211, 5466796, 20), (495783, 5466844, 60, .4),
         (495903, 5467957, 45), (495917, 5467906, 45), (496201, 5467229, 60)]
# Hier bleibt die vorhandene Straße trotz Zone genau auf ihrer Höhe (E, N, Radius): K 4188 an der Hornbergstraße
HALTEN = [(496211, 5466796, 27)]
# Eigene Vorgaben für die Ortsstraße (E, N, Radius, Faktor der Geländebindung, freier Spielraum m, Zielwölbung m, größte Abweichung m,
# ans Gelände statt ans Längsprofil binden):
# Hornbergstraße (Anschluss an die feste K 4188 und Knick 37 m dahinter), Hintere Straße, Am Lobenfelder Weg (Kehre am Hang)
WEICH = [(496224, 5466802, 24, .1, 1., .08, 1.3, False), (496246, 5466808, 16, .1, 1., .08, 1.3, False), (496050, 5467065, 24, .05, .9, .07, 1.2, False),
         (495645, 5466872, 40, .7, .4, .10, .8, False)]
if os.environ.get("REICH_VERSUCH") == "schleife":              # nur für den Vergleichsbau A mit gerundeter Wendeschleife
    WEICH.append((495700, 5466837, 24, .3, .6, .16, .8, False))
# scharfe Knicke und Kehren am Hang: dort zählt die gerundete Fahrlinie im Ausgleich mit
KEHREN = [(495631, 5466881), (495598, 5466894), (495918, 5466893), (495616, 5467359), (495777, 5467377), (496126, 5466999),
          (495606, 5467203), (496190, 5466783), (496248, 5466808), (495675, 5467398)]
FEIN = [z[:2] for z in ZONEN]               # hier ein feineres Fahrbahnnetz


# Achse weich von Hausecken abrücken (sichtbare Fassade stand in der Fahrbahn, nur ihre Kollision schob build.py an den Rand):
# Weg: (Mitte E, N, von, bis in m längs ab der Mitte, Versatz nach links, Auslauf in m)
AUSWEICHEN = {110739927: [(495639.7, 5467377.8, 0, 6, 1.55, 14)], 110321817: [(495929.8, 5467724.3, -4, 4, -.95, 12)], 101533018: [(495827.5, 5467273.8, 0, 8, -.85, 12)],
              195593164: [(495973.2, 5466916.3, -8, 1, .85, 10), (495994.0, 5466927.7, 0, 3, .35, 8)],
              195593174: [(495921.9, 5467198.8, 0, 8, -.75, 12), (495921.6, 5467236.8, 0, 4, -.35, 12)], 110316828: [(495912.1, 5467037.8, -28, 8, .5, 12)]}
KNOTEN = [((496048.9, 5467065.8), (.21, -.77))]       # Hintere Straße: gemeinsamer Knoten vom Haus weg


def ausweichen(xy, nodes, stellen, nr):
    """Versatz quer zur Achse mit Kosinusauslauf; Endpunkte bleiben, dazwischen alle 2 m ein Stützpunkt"""
    l = shapely.LineString(xy)
    s = np.array([l.project(shapely.Point(p)) for p in xy])
    z = [(l.project(shapely.Point(e, n)), a, b, d, w) for e, n, a, b, d, w in stellen]
    dazu = np.unique(np.round(np.concatenate([np.arange(max(c + a - w, 1), min(c + b + w, l.length - 1), 2.) for c, a, b, d, w in z]), 2))
    dazu = dazu[np.abs(dazu[:, None] - s).min(1) > .8]
    alle = np.concatenate([s, dazu])
    o = np.argsort(alle, kind="stable")
    kn = [*nodes, *(-(10 ** 13) - nr * 1000 - j for j in range(len(dazu)))]
    p = np.vstack([xy, shapely.get_coordinates(shapely.line_interpolate_point(l, dazu))])
    e = shapely.get_coordinates(shapely.line_interpolate_point(l, np.minimum(alle + 3, l.length))) - shapely.get_coordinates(shapely.line_interpolate_point(l, np.maximum(alle - 3, 0)))
    e /= np.hypot(*e.T)[:, None]
    v = sum(d * .5 * (1 + np.cos(np.pi * np.clip(np.maximum(c + a - alle, alle - c - b) / w, 0, 1))) for c, a, b, d, w in z)
    v[[0, len(xy) - 1]] = 0
    return (p + np.stack([-e[:, 1], e[:, 0]], 1) * v[:, None])[o], [kn[j] for j in o]


# Keine Hauswand näher als 0,3 m am Fahrstreifen.
# Fahrbahnbreiten und ein zweites Abrücken auf den schon versetzten Achsen
BREITE2 = {1325170900: 3.0, 195593164: 3.0, 110321817: 5.0, 110746490: 3.1, 110739927: 5.1, 101533018: 5.1, 110739890: 3.0, 149355501: 5.4, 101533051: 5.4}
NACHRUECKEN = {110321812: [(495893.0, 5467737.3, -2, 2, .6, 8)], 426310496: [(495674.0, 5467565.5, -2, 2, .48, 12)], 195593164: [(495988.3, 5466921.0, 0, 1, -.077, 6), (495993.3, 5466929.0, 0, 1, .015, 4)],
               195593174: [(495925.1, 5467209.5, 0, 1, .22, 7), (495921.0, 5467198.7, -4, 0, -.2, 5), (495920.3, 5467236.3, 0, 2, -.18, 8)],
               110316828: [(495907.9, 5467037.6, -3, 5, .2, 8)]}
# Am Lobenfelder Weg: Wendeschleife am Hang (20 x 14 m, Gelände bis 20 %). kappen: Weg endet an der Verzweigung davor; runden: Schleife mit Radius 6 m
SCHLEIFE = 1155696706
ABRUNDEN = [(101533028, (496248.7, 5466805.1), 8.)]        # Hornbergstraße: rechtwinkliger Knick 37 m hinter der K 4188
KEHRE, KEHRE_WEITER, KEHRE_RADIUS = (495629.3, 5466881.0), 1155696707, 7.
SCHLEIFE_ENDE = (495688.0, 5466837.9)


def runden(xy, nodes, r, nr):
    """Knicke über 40 Grad durch Bögen ersetzen (Radius r, höchstens 0,45 der Nachbarseite); Endpunkte bleiben"""
    p, k = [xy[0]], [nodes[0]]
    for j in range(1, len(xy) - 1):
        a, b = xy[j - 1] - xy[j], xy[j + 1] - xy[j]
        la, lb = np.hypot(*a), np.hypot(*b)
        a, b = a / la, b / lb
        w = np.arccos(np.clip(a @ b, -1, 1))
        if np.pi - w < np.radians(40) or nodes[j] in nodes[:j] or nodes[j] in nodes[j + 1:]:
            p.append(xy[j])
            k.append(nodes[j])
            continue
        t = min(r / np.tan(w / 2), .45 * la, .45 * lb)
        q = t * np.tan(w / 2)
        m = xy[j] + (a + b) / np.hypot(*(a + b)) * q / np.sin(w / 2)
        u, v = xy[j] + a * t - m, xy[j] + b * t - m
        g = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
        n = max(3, int(abs(g) * q / 1.0) | 1)
        for i, f in enumerate(np.linspace(0, g, n)):
            p.append(m + [u[0] * np.cos(f) - u[1] * np.sin(f), u[0] * np.sin(f) + u[1] * np.cos(f)])
            k.append(nodes[j] if i == n // 2 else -(2 * 10 ** 13) - nr * 10 ** 4 - j * 100 - i)
    return np.array([*p, xy[-1]]), [*k, nodes[-1]]


def nachziehen(rest, schleife="ende"):
    """BREITE2, NACHRUECKEN, ABRUNDEN und die Wendeschleife auf die fertige Wegliste anwenden"""
    for i, ort, radius in ABRUNDEN:
        nr = next(q for q, r in enumerate(rest) if r["id"] == i)
        xy, kn = np.array(rest[nr]["xy"], float)[:, :2], list(rest[nr]["nodes"])
        j = int(np.hypot(*(xy - ort).T).argmin())
        a, b = runden(xy[j - 1:j + 2], [-1, kn[j], -2], radius, nr + 200)
        rest[nr]["xy"], rest[nr]["nodes"] = np.vstack([xy[:j], a[1:-1], xy[j + 1:]]), [*kn[:j], *b[1:-1], *kn[j + 1:]]
        for r in rest:                                           # einmündende Wege enden auf dem Bogen
            if r["id"] != i and kn[j] in r["nodes"]:
                r["xy"] = np.array(r["xy"], float)[:, :2]
                r["xy"][r["nodes"].index(kn[j])] = a[b.index(kn[j])]
    for nr, r in enumerate(rest):
        i = r["id"]
        xy, kn = np.array(r["xy"], float)[:, :2], list(r["nodes"])
        if i in BREITE2:
            r["width"] = str(BREITE2[i])
        if i in NACHRUECKEN:
            xy, kn = ausweichen(xy, kn, NACHRUECKEN[i], nr + 500)
        if i == SCHLEIFE:
            j = int(np.hypot(*(xy - SCHLEIFE_ENDE).T).argmin())
            j = [q for q in range(len(kn)) if kn[q] == kn[j]][0]
            if schleife == "ende":                               # schon an der spitzen Kehre 73 m davor in den Weg nach Westen übergehen
                j = int(np.hypot(*(xy - KEHRE).T).argmin())
                w = next(q for q in rest if q["id"] == KEHRE_WEITER)
                p, n = np.array(w["xy"], float)[:, :2], list(w["nodes"])
                if n[0] != kn[j]:
                    raise ValueError("Kehre: Anschluss nicht gefunden")
                a, b = runden(np.array([xy[j - 1], xy[j], p[1]]), [-1, kn[j], -2], KEHRE_RADIUS, nr)
                m = b.index(kn[j])
                xy, kn = np.vstack([xy[:j], a[1:m + 1]]), [*kn[:j], *b[1:m + 1]]
                w["xy"], w["nodes"] = np.vstack([a[m:-1], p[1:]]), [*b[m:-1], *n[1:]]
            elif schleife == "kappen":
                xy, kn = xy[:j + 1], kn[:j + 1]
            else:
                xy, kn = runden(xy, kn, 6., nr)
        r["xy"], r["nodes"] = xy, kn
    return rest


def auswahl(netz, fehlt):
    import kirchheim_roads
    ids = {q[5] for q in pickle.load(open(fehlt, "rb")) if q[0] != "service" and q[4] > 0}
    wege = []
    for q in pickle.load(open(netz, "rb"))[0]:
        t, i = q["tags"], q["id"]
        if i not in ids:
            continue
        xy, nodes = np.asarray(q["xy"], float), list(q["nodes"])
        if i in KAPPEN:
            l = shapely.LineString(xy)
            a = l.length - KAPPEN[i]
            k = [j for j in range(len(xy)) if l.project(shapely.Point(xy[j])) > a + 1]
            xy, nodes = np.vstack([shapely.get_coordinates(l.interpolate(a)), xy[k]]), [-(10 ** 12) - i, *(nodes[j] for j in k)]
        wege.append(dict(id=i, hw=t["highway"], xy=xy, nodes=nodes, name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"), width=t.get("width"),
                         oneway=t.get("oneway", "no"), bridge=False, tunnel=False, layer=0, surface=t.get("surface", ""), junction=t.get("junction", ""),
                         brf=None, fsz=None, fussgaenger=False, gasse=False))
    print(len(wege), "Wege gewählt", round(sum(shapely.LineString(r["xy"]).length for r in wege)), "m")
    for r in wege:
        if r["id"] in VERSATZ:
            p, d = VERSATZ[r["id"]]
            j = np.hypot(*(r["xy"] - p).T).argmin()
            print("Stützpunkt versetzt", r["id"], r["xy"][j], "um", d)
            r["xy"] = np.array(r["xy"], float)
            r["xy"][j] += d
    vor = {r["id"]: r["hw"] for r in wege}
    rest, st = kirchheim_roads._fit([r for r in wege if r["id"] not in OHNE])
    print("an die Bebauung angepasst:", st, "| entfallen:", sorted(set(vor) - {r["id"] for r in rest}))
    for r in rest:
        if r["id"] in BREITE:
            r["width"] = type(r["width"])(BREITE[r["id"]]) if r.get("width") else str(BREITE[r["id"]])
    for nr, r in enumerate(rest):
        r["xy"] = np.array(r["xy"], float)
        for p, d in KNOTEN:
            k = np.hypot(*(r["xy"][:, :2] - p).T) < 1
            if k.any():
                print("  Knoten versetzt", r["id"], r["name"], r["xy"][k].round(1).tolist())
                r["xy"][k, :2] += d
        if r["id"] in AUSWEICHEN:
            r["xy"], r["nodes"] = ausweichen(r["xy"][:, :2], list(r["nodes"]), AUSWEICHEN[r["id"]], nr)
    import roads
    for r in rest:
        if r.get("width") or r["hw"] != vor[r["id"]]:
            print("  ", r["id"], r["name"], vor[r["id"]], "->", r["hw"], "Breite", roads.road_width(r), "frei", r.get("frei"))
    return nachziehen(rest)


def wege():
    return pickle.load(open(WEGE, "rb"))


def _laengs(xy):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(np.asarray(xy, float)[:, :2], axis=0).T))]


def fahrlinie(xy, sig=3.0):
    """OSM-Achse mit gerundeten Knicken (gleitendes Mittel, sig in m): so fährt ein Auto durch Kehren"""
    l = shapely.LineString(np.asarray(xy, float)[:, :2])
    s = np.linspace(0, l.length, max(3, int(l.length / .5) + 1))
    q = shapely.get_coordinates(shapely.line_interpolate_point(l, s))
    n = int(4 * sig)
    if len(q) <= n + 1:
        return shapely.LineString(q)
    k = np.exp(-.5 * (np.arange(-n, n + 1) * (s[1] - s[0]) / sig) ** 2)
    v = np.concatenate([2 * q[0] - q[1:n + 1][::-1], q, 2 * q[-1] - q[-n - 1:-1][::-1]])
    return shapely.LineString(np.stack([np.convolve(v[:, c], k / k.sum(), "valid") for c in (0, 1)], 1))


def kehren(eigen):
    """Fahrlinien durch die KEHREN, je 30 m davor und dahinter"""
    f = shapely.union_all([shapely.Point(p).buffer(30) for p in KEHREN])
    return [g for r in eigen for g in shapely.get_parts(fahrlinie(r["xy"]).intersection(f)) if g.length > 10]


def kreisebene(P=None):
    """Ebene des Kreisels aus den vorhandenen Profilen, Neigung auf KREISEL["neigung"] begrenzt -> (a, b, c), z = a dx + b dy + c"""
    import roads
    if P is not None:
        KREISEL["ebene"] = P
    if "ebene" not in KREISEL:
        q = [roads._PROFILES[i] for i in KREISEL["wege"]]
        p, z = np.vstack([np.asarray(x)[:, :2] for x, _ in q]) - KREISEL["mitte"], np.concatenate([z for _, z in q])
        e = np.linalg.lstsq(np.c_[p, np.ones(len(p))], z, rcond=None)[0]
        e[:2] *= min(1, KREISEL["neigung"] / np.hypot(*e[:2]))
        KREISEL["ebene"] = e
    return KREISEL["ebene"]


def _eben(p):
    a, b, c = kreisebene()
    return (p[:, 0] - KREISEL["mitte"][0]) * a + (p[:, 1] - KREISEL["mitte"][1]) * b + c


def linien(alle, eigen):
    """Zusätzliche Linien für den Ausgleich: [(Linie, Querversätze, Gewicht, Zielwert)]"""
    import reich_linien
    return reich_linien.alle(alle, eigen, KREISEL)


def profile(alle):
    """Nach chains.build: Höhen der gemeinsamen Knoten aus den vorhandenen Profilen, dann das Höhenfeld; Achsprofile der Ortsstraßen daraus"""
    import reich_feld
    import reich_linien
    import roads
    neu = {r["id"] for r in wege()}
    for r in alle:
        if r["id"] in neu or r["id"] not in roads._PROFILES or r["line"].distance(shapely.box(*BOX)) > 0:
            continue
        for n, p in zip(r["nodes"], np.asarray(r["xy"], float)[:, :2]):
            if n in _NEUKNOTEN:
                xy, z = roads._PROFILES[r["id"]]
                roads._NODEZ[n] = float(np.interp(r["line"].project(shapely.Point(p)) * _laengs(xy)[-1] / r["line"].length, _laengs(xy), z))
    eigen = [r for r in alle if r["id"] in neu]
    reich_feld.rechnen(alle, eigen, ZONEN, BOX, (shapely.Point(KREISEL["mitte"]).buffer(KREISEL["r"] + KREISEL["rand"]), _eben), spuren=list(shapely.get_parts(shapely.from_wkb(SPUREN.read_bytes()))) + kehren(eigen) + linien(alle, eigen), halten=HALTEN, weich=WEICH, vorgabe=[reich_linien.anschluss(eigen, alle)])
    for r in eigen:
        xy, z = roads.road_profile(r)
        h = reich_feld.hoehe(*np.asarray(xy, float)[:, :2].T)
        roads._PROFILES[r["id"]] = (xy, np.where(np.isfinite(h), h, z))


_NEUKNOTEN = set()


def einbau(dz, mit=True, parameter=None):
    """Nur für den laufenden Prozess"""
    import build
    import chains
    import emmertsgrund_netz as E
    import orte_roads
    import reich_feld
    import reich_fein
    E.einbau(chains.CACHE, dz, None, False)                     # Gehwegablage umlenken
    if not mit:
        return
    neu = wege()
    _NEUKNOTEN.update(n for r in neu for n in r["nodes"])
    lade = orte_roads._load

    def _load():
        a = lade()
        orte_roads._STEIL |= {r["id"] for r in neu}             # Hangort: Gelände gilt, keine Steigungsgrenze
        return a + [dict(r) for r in neu]
    orte_roads._load = _load
    bauen = chains.build

    def _bauen(alle, *a, **k):
        r = bauen(alle, *a, **k)
        profile(alle)
        return r
    chains.build = _bauen
    build.make_road_z = reich_feld.make_road_z(build.make_road_z)
    reich_fein.einbau(FEIN)


if __name__ == "__main__":
    ORDNER.mkdir(exist_ok=True)
    if sys.argv[1] == "nach":                # fertige Wegliste vor der Nacharbeit -> neue: reich_netz.py nach ALT kappen|runden
        w = nachziehen(pickle.load(open(sys.argv[2], "rb")), sys.argv[3])
    else:
        w = auswahl(*sys.argv[1:3])
    pickle.dump(w, open(WEGE, "wb"))
    print(len(w), "Wege", round(sum(shapely.LineString(r["xy"]).length for r in w) / 1000, 2), "km")
