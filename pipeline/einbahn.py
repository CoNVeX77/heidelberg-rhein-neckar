"""Einbahnstraßen-Beschilderung – Aufruf aus signs.main, Ausgabe in signs.kn5.

Quelle: OSM oneway=yes/1/-1 (roads.load_roads). Nicht beschildert werden:
  - Richtungsfahrbahnen geteilter Straßen (Gegenrichtung als eigene Einbahn-Fahrbahn innerhalb DUAL_M, antiparallel)
  - Autobahn/Kraftfahrstraße, Rampen und Abbiegespuren (*_link), Kreisverkehre, Zufahrten (service)
  - Einbahn-Züge (verbundene Einbahn-Abschnitte) unter MIN_ZUG_M
An jedem Knoten mit Einmündung (mindestens drei Straßenarme):
  - beginnt dort eine Einbahnstraße -> Zeichen 220 (weißer Pfeil auf Schwarz), parallel zur Straße, beidseitig lesbar,
    am rechten Rand der erlaubten Richtung
  - endet dort eine Einbahnstraße -> Zeichen 267 (Verbot der Einfahrt) für die, die falsch herum hineinfahren würden
Schilder selbst gezeichnet (Zellen 4 und 5 in signs.sign_atlas).
"""
from collections import defaultdict

import numpy as np
import shapely

HW = {"residential", "living_street", "unclassified", "tertiary", "secondary", "primary"}
DRIVE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
         "service", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
DUAL_M = 30.0
MIN_ZUG_M = 40.0
AB_KNOTEN = 6.0          # m vom Knoten in die Straße hinein
RAND = 0.7               # m neben dem Fahrbahnrand
H = 2.0                  # Unterkante Schild über Fahrbahn
POS = []                 # (Zeichen, E, N, NN, Blickrichtung x, y, Straßenname) -> build/einbahn_pos.json (Prüfung)


def _richtung(r):
    """+1: erlaubt in Digitalisierrichtung, -1: entgegen."""
    return -1 if r["oneway"] == "-1" else 1


def _tangente(r, s):
    L = r["line"]
    a, b = L.interpolate(max(0.0, s - 1.0)), L.interpolate(min(L.length, s + 1.0))
    t = np.array([b.x - a.x, b.y - a.y])
    return t / max(np.linalg.norm(t), 1e-9)


def kandidaten(roads, tree):
    """-> Liste der beschilderten Einbahn-Abschnitte (Index in roads)."""
    ow = [i for i, r in enumerate(roads) if r["oneway"] in ("yes", "1", "-1") and r["hw"] in HW
          and r.get("junction") != "roundabout" and not r["tunnel"]]
    gut = []
    for i in ow:
        r = roads[i]
        L = r["line"]
        p = L.interpolate(L.length / 2)
        t = _tangente(r, L.length / 2) * _richtung(r)
        dual = False
        for j in tree.query(p, predicate="dwithin", distance=DUAL_M):
            o = roads[j]
            if j == i or o["oneway"] not in ("yes", "1", "-1"):
                continue
            so = o["line"].project(p)
            if float(t @ (_tangente(o, so) * _richtung(o))) < -0.8:
                dual = True
                break
        if not dual:
            gut.append(i)
    # Einbahn-Züge: über gemeinsame Endknoten verbundene Kandidaten, Gesamtlänge
    knoten = defaultdict(list)
    for i in gut:
        for n in (roads[i]["nodes"][0], roads[i]["nodes"][-1]):
            knoten[n].append(i)
    zug, lang = {}, {}
    for i in gut:
        if i in zug:
            continue
        stack, teil = [i], []
        zug[i] = i
        while stack:
            k = stack.pop()
            teil.append(k)
            for n in (roads[k]["nodes"][0], roads[k]["nodes"][-1]):
                for m in knoten[n]:
                    if m not in zug:
                        zug[m] = i
                        stack.append(m)
        lang[i] = sum(roads[k]["line"].length for k in teil)
    return [i for i in gut if lang[zug[i]] >= MIN_ZUG_M]


def schilder(S, roads, tree, zc, free_spot, front, back, metal, cnt):
    """S = Modul signs (plate, box, circle, _z, Zellen). Fügt Zeichen 220/267 in die Akkumulatoren ein."""
    arme = defaultdict(int)                          # Straßenarme je Knoten (Endpunkt 1, Durchgang 2)
    for r in roads:
        if r["hw"] not in DRIVE:
            continue
        last = len(r["nodes"]) - 1
        for j, n in enumerate(r["nodes"]):
            arme[n] += 1 if j in (0, last) else 2
    kand = kandidaten(roads, tree)
    used = set()
    for i in kand:
        r = roads[i]
        L = r["line"].length
        if L < 2 * AB_KNOTEN:
            continue
        d = _richtung(r)
        start_n, ende_n = (r["nodes"][0], r["nodes"][-1]) if d > 0 else (r["nodes"][-1], r["nodes"][0])
        s_start = AB_KNOTEN if d > 0 else L - AB_KNOTEN          # Station nahe dem Einfahrtsknoten
        s_ende = L - AB_KNOTEN if d > 0 else AB_KNOTEN
        # Zeichen 220 am Beginn (Einmündung mit Querverkehr)
        if arme[start_n] >= 3:
            p = np.array(r["line"].interpolate(s_start).coords[0])
            t = _tangente(r, s_start) * d                       # erlaubte Fahrtrichtung
            rechts = np.array([t[1], -t[0]])
            q = p + rechts * (r["w"] / 2 + RAND)
            key = ("220", int(q[0] // 8), int(q[1] // 8))
            if key not in used and free_spot(q):
                used.add(key)
                z = S._z(r, zc, s_start) + 0.06
                S.box(metal, q, t, rechts, 0.03, 0.03, z - 0.6, z + H + S.Z220_H)
                # Platte parallel zur Straße: Normale = quer (rechts), Pfeil (+a) zeigt in Fahrtrichtung t
                S.plate(front, back, q + rechts * 0.05, rechts, t, z + H, S.RECT_220, S.UV_220, S.UV_220_RUECK)
                cnt["Einbahn 220"] += 1
                POS.append(("220", *map(float, q), z, *map(float, rechts), r.get("name") or ""))
        # Zeichen 267 am Ende für Falschfahrer
        if arme[ende_n] >= 3:
            p = np.array(r["line"].interpolate(s_ende).coords[0])
            t = -_tangente(r, s_ende) * d                       # Richtung der Falschfahrer
            rechts = np.array([t[1], -t[0]])
            q = p + rechts * (r["w"] / 2 + RAND)
            key = ("267", int(q[0] // 8), int(q[1] // 8))
            if key not in used and free_spot(q):
                used.add(key)
                z = S._z(r, zc, s_ende) + 0.06
                rad = 0.42
                S.box(metal, q + t * 0.07, t, rechts, 0.035, 0.035, z - 0.6, z + H + 2 * rad)
                S.plate(front, back, q, t, rechts, z + H, S.circle(rad), S.UV_267, S.UV_BACK)
                cnt["Einbahn 267"] += 1
                POS.append(("267", *map(float, q), z, *map(float, t), r.get("name") or ""))
    cnt["Einbahn-Abschnitte"] = len(kand)
    import json
    from config import BUILD
    (BUILD / "einbahn_pos.json").write_text(json.dumps(POS, ensure_ascii=False), encoding="utf-8")
