"""Wege der nachträglich gebauten Gebiete (Emmertsgrund/Boxberg, Campus am Hang) für die Kartenbilder.

Sie stehen nicht in load_roads(): dort würden sie die Blöcke, Runden und Schilder mitverändern. Nur zum Zeichnen:
    roads = zusatzwege.mit(load_roads())
und für das Navi (navi.netz ruft das selbst auf):
    roads = zusatzwege.fuer_navi(load_roads())
zusatzwege_hoehen.json: Fahrbahnhöhe (NHN) je Stützpunkt, aus den gebauten Modellen gelesen. Nach Änderungen an den Wegen
oder einem weiteren Gebiet neu erzeugen.
"""
import json
import pickle
from pathlib import Path

import shapely

HIER = Path(__file__).resolve().parent
GEBIETE = ("emmertsgrund", "campus")


def mit(roads):
    """roads plus Zusatzwege; eigene Nummern, damit Runden und Zeitstrecken ihre Wege weiter eindeutig finden."""
    neu = []
    for g in GEBIETE:
        p = HIER / g / "wege.pkl"
        for r in pickle.loads(p.read_bytes()) if p.exists() else []:
            linie = shapely.LineString(r["xy"][:, :2])
            neu.append({**r, "id": f"{g}_{len(neu)}", "line": linie, "len": linie.length})
    return list(roads) + neu


def fuer_navi(roads):
    """Wie mit(), dazu je Zusatzweg "hoehe". Stücke ohne Verbindung zum Netz entfallen: Ein Ziel würde dort einrasten,
    und die Suche fände keine Route."""
    neu = mit(roads)[len(roads):]
    hoehe = json.loads((HIER / "zusatzwege_hoehen.json").read_text(encoding="utf-8"))
    am_netz = {n for r in roads for n in r["nodes"]}
    dabei, offen = [], neu
    while True:
        jetzt = [r for r in offen if not am_netz.isdisjoint(r["nodes"])]
        if not jetzt:
            break
        offen = [r for r in offen if am_netz.isdisjoint(r["nodes"])]
        am_netz.update(n for r in jetzt for n in r["nodes"])
        dabei += jetzt
    for r in dabei:
        r["hoehe"] = hoehe[r["id"]]
        if len(r["hoehe"]) != len(r["xy"]):
            raise ValueError(f"Zusatzweg {r['id']}: Höhen passen nicht zu den Punkten, zusatzwege_hoehen.json neu erzeugen")
    print(f"Navi: {len(dabei)} Zusatzwege, {len(offen)} ohne Verbindung ausgelassen")
    return list(roads) + dabei
