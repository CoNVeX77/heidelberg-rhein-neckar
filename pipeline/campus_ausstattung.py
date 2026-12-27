"""Bäume, Laternen, parkende Autos, Parkplatzbelag und Kanaldeckel für den Campus.
Verfahren und Teile: emmertsgrund_ausstattung.py, hier mit den Blöcken, Kacheln und Wegen aus campus_netz.py.

    python campus_ausstattung.py BAU ohne|mit [belag,deckel,autos,laternen,baeume]        -> BAU/w_ohne|w_mit/*.kn5
"""
import sys
from pathlib import Path

import shapely

import campus_netz as netz
import emmertsgrund_ausstattung as A
import emmertsgrund_bauten as E

_gelaende = E.Gelaende
E.Gelaende = lambda dateien: _gelaende(dateien, netz.BOX)       # Vorgabewert der Klasse zeigt auf Emmertsgrund
A.netz, A.BL, A.KACHELN, A.BOX = netz, netz.BLOECKE, netz.KACHELN, shapely.box(*netz.BOX)



def licht_auf_dem_campus():
    """Die Ortslage endet vor den Geländen: dort stehen Laternen nur an den neuen Wegen"""
    import lamps
    alt, g = lamps.placements, shapely.from_wkb((netz.ORDNER / "licht.wkb").read_bytes())
    neu = {r["id"] for r in netz.wege()}

    def placements(roads, ort, *a, **k):
        alte = alt([r if r["id"] not in neu else dict(r, hw="-") for r in roads], ort, *a, **k)          # hw "-": keine Laternen, zählt aber als Fahrbahn
        return alte + alt([dict(r, hw="residential" if r["id"] in neu else "-") for r in roads], shapely.union(ort, g), *a, **k)
    lamps.placements = placements


if __name__ == "__main__":
    bau, art = Path(sys.argv[1]).resolve(), sys.argv[2]
    teile = sys.argv[3].split(",") if len(sys.argv) > 3 else ["belag", "deckel", "autos", "laternen", "baeume"]
    w, roads = A.vorbereiten(bau, art)
    if art == "mit":
        licht_auf_dem_campus()
    for t, f in (("belag", lambda: A.belag(w)), ("deckel", lambda: A.deckel(w, roads)), ("laternen", lambda: A.laternen(w, roads)), ("autos", lambda: A.autos(w)), ("baeume", lambda: A.baeume(w, bau))):
        if t in teile:
            f()
