"""Bäume, Laternen, parkende Autos, Parkplatzbelag und Kanaldeckel an den Ortsstraßen. Verfahren: emmertsgrund_ausstattung.py

    python reich_ausstattung.py BAU ohne|mit [belag,deckel,autos,laternen,baeume]        -> BAU/w_ohne|w_mit/*.kn5
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import shapely

import emmertsgrund_ausstattung as A
import emmertsgrund_bauten as E
import reich_netz as netz

_gelaende = E.Gelaende
E.Gelaende = lambda dateien: _gelaende(dateien, netz.BOX)       # Vorgabewert der Klasse zeigt auf Emmertsgrund
A.netz = SimpleNamespace(einbau=lambda cache, dz, mit=True: netz.einbau(dz, mit), BLOECKE=netz.BLOECKE)
A.BL, A.KACHELN, A.BOX = netz.BLOECKE, netz.KACHELN, shapely.box(*netz.BOX)


if __name__ == "__main__":
    bau, art = Path(sys.argv[1]).resolve(), sys.argv[2]
    teile = sys.argv[3].split(",") if len(sys.argv) > 3 else ["belag", "deckel", "autos", "laternen", "baeume"]
    w, roads = A.vorbereiten(bau, art)
    for t, f in (("belag", lambda: A.belag(w)), ("deckel", lambda: A.deckel(w, roads)), ("laternen", lambda: A.laternen(w, roads)), ("autos", lambda: A.autos(w)), ("baeume", lambda: A.baeume(w, bau))):
        if t in teile:
            f()
