"""Register der Rundstrecken.

Die Große Runde verläuft neu außen um die erweiterte Karte (179 km), dazu kommt
die Ostrunde (89 km, B 37/B 292/B 45). Je Runde eigene Zeitnahme (Lua + Bestzeiten), Tafeltext/-farbe, Kartenlinie und
Teleports; Rennbelag/Curbs gelten für alle aktiven Runden gemeinsam. Entwurf/Werkzeuge: build/rundkurs/neu/.

Schalter: NEU_FEST=True oder Umgebungsvariable AC_RUNDEN=neu -> neue Runden; sonst die bisherige (runde.json).
"""
import json
import os

from config import BUILD

RK = BUILD / "rundkurs"
NEU_FEST = True    # übernommen
NEU = NEU_FEST or os.environ.get("AC_RUNDEN", "").strip() == "neu"

# Felder: kennung, datei (Kantenliste im Format von runde.json), titel (Meldungen der Zeitnahme), tafel (Text der
# Routentafeln), farbe (Schlüssel in nav_signs.COL), karte (RGB der Linie im Kartenbild), lua (Name in build/ und
# extension/), tore (Kontrollpunkte), speicher (Präfix ac.storage = Bestzeiten)
RUNDE = dict(kennung="runde", datei=RK / "runde.json", titel="Große Runde", tafel="RUNDE", farbe="runde",
             karte=(255, 130, 20), lua="runde.lua", tore=RK / "tore.json", speicher="runde_")
AUSSEN = dict(kennung="aussen", datei=RK / "aussen.json", titel="Große Runde", tafel="RUNDE", farbe="runde",
              karte=(255, 130, 20), lua="runde_aussen.lua", tore=RK / "tore_aussen.json", speicher="runde179_")
OST = dict(kennung="ost", datei=RK / "ost.json", titel="Ostrunde", tafel="OSTRUNDE", farbe="ostrunde",
           karte=(30, 110, 230), lua="runde_ost.lua", tore=RK / "tore_ost.json", speicher="runde_ost_")

AKTIV = [AUSSEN, OST] if NEU else [RUNDE]


def aktive():
    """Aktive Runden, deren Kantendatei existiert (erster Eintrag = Hauptrunde)."""
    return [r for r in AKTIV if r["datei"].exists()]


def kanten():
    """Befahrene Wegstücke aller aktiven Runden, beide Richtungen: [Weg-ID, Station von, Station bis, …]."""
    out = []
    for r in aktive():
        d = json.loads(r["datei"].read_text(encoding="utf-8"))
        out += d["kanten"] + d.get("kanten_r", [])
    return out


def finde(kennung):
    return {r["kennung"]: r for r in (RUNDE, AUSSEN, OST)}[kennung]
