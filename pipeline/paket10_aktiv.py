"""Freigegebene Paket-10-Dateien für den regulären Neubau.
Die geprüfte Ausgabe bleibt unabhängig von späteren Testläufen in build/paket10.
"""
from pathlib import Path
import json
from config import BUILD
from paket78 import digest

AKTIV = BUILD / "paket10" / "aktiv"
FELD = "p10_landwirtschaft.kn5"
BLOCK = "block_473_5470.kn5"


def varianten(quellen):
    stand = json.loads((AKTIV / "stand.json").read_text(encoding="utf-8"))
    if len(stand) != 51 or FELD not in stand or BLOCK not in stand:
        raise RuntimeError("Paket 10 unvollständig")
    dateien = {}
    for name, (alt, neu) in stand.items():
        ziel = AKTIV / name
        if Path(name).name != name or digest(ziel) != neu:
            raise RuntimeError(f"Paket 10 hat abweichende Ausgabedatei {name}")
        if name != FELD:
            if name not in quellen or digest(quellen[name]) not in (alt, neu):
                raise RuntimeError(f"Paket 10 für geänderten Block neu prüfen: {name}")
        dateien[name] = ziel
    return dateien


def ergaenzen(names, dst):
    if BLOCK in names and FELD not in names:
        if not (dst / FELD).is_file():
            raise RuntimeError("Feldlandschaft fehlt, kompletter Neubau erforderlich")
        names.append(FELD)

