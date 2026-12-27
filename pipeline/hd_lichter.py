"""Lichtpunkte in extension/ext_config.ini nachziehen, wenn eine Stufe Laternen mit dem Boden höher oder tiefer setzt.

Die Lichter stehen als feste POSITION_n-Zeilen in der Datei (lamps.py). Geändert wird nur die Höhe in genau diesen Zeilen, alles andere bleibt
Byte für Byte. Ein zweiter Lauf ändert nichts. Eine Laterne ohne Lichtpunkt an alter oder neuer Stelle ist ein Fehler, außer die Datei enthält
die Laternen von lamps.py gar nicht (Tests, andere Layouts)."""
import re

import numpy as np

ZEILE = re.compile(r"(?m)^(POSITION_\d+ = )([-\d.]+), ([-\d.]+), ([-\d.]+)(?=\r?$)")
NAH = .035                          # m: gerundete Angaben aus zwei Quellen


def punkte(text):
    """-> [Treffer], (n, 3) x, y, z"""
    m = list(ZEILE.finditer(text))
    return m, np.array([[float(x) for x in q.groups()[1:]] for q in m]).reshape(-1, 3)


def versetzen(text, paare, name):
    """paare: [(x, y alt, z, y neu)]"""
    m, p = punkte(text)
    if not any(np.hypot(*(p[:, [0, 2]] - [x, z]).T).min() < NAH for x, _, z, _ in paare) if len(p) else True:
        print(f"  {name}: keine der {len(paare)} Laternen steht in ext_config.ini, nichts nachgezogen")
        return text
    tausch = {}
    for x, ya, z, yn in paare:
        j = np.flatnonzero((np.hypot(p[:, 0] - x, p[:, 2] - z) < NAH) & ((np.abs(p[:, 1] - ya) < NAH) | (np.abs(p[:, 1] - yn) < NAH)))
        if len(j) != 1 or j[0] in tausch:
            raise SystemExit(f"{name}: Laterne bei {x} {ya} {z} hat {len(j)} Lichtpunkte in ext_config.ini, erwartet 1")
        tausch[j[0]] = f"{yn:.2f}"
    aus, pos = [], 0
    for j in sorted(tausch):
        a, b = m[j].span(3)
        aus += [text[pos:a], tausch[j]]
        pos = b
    return "".join([*aus, text[pos:]])
