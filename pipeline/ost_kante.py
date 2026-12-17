"""Ausstattung nicht über den Rand der Ost-Erweiterung hinaus.

Die Ost-Ebenen (Schilder-Knoten, Ortslagen) und die Hauptstraßen der Ost-Blöcke reichen über Stufe 1 hinaus; Verbraucher
wie signs.py / guardrails_rural.py / build_trees.py filtern nicht auf config.in_map. kappen(k) hängt sich an EINE
KN5-Instanz und lässt beim add_mesh alle Dreiecke weg, deren Schwerpunkt im Ost-Rahmen (E 495–509 / N 5468–5486)
und außerhalb config.in_map liegt. Altgebiet (auch Bonfeld bei N 5450, Ränder westlich E 495) bleibt unberührt.
"""
import numpy as np

from config import ORIGIN_E, ORIGIN_N, in_map

RAHMEN = (495000.0, 5468000.0, 509000.0, 5486000.0)
# Rahmen über Stufe 2 und den Streifen jenseits von Karten-Ost-/Nordrand
# (E 495–515 / N 5452–5492). Bonfeld-Reihe N 5450–5452 und alles westlich E 495 bleiben unberührt.
RAHMEN = (495000.0, 5452000.0, 515000.0, 5492000.0)
WEG = {"dreiecke": 0}


def _keep(pos, idx):
    p = np.asarray(pos, np.float64)
    i = np.asarray(idx, np.int64).reshape(-1, 3)
    if not len(i):
        return i
    c = p[i].mean(1)
    x, y = c[:, 0] + ORIGIN_E, ORIGIN_N - c[:, 2]
    x0, y0, x1, y1 = RAHMEN
    rahmen = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if not rahmen.any():
        return i
    weg = rahmen & ~in_map(x, y)
    WEG["dreiecke"] += int(weg.sum())
    return i[~weg]


def kappen(k):
    orig = k.add_mesh

    def add_mesh(name, pos, idx, *a, **kw):
        i = _keep(pos, idx)
        if len(i):
            orig(name, pos, i, *a, **kw)
    k.add_mesh = add_mesh
    return k
