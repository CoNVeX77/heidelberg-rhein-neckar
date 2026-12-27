"""Reliefkarte des Stadtasphalts (geteilt/asphalt_nm.dds, Materialien road, road_rk, paint).

Die Vorlage aus der Asset-Bibliothek ist schief: Sie kippt die Fahrbahn im Mittel um 38 Grad zu einer Seite, einzelne Körner bis 90 Grad.
Unter Laternen lagen dadurch je nach Himmelsrichtung große Teile des Belags im Dunkeln (grobe schwarze und helle Flecken).
Hier werden die Steigungen je Achse um ihren Mittelwert bereinigt und auf STAERKE verkleinert, MIP-Stufen aus gemittelten Steigungen.
Die Blöcke behalten die Vorlage eingebettet (P36 bis P38 prüfen ihre Summen); sichtbar ist nur die geteilte Datei.

  python hd_asphalt.py VORLAGE.dds ZIEL.dds [STAERKE]"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

NAME = "asphalt_nm.dds"
STAERKE = 0.30


def normalen(bild):
    a = np.asarray(bild.convert("RGB"), np.float64) / 127.5 - 1
    return a / np.linalg.norm(a, axis=2, keepdims=True)


def steigung(n, staerke=STAERKE):
    s = n[..., :2] / np.maximum(n[..., 2:], .25)
    s = np.clip(s - s.mean((0, 1)), -3, 3)
    return (s - s.mean((0, 1))) * staerke


def bild(s):
    n = np.dstack([s, np.ones(s.shape[:2])])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip(np.rint((n + 1) * 127.5), 0, 255).astype(np.uint8)


def dds(s):
    import dds as D
    from schloss_qualitaet import _bc1_fein
    kopf, stufen = D.dds_bc1(Image.fromarray(bild(s)))[:128], []
    while True:
        a = bild(s)
        rand = [(0, -a.shape[0] % 4), (0, -a.shape[1] % 4), (0, 0)]
        stufen.append(_bc1_fein(np.pad(a, rand, mode="edge")))
        if s.shape[0] == 1 and s.shape[1] == 1:
            return kopf + b"".join(stufen)
        h, w = s.shape[:2]
        s = s.reshape(max(h // 2, 1), min(h, 2), max(w // 2, 1), min(w, 2), 2).mean((1, 3))


def anwenden(vorlage, ziel, staerke=STAERKE):
    with Image.open(vorlage) as b:
        daten = dds(steigung(normalen(b), staerke))
    if len(daten) != Path(vorlage).stat().st_size:
        raise ValueError(f"Unerwartetes Format: {vorlage}")
    Path(ziel).write_bytes(daten)


if __name__ == "__main__":
    anwenden(sys.argv[1], sys.argv[2], *map(float, sys.argv[3:4]))
