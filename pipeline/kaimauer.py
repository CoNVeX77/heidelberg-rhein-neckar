"""Kaimauern: Gelände + Fahrbahn an senkrechten Kaikanten auf Kaihöhe
.

Vorher (Altbestand seit Stufe 1, Tor 6 vom 15.12.): Neckarlauer Eberbach (OSM 75074640, highway=service, Pflaster, Parkplätze
bis an die Kaikante) – die Kaimauer ist im DGM (1 m) eine 2 m breite Schräge 123,25 -> 122,0; der Fahrbahnrand (1ROAD c3)
folgte ihr und lag auf 140 m Länge bis 0,2 m unter dem Blockwasser (122,26) bzw. der Neckar-Überlagerung (122,41).
Luftbild (data/dop_hi/498_5478): senkrechte Kaimauer, Parkreihe bis an die Kante. Nicht betroffen: die Slipanlage
(OSM 3594843620 leisure=slipway, E498982 N5478622) und der Absatz am Nordwestende (E498863 N5478727) – beide bleiben.
Jetzt: in einem Streifen längs der OSM-Uferlinie (Neckarfläche 144532716) von BIS_WASSER m wasserseitig bis BIS_LAND m
landseitig wird die Höhe (Gelände und Fahrbahn) mindestens Z; an den Streifenenden über ENDE m übergeblendet.
Hängt nur von (x, y, z) ab -> Nähte stimmen. AKTIV = False -> wie vorher."""
import numpy as np
import shapely

AKTIV = True
ENDE = 2.0
STELLEN = [
    # Neckarlauer Eberbach: Uferlinie (OSM 144532716 zwischen E498867 und E498972), Kaihöhe = DGM 2 m landseitig (123,20–123,28)
    dict(name="neckarlauer_eberbach", linie=[(498867.13, 5478730.07), (498972.0, 5478635.57)], z=123.25,
         bis_wasser=0.8, bis_land=3.0, wasser_pt=(498900.0, 5478680.0)),
]


def apply(xy, z, zr):
    """-> (z, zr) mit Kaihöhe im Streifen (nur anheben)."""
    if not AKTIV:
        return z, zr
    x, y = xy[:, 0], xy[:, 1]
    for s in STELLEN:
        L = shapely.LineString(s["linie"])
        x0, y0, x1, y1 = L.buffer(max(s["bis_land"], s["bis_wasser"]) + ENDE).bounds
        m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        a, b = np.asarray(s["linie"][0], float), np.asarray(s["linie"][-1], float)
        d = b - a
        ln = float(np.hypot(*d))
        u = d / ln
        nrm = np.array([-u[1], u[0]])
        if float(np.dot(np.asarray(s["wasser_pt"]) - a, nrm)) > 0:   # Normale zeigt landseitig
            nrm = -nrm
        rel = np.column_stack([x[idx], y[idx]]) - a
        t = rel @ u
        q = rel @ nrm                                                # > 0 landseitig
        quer = (q >= -s["bis_wasser"]) & (q <= s["bis_land"])
        w = np.clip(1.0 - np.maximum(-t, t - ln) / ENDE, 0.0, 1.0)  # 1 im Streifen, an den Enden auslaufend
        w = np.where(quer, w * w * (3 - 2 * w), 0.0)
        if not (w > 0).any():
            continue
        z, zr = np.asarray(z, float).copy(), np.asarray(zr, float).copy()
        z[idx] = z[idx] + np.maximum(s["z"] - z[idx], 0.0) * w
        zr[idx] = zr[idx] + np.maximum(s["z"] - zr[idx], 0.0) * w
    return z, zr
