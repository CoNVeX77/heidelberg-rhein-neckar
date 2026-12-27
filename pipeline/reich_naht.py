"""Höhensprünge von Gehweg und Gelände an den inneren Kachelgrenzen des Blocks schließen.

build.build_tile legt den Gehweg auf die Höhe des nächsten Fahrbahnrands der eigenen Kachel. Liegt der nähere Rand jenseits der
Kachelgrenze, sind beide Seiten verschieden hoch (bis 19 cm). Beide Seiten bekommen an der Grenze das Mittel, über WEIT m auslaufend.
Ecken der Fahrbahn und ihre Bordkanten bleiben. Nur Höhen, keine Dreiecke; geändert werden die Bytes der fertigen Datei.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WEIT = 4.0
GRUPPE = ("1ROAD_sw", "1ROAD_isl", "1GRASS", "1DIRT")


def schliessen(datei, linien=((0, 20000.0), (2, 2000.0)), grenze=.6):
    import kn5_read
    roh = bytearray(Path(datei).read_bytes())
    M = [m for m in kn5_read.read(datei)[2] if len(m["i"])]
    fahr = np.concatenate([np.asarray(m["v"])[:, [0, 2]] for m in M if m["name"].startswith("1ROAD") and not m["name"].startswith(("1ROAD_sw", "1ROAD_isl"))])
    fahr = cKDTree(fahr)
    teile = []
    for m in M:
        if m["name"].startswith(GRUPPE):
            v = np.array(m["v"], np.float32)
            teile.append([m, v, m["vertex_offset"], fahr.query(v[:, [0, 2]])[0] < .02])
    groesst, n = 0., 0
    for achse, wert in linien:
        quer = 2 - achse
        # Kanten auf der Linie je Seite
        K = {-1: [], 1: []}
        for m, v, o, f in teile:
            t = v[:, :3][m["i"]].astype(float)
            auf = np.abs(t[:, :, achse] - wert) < .002
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                k = auf[:, a] & auf[:, b] & ~auf[:, c]
                s = np.sign(t[k, c, achse] - wert)
                for j in (-1, 1):
                    K[j].append(np.concatenate([t[k][s == j][:, a][:, [quer, 1]], t[k][s == j][:, b][:, [quer, 1]]], 1))
        K = {j: np.concatenate(k) for j, k in K.items()}

        def hoehe(q, s):
            a, b = np.minimum(q[:, 0], q[:, 2]), np.maximum(q[:, 0], q[:, 2])
            z = np.full(len(s), np.nan)
            o = np.argsort(a)
            for i in o:
                k = np.flatnonzero((s >= a[i] - 1e-4) & (s <= b[i] + 1e-4) & np.isnan(z))
                if len(k) and b[i] > a[i]:
                    u = (s[k] - q[i, 0]) / (q[i, 2] - q[i, 0])
                    z[k] = q[i, 1] + u * (q[i, 3] - q[i, 1])
            return z
        s = np.unique(np.round(np.concatenate([K[j][:, [0, 2]].ravel() for j in K]), 3))
        z = {j: hoehe(K[j], s) for j in K}
        d = z[1] - z[-1]
        ok = np.isfinite(d) & (np.abs(d) < grenze)
        s, d = s[ok], d[ok]
        fest = fahr.query(np.column_stack([np.full(len(s), wert), s] if achse == 0 else [s, np.full(len(s), wert)]))[0] < .02
        d[fest] = 0
        groesst = max(groesst, np.abs(d).max(initial=0))
        for q in teile:
            v, f = q[1], q[3]
            e = v[:, achse] - wert
            k = np.flatnonzero((np.abs(e) < WEIT) & ~f)
            if not len(k):
                continue
            j = np.clip(np.searchsorted(s, v[k, quer]), 1, len(s) - 1)
            nah = np.minimum(np.abs(s[j] - v[k, quer]), np.abs(s[j - 1] - v[k, quer])) < 3.5
            w = np.interp(v[k, quer], s, d) * nah * (1 - np.abs(e[k]) / WEIT) * .5
            # genau auf der Linie entscheidet die Seite der eigenen Dreiecke
            t = np.zeros(len(v))
            cc = v[:, :3][q[0]["i"]][:, :, achse].mean(1) - wert
            for c in range(3):
                np.add.at(t, q[0]["i"][:, c], np.sign(cc))
            seite = np.where(np.abs(e[k]) < .002, np.sign(t[k]), np.sign(e[k]))
            v[k, 1] -= (w * seite).astype(np.float32)
            n += int((np.abs(w) > .001).sum())
    for m, v, o, f in teile:
        roh[o:o + v.nbytes] = v.tobytes()
    Path(datei).write_bytes(roh)
    print("Kachelgrenzen: größter Sprung %.3f m, %d Ecken angepasst" % (groesst, n))


if __name__ == "__main__":
    import sys
    schliessen(sys.argv[1])
