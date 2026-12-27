"""Nimmt die beiden OSM-Planken 161955623 und 161955625 (layer=1, fehlende Ueberfuehrung) aus motorway_details.kn5.
python planke_weg.py EIN.kn5 AUS.kn5
Nur die Indexlisten zweier Netze werden kuerzer; Eckpunkte und alle anderen Bytes bleiben gleich. Abbruch (nichts wird
geschrieben), wenn nicht genau die erwarteten Teile gefunden werden.
Die beiden Netznamen in SOLL vergibt kn5_merge. Nach einem Neubau von motorway_details.kn5 Namen und Teile neu abgleichen:
heißen die Netze anders, bricht die Stufe ab; liegen die Planken in einem anderen Netz, findet sie nichts."""
import struct
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kn5_read  # noqa: E402

LINIEN = {   # UTM 32, gerundet auf 0,1 m aus data/osm/motorway_guardrails.json
    161955623: [(466976.0, 5467786.5), (466977.2, 5467786.6), (467003.4, 5467796.2), (467027.9, 5467804.9),
                (467052.9, 5467813.9), (467065.1, 5467818.4), (467073.7, 5467821.5), (467084.4, 5467825.3),
                (467100.3, 5467831.3), (467114.9, 5467836.4), (467127.6, 5467840.9), (467147.6, 5467847.4),
                (467165.6, 5467853.1), (467176.0, 5467855.7), (467185.6, 5467858.1), (467198.6, 5467860.9),
                (467211.3, 5467863.5)],
    161955625: [(467213.3, 5467858.2), (467201.6, 5467856.0), (467187.1, 5467852.7), (467171.8, 5467848.9),
                (467154.6, 5467843.7), (467143.9, 5467840.0), (467128.4, 5467834.2), (467112.1, 5467828.7),
                (467096.4, 5467823.2), (467083.5, 5467818.4), (467069.8, 5467813.5), (467054.9, 5467808.0),
                (467048.4, 5467805.8), (467036.6, 5467801.4), (467023.0, 5467796.6), (467005.6, 5467790.2),
                (466989.5, 5467784.3), (466977.5, 5467779.9)]}
# Netz -> (groesster Abstand aller Ecken eines Teils zur OSM-Linie, erwartete Dreieckszahlen der Teile)
SOLL = {"1WALL_hwrail_490_500_c0_m0": (.45, [28, 28, 36, 36, 68]),
        "hw_guardrail_c52_m0": (.32, [12] * 15 + [18] * 4 + [24] * 4 + [48] * 2)}


def teile(m):
    """Nummer des zusammenhaengenden Teils je Ecke."""
    i = m["i"].astype(int)
    a, b = np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]]
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(m["v"]),) * 2), directed=False)[1]


def auswahl(m, tol):
    """-> bool je Dreieck: gehoert zu einem Teil, dessen saemtliche Ecken auf einer der beiden Linien liegen."""
    c = teile(m)
    p = shapely.points(m["v"][:, 0].astype(float) + 476000., 5469000. - m["v"][:, 2].astype(float))
    weg = np.zeros(len(m["i"]), bool)
    for xy in LINIEN.values():
        d = np.zeros(c.max() + 1)
        np.maximum.at(d, c, shapely.distance(p, shapely.LineString(xy)))
        weg |= d[c[m["i"][:, 0]]] < tol
    zahl = sorted(np.unique(c[m["i"][weg, 0]], return_counts=True)[1].tolist())
    return weg, zahl


def main(ein, aus, leer_ok=False):
    """leer_ok: Liegt auf beiden Linien nichts mehr (Datei schon bereinigt oder mit dem neuen Erzeuger gebaut), nichts schreiben -> False."""
    ein, aus = Path(ein), Path(aus)
    if ein.resolve() == aus.resolve():
        raise SystemExit("EIN und AUS sind dieselbe Datei")
    raw = ein.read_bytes()
    netze = [m for m in kn5_read.read(ein)[2]]
    gefunden = {}
    for name, (tol, soll) in SOLL.items():
        m = [q for q in netze if q["name"] == name]
        if len(m) != 1:
            raise SystemExit(f"{name}: {len(m)} Netze statt 1")
        gefunden[name] = (m[0],) + auswahl(m[0], tol)
    if leer_ok and not any(zahl for _, _, zahl in gefunden.values()):
        print(f"{ein.name}: keine Planke auf den beiden Linien, nichts zu tun")
        return False
    schnitte = []
    for name, (tol, soll) in SOLL.items():
        m, weg, zahl = gefunden[name]
        if zahl != soll:
            raise SystemExit(f"{name}: Teile {zahl} statt {soll}")
        a = m["vertex_offset"] + m["v"].nbytes
        ib = m["i"]
        assert struct.unpack_from("<I", raw, a)[0] == ib.size and raw[a + 4:a + 4 + ib.nbytes] == ib.tobytes()
        neu = ib[~weg]
        schnitte.append((a, a + 4 + ib.nbytes, struct.pack("<I", neu.size) + neu.tobytes()))
        print(f"{name}: {len(ib)} -> {len(neu)} Dreiecke ({int(weg.sum())} weg in {len(zahl)} Teilen)")
    for a, b, neu in sorted(schnitte, reverse=True):
        raw = raw[:a] + neu + raw[b:]
    aus.write_bytes(raw)
    kn5_read.read(aus)
    print(f"{aus}: {len(raw)} Bytes")
    return True


DATEI = "motorway_details.kn5"


def anwenden(dst, ordner):
    """Abschlussstufe (hd_abschluss.py): bereinigte Kopie nach ORDNER. Eine Datei ohne diese Planken bleibt, wie sie ist;
    stehen andere Teile als erwartet auf den Linien, bricht der Bau ab."""
    if (Path(dst) / DATEI).is_file():
        main(Path(dst) / DATEI, Path(ordner) / DATEI, leer_ok=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
