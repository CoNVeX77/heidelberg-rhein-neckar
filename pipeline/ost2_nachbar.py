"""Randkacheln der Ost-Stufe 2 (config.OST_STUFE2) an der hessischen Grenze ergänzen.
Wie ost_nachbar.py (Stufe 1), nur mit der Kachelliste der Stufe-2-Blöcke:
  lgl | hessen | dop | lod2 | zeigen   (Beschreibung siehe ost_nachbar.py)
Quellen: LGL, www.lgl-bw.de; © HVBG (gds.hessen.de); beide dl-de/by-2-0
python ost2_nachbar.py zeigen|lgl|hessen|dop|lod2
"""
import sys

import ost_nachbar as ON
from config import OST_STUFE2

ON.TILES = sorted({(e + de, n + dn) for e, n in OST_STUFE2 for de in (0, 1) for dn in (0, 1)})

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "zeigen"
    {"lgl": ON.lgl, "hessen": ON.hessen, "dop": ON.dop, "lod2": ON.lod2}.get(cmd, lambda: (
        print("Bedarf DGM:", {k: round(v, 2) for k, v in ON.need().items()}),
        print("ohne Luftbild:", sorted((e, n) for e, n in ON.TILES if not (ON.DATA / "dop" / f"{e}_{n}.jpg").exists()))))()
