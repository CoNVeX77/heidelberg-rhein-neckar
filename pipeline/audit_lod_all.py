"""Kartenweit: Mesh-Teilstücke, deren Geometrie weiter vom LOD-Mittelpunkt entfernt liegt als ihre Sichtweite."""
import sys
from collections import Counter

import numpy as np

from config import AC_ROOT, BUILD, TRACK_NAME
from kn5_read import read

base = BUILD / "kn5" if (len(sys.argv) > 1 and sys.argv[1] == "build") else AC_ROOT / "content" / "tracks" / TRACK_NAME
bad, total, worst = Counter(), Counter(), []
for p in sorted(base.glob("block_*.kn5")):
    _, _, meshes, _ = read(p)
    for m in meshes:
        if m["lod_out"] <= 0:
            continue
        kind = m["name"].split("_block")[0].split("_4")[0]
        total[kind] += 1
        c = np.array(m["center"])
        reach = float(np.max(np.hypot(m["v"][:, 0] - c[0], m["v"][:, 2] - c[2])))
        if reach > m["lod_out"] * 0.9:
            bad[kind] += 1
            worst.append((reach - m["lod_out"], p.stem, m["name"], round(reach), m["lod_out"]))
print(f"Quelle: {base}")
for k in sorted(total, key=lambda k: -bad[k]):
    print(f"  {k:18s} {bad[k]:5d} von {total[k]:5d} Teilstücken reichen über die eigene Sichtweite hinaus")
worst.sort(reverse=True)
for w in worst[:8]:
    print("  ", w[1:])
