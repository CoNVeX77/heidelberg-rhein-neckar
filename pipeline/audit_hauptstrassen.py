"""Fahrbahn der gerundeten Straßen (primary/secondary/tertiary + links) im Blockstand gegen das Profil."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from pathlib import Path
from multiprocessing import Pool
import underpass_auto as ua, ai_network, bridges, chains
import roads as R
SRC = Path(sys.argv[1])
CL = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "motorway_link", "trunk_link", "motorway", "trunk"}
_S = {}
def init():
    allr = R.load_roads(); bridges.init_ground_ends(allr); chains.build(allr, use_cache=True)
    _S["roads"] = [r for r in allr if r["hw"] in CL and not r.get("tunnel") and not r.get("bridge")]
    _S["at"] = ua._installed_road(SRC)
def work(k):
    n = bad = 0; worst = []
    at = _S["at"]
    for r in _S["roads"][k::10]:
        _, st, z = ai_network.profile_z(r); L = r["line"].length; half = r["w"] / 2
        for s in np.arange(1.5, L - 1.0, 6.0):
            p0 = np.array(r["line"].interpolate(s).coords[0]); p1 = np.array(r["line"].interpolate(min(s + 0.4, L)).coords[0])
            t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9); nrm = np.array([-t[1], t[0]]); zr = float(np.interp(s, st, z))
            for f in (-0.6, 0.0, 0.6):
                pt = p0 + nrm * half * f
                h = at(*pt); n += 1
                dv = 99.0 if not len(h) else float(np.min(np.abs(h - zr)))
                if dv > 0.4:
                    bad += 1; worst.append((round(dv, 2), r["id"], r["hw"], str(r.get("ref") or r.get("name") or "")[:18], round(pt[0]), round(pt[1]), f))
    return n, bad, worst
if __name__ == "__main__":
    with Pool(10, initializer=init) as pool:
        res = pool.map(work, range(10))
    n = sum(r[0] for r in res); bad = sum(r[1] for r in res); worst = sorted((w for r in res for w in r[2]), reverse=True)
    spots = {}
    for w in worst: spots.setdefault((w[1], w[4] // 40, w[5] // 40), w)
    print(f"{SRC}: {n} Proben, {bad} Fehlproben (> 0,4 m neben dem Profil oder ohne Fahrbahn) an {len(spots)} Stellen")
    json.dump(worst, open(__import__("config").BUILD / ("hauptstrassen_" + SRC.name + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    for w in list(spots.values())[:22]: print("   ", w)
