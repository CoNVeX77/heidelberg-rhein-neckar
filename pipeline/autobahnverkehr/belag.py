"""Fahrbahndreiecke (1ROAD) der fertigen Karte im Umkreis von 45 m um OSM motorway/motorway_link -> netz/belag.npz
   T float32 (n,3,3) AC-Koordinaten (x,y,z), art 0 Fahrbahn 1 Gehweg/Insel 2 Bahn/Gleis, datei, namen
   python -B belag.py STRECKENORDNER"""
import sys, re, collections; from pathlib import Path
import numpy as np, shapely
HIER = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HIER.parent))
from roads import load_roads; from kn5_read import read
KARTE = Path(sys.argv[1]); pf = lambda n: KARTE / n
L = [shapely.force_2d(r['line']) for r in load_roads() if r['hw'] in ('motorway', 'motorway_link')]
C = np.concatenate([shapely.get_coordinates(shapely.segmentize(l, 10.)) for l in L]); from scipy.spatial import cKDTree
kd = cKDTree(np.c_[C[:, 0] - 476000., 5469000. - C[:, 1]])
bl = sorted({(int(np.floor(((e + a) / 1000 - 1) / 2) * 2 + 1), int(np.floor((n + b) / 2000) * 2)) for e, n in C for a in (-60, 60) for b in (-60, 60)})
T = []; A = []; F = []; N = []; fehlt = []
for f in ['block_%d_%d.kn5' % b for b in bl] + ['bruecken.kn5', 'tunnels.kn5', 'sites.kn5', 'campus.kn5', 'campus_strassen.kn5', 'emmertsgrund_strassen.kn5', 'reichartshausen_strassen.kn5']:
    if not pf(f).exists(): fehlt.append(f); continue
    z = 0
    for m in read(pf(f))[2]:
        u = m['name']
        if not u.startswith('1ROAD') or not len(m['i']): continue
        t = m['v'][:, :3][m['i']]; c = t.mean(1)[:, [0, 2]]; r = np.hypot(*(t[:, :, [0, 2]] - c[:, None]).transpose(2, 0, 1)).max(1)
        d, _ = kd.query(c); k = d < 45. + np.minimum(r, 200)
        if k.any(): T.append(t[k]); A.append(np.full(k.sum(), 1 if re.match('1ROAD_(sw|isl)', u) else 2 if u.startswith('1ROAD_bahn') else 0, 'i1')); F.append(np.full(k.sum(), len(N), 'i2')); z += k.sum()
    N.append(f)
(HIER / 'netz').mkdir(exist_ok=True)
np.savez(HIER / 'netz/belag.npz', T=np.concatenate(T).astype('f4'), art=np.concatenate(A), datei=np.concatenate(F), namen=np.array(N))
print('Dreiecke', sum(map(len, T)), 'Dateien', len(N), 'fehlt', fehlt)
