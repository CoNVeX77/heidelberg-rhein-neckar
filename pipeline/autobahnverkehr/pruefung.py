"""Zweite, unabhaengige Pruefung einer .aip aus ki42.py (liest nur Dateien, nicht den Bau):  python -B pruefung.py DATEI.aip [V38.aip]
Uebergaenge mit abnahme.messen, aber die durchgehende Linie auch bei Zielindex > 0 (abnahme.py misst dort gegen/beule nicht)."""
import sys, json, re, zipfile, collections, csv; from pathlib import Path
import numpy as np, shapely
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import abnahme as AB
datei = sys.argv[1]; G, V = AB.netz(datei); I = json.load(open(H / 'ki42.json')) if 'v39' not in datei else None; K39 = json.load(open(H / 'ki39.json')); KL = I['klasse'] if I else K39['klasse']
z = zipfile.ZipFile(datei); ROH = {n: np.frombuffer(z.read(n), '<f4', offset=8).reshape(-1, 5) for n in z.namelist() if n.endswith('.ai')}; t = z.read('config.yml').decode()
print('Version', re.search(r'Version: (\S+)', t).group(1), 'Spuren', len(G), collections.Counter(KL[n] for n in G), 'Punkte', sum(map(len, G.values())))
# --- Aufbau
fehl = []
for n, a, e, i, art in V:
    if e not in G or not 0 <= i < len(G[e]) or not 0 <= a < len(G[n]): fehl.append((n, a, e, i))
    if art == 'abzweig' and a >= len(G[n]) - 1: fehl.append(('Abzweig am Ende', n, a))
cs = collections.Counter((n, a) for n, a, *_ in V); ct = collections.Counter((e, i) for _, _, e, i, _ in V); pr = collections.defaultdict(float)
for b in re.split(r'(?m)^(?=- Name: )', t.split('Splines:\n')[1])[1:]:
    for p in re.findall(r'Probability: (\S+)', b): pr[re.match(r'- Name: (\S+)', b)[1]] += float(p)
print('Verweise ungueltig', fehl, '| Startpunkt doppelt', [k for k, v in cs.items() if v > 1], '| Zielpunkt doppelt', len([k for k, v in ct.items() if v > 1]), '| nan', [n for n, r in ROH.items() if not np.isfinite(r).all()], '| Radius <= 0', [n for n, r in ROH.items() if (r[:, 3] <= 0).any()])
L = {n: float(AB.bogen(p)[-1]) for n, p in G.items()}; ce = {n for n, *_, art in V if art == 'ende'}; hat = {e for _, _, e, _, _ in V}
print('unter 50 m', {n: round(L[n], 1) for n in G if L[n] < 50}, 'unter 20 Punkten', {n: len(G[n]) for n in G if len(G[n]) < 20}, '| Anfang-Ende < 50 m ohne ConnectEnd', [n for n in G if n not in ce and np.hypot(*(G[n][0, :2] - G[n][-1, :2])) < 50], '| groesste Summe der Wahrscheinlichkeiten je Spur', max(pr.items(), key=lambda x: x[1]))
en = lambda p: (round(p[0] + 476000), round(5469000 - p[1]))
print('Enden ohne Fortsetzung', len(G) - len(ce), [(n, KL[n], en(G[n][-1])) for n in G if n not in ce]); print('Spuren ohne Vorgaenger', collections.Counter(KL[n] for n in G if n not in hat))
# --- Punktabstand, Drehung
dr = []; ab = []
for n, p in G.items():
    d = np.diff(p[:, :2], axis=0); l = np.hypot(*d.T); ab += list(l); h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); w = np.degrees(np.abs(np.diff(h))); dr += [(x, n, k + 1) for k, x in enumerate(w)]
    if (r := l[1:] / l[:-1]).size and (r.max() > 1.6 or r.min() < 1 / 1.6): print('   Abstandssprung', n, KL[n], round(float(r.min()), 2), round(float(r.max()), 2), 'bei', int(np.argmax(np.maximum(r, 1 / r))), 'von', len(p))
dw = np.array([x[0] for x in dr]); print('Punktabstand 0/1/50/100 %', np.percentile(ab, [0, 1, 50, 100]).round(2), '| Drehung je Punkt 50/99/100 %', np.percentile(dw, [50, 99, 100]).round(2), 'ueber 1,5:', int((dw > 1.5).sum()), [(round(x, 2), n, k, en(G[n][k])) for x, n, k in sorted(dr, reverse=True)[:12] if x > 1.5])
# --- Uebergaenge gegen die durchgehende Linie
CE = {n: (e, i) for n, a, e, i, art in V if art == 'ende'}; zu = collections.defaultdict(list)
for n, a, e, i, art in V: zu[(e, i)].append((n, a, art))
def weiter(n, i, m):
    P = [G[n][i:]]; l = AB.bogen(P[0])[-1]; w = {n}
    while l < m and n in CE and CE[n][0] not in w: n, i = CE[n]; P.append(G[n][i:]); l += AB.bogen(P[-1])[-1] if len(P[-1]) > 1 else 0; w.add(n)
    return np.vstack(P)
def zurueck(n, i, m, ohne=None):
    P = [G[n][:i]]; l = AB.bogen(P[0])[-1] if i > 1 else 0
    while l < m:
        k = [x for x in zu.get((n, 0), []) if x[2] == 'ende' and x[0] != ohne]
        if not k: break
        k = min(k, key=lambda x: (KL[x[0]] != KL[n], x[0][0] != n[0], AB.messen(G[x[0]], weiter(n, 0, 60))['knick'])); n, i = k[0], k[1] + 1; P.insert(0, G[n][:i]); l += AB.bogen(P[0])[-1]
    return np.vstack(P)
erg = []
for n, a, e, i, art in V:
    S = zurueck(n, a + 1, 260) if a < 90 else G[n][:a + 1]; T = weiter(e, i, 260); P = Sw = None
    if art == 'abzweig': Sw = weiter(n, a, 420)
    else:
        q = zurueck(e, i, 420, n)
        if len(q) > 5:
            andere = [x for x in zu[(e, i)] if x[0] != n and x[2] == 'ende']
            if i > 0 or (KL[n], n[0]) != (KL[e], e[0]): P = q
    oD = lambda P: P if P is None or len(P) < 2 else P[np.r_[True, np.hypot(*np.diff(P[:, :2], axis=0).T) > .3]]
    r = AB.messen(S, T, oD(P), oD(Sw)); r.update(quelle=n, start=a, ziel=e, zi=i, art0=art, ort=en(S[-1])); erg.append(r)
g = AB.GRENZE; schl = [r for r in erg if any(r[k] > x for k, x in g.items())]
print('Uebergaenge', len(erg), collections.Counter(r['art'] for r in erg), 'mit Verstoss', len(schl), {k: sum(r[k] > x for r in erg) for k, x in g.items()})
for r in sorted(schl, key=lambda r: -max(r[k] / x for k, x in g.items())): print('  ', r['quelle'], r['start'], '->', r['ziel'], r['zi'], r['art'], r['ort'], {k: round(r[k], 2) for k, x in g.items() if r[k] > x})
# Laenge der Ueberblendung 3 m -> 0,3 m Querabstand
lw = collections.defaultdict(list)
for r in erg:
    if r['art'] == 'folge': continue
    n, a, e, i = r['quelle'], r['start'], r['ziel'], r['zi']
    if r['art'] == 'einfaedeln': F = G[n][:a + 1][::-1]; X = np.vstack([zurueck(e, i, 420, n), weiter(e, i, 100)])
    else: F = G[e][i:]; X = np.vstack([zurueck(n, a + 1, 100), weiter(n, a + 1, 420)])
    F = F[AB.bogen(F) < 400]; q, st = AB.quer(F, X); q = abs(q); s = AB.bogen(F); u = np.argmax(q > .3) if (q > .3).any() else 0; o = np.argmax(q > 3) if (q > 3).any() else len(q) - 1
    lw['A' if KL[n] == KL[e] == 'A' else 'Rampe an A' if 'A' in (KL[n], KL[e]) else 'Rampe an Rampe'].append(s[o] - s[u])
print('Laenge Querabstand 0,3 -> 3 m (Min/10/50/90 %)', {k: np.percentile(v, [0, 10, 50, 90]).round(0).tolist() for k, v in lw.items()})
# --- Asphalt, Hoehe
b = np.load(H / 'belag.npz'); k = b['art'] == 0; T = b['T'][k].astype(float); D = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 2] - T[:, 0, 2]) - (T[:, 1, 2] - T[:, 0, 2]) * (T[:, 2, 0] - T[:, 0, 0]); k = abs(D) > 1e-9; T, D = T[k], D[k]; baum = shapely.STRtree(shapely.polygons(T[:, :, [0, 2]]))
def hoehe(q, y, f=1.5):
    i, j = baum.query(shapely.points(q), predicate='dwithin', distance=.02); A, B, C = T[j, 0], T[j, 1], T[j, 2]; x, zz = q[i, 0], q[i, 1]; u = ((x - A[:, 0]) * (C[:, 2] - A[:, 2]) - (zz - A[:, 2]) * (C[:, 0] - A[:, 0])) / D[j]; v = ((B[:, 0] - A[:, 0]) * (zz - A[:, 2]) - (B[:, 2] - A[:, 2]) * (x - A[:, 0])) / D[j]
    h = A[:, 1] + u * (B[:, 1] - A[:, 1]) + v * (C[:, 1] - A[:, 1]); r = np.full(len(q), np.nan); m = abs(h - y[i]) < f; np.fmax.at(r, i[m], h[m]); return r
nm = np.concatenate([[n] * len(G[n]) for n in G]); ix = np.concatenate([np.arange(len(G[n])) for n in G]); X = np.vstack([G[n] for n in G]); tx = np.vstack([np.gradient(G[n][:, :2], axis=0) for n in G]); tx /= np.maximum(np.hypot(*tx.T), 1e-9)[:, None]; nx = np.c_[tx[:, 1], -tx[:, 0]]
A_ = np.array([KL[n] == 'A' for n in nm]); neu = np.ones(len(X), bool)
if len(sys.argv) > 2:
    z8 = zipfile.ZipFile(sys.argv[2]); alt = np.vstack([np.frombuffer(z8.read(n), '<f4', offset=8).reshape(-1, 5) for n in z8.namelist() if n.endswith('.ai')]); s8 = {x.tobytes() for x in alt[:, [0, 1, 2, 4]]}; s8r = {x.tobytes() for x in alt}
    R5 = np.vstack([ROH[n] for n in G]); neu = np.array([x.tobytes() not in s8 for x in R5[:, [0, 1, 2, 4]]]); rn = np.array([x.tobytes() not in s8r for x in R5]) & ~neu; print('bitgleich mit v38: A', int((A_ & ~neu).sum()), 'von', int(A_.sum()), ' L', int((~A_ & ~neu).sum()), 'von', int((~A_).sum()), '| Lage gleich, nur Radius anders', collections.Counter(nm[rn]))
y = hoehe(X[:, :2], X[:, 2]); d = np.abs(y - X[:, 2]); f = np.isfinite(d)
for nme, m in (('alle', f), ('neu', f & neu), ('unveraendert v38', f & ~neu)): print('Hoehe %-16s' % nme, int(m.sum()), 'Punkte: cm 50/99/99,9/max', (np.percentile(d[m], [50, 99, 99.9, 100]) * 100).round(2) if m.any() else '', 'ueber 2 cm', int((d[m] > .02).sum()), 'ueber 5 cm', int((d[m] > .05).sum()))
for k in np.flatnonzero(f & (d > .05))[:12]: print('    ueber 5 cm', nm[k], ix[k], en(X[k]), round(float(d[k] * 100), 1), 'neu' if neu[k] else 'v38')
print('ohne Belag', collections.Counter((nm[k], bool(neu[k])) for k in np.flatnonzero(~f)))
for r in (.9, 1.2):
    for s, w in (('links', -r), ('rechts', r)): o = ~np.isfinite(hoehe(X[:, :2] + nx * w, X[:, 2], 2.)); print('Rad %.1f m %s neben Asphalt:' % (r, s), int(o.sum()), 'davon neu', int((o & neu).sum()), collections.Counter(nm[o & neu]).most_common(8))
# --- Laengsneigung und Hoehenstufen
stf = []
for n in G:
    s = AB.bogen(G[n]); g = np.diff(G[n][:, 2]) / np.maximum(np.diff(s), .1); k = np.abs(np.diff(g)); stf += [(float(x), n, i + 1) for i, x in enumerate(k)]
    if np.abs(g).max() > .1: print('   Neigung ueber 10 %', n, KL[n], round(float(np.abs(g).max() * 100), 1), 'bei', int(np.abs(g).argmax()), en(G[n][int(np.abs(g).argmax())]))
print('Neigungswechsel je Punkt in % (99/99,9/max)', (np.percentile([x[0] for x in stf], [99, 99.9, 100]) * 100).round(1), [(round(x * 100, 1), n, i, en(G[n][i])) for x, n, i in sorted(stf, reverse=True)[:8]])
# --- Tempo
v = 3.6 * np.sqrt(9.80665 * .65 * np.concatenate([ROH[n][:, 3] for n in G])); k = A_ & (v < 79.5); print('Klasse A unter 80 km/h', {n: (int(ix[k & (nm == n)].min()), int(ix[k & (nm == n)].max()), round(float(v[k & (nm == n)].min()))) for n in sorted(set(nm[k]))}, '| Rampen km/h 0/5/50 %', np.percentile(v[~A_], [0, 5, 50]).round())

# --- Querlage zur Richtungsfahrbahn (OSM-Weg, Breite w), nur Klasse A
import pickle
R = [r for r in pickle.load(open(H / 'netz/strassen.pkl', 'rb')) if r['hw'] == 'motorway']; ln = [shapely.linestrings(r['xy'][::-1] if r['ein'] == '-1' else r['xy']) for r in R]; tr = shapely.STRtree(ln)
EN = np.c_[X[:, 0] + 476000, 5469000 - X[:, 1]]; tE = np.c_[tx[:, 0], -tx[:, 1]]; I_ = np.flatnonzero(A_); i, j = tr.query(shapely.points(EN[I_]), predicate='dwithin', distance=14.); L_ = np.array(ln, object)[j]; P_ = shapely.points(EN[I_])[i]; s_ = shapely.line_locate_point(L_, P_); a_ = shapely.get_coordinates(shapely.line_interpolate_point(L_, np.maximum(s_ - 2, 0))); b_ = shapely.get_coordinates(shapely.line_interpolate_point(L_, np.minimum(s_ + 2, shapely.length(L_)))); u = b_ - a_; u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]; dst = shapely.distance(L_, P_); ok = (u * tE[I_][i]).sum(1) > .8
w = np.array([R[k]['w'] for k in j]); ub = np.where(ok, dst + .9 - w / 2, 99.); best = np.full(len(I_), 99.); np.fmin.at(best, i, ub); o = best > 0; print('Klasse A: Wagenseite (0,9 m) ausserhalb der OSM-Breite', int(o.sum()), 'davon neu', int((o & neu[I_]).sum()), 'ohne Weg', int((best > 90).sum()), collections.Counter(nm[I_][o]).most_common(12)); m = o & (best < 90); print('   Ueberstand m 50/90/max', np.percentile(best[m], [50, 90, 100]).round(2) if m.any() else '')
# --- Doppelspuren: Klasse-A-Punkte mit fremder A-Spur naeher als 2,2 m
from scipy.spatial import cKDTree
kd = cKDTree(EN[I_]); nn_ = nm[I_]; c = collections.Counter()
for q, l in enumerate(kd.query_ball_point(EN[I_], 2.2)):
    for m in {nn_[x] for x in l if nn_[x] != nn_[q] and (tE[I_[x]] @ tE[I_[q]]) > .8 and abs(X[I_[x], 2] - X[I_[q], 2]) < 2}: c[(nn_[q], m)] += 1
print('Klasse A naeher als 2,2 m an fremder A-Spur (Spur, Nachbar): Punkte', [(k, v) for k, v in c.most_common(24)])
