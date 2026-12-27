"""Verkehrsnetz nur fuer Autobahnen: volles Netz (v38) -> Auswahl Autobahn (wie ki39.py) -> Uebergaenge, Querlage, Hoehen, Tempo (v42).
  python3 -B ki42.py V38.aip fast_lane_v42.aip [--blinker] [--ohnemitte]
Braucht ki39.json (ki39.py), netz/belag.npz (belag.py) und netz/farbe.npz: Dreiecke der Fahrbahnmarkierung als Feld T (n,3,3) wie in
belag.npz, der Erzeuger dafuer ist nicht enthalten. --ohnemitte laesst die Ausrichtung der Rampen an der gemalten Mitte weg.
S1 Autobahnenden   S2 Uebergaenge als einseitiges, monotones Querprofil laengs der durchgehenden Spur   S3 Hoehe/Radius/Indizes
S4 Tempodeckel     S5 Parallelspuren   S6 Wahrscheinlichkeiten   S7 Kreuz Mannheim/Viernheim   S8 Blinker (nur mit Schalter)
Hauptspuren (Klasse A) bleiben bytegleich, ausser: S1-Schnitt, S4-Radius, kleine Zacken ueber 1,5 Grad je Punkt, Enden/Verlaengerungen der m-Spuren."""
import sys, re, os, zipfile, json, collections, pickle, struct
from pathlib import Path
import numpy as np, shapely
sys.dont_write_bytecode = True
HIER = Path(__file__).resolve().parent; sys.path.insert(0, str(HIER.parent))
OX, OZ = 476000., 5469000.; G_CORNER = 9.80665 * .65; MITTE = 3.0; LOG = []
def log(*a): print(*a, flush=True); LOG.append(' '.join(map(str, a)))
hyp = lambda d: np.hypot(d[..., 0], d[..., 1])
def bogen(p): return np.r_[0, np.cumsum(hyp(np.diff(p[:, :2], axis=0)))]
def einheit(v): return v / np.maximum(hyp(v), 1e-9)[..., None]

# ------------------------------------------------------------------ Strassen, Belag
def strassen():
    c = HIER / 'netz/strassen.pkl'
    if not c.exists():
        from roads import load_roads; from ai_network import NET_HW; from config import OSM_DIR
        ms = pickle.load(open(OSM_DIR / 'maxspeed.pkl', 'rb'))
        o = [dict(id=r['id'], hw=r['hw'], ref=r['ref'] or '', w=r['w'], fsz=r.get('fsz'), lanes=r.get('lanes'), ein=r['oneway'], xy=shapely.get_coordinates(r['line']), ms=ms.get(r['id'])) for r in load_roads() if r['hw'] in NET_HW or r['hw'] in ('service', 'living_street')]
        pickle.dump(o, open(c, 'wb'))
    R = pickle.load(open(c, 'rb'))
    for r in R:
        if r['ein'] == '-1': r['xy'] = r['xy'][::-1]
        r['line'] = shapely.linestrings(r['xy'])
    return R
R = strassen(); BAUM = shapely.STRtree([r['line'] for r in R]); HW = np.array([r['hw'] for r in R])
RM = [r for r in R if r['hw'].startswith('motorway')]; BAUMM = shapely.STRtree([r['line'] for r in RM])
_b = np.load(HIER / 'netz/belag.npz'); _k = _b['art'] < 2; BT = _b['T'][_k].astype(float); BA = _b['art'][_k]
_d = (BT[:, 1, 0] - BT[:, 0, 0]) * (BT[:, 2, 2] - BT[:, 0, 2]) - (BT[:, 1, 2] - BT[:, 0, 2]) * (BT[:, 2, 0] - BT[:, 0, 0]); _k = np.abs(_d) > 1e-9; BT, BA, BD = BT[_k], BA[_k], _d[_k]
BB = shapely.STRtree(shapely.polygons(BT[:, :, [0, 2]]))
def belag(p, h, fenster=1.5, weit=0.):
    """p (E, N), h Bezugshoehe (AC-y) -> oberste Fahrbahn (1ROAD ohne Gehweg/Insel) hoechstens `fenster` neben h, sonst nan"""
    q = np.c_[p[:, 0] - OX, OZ - p[:, 1]]; pt = shapely.points(q); i, j = BB.query(pt, predicate='dwithin', distance=weit) if weit else BB.query(pt, predicate='intersects')
    T, d = BT[j], BD[j]; a, b, c = T[:, 0], T[:, 1], T[:, 2]; x, z = q[i, 0], q[i, 1]
    u = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (z - a[:, 2]) * (c[:, 0] - a[:, 0])) / d; v = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (b[:, 2] - a[:, 2]) * (x - a[:, 0])) / d
    y = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1]); k = (np.abs(y - h[i]) < fenster) & (BA[j] == 0); r = np.full(len(p), np.nan); np.fmax.at(r, i[k], y[k]); return r
def tempo(p):
    """Tempolimit km/h wie Erzeuger (build_ai_traffic.speed_limits) vom naechsten gleichgerichteten Autobahnweg"""
    t = einheit(np.gradient(p[:, :2], axis=0)); aus = np.full(len(p), 130.); pt = shapely.points(p[:, :2]); i, j = BAUMM.query(pt, predicate='dwithin', distance=15.); best = np.full(len(p), 1e9)
    for a, b in zip(i, j):
        ln = RM[b]['line']; s = ln.project(pt[a]); c = shapely.get_coordinates([ln.interpolate(max(s - 2, 0)), ln.interpolate(min(s + 2, ln.length))]); 
        if (c[1] - c[0]) @ t[a] < .7 * np.hypot(*(c[1] - c[0])): continue
        d = ln.distance(pt[a])
        if d < best[a]:
            v = RM[b]['ms']; v = v[0 if RM[b]['ein'] != '-1' else 1] if v else None; best[a] = d; aus[a] = 130. if v in (None, 'none') else float(v)
    return aus
def radius(p):
    """Radius wie Erzeuger (Dreipunktkreis ueber +-5 Punkte = +-15 m), hier ueber die Bogenlaenge, damit er bei engerem Punktabstand gleich bleibt"""
    s = bogen(p); r = np.full(len(p), 1000.)
    if s[-1] < 32: return r
    m = np.clip(s, 15., s[-1] - 15.); f = lambda x: np.c_[np.interp(x, s, p[:, 0]), np.interp(x, s, p[:, 1])]; a, b, c = f(m - 15), f(m), f(m + 15); l, q = b - a, c - b
    return np.minimum(10000., hyp(l) * hyp(q) * hyp(l + q) / (2 * np.maximum(np.abs(l[:, 0] * q[:, 1] - l[:, 1] * q[:, 0]), 1e-8)))

# ------------------------------------------------------------------ v38 lesen
arg = [a for a in sys.argv[1:] if not a.startswith('--')]; ein, aus = arg[:2]; BLINKER = '--blinker' in sys.argv
z = zipfile.ZipFile(ein); info = z.infolist(); D = {i.filename: z.read(i) for i in info}
kopf, rest = D['config.yml'].decode().split('Splines:\n'); assert 'Version: 38' in kopf
class Spur: pass
S = {}; CE = {}; J = collections.defaultdict(list)          # CE[n] = (ziel, index);  J[n] = [[start, ziel, index, p]]
KL = json.load(open(HIER / 'ki39.json'))['klasse']; REFA = {n: i['ref'] for n, i in json.load(open(HIER / 'ki39.json'))['info'].items()}
for b in re.split(r'(?m)^(?=- Name: )', rest):
    if not b: continue
    n = re.match(r'- Name: (\S+)', b).group(1); P = np.frombuffer(D[n], '<f4', offset=8).reshape(-1, 5); s = Spur(); s.name = n; s.kl = KL[n]; s.roh = P
    s.p = np.c_[P[:, 0].astype(float) + OX, OZ - P[:, 2].astype(float), P[:, 1].astype(float)]; s.r = P[:, 3].copy(); s.neu = np.zeros(len(P), bool); s.herkunft = [n]; S[n] = s
    c = re.search(r'(?m)^  ConnectEnd: (\S+)@(\d+)', b)
    if c: CE[n] = (c.group(1), int(c.group(2)))
    for a, e, i, pr in re.findall(r'  - Start: (\d+)\n    End: (\S+)@(\d+)\n    Probability: (\S+)\n', b): J[n].append([int(a), e, int(i), float(pr)])
RANG = {n: i for i, n in enumerate(S)}                       # feste Reihenfolge

# ------------------------------------------------------------------ S1 Mischspuren am Klassenwechsel kuerzen
def schneiden(n, a, b):
    s = S[n]; s.p, s.r, s.neu = s.p[a:b], s.r[a:b], s.neu[a:b]; s.roh = s.roh[a:b]; N = b - a
    J[n] = [[x - a, e, i, p] for x, e, i, p in J[n] if 0 <= x - a < N - 1]
for n in ('n02193.ai', 'n02194.ai', 'n02290.ai', 'n02296.ai', 'n00087.ai'):
    s = S[n]; pt = shapely.points(s.p[:, :2]); j = BAUM.nearest(pt); bab = HW[j] == 'motorway'
    c = np.r_[0, np.cumsum(np.where(bab, 1, -1))]; vorn, hint = c.max(), (c[-1] - c).max()          # Schnitt mit den wenigsten Fehlpunkten
    a, b = (0, int(np.argmax(c))) if vorn >= hint else (int(np.argmin(c)), len(bab))
    schneiden(n, a, b); s.kl = 'A'
    if b < len(bab): CE.pop(n, None)
    log('S1', n, 'Punkte', a, '-', b, 'von', len(bab), 'Laenge %.0f m' % bogen(s.p)[-1], 'E%.0f N%.0f -> E%.0f N%.0f' % (*s.p[0, :2], *s.p[-1, :2]), 'im Bereich nicht Autobahn', int((~bab[a:b]).sum()))
# Auswahl wie ki39: A bleibt, L nur mit Weg vorwaerts auf eine bleibende Spur
K = {n for n in S if S[n].kl != '-'}
while True:
    weg = {n for n in K if S[n].kl == 'L' and not (({CE[n][0]} if n in CE else set()) | {e for _, e, _, _ in J[n]}) & K}
    if not weg: break
    K -= weg
for n in list(S):
    if n not in K: del S[n]; CE.pop(n, None); J.pop(n, None)
for n in list(S):
    J[n] = [x for x in J[n] if x[1] in K]
    if n in CE and CE[n][0] not in K:
        del CE[n]
        if J[n] and S[n].kl == 'L':                           # Rampe ohne Fortsetzung: am letzten bleibenden Abzweig kuerzen, er wird zum Spurende
            x = max(J[n]); s = S[n]; s.p, s.r, s.neu, s.roh = (q[:x[0] + 1] for q in (s.p, s.r, s.neu, s.roh)); CE[n] = (x[1], x[2]); J[n] = [y for y in J[n] if y is not x and y[0] < x[0]]
log('Auswahl', len(S), collections.Counter(s.kl for s in S.values()))

# ------------------------------------------------------------------ Verbindungen aufraeumen: Rampenketten zusammenlegen
def richt(p, vorn, m=10.):
    s = bogen(p); k = s <= m if vorn else s >= s[-1] - m; q = p[k][:, :2]
    if len(q) < 2: q = p[:2, :2] if vorn else p[-2:, :2]
    return einheit(q[-1] - q[0])
def knick(a, b): return float(abs(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))))
def vorg():
    v = collections.defaultdict(list)
    for n in S:
        if n in CE: v[CE[n]].append((n, len(S[n].p) - 1, 'ende'))
        for x in J[n]: v[(x[1], x[2])].append((n, x[0], 'abzweig'))
    return v
def umhaengen(alt, neu, d):                                   # alle Verweise (alt, i) -> (neu, i + d)
    for n in S:
        if n in CE and CE[n][0] == alt: CE[n] = (neu, CE[n][1] + d)
        for x in J[n]:
            if x[1] == alt: x[1] = neu; x[2] += d
def anhaengen(a, b):
    """Spur b (Anfang) an Spur a (Ende) haengen; a.ce = (b, 0)"""
    A, B = S[a], S[b]; ta = richt(A.p, False, 6.); k = 0
    while k < min(6, len(B.p) - 3) and (B.p[k, :2] - A.p[-1, :2]) @ ta < .5: k += 1
    if hyp(B.p[k, :2] - A.p[-1, :2]) > 12: return False
    d = len(A.p) - k; del CE[a]; A.p = np.r_[A.p, B.p[k:]]; A.r = np.r_[A.r, B.r[k:]]; A.neu = np.r_[A.neu, B.neu[k:]]; A.neu[:] = True; A.roh = None; A.herkunft += B.herkunft; A.naht = getattr(A, 'naht', []) + [len(A.p) - len(B.p) + k]
    jb = [[max(x[0] + d, len(A.p) - len(B.p) + k), *x[1:]] for x in J.pop(b, [])]; cb = CE.pop(b, None); del S[b]
    for n in S:
        if n in CE and CE[n][0] == b: CE[n] = (a, max(CE[n][1] + d, 1))
        for x in J[n]:
            if x[1] == b: x[1] = a; x[2] = max(x[2] + d, 1)
    for x in jb:
        if x[1] == b: x[1] = a; x[2] = max(x[2] + d, 1)
    J[a] = J[a] + jb
    if cb: CE[a] = (a if cb[0] == b else cb[0], cb[1] + (d if cb[0] == b else 0))
    return True
# Fahrbeziehungen vorher festhalten (jede v38-Verbindung im Auswahlnetz), Nachweis am Ende
nahtdoppel = 0
for n in list(S):                                             # v38: letzter Punkt = erster Punkt der Folgespur (Abstand 0): letzten Punkt streichen
    if n in CE and CE[n][1] == 0 and hyp(S[n].p[-1, :2] - S[CE[n][0]].p[0, :2]) < .6 and len(S[n].p) > 25 and all(x[0] < len(S[n].p) - 2 for x in J[n]):
        s = S[n]; s.p, s.r, s.neu, s.roh = s.p[:-1], s.r[:-1], s.neu[:-1], s.roh[:-1]; nahtdoppel += 1
log('S2 doppelte Nahtpunkte gestrichen', nahtdoppel)
VERB0 = [(n, CE[n][0], 'ende') for n in S if n in CE] + [(n, x[1], 'abzweig') for n in S for x in J[n]]
gesperrt = set(); anz = 0
while True:
    v = vorg(); kand = []
    for (t, i), l in v.items():
        if S[t].kl != 'L' or i or t in gesperrt: continue
        l = [x for x in l if x[2] == 'ende']
        if any(S[n].kl == 'A' for n, _, _ in l): continue
        l = [(round(knick(richt(S[n].p, False), richt(S[t].p, True)), 3), RANG[n], n) for n, _, _ in l if S[n].kl == 'L' and n != t]
        if l: kand.append((min(l), t))
    if not kand: break
    (_, _, a), t = min(kand, key=lambda x: RANG[x[1]])
    if anhaengen(a, t): anz += 1
    else: gesperrt.add(t)
v = vorg()
log('S3d Rampenketten zusammengelegt', anz, 'nicht moeglich', sorted(gesperrt), '-> Spuren', len(S), collections.Counter(s.kl for s in S.values()))

# Kurze Stichstrecken ohne Zufluss (zweiter Schenkel einer Kreuzung am Rampenanfang), die in eine andere Auffahrt muenden: weglassen
def loeschen(n): S.pop(n); CE.pop(n, None); J.pop(n, None)
stich = []
for n in sorted(S, key=RANG.get):
    if S[n].kl == 'L' and not any(k[0] == n for k in v) and n in CE and S[CE[n][0]].kl == 'L' and bogen(S[n].p)[-1] < 100. and not J[n]: stich.append((n, round(bogen(S[n].p)[-1]), CE[n][0]))
for n, _, _ in stich: loeschen(n)
log('S3d Stichstrecken unter 100 m ohne Zufluss weggelassen', len(stich), '%.2f km' % (sum(x[1] for x in stich) / 1000), stich)

# ------------------------------------------------------------------ S6 Wahrscheinlichkeiten (vor den Geometrieschritten, Klassen noch eindeutig)
def ziel_autobahn(n, tiefe=0, g=None):
    """auf welche Autobahnnummern fuehrt Rampe n?"""
    g = set() if g is None else g
    if n in g: return set()
    g.add(n)
    if S[n].kl == 'A': return {REFA.get(n, '')}
    o = set()
    for e in ([CE[n][0]] if n in CE else []) + [x[1] for x in J[n]]: o |= ziel_autobahn(e, tiefe + 1, g)
    return o
pz = collections.Counter()
for n in S:
    for x in J[n]:
        if S[n].kl == 'A' and S[x[1]].kl == 'L': x[3] = .5 if n == 'n00436.ai' else .2 if ziel_autobahn(x[1]) - {REFA.get(n, ''), ''} else .15
        elif S[n].kl == 'L': x[3] = .5
        pz[(S[n].kl, S[x[1]].kl, x[3])] += 1
log('S6 Abzweige', dict(pz))

# ------------------------------------------------------------------ Glaetten und Abtasten freier Spuren (Rampen)
def dicht(p, ds=1.):
    s = bogen(p); k = np.r_[True, np.diff(s) > 1e-6]; s, p = s[k], p[k]; t = np.linspace(0, s[-1], max(int(round(s[-1] / ds)), 2) + 1); return np.c_[tuple(np.interp(t, s, p[:, c]) for c in range(p.shape[1]))]
def kruemm(p, m=3.):
    """|Kruemmung| 1/m an jedem Punkt, Richtungen ueber je m Meter"""
    s = bogen(p); f = lambda x: np.c_[np.interp(x, s, p[:, 0]), np.interp(x, s, p[:, 1])]; t = np.clip(s, m, max(s[-1] - m, m)); a, b, c = f(t - m), f(t), f(t + m); l, q = b - a, c - b
    return np.abs(np.arctan2(l[:, 0] * q[:, 1] - l[:, 1] * q[:, 0], (l * q).sum(1))) / m
def gauss(p, sig):
    """Glaettung laengs einer 1-m-Kette, Enden fest (Spiegelung am Endpunkt)"""
    r = int(4 * sig); g = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); g /= g.sum(); r = min(r, len(p) - 1); m = len(g) // 2; g = g[m - r:m + r + 1] / g[m - r:m + r + 1].sum()
    q = np.r_[2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]]; return np.c_[tuple(np.convolve(q[:, c], g, 'valid') for c in range(p.shape[1]))]
RAND = .95; ENG_D, ENG_L, ENG_K = 20., 46., 5.               # B6: 0,3 -> 3 m auf mindestens 20 m je Meter, Strecke unter 1,6 m Abstand moeglichst 46 m
def weiten(m, r): c = np.r_[0, np.cumsum(m)]; i = np.arange(len(m)); return (c[np.minimum(i + r + 1, len(m))] - c[np.maximum(i - r, 0)] > 0).astype(float)
def seiten(p, rand=RAND):
    n = einheit(np.gradient(p[:, :2], axis=0)); n = np.c_[-n[:, 1], n[:, 0]]; return p[:, :2] + n * rand, p[:, :2] - n * rand
def auf_asphalt(p, rand=RAND):
    """je Punkt: Mitte und beide Radspuren auf 1ROAD?"""
    a, b = seiten(p, rand); h = p[:, 2]; ok = np.isfinite(belag(p, h, 2., .03))
    for q in (a, b): ok &= np.isfinite(belag(q, h, 2., .03))
    return ok
def glatt(p, name=''):
    """1-m-Kette glaetten; wo es enger als R = 45 m bleibt, staerker, solange die Spur auf dem Asphalt bleibt"""
    p = dicht(p); q = gauss(p, 4.); ok0 = auf_asphalt(q)
    for sig in (6., 9., 13., 18.):
        k = kruemm(q); eng = k > 1 / 45.; eng[:4] = eng[-4:] = False
        if not eng.any(): break
        r = int(3 * sig); w = weiten(eng, r); w = np.clip(gauss(w[:, None], sig / 2)[:, 0], 0, 1); t = q + w[:, None] * (gauss(q, sig) - q)
        schlecht = ok0 & ~auf_asphalt(t)
        if schlecht.any():                                    # nur dort zuruecknehmen, wo der Asphalt verlassen wird
            c = weiten(schlecht, 2 * r); c = np.clip(gauss(c[:, None], sig)[:, 0], 0, 1); t = q + ((1 - c) * w)[:, None] * (gauss(q, sig) - q)
        q = t
    return q
def abtasten(p, ds0=3.0, dsmin=.55, grad=1.1, fest=()):
    """Kette p (1 m) -> Punkte mit hoechstens `grad` Richtungsaenderung je Punkt, Abstand hoechstens 3 m, weich wechselnd"""
    from scipy.interpolate import CubicSpline
    s = bogen(p); f = CubicSpline(s, p, axis=0); k = kruemm(p, 2.); k = np.maximum.reduce([np.roll(k, i) for i in range(-3, 4)]); ds = np.clip(np.radians(grad) / np.maximum(k, 1e-6), dsmin, ds0); ds[0] = ds[-1] = min(ds[0], ds[-1], ds0) if False else ds0 if k[0] < .007 and k[-1] < .007 else ds[0]
    ds = np.clip(np.radians(grad) / np.maximum(k, 1e-6), dsmin, ds0)
    for i in range(1, len(ds)): ds[i] = min(ds[i], ds[i - 1] + .12 * (s[i] - s[i - 1]))
    for i in range(len(ds) - 2, -1, -1): ds[i] = min(ds[i], ds[i + 1] + .12 * (s[i + 1] - s[i]))
    u = np.r_[0, np.cumsum(np.diff(s) * (1 / ds[1:] + 1 / ds[:-1]) / 2)]; N = max(int(np.ceil(u[-1])), 2); t = np.interp(np.linspace(0, u[-1], N + 1), u, s); return f(t)

# ------------------------------------------------------------------ S2 Anlegen an eine durchgehende Linie
FERTIG = {n for n in S if S[n].kl == 'A'}
def nachbar(n, zurueck, V):
    """naechste Spur der durchgehenden Linie: (name) oder None"""
    if zurueck:
        l = [x for x in V.get((n, 0), []) if x[2] == 'ende' and x[0] != n]
        if not l: return None
        return min(l, key=lambda x: (S[x[0]].kl != S[n].kl, x[0][0] != n[0], round(knick(richt(S[x[0]].p, False), richt(S[n].p, True)), 2), RANG.get(x[0], 9e9)))[0]
    return CE[n][0] if n in CE and CE[n][1] == 0 else None
def linie(n, i, zur=350., vor=350., V=None):
    """durchgehende Linie um Punkt i der Spur n -> Punkte (m, 3), Kennung [(spur, index)], Stelle von i"""
    V = V or vorg(); ids = [(n, k) for k in range(len(S[n].p))]; P = [S[n].p[k] for _, k in ids]; s = bogen(S[n].p); st = i; weg = {n}
    m = n; l = s[i]
    while l < zur:
        m = nachbar(m, True, V)
        if m is None or m in weg: break
        weg.add(m); q = S[m].p; k = len(q) - 1 if hyp(q[-1, :2] - P[0][:2]) < .6 else len(q); ids = [(m, x) for x in range(k)] + ids; P = [*q[:k]] + P; st += k; l += bogen(q)[-1]
    m = n; l = s[-1] - s[i]
    while l < vor:
        m = nachbar(m, False, V)
        if m is None or m in weg: break
        weg.add(m); q = S[m].p
        if hyp(q[0, :2] - P[-1][:2]) < .6: P.pop(); ids.pop()    # doppelter Punkt an der Naht: der Zielanfang zaehlt
        ids += [(m, x) for x in range(len(q))]; P += [*q]; l += bogen(q)[-1]
    P = np.array(P); s = bogen(P); k = (s > s[st] - zur) & (s < s[st] + vor); a = int(np.argmax(k)); return P[k], [ids[x] for x in np.flatnonzero(k)], st - a
def projektion(F, X):
    """F (n, 2+) auf Linienzug X -> Station, Querabstand (+ links), Richtungscosinus"""
    a = X[:-1, :2]; d = np.diff(X[:, :2], axis=0); l2 = np.maximum((d ** 2).sum(1), 1e-12); s0 = bogen(X)[:-1]; tF = einheit(np.gradient(F[:, :2], axis=0)); e = F[:, None, :2] - a[None]
    t = np.clip((e * d).sum(2) / l2, 0, 1); f = e - t[..., None] * d; ab = hyp(f); c = tF @ einheit(d).T; ab = np.where(c > .5, ab, 1e6); j = ab.argmin(1); r = np.arange(len(F))
    vz = np.sign(d[j, 0] * e[r, j, 1] - d[j, 1] * e[r, j, 0]); return s0[j] + t[r, j] * np.sqrt(l2[j]), ab[r, j] * np.where(vz == 0, 1, vz), c[r, j]
def profil(q0, m0, L, x, q1=None):
    """Querabstand auf 0 <= x <= L: beginnt mit q0 > 0 und Steigung m0 <= 0, endet mit 0 und Steigung 0, monoton"""
    if q1 is not None:                                        # erst mit gleichbleibender Kruemmung bis q1 heran, dann flach (Kubik) auf 0
        m1 = -q1 / max(L - 2 * (q0 - q1) / max(-m0, 1e-6), 1.)
        for _ in range(4): L1 = 2 * (q0 - q1) / (-m0 - m1); m1 = -q1 / max(L - L1, 1.)
        L2 = L - L1; v = np.clip((x - L1) / L2, 0, 1); return np.where(x < L1, q0 + m0 * x + (m1 - m0) * x * x / (2 * L1), q1 * (2 * v ** 3 - 3 * v ** 2 + 1) + m1 * L2 * (v ** 3 - 2 * v ** 2 + v))
    u = x / L; a = -m0 * L / q0
    if a >= 3: return q0 * (1 - u) ** a
    return q0 * (2 * u ** 3 - 3 * u ** 2 + 1) + m0 * L * (u ** 3 - 2 * u ** 2 + u)
def anlegen(F, X, st, frei=0, lsoll=None, qmax=14., emax=None, name='', verb=()):
    """freie Kette F (1 m, Ende muendet) an Linie X (Knoten nahe Punkt st). -> (neue Kette, Punktindex e auf X, Kennzahlen) oder None"""
    vorn_ = F[:max(0, len(F) - 420)]; F = F[len(vorn_):]
    sx = bogen(X); s, q, c = projektion(F, X); k1 = len(F)
    # zusammenhaengender Schluss: nah, gleichgerichtet, Station waechst
    k0 = k1 - 1
    while k0 > 0 and abs(q[k0 - 1]) < 16 and c[k0 - 1] > .6 and s[k0 - 1] <= s[k0] + .3: k0 -= 1
    k0 = max(k0, frei)
    if k1 - k0 < 4: return None
    fern = np.abs(q[k0:]); seite = np.sign(q[k0:][int(np.argmax(np.minimum(fern, 8.)))]) or 1.; y = q * seite
    # kleine Gegenbewegungen der Rampe selbst (0,1 bis 0,8 m) im Nahbereich ausbuegeln: Mittel aus laufendem Kleinst- und rueckwaerts Groesstwert
    g_ = y[k0:]; h_ = np.flatnonzero(g_ > 13.); a_ = k0 + (h_[-1] + 1 if len(h_) else 0); g_ = y[a_:]; ende = int(np.argmin(g_)) + 1; g_ = g_[:ende]
    if len(g_) > 30:
        mo = (np.minimum.accumulate(g_) + np.maximum.accumulate(g_[::-1])[::-1]) / 2; bu = float((g_ - np.minimum.accumulate(g_)).max())
        if .1 < bu < .8:
            dy = gauss(np.r_[np.zeros(30), mo - g_, np.zeros(30)][:, None], 5.)[30:-30, 0] * np.clip(np.minimum(np.arange(len(g_)), len(g_) - 1 - np.arange(len(g_))) / 10., 0, 1); tF = einheit(np.gradient(F[:, :2], axis=0))[a_:a_ + ende]; F = F.copy(); F[a_:a_ + ende, :2] += np.c_[-tF[:, 1], tF[:, 0]] * (dy * seite)[:, None]; s, q, c = projektion(F, X); y = q * seite
    tx = einheit(np.gradient(X[:, :2], axis=0)); nx = np.c_[-tx[:, 1], tx[:, 0]] * seite; qs = np.arange(-1.25, 15.01, .25); G = X[:, None, :2] + nx[:, None] * qs[None, :, None]; ma = (sx > s[k0] - 5)
    H = np.zeros((len(X), len(qs)), bool); H[ma] = np.isfinite(belag(G[ma].reshape(-1, 2), np.repeat(X[ma, 2], len(qs)), 2., .03)).reshape(-1, len(qs)); w = 4; OKR = H.copy(); OKR[:, w:] &= H[:, :-w]; OKR[:, :-w] &= H[:, w:]
    I10 = lambda x: np.c_[np.interp(x, sx, X[:, 0]), np.interp(x, sx, X[:, 1])]; vo, hi = I10(sx + 10) - X[:, :2], X[:, :2] - I10(sx - 10); kn = np.degrees(np.abs(np.arctan2(hi[:, 0] * vo[:, 1] - hi[:, 1] * vo[:, 0], (hi * vo).sum(1))))
    sl = np.gradient(gauss(y[:, None], 2.)[:, 0] if len(y) > 8 else y) / np.maximum(np.gradient(s), .2)
    best = None; kF = kruemm(F); dsx = np.gradient(sx)
    for i in range(k0, k1, 1 if k1 - k0 < 60 else 2):
        if not .05 < y[i] <= qmax or sl[i] > .03 or sl[i] < -.7: continue
        if y[k0:i].size and y[k0:i].min() < y[i] - .07: continue          # vorher schon naeher gewesen: nicht einseitig
        g_ = y[k0:i + 1]; h_ = np.flatnonzero(g_ > 12.); g_ = g_[h_[-1] + 1:] if len(h_) else g_; beul = float((g_ - np.minimum.accumulate(g_)).max()) if len(g_) else 0.
        m0 = min(sl[i], 0.); soll = lsoll or np.clip(25 * y[i], 60, 180)
        for e in range(int(np.searchsorted(sx, s[i] + 12)), len(X) - 4, 2):
            L = sx[e] - s[i]
            if e in verb: continue
            if L > max((1.25 if lsoll else 1.5) * soll, 60) or (emax is not None and e > emax): break
            xs = sx[(sx > s[i]) & (sx <= sx[e])]; jx = np.flatnonzero((sx > s[i]) & (sx <= sx[e]))
            for q1 in (None, 1.8, 2.4, 3.0):
                if q1 is not None and (y[i] < q1 + 1 or m0 > -.06 or not 55 <= L - 2 * (y[i] - q1) / (-m0 + .02) <= 150): continue
                prof = profil(y[i], m0, L, xs - s[i], q1); ang = np.degrees(np.interp(L - 10., xs - s[i], prof) / 10.) + kn[e] if L > 10 else 9.; D3 = 3. * ((prof > .3) & (prof < 3.)).sum()
                aus = 1 - OKR[jx, np.clip(np.round((prof + 1.25) / .25).astype(int), 0, len(qs) - 1)].mean()
                P = X[jx, :2] + nx[jx] * prof[:, None]; v = np.r_[F[max(i - 9, 0):i + 1:3, :2], P, X[e + 1:e + 4, :2]]; kr = kruemm(v, 4.)[1:-1].max() if len(v) > 5 else .1
                kost = (kr / .009) ** 2 + (kr / .015) ** 4 + (3 if beul > .25 else 0) + 1.5 * max(0, 1 - L / soll) + (7 * max(0, 1 - D3 / (25 * max(min(y[i], 3.) - .3, .4))) if lsoll else 7 * max(0, 1 - D3 / (ENG_D * max(min(y[i], 3.) - .3, .4))) + ENG_K * max(0, ((prof < 1.6) * dsx[jx]).sum() / ENG_L - 1)) + 40 * aus * L / 20 + (1 + 4 * (ang - 2.5) if ang > 2.5 else 0) + (3 + 3 * kn[e] if kn[e] > 2.1 else 0) + .004 * max(0, sx[e] - sx[min(st, len(sx) - 1)])
                if best is None or kost < best[0]: best = (kost, i, e, L, y[i], m0, kr, aus, q1)
    if best is None: return None
    kost, i, e, L, q0, m0, kr, aus, q1 = best; xs = np.arange(s[i] + 1., sx[e] - .5, 1.); xs = np.r_[xs, sx[e]]; pr = profil(q0, m0, L, xs - s[i], q1); f = lambda A: np.interp(xs, sx, A); n_ = np.c_[f(nx[:, 0]), f(nx[:, 1])]; n_ = einheit(n_)
    neu = np.c_[f(X[:, 0]) + n_[:, 0] * pr, f(X[:, 1]) + n_[:, 1] * pr, f(X[:, 2])]; K_ = np.r_[F[:i + 1], neu]; K2 = gauss(dicht(K_), 3.); a = bogen(dicht(K_)); g = np.clip((a[-1] - a) / 12, 0, 1); a0 = np.clip(1 - np.abs(a - bogen(K_)[i]) / 25, 0, 1); K_ = dicht(K_) + (np.minimum(g, np.clip(2 * a0, 0, 1)))[:, None] * (K2 - dicht(K_))
    return np.r_[vorn_, K_], e, dict(kost=round(kost, 2), L=round(L), quer=round(float(q0), 2), winkel=round(float(np.degrees(np.arctan(-m0))), 1), R=round(1 / max(kr, 1e-4)), aus=round(float(aus), 2), join=i, q1=q1 or 0)

def ersetzen(n, F):
    """Spur n bekommt die Kette F (1 m); Abzweigstellen und fremde Ziele auf n nach Ort nachfuehren"""
    s = S[n]; alt = s.p; Q = abtasten(gauss(dicht(F), 2.)); ort = lambda i: int(np.argmin(hyp(Q[:, :2] - alt[min(i, len(alt) - 1), :2])))
    for x in J[n]: x[0] = min(max(ort(x[0]), 1), len(Q) - 2)
    for m in S:
        if m in CE and CE[m][0] == n and CE[m][1]: CE[m] = (n, max(ort(CE[m][1]), 1))
        for x in J[m]:
            if x[1] == n and x[2]: x[2] = max(ort(x[2]), 1)
    s.p = Q; s.r = np.full(len(Q), np.nan); s.neu = np.ones(len(Q), bool); s.roh = None
def hermite_ende(F, T):
    """freies Ende der Kette F tangential auf den festen Anfang T fuehren (kein durchgehender Vorgaenger)"""
    t1 = einheit(T[min(3, len(T) - 1), :2] - T[0, :2]); a = bogen(F); best = None
    for L in range(10, int(min(a[-1] - 5, 140)), 4):
        i = int(np.searchsorted(a, a[-1] - L)); t0 = einheit(F[i, :2] - F[max(i - 4, 0), :2]); d = hyp(T[0, :2] - F[i, :2]); u = np.linspace(0, 1, max(int(d), 4) + 1)[1:, None]
        h = (2 * u ** 3 - 3 * u ** 2 + 1) * F[i, :2] + (u ** 3 - 2 * u ** 2 + u) * d * t0 + (-2 * u ** 3 + 3 * u ** 2) * T[0, :2] + (u ** 3 - u ** 2) * d * t1; y = F[i, 2] + (T[0, 2] - F[i, 2]) * u
        N = np.r_[F[:i + 1], np.c_[h, y]][:-3]; g = N[max(0, i - 6):]; kr = kruemm(np.r_[g, T[1:4]], 4.).max(); aus_ = 1 - auf_asphalt(g[::3]).mean(); ko = (kr / .003) ** 2 + 40 * aus_ * len(g) / 20 + L / 400
        if best is None or ko < best[0]: best = (ko, N, dict(L=L, R=round(1 / max(kr, 1e-4)), aus=round(float(aus_), 2)))
    return best
BER = []; ziele = {}; starts = {}
def belegt(ids, was, n=None):
    fest = {CE[m] for m in S if m in CE and m != n} | {(x[1], x[2]) for m in S for x in J[m]}; return {k - 1 for k, x in enumerate(ids) if x in was or x in fest}
def ende_anlegen(n, F, V):
    t, i = CE[n]; andere = [x for x in V.get((t, i), []) if x[0] != n and x[2] == 'ende']
    if i == 0 and not andere:
        k = hermite_ende(F, S[t].p); BER.append((n, 'folge', t, k[2])); return k[1]
    if i == 0 and S[t].kl == 'A' and not any(S[x[0]].kl == 'A' for x in andere) and min([(round(knick(richt(S[x[0]].p, False), richt(S[t].p, True)), 2), RANG[x[0]], x[0]) for x in andere] + [(round(knick(richt(F, False), richt(S[t].p, True)), 2), RANG[n], n)])[2] == n:
        k = hermite_ende(F, S[t].p); BER.append((n, 'folge', t, k[2])); return k[1]
    X, ids, st = linie(t, i, V={k: [x for x in l if x[0] != n] for k, l in V.items()}); r = anlegen(F, X, st, verb=belegt(ids, ziele, n))
    if r is None: BER.append((n, 'FEHLT ende', t, dict(kost=999))); return F
    K_, e, kz = r; CE[n] = ids[e + 1]; ziele[ids[e + 1]] = n; BER.append((n, 'ende', ids[e + 1][0], kz)); return K_
def anfang_anlegen(n, F, V):
    q, j = [(x[0], x[1]) for x in V[(n, 0)] if x[2] == 'abzweig'][0]; X, ids, st = linie(q, j, V=V); Xr = X[::-1]; idr = ids[::-1]
    verb = {k - 1 for k, x in enumerate(idr) if x in starts or x[1] >= len(S[x[0]].p) - 1 or x[1] < 4}; r = anlegen(F[::-1], Xr, len(X) - 1 - st, verb=verb)
    if r is None: BER.append((n, 'FEHLT anfang', q, dict(kost=999))); return F
    K_, e, kz = r; x = [x for x in J[q] if x[1] == n and x[2] == 0][0]; J[q].remove(x); q2, j2 = idr[e + 1]; J[q2].append([j2, n, 0, x[3]]); starts[(q2, j2)] = n
    BER.append((n, 'anfang', q2, kz)); return np.r_[K_[::-1]]
def anfang_kuerzen(F):
    """freier Rampenanfang: enge Bögen (R < 45 m) auf den ersten 120 m wegschneiden, mindestens 70 m behalten"""
    k = np.flatnonzero(kruemm(F)[:120] > 1 / 45.); c = min(int(k[-1]) + 3, len(F) - 70) if len(k) else 0; F = F[max(c, 0):]; k = np.flatnonzero(~auf_asphalt(F[:40])); c = min(int(k[-1]) + 2, len(F) - 70) if len(k) else 0; return F[max(c, 0):]
# ------------------------------------------------------------------ S0 Querlage der Hauptspuren nach der gebauten Markierung
# v38 schwang an 9 Naehten in den letzten und ersten 25 Punkten eine Spurbreite nach links; die OSM-Achse und die Farbe sind dort stetig.
# q = Querabstand zur OSM-Autobahnachse (+ links). Plan = Stuetzstellen (Spur, Index, q); dazwischen weicher monotoner Uebergang. q None = heutiger Wert.
_M = [r for r in RM if r['hw'] == 'motorway']; ASG = np.concatenate([np.stack([r['xy'][:-1], r['xy'][1:]], 1) for r in _M]); ASD = einheit(ASG[:, 1] - ASG[:, 0]); ABM = shapely.STRtree(shapely.linestrings(ASG))
def achsabstand(p):
    t = einheit(np.gradient(p[:, :2], axis=0)); pt = shapely.points(p[:, :2]); i, j = ABM.query(pt, predicate='dwithin', distance=16.); k = (t[i] * ASD[j]).sum(1) > .9; i, j = i[k], j[k]; d = shapely.distance(pt[i], ABM.geometries[j]); o = np.lexsort((j, d, i)); i, j, d = i[o], j[o], d[o]; _, f = np.unique(i, return_index=True)
    q = np.full(len(p), np.nan); v = p[i[f], :2] - ASG[j[f], 0]; q[i[f]] = d[f] * np.sign(ASD[j[f], 0] * v[:, 1] - ASD[j[f], 1] * v[:, 0]); assert np.isfinite(q).all(); return q
def kette(a, b):
    """Spuren a -> ... -> b ueber die Spurenden: Punkte, Kennung"""
    l = [a]
    while l[-1] != b: assert CE[l[-1]][1] == 0 and len(l) < 12, l; l.append(CE[l[-1]][0])
    return np.vstack([S[n].p for n in l]), [(n, i) for n in l for i in range(len(S[n].p))]
def stufen(s, sk, qk):
    k = np.clip(np.searchsorted(sk, s, side='right') - 1, 0, len(sk) - 2); u = np.clip((s - sk[k]) / (sk[k + 1] - sk[k]), 0, 1); return qk[k] + (qk[k + 1] - qk[k]) * u * u * (3 - 2 * u)
def stuetz(plan, ids, s, q):
    ix = {x: k for k, x in enumerate(ids)}; k = [ix[(n + '.ai', i if i >= 0 else len(S[n + '.ai'].p) + i)] for n, i, _ in plan]; return k, s[k], np.array([q[a] if x[2] is None else x[2] for a, x in zip(k, plan)], float)
def querlage(*plan):
    P, ids = kette(plan[0][0] + '.ai', plan[-1][0] + '.ai'); s = bogen(P) + np.arange(len(P)) * 1e-9; q = achsabstand(P); k, sk, qk = stuetz(plan, ids, s, q); d = np.where((s >= sk[0]) & (s <= sk[-1]), stufen(s, sk, qk) - q, 0.); g = np.exp(-.5 * (np.arange(-6, 7) / 1.5) ** 2); g /= g.sum(); d = np.convolve(np.pad(d, 6, mode='edge'), g, 'valid')
    Q = dicht(np.c_[P, s]); T = einheit(np.gradient(gauss(Q, 4.)[:, :2], axis=0)); t = einheit(np.c_[np.interp(s, Q[:, 3], T[:, 0]), np.interp(s, Q[:, 3], T[:, 1])]); P2 = P.copy(); P2[:, :2] += np.c_[-t[:, 1], t[:, 0]] * d[:, None]
    m = np.abs(d) > .002; ok = auf_asphalt(P2, .9) | ~m
    for (n, i), x in zip([ids[a] for a in np.flatnonzero(m)], P2[m]): S[n].p[i] = x; S[n].neu[i] = True
    log('S0 Querlage', plan[0][:2], '->', plan[-1][:2], 'Punkte', int(m.sum()), 'Verschiebung max %.2f m' % np.abs(d).max(), 'neben Asphalt (0,9 m)', int((~ok).sum()))
def naht(n, weit=27):
    """durchgehende Spur ueber das Ende von n: Schwinger weg, Querlage weich vom Wert 81 m davor zum Wert 81 m danach"""
    m = CE[n + '.ai'][0][:-3]; querlage((n, -1 - weit, None), (m, weit, None))
for _n in ('m04305', 'n01320', 'n04835', 'm00814', 'm04838', 'm00813'): naht(_n)
CE_V38 = dict(CE)
# v42, A 659 Richtung Suedwest: ein Streifen auf 200 m (n03161), drei auf 165 m (n04232) -> Spur gerade durch, Querlage der Nachbarstrecken (-1,125) bleibt
querlage(('n04059', -5, -1.125), ('n04231', 30, -1.125))
# A 656: rechter Streifen zwischen Leitlinie -0,75 und Asphaltkante -3,75 (die Randlinie -4,5 liegt im Gras) -> Mitte -2,25 (v38: -1,5)
querlage(('n00373', 1460, -.875), ('n00373', 1494, -2.25), ('n02318', -26, -2.25), ('n02320', 21, -.875))
querlage(('n02321', -18, -.875), ('n02322', 18, -2.25), ('n00056', 243, -2.25), ('n00056', 280, -.875))
# rechter Streifen n00208 (-2,5 bis Asphaltkante -5,9) und n02357 (-2,75 bis Asphaltkante -5,5), danach zurueck in die Flucht der Folgefahrbahn
querlage(('n00208', 952, -.625), ('n00208', 1004, -4.2), ('n00208', 1250, -4.2), ('n00208', 1300, -.625))
querlage(('n02357', 12, -.875), ('n02357', 58, -4.1), ('n02357', -22, -4.1), ('n04823', 22, -2.625))
# kurze Wege mit versetzter Fahrbahn (40 m): geradeaus statt 0,9 m nach links und zurueck
querlage(('n02270', 25, None), ('n02270', 110, None)); querlage(('m02270', 25, None), ('m02270', 110, None)); querlage(('n01063', 105, None), ('n01063', 190, None))
# n01014: rechter Streifen kommt 150 m nach einem Versatz nach links hinzu -> erst 300 m Spur halten, dann nach rechts
querlage(('n01014', 60, 1.125), ('n01014', 160, 1.125), ('n01014', 212, -2.625))
querlage(('n00359', 0, None), ('n00359', 40, -.625))      # Anfang der A 61: Versatz um 1,35 m nach links auf 115 statt 35 m
# n01063 Nordende: drei auf zwei Streifen
querlage(('n01063', 1793, -2.875), ('n01063', 1843, -.375))

# ------------------------------------------------------------------ S2/A: kleine Zacken der Hauptspuren (ueber 1,3 Grad je Punkt) glaetten
def drehung(p):
    d = np.diff(p[:, :2], axis=0); k = hyp(d) > .5; h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); r = np.zeros(len(p)); r[1:-1] = np.degrees(np.abs(np.diff(h))); return r
LOSE = set()                                                  # Spuren, deren altes Ende auf eine verschobene Naht zeigte: Schluss wird in S5 neu angelegt, hier nicht in die Zielspur glaetten
for n in S:
    if S[n].kl == 'A' and n in CE and CE[n][1] == 0:
        t_ = richt(S[CE[n][0]].p, True); d_ = S[CE[n][0]].p[0, :2] - S[n].p[-1, :2]
        if abs(t_[0] * d_[1] - t_[1] * d_[0]) > .5: LOSE.add(n)
log('S2 lose Enden', sorted(LOSE)); zack = []; V = vorg()
for n in sorted(S, key=RANG.get):
    if S[n].kl != 'A': continue
    for runde in range(12):
        X, ids, st = linie(n, len(S[n].p) // 2, bogen(S[n].p)[-1] / 2 + 60, bogen(S[n].p)[-1] / 2 + 60, V); r = drehung(X); r[:3] = r[-3:] = 0; b = list(np.flatnonzero(r > 1.3))
        sx = bogen(X); f = lambda x: np.c_[np.interp(x, sx, X[:, 0]), np.interp(x, sx, X[:, 1])]; vo, hi = f(sx + 10) - X[:, :2], X[:, :2] - f(sx - 10); kn = np.degrees(np.abs(np.arctan2(hi[:, 0] * vo[:, 1] - hi[:, 1] * vo[:, 0], (hi * vo).sum(1))))
        b += [k for k in range(4, len(X) - 4) if ids[k][1] == 0 and max(kn[k], kn[k - 1]) > 2.7]          # Naht zweier Hauptspuren: Knick ueber je 10 m
        b = [k for k in b if n in (ids[k][0], ids[k - 1][0])]
        if n in LOSE: eig = np.array([x[0] == n and x[1] < len(S[n].p) - 12 for x in ids]); b = [k for k in b if eig[k]]
        if not len(b): break
        w = np.zeros(len(X)); 
        for k in b: w = np.maximum(w, np.clip(1.5 - np.abs(np.arange(len(X)) - k) / 6, 0, 1))
        if n in LOSE: w = w * eig
        g = np.exp(-.5 * (np.arange(-9, 10) / 3.) ** 2); g /= g.sum(); Y = np.c_[tuple(np.convolve(np.r_[2 * X[0, c] - X[9:0:-1, c], X[:, c], 2 * X[-1, c] - X[-2:-11:-1, c]], g, 'valid') for c in (0, 1))]
        for k in np.flatnonzero(w > 0):
            m, i = ids[k]; q = X[k, :2] + w[k] * (Y[k] - X[k, :2]); zack.append((m, i, float(hyp(q - S[m].p[i, :2])))); alt = S[m].p[i, :2].copy(); S[m].p[i, :2] = q; S[m].neu[i] = True
            if i == 0:                                          # doppelte Nahtpunkte der Vorgaenger mitnehmen
                for x, l, a in V.get((m, 0), []):
                    if a == 'ende' and hyp(S[x].p[l, :2] - alt) < .3: S[x].p[l, :2] = q; S[x].neu[l] = True
log('S2 Hauptspurzacken geglaettet: Punkte', len({x[:2] for x in zack}), 'Spuren', sorted({x[0] for x in zack}), 'groesste Verschiebung je Runde %.2f m' % max([x[2] for x in zack] + [0]))

# ------------------------------------------------------------------ S7 fehlende Verbindungen
def neue_spur(name, p, kl):
    s = Spur(); s.name = name; s.kl = kl; s.p = p; s.r = np.full(len(p), np.nan); s.neu = np.ones(len(p), bool); s.roh = None; s.herkunft = ['neu']; S[name] = s; RANG[name] = len(RANG) + 1; return s
# a) Kreuz Mannheim: A 6 Nord -> A 656 (Knick 36 Grad lag in v38 knapp ueber der Grenze des Erzeugers)
J['n01066.ai'].append([len(S['n01066.ai'].p) - 3, 'n00592.ai', 0, .2]); log('S7 Abzweig n01066 -> n00592 ergaenzt')
# b) A 659 Viernheim Richtung Nordost: Hauptfahrbahn hinter n03163 bis zum Kartenrand (OSM-Weg, rechter Streifen)
def fortsetzen(n, name, laenge):
    """rechte Spur ab Ende von n auf den gleichgerichteten motorway-Wegen weiterfuehren"""
    P0 = S[n].p[-1]; t = richt(S[n].p, False); kette = []; ort = P0[:2]; l = 0; benutzt = set()
    while l < laenge:
        best = None
        for k in BAUMM.query(shapely.Point(ort), predicate='dwithin', distance=12.):
            r = RM[k]
            if r['hw'] != 'motorway' or k in benutzt: continue
            s = r['line'].project(shapely.Point(ort)); a = shapely.get_coordinates([r['line'].interpolate(min(s, r['line'].length - 3)), r['line'].interpolate(min(s + 3, r['line'].length))]); u = einheit(a[1] - a[0])
            if u @ t < .8 or r['line'].length - s < 4: continue
            if best is None or r['line'].distance(shapely.Point(ort)) < best[0]: best = (r['line'].distance(shapely.Point(ort)), k, s)
        if best is None: break
        _, k, s = best; benutzt.add(k); r = RM[k]; g = np.arange(s + (3 if kette else 0), r['line'].length, 3.); m = shapely.get_coordinates(shapely.line_interpolate_point(r['line'], g)); kette += [(*x, r['w'], r['id']) for x in m]; l += r['line'].length - s; ort = r['xy'][-1]; t = einheit(r['xy'][-1] - r['xy'][-2])
    if len(kette) < 20: return None
    K_ = np.array([x[:3] for x in kette]); m = gauss(dicht(K_), 18.); t = einheit(np.gradient(m[:, :2], axis=0)); re_ = np.c_[t[:, 1], -t[:, 0]]; off = m[:, 2] / 2 - 1.875 - .75
    q0 = float((P0[:2] - m[0, :2]) @ re_[0]); a = bogen(m); u = np.clip(a / 100, 0, 1); off = q0 + (off - q0) * (u * u * (3 - 2 * u)); p = m[:, :2] + re_ * off[:, None]; h = np.zeros(len(p)); y = P0[2]
    for i in range(len(p)):
        b = belag(p[i:i + 1], np.array([y]), 1.); y = b[0] if np.isfinite(b[0]) else y; h[i] = b[0]
    e = int(np.argmax(~np.isfinite(h))) if (~np.isfinite(h)).any() else len(h); return np.c_[p, h][:e], [x[3] for x in kette]
f = fortsetzen('n03163.ai', 'n03166.ai', 900.)
if f is not None and len(f[0]) > 100:
    assert 'n90659.ai' not in S; q = f[0]; q = q[:-9][::3]; neue_spur('n90659.ai', q, 'A'); REFA['n90659.ai'] = 'A 659'; CE['n03163.ai'] = ('n90659.ai', 0); CE['m03163.ai'] = ('n90659.ai', 0); J['n03163.ai'].append([len(S['n03163.ai'].p) - 3, 'n02946.ai', 0, .15]); querlage(('n03164', -10, -1.125), ('n90659', 34, -1.125), ('n90659', 76, .875), ('n90659', 112, .875), ('n90659', 126, .75), ('n90659', 160, .75), ('n90659', 214, -3.), ('n90659', -1, -3.))
    log('S7 A 659 Nordost verlaengert', '%.0f m' % bogen(q)[-1], 'E%.0f N%.0f -> E%.0f N%.0f' % (*q[0, :2], *q[-1, :2]), 'Wege', sorted(set(f[1])))
else: log('S7 A 659 Nordost: keine Fahrbahn gefunden', f is not None and len(f[0]))
# c) Kreuz Mannheim: A 6 Richtung Sueden -> A 656 Richtung Mannheim: die eigene Rampe n03779 war in v38 da, hatte aber keinen Zufluss (Knick am Abzweig)
_i = int(np.argmin(hyp(S['n04927.ai'].p[:, :2] - S['n03779.ai'].p[0, :2]))); J['n04927.ai'].append([_i, 'n03779.ai', 0, .5]); log('S7 Abzweig n04927 -> n03779 ergaenzt, Punkt', _i, 'Abstand %.2f m' % hyp(S['n04927.ai'].p[_i, :2] - S['n03779.ai'].p[0, :2]))
FERTIG = {n for n in S if S[n].kl == 'A'}
# ------------------------------------------------------------------ v42: freie Rampen an die gemalte Mitte
_f = np.load(HIER / 'netz/farbe.npz')['T'].astype(float); FY = _f[:, :, 1].mean(1); FP = shapely.polygons(np.c_[_f[:, :, 0].ravel() + OX, OZ - _f[:, :, 2].ravel()].reshape(-1, 3, 2)); FB = shapely.STRtree(FP)
def farbabstand(p):
    """je Punkt der 1-m-Kette Abstand zur naechsten gemalten Linie links, rechts (Strichluecken ueber +-9 m ueberbrueckt), nan = keine"""
    t = einheit(np.gradient(gauss(p, 3.)[:, :2], axis=0)); n = np.c_[-t[:, 1], t[:, 0]]; o = []
    for sg in (1, -1):
        i, j = FB.query(shapely.linestrings(np.stack([p[:, :2], p[:, :2] + sg * n * 5.5], 1)), predicate='intersects'); g = np.abs(FY[j] - p[i, 2]) < .7; i, j = i[g], j[g]
        c = shapely.get_coordinates(shapely.centroid(shapely.intersection(shapely.linestrings(np.stack([p[i, :2], p[i, :2] + sg * n[i] * 5.5], 1)), FP[j]))); v = np.full(len(p), np.inf); np.fmin.at(v, i, ((c - p[i, :2]) * n[i]).sum(1) * sg)
        w = np.min([np.r_[v[k:], np.full(k, np.inf)] if k >= 0 else np.r_[np.full(-k, np.inf), v[:k]] for k in range(-9, 10)], axis=0); o.append(np.where(np.isinf(w), np.nan, w))
    return o[0], o[1], n
def frei(n, p):
    """1-m-Kette p der Rampe n: kein gleichgerichteter Nachbar naeher als 9 m"""
    from scipy.spatial import cKDTree
    N_ = [m for m in S if m != n]; X = np.concatenate([S[m].p[:, :2] for m in N_]); T = np.concatenate([einheit(np.gradient(S[m].p[:, :2], axis=0)) for m in N_]); t = einheit(np.gradient(p[:, :2], axis=0)); r = np.ones(len(p), bool)
    for i, l in enumerate(cKDTree(X).query_ball_point(p[:, :2], 9.)): r[i] = not (len(l) and (T[l] @ t[i] > .9).any())
    return weiten(~r, 8) == 0
def lage(n, p):
    li, re_, nn = farbabstand(p); ok = np.isfinite(li + re_) & (li + re_ > 3) & (li + re_ < 5.2) & frei(n, p); return np.where(ok, (li - re_) / 2, np.nan), np.where(ok, np.minimum(li, re_), np.nan), nn
def verstoss(o, m): return int((np.isfinite(o) & ((np.abs(o) > .45) | (m < 1.05))).sum())
MB = []; OHNE_MITTE = ('n04123.ai', 'n05613.ai', 'n05677.ai')      # Fahrbahn wird dort kurz breiter oder kreuzt Wege: der Markierung zu folgen braechte dort neues Hin und Her (gemessen 0,3-0,7 -> 1,0-2,2 m)
def mitteln(n, F):
    """Rampe dort zur gemalten Mitte ziehen, wo sie mehr als 0,45 m daneben oder naeher als 1,05 m an einer Linie liegt; nur uebernehmen, wenn sie auf dem Asphalt bleibt und R >= 26 m"""
    alt = F; F = dicht(F); o, m, nn = lage(n, F); v0 = verstoss(o, m); w0 = float(np.nanmax(np.abs(o))) if np.isfinite(o).any() else 0.
    if not v0: return alt
    a0 = int((~auf_asphalt(F)).sum()); k0 = float(kruemm(F).max()); best = (v0, alt)
    for sig in (4., 7.):
        G = F
        for r in range(6):
            o, m, nn = lage(n, G); k = np.isfinite(o)
            if not k.any(): break
            i = np.arange(len(G)); d = np.interp(i, i[k], o[k]); ab_ = np.abs(i[:, None] - i[k][None]).min(1) if len(G) < 3000 else np.zeros(len(G)); d = d * np.clip(1 - ab_ / 12, 0, 1)       # + = links der Linie mehr Platz
            schl = np.where(k, (np.abs(np.nan_to_num(o)) > .3), False); nah = np.clip(gauss(weiten(schl, 14)[:, None], 6.)[:, 0], 0, 1); d = gauss((d * nah)[:, None], sig)[:, 0] * np.clip(np.minimum(i, len(G) - 1 - i) / 15., 0, 1)
            H = G.copy(); H[:, :2] += nn * d[:, None]; H = gauss(dicht(H), 2.5); o, m, _ = lage(n, H); v = verstoss(o, m); G = H
            if v < best[0] and (~auf_asphalt(H)).sum() <= a0 + 3 and kruemm(H).max() < max(1 / 26., k0): best = (v, H)
            if not v: break
        if not best[0]: break
    o, m, _ = lage(n, best[1]); MB.append((n, v0, best[0], round(w0, 2), round(float(np.nanmax(np.abs(o))), 2))); return best[1]
offen = [n for n in sorted(S, key=RANG.get) if S[n].kl == 'L']
while offen:
    V = vorg(); art = {}
    for n in offen:
        ab_ = [x[0] for x in V.get((n, 0), []) if x[2] == 'abzweig']; art[n] = sum(m not in FERTIG for m in ab_ + ([CE[n][0]] if n in CE else []) if m != n)
    n = min(offen, key=lambda n: (art[n], RANG[n])); s = S[n]; F = glatt(s.p, n); F0 = F; F = F if '--ohnemitte' in sys.argv or n in OHNE_MITTE else mitteln(n, F); vn = V.get((n, 0), [])
    F1 = F
    if F0 is not F and not vn:                                # freier Anfang: Schnittstelle wie v41 ausrechnen (Schluss mit alter Kette probeweise anlegen), dann zuruecksetzen
        m_ = (CE.get(n), dict(ziele), len(BER)); a_ = anfang_kuerzen(ende_anlegen(n, F0, V) if n in CE else F0)[0, :2]; ziele.clear(); ziele.update(m_[1]); del BER[m_[2]:]
        if m_[0]: CE[n] = m_[0]
    if art[n]: log('  Reihenfolge erzwungen', n, art[n])
    if n in CE: F = ende_anlegen(n, F, V)
    if any(x[2] == 'abzweig' for x in vn): F = anfang_anlegen(n, F, V)
    elif vn and any(x[2] == 'ende' for x in vn):               # Autobahnspur laeuft als Ganzes auf die Rampe: Anfang fest am Spurende
        m = min((x for x in vn), key=lambda x: (x[0][0] != 'n', RANG[x[0]]))[0]; k = hermite_ende(F[::-1], S[m].p[::-1]); F = k[1][::-1]; BER.append((n, 'folge anfang', m, k[2]))
    else:
        if F0 is F1: F = anfang_kuerzen(F)
        else: F = F[int(np.argmin(hyp(F[:max(len(F) - 60, 1), :2] - a_))):]      # Anfang bleibt, wo er in v41 lag
    ersetzen(n, F); FERTIG.add(n); offen.remove(n)

log('v42 Rampen zur gemalten Mitte (Spur, m ausserhalb vorher, nachher, groesste Abweichung vorher, nachher)', MB)
# ------------------------------------------------------------------ S5 Parallelspuren
LB = 3.75
def streifen(p):
    """gebaute Streifenzahl je Punkt (fsz, sonst Breite) und Breite des gleichgerichteten Autobahnwegs, Querlage rechts der Wegmitte"""
    t = einheit(np.gradient(p[:, :2], axis=0)); pt = shapely.points(p[:, :2]); i, j = BAUMM.query(pt, predicate='dwithin', distance=16.); n = np.zeros(len(p), int); w = np.full(len(p), np.nan); q = np.full(len(p), np.nan); best = np.full(len(p), 1e9); hw = np.zeros(len(p), int)
    for a, b in zip(i, j):
        r = RM[b]; s = r['line'].project(pt[a]); c = shapely.get_coordinates([r['line'].interpolate(max(s - 2, 0)), r['line'].interpolate(min(s + 2, r['line'].length))]); u = c[1] - c[0]; u = u / max(np.hypot(*u), 1e-9)
        if u @ t[a] < .8: continue
        d = r['line'].distance(pt[a]) + (3 if r['hw'] == 'motorway_link' else 0)
        if d < best[a]:
            f = re.match(r'\d+', str(r['fsz'] or '')); n[a] = int(f.group()) if f and int(f.group()) else max(1, round((r['w'] - 3) / 3.75)); w[a] = r['w']; best[a] = d; m = c.mean(0); q[a] = (p[a, :2] - m) @ np.array([u[1], -u[0]]); hw[a] = r['hw'] == 'motorway'
    return n, w, q, hw

KD_M = None
def linkslinie(n, a, b, V, off=LB):
    """Kette links neben n[a..b) im Abstand off"""
    X, ids, st = linie(n, a, 60., bogen(S[n].p)[b - 1] - bogen(S[n].p)[a] + 60., V); t = einheit(np.gradient(gauss(X, 2.)[:, :2], axis=0)); L_ = np.c_[X[:, :2] + np.c_[-t[:, 1], t[:, 0]] * off, X[:, 2]]
    return np.array([L_[k] for k, x in enumerate(ids) if x[0] == n and a <= x[1] < b])
# A 659: zwei Kurzstuecke. m03164 + m03163 (447 m) werden eine Spur; m04232 (166 m ohne Zufluss, 1,8 m neben n04232, laeuft gleich wieder auf sie zu) entfaellt
a, b = S['m03164.ai'], S['m03163.ai']; a.p, a.r, a.neu = np.r_[a.p, b.p], np.r_[a.r, b.r], np.r_[a.neu, b.neu]; a.roh = None; a.herkunft += b.herkunft; CE['m03164.ai'] = CE['m03163.ai']; loeschen('m03163.ai'); loeschen('m04232.ai'); loeschen('m02318.ai')
S5 = [('n00867.ai', 0, None, 'm04835.ai', 'm02287.ai'), ('n01013.ai', 0, 455, 'm02275.ai', None), ('n00378.ai', 0, 134, 'm00371.ai', None), ('n01721.ai', 0, 238, 'm04825.ai', None), ('n01014.ai', 214, None, None, 'm04838.ai'),
      ('n02357.ai', 58, None, None, 'm04823.ai'), ('n01003.ai', 153, None, None, 'm03942.ai')]
def schwanz(n, behalten, neu):
    """Spur n: Punkte [0, behalten) unveraendert, danach neue Punkte"""
    s = S[n]; s.p = np.r_[s.p[:behalten], neu]; s.r = np.r_[s.r[:behalten], np.full(len(neu), np.nan)]; s.neu = np.r_[s.neu[:behalten], np.ones(len(neu), bool)]; assert all(x[0] < behalten for x in J[n]), n
ENDEN = {}
for n, a, b, vorm, nachm in S5:
    V = vorg(); name = 'm' + n[1:]; assert name not in S; b = b or len(S[n].p); q = linkslinie(n, a, b, V)
    if nachm:                                                   # Querlage des Folgeanfangs in den letzten 100 m treffen, letzter Punkt = Anfang der Folgespur
        s = bogen(q); d = S[nachm].p[0, :2] - q[-1, :2]; t = einheit(q[-1, :2] - q[-3, :2]); d = d - (d @ t) * t; u = np.clip((s - s[-1] + 100) / 100, 0, 1); q[:, :2] += (u * u * (3 - 2 * u))[:, None] * d
        while (S[nachm].p[0, :2] - q[-1, :2]) @ t < 1.5: q = q[:-1]
    if vorm:                                                    # Vorgaenger lief bisher auf n zu: seinen Schluss parallel fortfuehren
        X, ids, st = linie(CE[vorm][0], 0, 400., 60., V={k: [x for x in l if x[0] != vorm] for k, l in V.items()}); M = S[vorm].p; sx = bogen(X); sm, qm, _ = projektion(M, X); k = np.flatnonzero((sm > sx[st] - 260) & (qm > 3.0)); g = float(np.median(qm[k[:10]])); f_ = k[np.abs(qm[k] - g) < .08]; k = int(f_[-1]) - 2
        xs = np.arange(sm[k] + 3., sx[st] - 1.4, 3.); t = einheit(np.gradient(gauss(X, 2.)[:, :2], axis=0)); I = lambda A: np.interp(xs, sx, A); u = np.clip((xs - sm[k]) / 100, 0, 1); off = qm[k] + (LB - qm[k]) * u * u * (3 - 2 * u); nn = einheit(np.c_[I(-t[:, 1]), I(t[:, 0])]); schwanz(vorm, k + 1, np.c_[I(X[:, 0]) + nn[:, 0] * off, I(X[:, 1]) + nn[:, 1] * off, I(X[:, 2])])
    neue_spur(name, q, 'A'); REFA[name] = REFA.get(n, '')
    if vorm: CE[vorm] = (name, 0)
    if nachm: CE[name] = (nachm, 0)
    else: CE[name] = (n, b - 1); ENDEN[name] = (n, b - 1)
    log('S5 neue mittlere Spur', name, 'neben', n, '%.0f m' % bogen(q)[-1], 'aus', vorm, 'nach', nachm or 'Einordnen rechts')
querlage(('m02357', 0, -.875), ('m02357', -23, -.875), ('m04823', 22, 1.125))
def begleiter(name, von, ziel, *plan):
    """mittlere Spur mit eigenem Querplan neben der Kette von -> ziel; endet dort, wo die rechte Spur in dieselbe Querlage kommt (beide laufen monoton aufeinander zu)"""
    P, ids = kette(von[0] + '.ai', ziel[0] + '.ai'); s = bogen(P) + np.arange(len(P)) * 1e-9; q = achsabstand(P); a, b = ids.index((von[0] + '.ai', von[1])), ids.index((ziel[0] + '.ai', ziel[1])); k, sk, qk = stuetz(plan, ids, s, q); off = stufen(s, sk, qk) - q
    Q = dicht(np.c_[P, s]); T = einheit(np.gradient(gauss(Q, 4.)[:, :2], axis=0)); t = einheit(np.c_[np.interp(s, Q[:, 3], T[:, 0]), np.interp(s, Q[:, 3], T[:, 1])]); M = P.copy(); M[:, :2] += np.c_[-t[:, 1], t[:, 0]] * off[:, None]; assert name + '.ai' not in S
    neue_spur(name + '.ai', M[a:b], 'A'); REFA[name + '.ai'] = REFA.get(von[0] + '.ai', ''); CE[name + '.ai'] = (ziel[0] + '.ai', ziel[1]); ziele[CE[name + '.ai']] = name + '.ai'; FEST.add(name + '.ai')
    log('S5 mittlere Spur mit Querplan', name, '%.0f m' % bogen(M[a:b])[-1], 'nach', ziel, 'Restabstand am Ziel %.3f m' % abs(off[b]), 'neben Asphalt', int((~auf_asphalt(M[a:b], .9)).sum()))
FEST = set()
begleiter('m02318', ('n02318', 0), ('n02320', 57), ('n02318', 0, 1.125), ('n02320', 16, 1.125), ('n02320', 56, -.875), ('n02320', 68, -.875))      # v42: erst hinter dem Ende von n03779
begleiter('m01063', ('n01063', 165), ('n01063', 1844), ('n01063', 165, .875), ('n01063', 1793, .875), ('n01063', 1843, -.375), ('n01063', 1850, -.375))
begleiter('m00208', ('n00208', 1005), ('n00208', 1301), ('n00208', 1005, -.625), ('n00208', 1310, -.625))
# alle Enden von m-/l-Spuren, die auf eine Nachbarspur laufen: lange einseitige Zusammenfuehrung
for n in sorted(S, key=RANG.get):
    if S[n].kl != 'A' or n[0] == 'n' or n not in CE or n in FEST: continue
    V = vorg(); t, i = CE[n]; andere = [x for x in V.get((t, i), []) if x[0] != n and x[2] == 'ende' and S[x[0]].kl == 'A']
    if n not in ENDEN and (not andere or t[0] == n[0]): continue
    X, ids, st = linie(t, i, 420., 100., V={k: [x for x in l if x[0] != n] for k, l in V.items()}); M = S[n].p; sx = bogen(X); 
    # vorhandene kurze Ueberblendung verwerfen: Spur parallel bis zum Knoten fortfuehren, dann neu anlegen
    sm, qm, c = projektion(M, X); k = np.flatnonzero((sm > 5) & (np.abs(qm) > 2.9) & (sm < sx[st] - 2)); g = float(np.median(qm[k[-60:]])); f_ = k[np.abs(qm[k] - g) < .12]; k = int(f_[-1]) - 2; tt = einheit(np.gradient(gauss(X, 2.)[:, :2], axis=0)); xs = np.arange(sm[k] + 1., sx[min(st, len(sx) - 1)] + 2, 1.); I = lambda A: np.interp(xs, sx, A); nn = einheit(np.c_[I(-tt[:, 1]), I(tt[:, 0])])
    par = np.r_[M[max(0, k - 140):k + 1], np.c_[I(X[:, 0]) + nn[:, 0] * qm[k], I(X[:, 1]) + nn[:, 1] * qm[k], I(X[:, 2])]]; k0 = max(0, k - 140); r = anlegen(dicht(par), X, st, lsoll=140., emax=st + 2, verb=belegt(ids, ziele, n) | {len(X) - 5, len(X) - 6})
    if r is None: log('FEHLT S5 Ende', n); continue
    K_, e, kz = r; a = bogen(M); j = max(int(np.searchsorted(a, a[k0] + max(kz['join'] - 26, 4))), 1); i0 = int(np.argmin(hyp(K_[:, :2] - M[j, :2]))); rest_ = K_[i0:]; L_ = bogen(rest_); N = max(int(round(L_[-1] / 3.)), 2); tt = np.linspace(0, L_[-1], N + 1)[1:]; schwanz(n, j + 1, np.c_[tuple(np.interp(tt, L_, rest_[:, c]) for c in range(3))]); CE[n] = ids[e + 1]; ziele[ids[e + 1]] = n; BER.append((n, 'S5 ende', ids[e + 1][0], kz))

# ------------------------------------------------------------------ S3 Hoehe und Radius, S4 Tempodeckel
ohne = collections.Counter(); nurh = collections.Counter(); hub = []; s4 = []
V38P = {n: None for n in ()}
for n in sorted(S, key=RANG.get):
    s = S[n]; k = np.flatnonzero(s.neu)
    if len(k):
        ref = s.p[k, 2]; y = belag(s.p[k], ref, 1.5, .02); f = ~np.isfinite(y); y[f] = belag(s.p[k[f]], ref[f], 1.5, .4); f = np.isfinite(y); ohne[n] += int((~f).sum()); hub += list(np.abs(y[f] - ref[f])); s.p[k[f], 2] = y[f]
        if (~f).any() and f.any(): s.p[k[~f], 2] = np.interp(k[~f], k[f], y[f])
        if s.kl == 'L':                                         # Rampen: kleine Stufen zwischen Belagnetzen mildern, hoechstens 1,5 cm neben dem Belag
            a_ = bogen(s.p); w_ = np.exp(-.5 * ((a_[:, None] - a_[None]) / 2.) ** 2); g_ = (w_ @ s.p[:, 2]) / w_.sum(1); m_ = np.zeros(len(a_), bool); m_[k] = True; m_[:4] = m_[-4:] = False; s.p[m_, 2] = np.clip(g_[m_], s.p[m_, 2] - .015, s.p[m_, 2] + .015)
    a_ = np.flatnonzero(~s.neu); y = belag(s.p[a_], s.p[a_, 2], 1.5, .02); f = np.abs(y - s.p[a_, 2]) > .005; s.p[a_[f], 2] = y[f]; nurh[n] += int(f.sum())
    form = np.minimum(radius(s.p), (tempo(s.p) / 3.6) ** 2 / G_CORNER); kn_ = s.neu | ~np.isfinite(s.r); s.r = np.where(kn_, form, s.r).astype(float)
    if s.kl == 'A':
        d = np.flatnonzero((3.6 * np.sqrt(G_CORNER * s.r) < 79.5) & (form > 1.5 * s.r) & ~kn_)
        if len(d): s4.append((n, int(d[0]), int(d[-1]), len(d), round(3.6 * float(np.sqrt(G_CORNER * s.r[d].min())), 1), round(3.6 * float(np.sqrt(G_CORNER * form[d].min())), 1))); s.r[d] = form[d]; s.radneu = d
log('S3 Hoehe: neue Punkte', sum(int(s.neu.sum()) for s in S.values()), 'ohne Belag', dict(+ohne), 'Hub Median %.3f 99%% %.2f max %.2f m' % (np.median(hub), np.percentile(hub, 99), max(hub)))
log('S3 unveraenderte Punkte, nur Hoehe ueber 0,5 cm berichtigt', sum(nurh.values()), 'in', len(+nurh), 'Spuren')
log('S4 Tempodeckel ersetzt (Spur, von, bis, Punkte, km/h vorher, nachher)', s4)
langsam = [(n, int(k[0]), int(k[-1]), round(float(v_.min()))) for n in S if S[n].kl == 'A' for v_ in [3.6 * np.sqrt(G_CORNER * S[n].r)] for k in [np.flatnonzero(v_ < 79.5)] if len(k)]; log('Klasse A unter 80 km/h nach S4', langsam)

# ------------------------------------------------------------------ Schreiben
def bytes_von(n):
    s = S[n]; a = np.empty((len(s.p), 5), '<f4'); a[:, 0] = s.p[:, 0] - OX; a[:, 1] = s.p[:, 2]; a[:, 2] = OZ - s.p[:, 1]; a[:, 3] = s.r; a[:, 4] = 0
    if s.roh is not None and len(s.roh) == len(s.p): a[~s.neu, 4] = s.roh[~s.neu, 4]
    assert np.isfinite(a).all(), n; return struct.pack('<ii', -1, len(a)) + a.tobytes()
def yaml(blink=False):
    y = [kopf.replace('Version: 38', 'Version: 42') + 'Splines:']; assert 'Version: 42' in y[0]
    for n in ORD:
        y.append('- Name: ' + n)
        if n in CE:
            y.append('  ConnectEnd: %s@%d' % CE[n])
            if blink and n in BLINK_E: y += ['  IndicateEnd: ' + BLINK_E[n], '  IndicateEndDistancePre: 120', '  IndicateEndDistancePost: 10']
        if J[n]:
            y.append('  Junctions:')
            for a, e, i, pr in sorted(J[n]):
                y += ['  - Start: %d' % a, '    End: %s@%d' % (e, i), '    Probability: %s' % ('%.2f' % pr)]
                if blink and (n, a) in BLINK_J: y += ['    IndicateWhenTaken: ' + BLINK_J[(n, a)], '    IndicateDistancePre: 180', '    IndicateDistancePost: 40']
    return '\n'.join(y) + '\n'
alt_ = [i.filename for i in info if i.filename in S]; ORD = alt_ + [n for n in S if n not in set(alt_)]
def schreiben(pfad, blink=False):
    with zipfile.ZipFile(pfad, 'w', zipfile.ZIP_DEFLATED) as zf:
        for n in ORD: zf.writestr(zipfile.ZipInfo(n, (2026, 12, 27, 12, 0, 0)), bytes_von(n), zipfile.ZIP_DEFLATED)
        zf.writestr(zipfile.ZipInfo('config.yml', (2026, 12, 27, 12, 0, 0)), yaml(blink), zipfile.ZIP_DEFLATED)
# Zielpunkt je Verbindung einmalig? Startpunkt einmalig?
zp = collections.Counter([CE[n] for n in S if n in CE] + [(x[1], x[2]) for n in S for x in J[n]]); sp = collections.Counter([(n, len(S[n].p) - 1) for n in S if n in CE] + [(n, x[0]) for n in S for x in J[n]])
log('Zielpunkte mehrfach', {k: v_ for k, v_ in zp.items() if v_ > 1}, 'Startpunkte mehrfach', {k: v_ for k, v_ in sp.items() if v_ > 1})
# S8 Blinker: Feldnamen laut AssettoServer 563a17ff, Server/Ai/Configuration/SplineConfiguration.cs und JunctionRecord.cs
BLINK_E = {}; BLINK_J = {}
def seite_von(p, X): s_, q, c = projektion(p, X); k = np.flatnonzero((np.abs(q) > .8) & (np.abs(q) < 14)); return 0 if not len(k) else float(np.sign(np.median(q[k])))
V = vorg()
for n in S:
    if n in CE and zp[CE[n]] == 1:
        t, i = CE[n]; andere = i > 0 or any(x[0] != n for x in V.get((t, i), []))
        if andere:
            X, ids, st = linie(t, i, 300., 60., V={k: [x for x in l if x[0] != n] for k, l in V.items()}); q = seite_von(S[n].p[-60:], X)
            if q: BLINK_E[n] = 'Left' if q < 0 else 'Right'
    for x in J[n]:
        if zp[(x[1], x[2])] == 1:
            X, ids, st = linie(n, x[0], 60., 300., V); q = seite_von(S[x[1]].p[:60], X)
            if q: BLINK_J[(n, x[0])] = 'Right' if q < 0 else 'Left'
log('S8 blinkfaehig: Enden', collections.Counter(BLINK_E.values()), 'Abzweige', collections.Counter(BLINK_J.values()))
schreiben(aus)
if BLINKER: schreiben(str(aus).replace('.aip', '_blinker.aip'), True)
km = collections.Counter()
for n in S: km[(S[n].kl, REFA.get(n, '') if S[n].kl == 'A' else '')] += bogen(S[n].p)[-1] / 1000
log('Spuren', len(S), collections.Counter(s.kl for s in S.values()), 'km', {' '.join(k).strip(): round(v_, 1) for k, v_ in sorted(km.items())})
json.dump(dict(klasse={n: S[n].kl for n in ORD}, ref={n: REFA.get(n, '') for n in ORD}, herkunft={n: S[n].herkunft for n in ORD}, neu={n: np.flatnonzero(S[n].neu).tolist() if S[n].roh is not None or S[n].kl == 'A' else 'alle' for n in ORD}, uebergaenge=[[b[0], b[1], b[2], {k: float(x) for k, x in b[3].items()}] for b in BER], stichstrecken=stich, protokoll=LOG), open(HIER / 'ki42.json', 'w'), indent=0)
