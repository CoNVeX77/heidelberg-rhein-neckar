"""Verkehrsnetz v39 = v38, nur Autobahn.
  python3 -B ki39.py V38.aip AUS.aip
Bleiben: Spuren auf OSM highway=motorway (A) und motorway_link (L), soweit ein L vorwaerts wieder auf eine bleibende Spur fuehrt
(Auffahrten und Rampen in Autobahnkreuzen bleiben, Abfahrten ins uebrige Netz fallen weg). Spurpunkte unveraendert (bytegleich),
in config.yml nur Version und gestrichene Verbindungen."""
import sys, re, zipfile, json, collections
import numpy as np, shapely
sys.dont_write_bytecode = True; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from roads import load_roads
from ai_network import NET_HW
OX, OZ = 476000., 5469000.
ein, aus = sys.argv[1:3]
z = zipfile.ZipFile(ein); info = z.infolist(); D = {i.filename: z.read(i) for i in info}
R = [r for r in load_roads() if r['hw'] in NET_HW or r['hw'] in ('service', 'living_street')]
tree = shapely.STRtree([r['line'] for r in R]); HW = np.array([r['hw'] for r in R]); REF = np.array([r['ref'] or '' for r in R])
def pts(n):
    P = np.frombuffer(D[n], '<f4', offset=8).reshape(-1, 5); return np.c_[P[:, 0].astype(float) + OX, OZ - P[:, 2].astype(float)]
KL = {}; INFO = {}
for n in sorted(D):
    if not n.endswith('.ai'): continue
    p = pts(n); p = p[np.isfinite(p).all(1)]; q = p[:: max(1, len(p) // 60)]
    j = tree.nearest(shapely.points(q)); d = shapely.distance(shapely.points(q), tree.geometries[j]); h = HW[j]
    a = np.mean((h == 'motorway') & (d < 14)); l = np.mean((h == 'motorway_link') & (d < 10))
    KL[n] = 'A' if a >= .6 else 'L' if a + l >= .6 else '-'
    ln = float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.
    INFO[n] = dict(a=round(float(a), 2), l=round(float(l), 2), km=ln / 1000, ref=collections.Counter(REF[j][h == 'motorway']).most_common(1)[0][0] if (h == 'motorway').any() else '',
                   ende=[round(float(p[-1, 0]), 1), round(float(p[-1, 1]), 1)], anfang=[round(float(p[0, 0]), 1), round(float(p[0, 1]), 1)], dmax=round(float(d.max()), 1))
# config.yml in Bloecke je Spur
t = D['config.yml'].decode(); kopf, rest = t.split('Splines:\n'); bl = re.split(r'(?m)^(?=- Name: )', rest); bl = [b for b in bl if b]
def lesen(b):
    name = re.match(r'- Name: (\S+)', b).group(1); ce = re.search(r'(?m)^  ConnectEnd: (\S+)@(\d+)', b)
    js = re.findall(r'  - Start: (\d+)\n    End: (\S+)@(\d+)\n    Probability: (\S+)\n', b); return name, ce, js
S = {}
for b in bl:
    n, ce, js = lesen(b); S[n] = (ce.group(1) if ce else None, [(int(a), e, pr) for a, e, _, pr in js])
assert set(S) == {n for n in D if n.endswith('.ai')}, 'Spuren in config und Archiv verschieden'
K = {n for n in S if KL[n] != '-'}; runden = 0
while True:
    weg = {n for n in K if KL[n] == 'L' and not ({S[n][0]} | {e for _, e, _ in S[n][1]}) & K}
    if not weg: break
    K -= weg; runden += 1
vor = collections.defaultdict(set)
for n in K:
    for e in [S[n][0]] + [e for _, e, _ in S[n][1]]:
        if e in K: vor[e].add(n)
yaml = [kopf.replace('Version: 38', 'Version: 39') + 'Splines:']; assert 'Version: 39' in yaml[0]
gestr = collections.Counter(); sack = []
for b in bl:
    n, ce, js = lesen(b)
    if n not in K: continue
    yaml.append('- Name: ' + n)
    c, J = S[n]; J = [x for x in J if x[1] in K]; gestr['abzweig'] += len(S[n][1]) - len(J)
    if c in K: yaml.append('  ConnectEnd: %s@0' % c)
    else:
        gestr['ende'] += c is not None
        if J and KL[n] == 'L': J = J[:-1] + [(J[-1][0], J[-1][1], '1')]      # Rampe ohne Fortsetzung: letzter bleibender Abzweig wird Pflicht
        sack.append(dict(spur=n, klasse=KL[n], hatte=c, abzweige=len(J), **{k: INFO[n][k] for k in ('ref', 'ende')}))
    if J:
        yaml.append('  Junctions:')
        for a, e, pr in J: yaml += ['  - Start: %d' % a, '    End: %s@0' % e, '    Probability: %s' % pr]
neu = '\n'.join(yaml) + '\n'
with zipfile.ZipFile(aus, 'w') as zf:
    for i in info:
        if i.filename == 'config.yml': zf.writestr(i, neu)
        elif i.filename in K: zf.writestr(i, D[i.filename])
km = collections.Counter(); kmk = collections.Counter()
for n in S: km[KL[n]] += INFO[n]['km']
for n in K: kmk[KL[n]] += INFO[n]['km']
kr = collections.Counter()
for n in K:
    if KL[n] == 'A': kr[INFO[n]['ref']] += INFO[n]['km']
print('Spuren v38', len(S), 'Klassen', dict(collections.Counter(KL.values())), 'km', {k: round(v) for k, v in km.items()})
print('bleiben', len(K), dict(collections.Counter(KL[n] for n in K)), 'km', {k: round(v, 1) for k, v in kmk.items()}, 'Rampen-Runden', runden)
print('Autobahn-km je Nummer', {k: round(v, 1) for k, v in kr.most_common()})
print('gestrichen', dict(gestr), 'Enden ohne Fortsetzung', len(sack), 'davon A', sum(s['klasse'] == 'A' for s in sack), 'ohne Vorgaenger', sum(1 for n in K if not vor[n]))
json.dump(dict(klasse=KL, info=INFO, bleibt=sorted(K), enden=sack, ohne_vor=sorted(n for n in K if not vor[n])), open('ki39.json', 'w'), indent=0)
