"""Abnahme der Uebergaenge einer .aip.
Massstab: Ein Spurwechsel laeuft sauber zu einer Seite, ohne Ausschlag zur Gegenseite.
Je Verbindung Quelle S (bis Abzweigpunkt bzw. Ende) -> Ziel T@i:
  luecke   Abstand S-Ende -> T-Anfang (m), davon quer zur Zielrichtung
  knick    Richtungssprung am Uebergang (Grad, Richtungen je ueber 10 m gemittelt)
  Einfaedeln (T hat eine andere, durchgehende Vorgaengerspur P): Querabstand q der letzten 250 m von S zur Linie P+T.
  Ausfaedeln (Abzweig von S, S laeuft weiter): Querabstand q der ersten 250 m von T zur Linie S.
     gegen   groesster Ausschlag auf die FALSCHE Seite der Bezugslinie (m)          -> „nach links ausschlagen“
     beule   groesste Ruecknahme des Annaeherns/Entfernens (nicht monoton) (m)
  schwung  Naht durchgehender Spuren (Art 'folge', Ziel Punkt 0; seit v41): Hin-und-zurueck-Bewegung des Querabstands zur Strassenachse
           (OSM, netz/strassen.pkl) auf 100 m vor bis 100 m nach der Naht; monoton laufender Querabstand gibt 0 (m). Ohne Achse: drei Kruemmungslappen der Spur selbst.
  zucken   groesste Richtungsaenderung zwischen zwei Punkten im Bereich 150 m vor bis 150 m nach dem Uebergang (Grad)
  python3 -B abnahme.py DATEI.aip [aus.csv]      |      python3 -B abnahme.py selbsttest"""
import sys, re, zipfile, numpy as np
GRENZE = dict(luecke_quer=0.5, laengs_fehl=1.5, knick=3.0, gegen=0.30, beule=0.30, zucken=1.5, schwung=0.30)
NAH = 12.      # nur der Teil der Spur, der naeher als NAH an der Bezugslinie liegt, zaehlt als Wechselzone

def bogen(p): return np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
def quer(p, L):
    """vorzeichenbehafteter Abstand der Punkte p zur Linie L (+ = links in Laufrichtung von L) und Station auf L"""
    a, b = L[:-1, :2], L[1:, :2]; d = b - a; l2 = (d ** 2).sum(1); l2[l2 == 0] = 1e-12; s0 = bogen(L)[:-1]
    q = np.zeros(len(p)); st = np.zeros(len(p))
    for k, x in enumerate(p[:, :2]):
        t = np.clip(((x - a) * d).sum(1) / l2, 0, 1); f = a + t[:, None] * d; e = np.hypot(*(x - f).T); j = int(np.argmin(e))
        q[k] = e[j] * np.sign(d[j, 0] * (x[1] - a[j, 1]) - d[j, 1] * (x[0] - a[j, 0]) or 1.); st[k] = s0[j] + t[j] * np.sqrt(l2[j])
    return q, st
def richtung(p, vorn, m=10.):
    s = bogen(p); k = (s <= m) if vorn else (s >= s[-1] - m)
    if k.sum() < 2: k = np.zeros(len(p), bool); k[:2 if vorn else -2] = True; k[-2:] |= not vorn
    q = p[k]; v = q[-1, :2] - q[0, :2]; return v / max(np.hypot(*v), 1e-9)
def monoton(q, annaehern):
    """q = Querabstand entlang der Fahrt. Einfaedeln: |q| soll fallen; Ausfaedeln: steigen. -> (gegen, beule)"""
    if len(q) < 3: return 0., 0.
    seite = np.sign(q[np.argmax(np.abs(q))]) or 1.; x = q * seite          # x >= 0 auf der richtigen Seite
    gegen = float(max(0., -x.min()))
    y = x if annaehern else x[::-1]                                         # y soll monoton fallen
    beule = float(max(0., (y - np.minimum.accumulate(y)).max()))
    return gegen, beule
# ---------------------------------------------------------------- Naehte durchgehender Spuren
def kette_m(p, ds=1.):
    p = p[np.r_[True, np.hypot(*np.diff(p[:, :2], axis=0).T) > 1e-3]]; s = bogen(p); u = np.arange(0, s[-1], ds); return np.c_[np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])]
def glaetten(x, sig=3.):
    r = int(4 * sig); g = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); g /= g.sum(); return np.convolve(np.pad(x, r, mode='edge'), g, 'valid')
def hin_und_zurueck(q):
    """groesste Bewegung, die wieder zurueckgenommen wird (m): je Punkt min(Weg seit dem Tiefpunkt davor, Weg zum Tiefpunkt danach), beide Seiten"""
    if len(q) < 5: return 0.
    v = lambda y: np.minimum(y - np.minimum.accumulate(y), y - np.minimum.accumulate(y[::-1])[::-1]).max(); return float(max(v(q), v(-q)))
def achsen_laden(hw):
    """gerichtete OSM-Wege in AC-Koordinaten (x, z): Segmente (n, 2, 2)"""
    import pickle; from pathlib import Path
    f = Path(__file__).resolve().parent / 'netz/strassen.pkl'; X = [(r['xy'][::-1] if r['ein'] == '-1' else r['xy']) for r in pickle.load(open(f, 'rb')) if r['hw'] in hw]
    sg = np.concatenate([np.stack([x[:-1], x[1:]], 1) for x in X]); return np.stack([sg[..., 0] - 476000, 5469000 - sg[..., 1]], -1)
def achsabstand(w, sg, weit=16.):
    """Querabstand je Punkt der 1-m-Kette w zur naechsten gleichgerichteten Achse, nan ohne Achse"""
    c = w.mean(0); h = np.abs(w - c).max() + 30; lo, hi = sg.min(1), sg.max(1); g = sg[((lo < c + h) & (hi > c - h)).all(1)]; q = np.full(len(w), np.nan)
    if not len(g): return q
    d = g[:, 1] - g[:, 0]; l2 = np.maximum((d ** 2).sum(1), 1e-9); e = d / np.sqrt(l2)[:, None]; t = np.gradient(w, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    v = w[:, None] - g[None, :, 0]; u = np.clip((v * d).sum(2) / l2, 0, 1); f = v - u[..., None] * d; a = np.hypot(f[..., 0], f[..., 1]); a = np.where(t @ e.T > .9, a, 1e6); j = a.argmin(1); k = np.arange(len(w)); ok = a[k, j] < weit
    q[ok] = (a[k, j] * np.sign(e[j, 0] * v[k, j, 1] - e[j, 1] * v[k, j, 0]))[ok]; return q
def schwung(w, sg=None):
    """w: 1-m-Kette ueber die Naht. -> (Ausschlag m, Bezug); Wechsel der Achse (Sprung ueber 0,3 m je Meter) herausgerechnet"""
    if len(w) < 40: return 0., 'kurz'
    q = achsabstand(w, sg) if sg is not None else np.full(len(w), np.nan); f = np.isfinite(q)
    if f.mean() > .95:
        q = np.interp(np.arange(len(q)), np.flatnonzero(f), q[f]); d = np.diff(q); d[np.abs(d) > .3] = 0; return hin_und_zurueck(glaetten(np.r_[0, np.cumsum(d)])), 'achse'
    # ohne durchgehende Achse (Spur wird Rampe oder umgekehrt): drei aufeinanderfolgende Kruemmungslappen +,-,+ der Spur selbst = hin und zurueck; ein Versatz hat nur zwei
    return lappen(w), 'eigene Linie'
def lappen(w):
    """Seitenweg (m) des groessten Schlenkers aus drei Kruemmungslappen, Kruemmung gegen die Gerade zwischen Anfangs- und Endkruemmung"""
    k = np.gradient(glaetten(np.unwrap(np.arctan2(*np.gradient(w, axis=0).T[::-1])), 4.)); k = glaetten(k[8:-8]); k = k - np.linspace(np.median(k[:15]), np.median(k[-15:]), len(k)); z = np.flatnonzero(np.diff(np.sign(k))); g = np.r_[0, z + 1, len(k)]; l = [float(k[a:b].sum()) for a, b in zip(g[:-1], g[1:])]; aus = 0.
    for i in range(1, len(l) - 1): aus = max(aus, min(abs(l[i - 1]), abs(l[i]) / 2, abs(l[i + 1])) * (g[i + 1] - g[i]) / 2)
    return float(aus)
def messen(S, T, P=None, Sweiter=None):
    """S: Quelle bis zum Uebergang, T: Ziel ab Uebergang, P: durchgehender Vorgaenger von T (Einfaedeln), Sweiter: S hinter dem Abzweig"""
    rs, rt = richtung(S, False), richtung(T, True); v = T[0, :2] - S[-1, :2]
    pa = float(np.median(np.hypot(*np.diff(T[:12, :2], axis=0).T))); la = float(rt @ v)
    r = dict(luecke=float(np.hypot(*v)), luecke_quer=float(abs(rt[0] * v[1] - rt[1] * v[0])), laengs=la, laengs_fehl=float(max(-la, la - 1.5 * pa, 0.)),
             knick=float(abs(np.degrees(np.arctan2(rs[0] * rt[1] - rs[1] * rt[0], rs @ rt)))), gegen=0., beule=0., schwung=0., bezug='', art='folge')
    sS, sT = bogen(S), bogen(T); a = S[sS >= sS[-1] - 150.]; b = T[sT <= 150.]; w = np.vstack([a, b])[:, :2]; d = np.diff(w, axis=0); d = d[np.hypot(*d.T) > .5]
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); r['zucken'] = float(np.degrees(np.abs(np.diff(h))).max()) if len(h) > 1 else 0.
    if P is not None and len(P) > 2:
        sP = bogen(P); L = np.vstack([P[sP >= sP[-1] - 400.], T[sT <= 150.]]); q, _ = quer(S[sS >= sS[-1] - 250.], L); f = np.flatnonzero(np.abs(q) > NAH); q = q[f[-1] + 1:] if len(f) else q
        r['gegen'], r['beule'] = monoton(q, True); r['art'] = 'einfaedeln'; r['quer_anfang'] = float(q[0]) if len(q) else 0.
    elif Sweiter is not None and len(Sweiter) > 2:
        sw = bogen(Sweiter); L = np.vstack([S[sS >= sS[-1] - 100.], Sweiter[sw <= 400.]]); q, _ = quer(T[sT <= 250.], L); f = np.flatnonzero(np.abs(q) > NAH); q = q[: f[0]] if len(f) else q
        r['gegen'], r['beule'] = monoton(q, False); r['art'] = 'ausfaedeln'; r['quer_ende'] = float(q[-1]) if len(q) else 0.
    return r

def netz(datei):
    z = zipfile.ZipFile(datei); t = z.read('config.yml').decode(); G = {}; V = []
    for n in z.namelist():
        if n.endswith('.ai'):
            a = np.frombuffer(z.read(n), '<f4', offset=8).reshape(-1, 5); G[n] = np.c_[a[:, 0].astype(float), a[:, 2].astype(float), a[:, 1].astype(float)]
    for b in re.split(r'(?m)^(?=- Name: )', t.split('Splines:\n')[1]):
        if not b: continue
        n = re.match(r'- Name: (\S+)', b).group(1); c = re.search(r'(?m)^  ConnectEnd: (\S+)@(\d+)', b)
        if c: V.append((n, len(G[n]) - 1, c.group(1), int(c.group(2)), 'ende'))
        for a, e, i in re.findall(r'  - Start: (\d+)\n    End: (\S+)@(\d+)', b): V.append((n, int(a), e, int(i), 'abzweig'))
    return G, V
def alle(datei):
    G, V = netz(datei); vor = {}; BAB = achsen_laden(('motorway',))
    for n, a, e, i, art in V: vor.setdefault((e, i), []).append((n, a, art))
    ce = {n: (e, i) for n, a, e, i, art in V if art == 'ende'}
    def zurueck(n, i, m):                                                     # Weg rueckwaerts ueber den glattesten Vorgaenger auf Punkt 0
        p = G[n][:i + 1]; weg = {n}
        while bogen(p)[-1] < m:
            c = [(x, b) for x, b, y in vor.get((n, 0), []) if y == 'ende' and x not in weg and len(G[x]) > 3]
            if not c: break
            x, b = min(c, key=lambda c: (c[0][0] != n[0], messen(G[c[0]][: c[1] + 1], G[n])['knick'])); weg.add(x); p = np.vstack([G[x][: b + 1], p]); n = x
        s = bogen(p); return p[s >= s[-1] - m]
    def weiter(n, i, m):
        p = G[n][i:]; weg = {n}
        while bogen(p)[-1] < m and n in ce and ce[n][0] not in weg: n, i = ce[n]; weg.add(n); p = np.vstack([p, G[n][i:]])
        return p[bogen(p) <= m]
    aus = []
    for n, a, e, i, art in V:
        S = G[n][: a + 1]; T = G[e][i:]
        if len(S) < 3 or len(T) < 3: aus.append(dict(quelle=n, start=a, ziel=e, art0=art, fehler='zu kurz')); continue
        P = None; Sw = None
        if art == 'abzweig': Sw = np.vstack([G[n][a:]] + ([G[ce[n][0]][ce[n][1]:]] if n in ce else []))
        else:
            and_ = [(m, b) for m, b, _ in vor[(e, i)] if m != n and len(G[m][: b + 1]) > 2]
            if and_:      # durchgehender Vorgaenger = kleinster Knick + Luecke; ist S selbst der glattere, bleibt es bei 'folge'
                def guete(m, b):
                    x = messen(G[m][: b + 1], T); return x['knick'] + 10 * x['luecke']
                m, b = min(and_, key=lambda mb: guete(*mb)); x = messen(S, T)
                if guete(m, b) < x['knick'] + 10 * x['luecke']: P = G[m][: b + 1]
        r = messen(S, T, P, Sw); 
        if art == 'ende' and i == 0:                                          # auch wenn eine zweite Spur auf denselben Punkt laeuft (Art 'einfaedeln')
            w = kette_m(np.vstack([zurueck(n, a, 100.), weiter(e, i, 100.)])); r['schwung'], r['bezug'] = schwung(w, BAB)
            if r['art'] != 'folge' and r['bezug'] != 'achse': r['schwung'], r['bezug'] = 0., ''    # Rampe von aussen: gegen/beule gelten
        r.update(quelle=n, start=a, ziel=e, art0=art, E=float(S[-1, 0] + 476000), N=float(5469000 - S[-1, 1])); aus.append(r)
    return aus

def selbsttest():
    s = np.arange(0, 800., 3.); R = 450.                                   # Hauptspur im Bogen R = 450 m
    haupt = np.c_[R * np.sin(s / R), R * (1 - np.cos(s / R)), 0 * s]; nrm = np.c_[-np.sin(s / R), np.cos(s / R)]
    def spur(off): return np.c_[haupt[:, :2] + nrm * off[:, None], 0 * s]
    k = s <= 400; P, T = haupt[k], haupt[~k]; u = np.clip((s[k] - 250) / 150, 0, 1)
    sauber = spur(-3.5 * (1 - (u * u * (3 - 2 * u))) + 0 * s[k] if False else np.r_[-3.5 * (1 - (u * u * (3 - 2 * u))), np.zeros((~k).sum())])[k]
    aus = np.where(u < .5, -3.5 + 4.3 * np.sin(np.pi * u), -3.5 + 4.3 - (0.8) * (u - .5) * 2 - 0)        # schlaegt ueber die Zielspur (+0,8 m) und kommt zurueck
    schlecht = spur(np.r_[aus, np.zeros((~k).sum())])[k]
    weg = spur(np.r_[np.where(u < .3, -3.5 - 1.2 * np.sin(np.pi * u / .3), -3.5 * (1 - (u - .3) / .7)), np.zeros((~k).sum())])[k]    # erst 1,2 m WEG von der Zielspur, dann hin
    a, b, c = messen(sauber, T, P), messen(schlecht, T, P), messen(weg, T, P)
    for n, r in (('sauber', a), ('ueberschwingen', b), ('erst weg', c)): print(n, {k: round(v, 2) for k, v in r.items() if not isinstance(v, str)})
    assert a['gegen'] < .05 and a['beule'] < .05 and a['luecke_quer'] < .1 and a['laengs_fehl'] == 0 and a['knick'] < 2, a
    assert .6 < b['gegen'] < 1.0, b
    assert c['gegen'] < .05 and 1.0 < c['beule'] < 1.4, c
    ab = spur(np.r_[np.zeros(k.sum()), -3.5 * np.clip((s[~k] - 400) / 150, 0, 1) ** 2])[~k]; d = messen(P, ab, None, T); print('ausfaedeln sauber', {k: round(v, 2) for k, v in d.items() if not isinstance(v, str)})
    assert d['art'] == 'ausfaedeln' and d['gegen'] < .05 and d['beule'] < .05, d
    ab2 = spur(np.r_[np.zeros(k.sum()), np.where(s[~k] < 460, 1.0 * np.sin(np.pi * (s[~k] - 400) / 60), -3.5 * np.clip((s[~k] - 460) / 120, 0, 1))])[~k]; e = messen(P, ab2, None, T); print('ausfaedeln erst links', {k: round(v, 2) for k, v in e.items() if not isinstance(v, str)})
    assert .8 < e['gegen'] < 1.1, e
    # Naehte durchgehender Spuren: Achse = Bogen R = 450 m, Spur daneben
    ax = np.stack([haupt[:-1, :2], haupt[1:, :2]], 1); mm = np.arange(300., 500.); kr = np.c_[R * np.sin(mm / R), R * (1 - np.cos(mm / R))]; nn = np.c_[-np.sin(mm / R), np.cos(mm / R)]
    hut = lambda a, b: a * np.where(np.abs(mm - 400) < b, .5 + .5 * np.cos(np.pi * (mm - 400) / b), 0); w3 = np.clip((mm - 330) / 140, 0, 1); w3 = w3 * w3 * (3 - 2 * w3)
    for nme, off, u_, o_ in (('Naht sauber', 0 * mm - 2.6, 0, .05), ('Naht Versatz 1,75 m monoton', -2.6 + 1.75 * w3, 0, .05), ('Naht Spurwechsel 3,75 m monoton', -3.75 * w3, 0, .05), ('Naht Ausschlag 3,75 m', -2.6 + hut(3.75, 80), 3.5, 3.8), ('Naht Ausschlag 3,75 m mit Versatz', -2.6 + 1.75 * w3 + hut(3.75, 80), 2., 3.8), ('Naht Ausschlag 0,4 m rechts', -2.6 - hut(.4, 80), .33, .42), ('Naht Ausschlag 0,2 m', -2.6 + hut(.2, 80), .1, .25)):
        x = kr + nn * off[:, None]; v = schwung(x, ax); k_ = schwung(x); print(nme, v[1], round(v[0], 2), '| ohne Achse', round(k_[0], 2)); assert v[1] == 'achse' and u_ <= v[0] <= o_, (nme, v)
        if 'Ausschlag 3,75' in nme: assert k_[0] > .6, k_
        if 'monoton' in nme or 'sauber' in nme: assert k_[0] < .1, k_
    print('Selbsttest bestanden')
if __name__ == '__main__':
    if sys.argv[1] == 'selbsttest': selbsttest(); sys.exit()
    A = alle(sys.argv[1]); ok = [r for r in A if 'fehler' not in r]
    print(len(A), 'Verbindungen,', len(A) - len(ok), 'zu kurz;', {a: sum(r['art'] == a for r in ok) for a in ('folge', 'einfaedeln', 'ausfaedeln')})
    schlecht = set()
    for k, g in GRENZE.items():
        m = [r for r in ok if r[k] > g]; schlecht |= {(r['quelle'], r['start'], r['ziel']) for r in m}
        print('  %-7s ueber %.2f: %3d   groesste: %s' % (k, g, len(m), ', '.join('%.2f %s->%s' % (r[k], r['quelle'][:6], r['ziel'][:6]) for r in sorted(m, key=lambda r: -r[k])[:4])))
    print('  Naehte durchgehender Spuren, Bezug', {b: sum(r['bezug'] == b for r in ok) for b in ('achse', 'eigene Linie', 'kurz')})
    print('Verbindungen mit mindestens einem Verstoss:', len(schlecht), 'von', len(ok))
    if len(sys.argv) > 2:
        import csv; sp = 'quelle start ziel art0 art luecke luecke_quer laengs laengs_fehl knick gegen beule zucken schwung bezug E N'.split()
        w = csv.writer(open(sys.argv[2], 'w', newline='')); w.writerow(sp); w.writerows([[('%.3f' % r[c] if isinstance(r.get(c), float) else r.get(c, '')) for c in sp] for r in ok])
