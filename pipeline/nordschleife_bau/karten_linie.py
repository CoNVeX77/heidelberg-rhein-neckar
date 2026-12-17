"""Nordschleife für Karten und Navi: Runde und Zufahrt mit Höhe und Abschnittsnamen -> karte/karten_linie.npz
In build/nordschleife nach bau_ns.py karte laufen lassen. Koordinaten = Karte (UTM E, N, Höhe NHN wie im Spiel)."""
import numpy as np
from scipy.spatial import cKDTree
import ring
import verbindung as VB
O = np.array([355000., 5580000.])
g = np.load('geo.npz'); P = g['P'][::10] + O; z = g['z'][::10].mean(1) - 100
roh, wege = ring.roh()                                  # OSM-Punkte + Weg je Kante (echte Lage)
pk, nk = [], []
for a, b, w in zip(roh, roh[1:], wege):
    m = max(2, int(np.hypot(*(b - a)) // 2))
    pk.append(a + (b - a) * ((np.arange(m) + .5) / m)[:, None]); nk += [w['tags'].get('name', '')] * m
d, i = cKDTree(np.vstack(pk)).query(P)
name = np.array(['Nordschleife' if nk[q] in ('', 'Nürburgring Nordschleife') else 'Nordschleife ' + nk[q] for q in i])
R = np.c_[VB.w(P), z]; Z = np.c_[VB.P, VB.Z][::10]
if np.hypot(*(Z[-1, :2] - VB.P[-1]))>.01: Z = np.r_[Z, np.c_[VB.P, VB.Z][-1:]]
alt = np.load('karte/linie.npz')
assert np.abs(alt['runde'] - R[:, :2]).max() < .01 and np.abs(alt['zufahrt'] - Z[:len(alt['zufahrt']), :2]).max() < .01
np.savez('karte/karten_linie.npz', runde=R, zufahrt=Z, name=name)
ab = [(str(name[0]), 0)] + [(str(b), k + 1) for k, (a, b) in enumerate(zip(name, name[1:])) if a != b]
print('OSM-Abstand max %.1f m' % d.max(), 'Höhe Runde', R[:, 2].min().round(1), R[:, 2].max().round(1), 'Zufahrt', Z[[0, -1], 2].round(1)); print(len(ab), ab)
