"""Prüfungen der Bandbrückenstufe an einem kleinen künstlichen Block, ohne Kartendateien."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import hd_bandbruecke as b
import kn5
import kn5_read


def punkt(name, dy=0., neben=0.):
    s, q = b.ECKEN[name[0]]
    s, q = s + neben, q + neben / 2
    x, z = b.WEST + b.LAENGS * s + b.QUER * q
    return [x, b.FEST[name[1]] + dy, z]


def dreieck(t, dy=0.):
    """Splitter: Der zweite Punkt an derselben Ecke liegt wie im Block 2 mm daneben"""
    n = t.split()
    return [punkt(x, dy, .002 if x[0] in [y[0] for y in n[:i]] and set("".join(n)) <= set("c0123e") else 0) for i, x in enumerate(n)]


def klotz(dachname="roof_ziegel_grau_x", mischen=0, weg=None, dy=0., teilen=False, fremd=()):
    """Bandbrücke wie im fertigen Block: 14 Wand- und 7 Dachdreiecke mit eigenen Ecken, dazu Nachbarn und Kollision"""
    richtung = {"b0 a0 a2": "-s", "b0 a2 b2": "-s", "d2 c2 c1": "s", "d2 c1 d1": "s", "b0 b2 d2": "q", "d1 d0 b0": "q", "d2 d1 b0": "q"}
    achse = {"s": [b.LAENGS[0], 0, b.LAENGS[1]], "-s": [-b.LAENGS[0], 0, -b.LAENGS[1]], "q": [b.QUER[0], 0, b.QUER[1]],
             "-q": [-b.QUER[0], 0, -b.QUER[1]]}
    waende = [t for t in (*b.WAENDE, *b.PLATZ, *b.BLEIBT) if t != weg]
    k = kn5.KN5()
    for m in ("wand", "dach", "boden"):
        k.add_material(m)

    def netz(name, mat, dreiecke, normalen):
        p, n, uv = [], [], []
        for t, r in zip(dreiecke, normalen):
            t = np.array(t, float)
            if np.cross(t[1] - t[0], t[2] - t[0]) @ np.array(r, float) < 0:
                t = t[::-1]
            p += t.tolist()
            n += [r] * 3
            uv += [[x / 5, .3 - (y - b.FEST["0"]) / 5] for x, y, _ in t]
        i = np.arange(len(p)).reshape(-1, 3)
        if teilen and name.startswith("walls_"):
            i = np.vstack([i, i[:1]])
        k.add_mesh(name, np.array(p, np.float32), i, mat, normals=np.array(n, np.float32), uv=np.array(uv, np.float32))

    w = [dreieck(t, dy) for t in waende]
    r = [achse[richtung.get(t, "-q")] for t in waende]
    # Nachbarwände: gleicher Grundriss mit anderer Höhe, gleiche Höhen neben dem Grundriss
    hoch = np.array(w[0])
    hoch[2, 1] = 61.49
    daneben = np.array(w[0]) + [40, 0, 40]
    w, r = w + [hoch.tolist(), daneben.tolist(), *fremd], r + [r[0], r[0]] + [r[0]] * len(fremd)
    o = np.random.default_rng(mischen).permutation(len(w)) if mischen else range(len(w))
    netz("walls_block_x_industrial_6_c0", "wand", [w[j] for j in o], [r[j] for j in o])
    d = [dreieck(t, dy) for t in b.DACH]
    netz(dachname, "dach", d[:-1], [[0, 1, 0]] * 6)
    netz("roof_flach_grau_x", "dach", d[-1:], [[0, 1, 0]])
    boden = [[[-11900, 6, -7650], [-11800, 6, -7650], [-11900, 6, -7600]]]
    for n in ("1WALL_x", "1ROAD_x", "1GRASS_x", "bridge_x"):
        netz(n, "boden", boden, [[0, 1, 0]])
    return k


class Bandbruecke(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dst, self.ziel = Path(t.name) / "karte", Path(t.name) / "ziel"
        self.dst.mkdir()

    def lauf(self, **kw):
        klotz(**kw).write(self.dst / b.BLOCK)
        self.assertEqual(b.anwenden(self.dst, self.ziel), [b.BLOCK])
        return [kn5_read.read(o / b.BLOCK)[2] for o in (self.dst, self.ziel)]

    def abbruch(self, **kw):
        klotz(**kw).write(self.dst / b.BLOCK)
        with self.assertRaises(ValueError):
            b.anwenden(self.dst, self.ziel)
        self.assertFalse((self.ziel / b.BLOCK).exists())

    def test_nur_sechzig_ecken(self):
        alt, neu = self.lauf()
        self.assertEqual((self.dst / b.BLOCK).stat().st_size, (self.ziel / b.BLOCK).stat().st_size)
        self.assertEqual([m["name"] for m in alt], [m["name"] for m in neu])
        zahl = {}
        for x, y in zip(alt, neu):
            self.assertTrue(np.array_equal(x["i"], y["i"]))
            zahl[x["name"]] = int((x["v"] != y["v"]).any(1).sum())
        self.assertEqual(zahl, {"walls_block_x_industrial_6_c0": 39, "roof_ziegel_grau_x": 18, "roof_flach_grau_x": 3,
                                "1WALL_x": 0, "1ROAD_x": 0, "1GRASS_x": 0, "bridge_x": 0})

    def test_hoehen(self):
        _, neu = self.lauf()
        for m, _, art, namen in b.suchen(neu):
            for n in namen:
                self.assertIn(n[1], "og" if art == "roof_" else "01uo")
        v = np.concatenate([m["v"][m["i"][j]] for m, j, art, n in b.suchen(neu) if set("".join(n)) & set("uog")])
        s = b._s(v[:, 0], v[:, 2])
        self.assertGreater((v[:, 1] - (b.KANTE + b.NEIGUNG * s - b.BAUHOEHE)).min(), -.01)

    def test_umlaufsinn_und_normalen(self):
        _, neu = self.lauf()
        for m, j, _, namen in b.suchen(neu):
            v = m["v"][m["i"][j]].astype(float)
            kreuz = np.cross(v[1, :3] - v[0, :3], v[2, :3] - v[0, :3])
            self.assertGreaterEqual(kreuz @ v[0, 3:6], -1e-6, namen)
            self.assertAlmostEqual(np.linalg.norm(v[0, 3:6]), 1, places=5)
            if np.linalg.norm(kreuz) > 1:
                self.assertGreater(kreuz @ v[0, 3:6] / np.linalg.norm(kreuz), .999, namen)

    def test_enden_und_boden_geschlossen(self):
        """Ostgiebel, Boden und Westwand des Nachbarteils decken ihre ganze Fläche"""
        _, neu = self.lauf()
        flaeche = dict(ost=0., west=0., unten=0.)
        for m, j, art, _ in b.suchen(neu):
            v = m["v"][m["i"][j]].astype(float)
            s = b._s(v[:, 0], v[:, 2])
            a = np.linalg.norm(np.cross(v[1, :3] - v[0, :3], v[2, :3] - v[0, :3])) / 2
            if art == "walls_" and v[0, 4] < -.9:
                flaeche["unten"] += a
            elif art == "walls_" and s.min() > 349:
                r = v[0, [3, 5]] @ b.LAENGS
                if abs(r) > .9:
                    flaeche["ost" if r > 0 else "west"] += a
        self.assertAlmostEqual(flaeche["ost"], 7.995 * b.BAUHOEHE, delta=.1)
        self.assertAlmostEqual(flaeche["west"], 7.995 * 9.38, delta=.1)
        self.assertAlmostEqual(flaeche["unten"], 7.995 * 349.47 * np.hypot(1, b.NEIGUNG), delta=2)

    def test_reihenfolge_und_dachname_egal(self):
        for i in (1, 2, 3):
            alt, neu = self.lauf(mischen=i, dachname="roof_ziegel_grau_464_5476_c0")
            self.assertEqual(sum(int((x["v"] != y["v"]).any(1).sum()) for x, y in zip(alt, neu)), 60)

    def test_zweiter_aufruf_schreibt_nichts(self):
        self.lauf()
        drei = self.ziel.with_name("drei")
        self.assertEqual(b.anwenden(self.ziel, drei), [])
        self.assertFalse(drei.exists())

    def test_falsche_zahl_bricht_ab(self):
        self.abbruch(weg="b0 b2 d2")
        self.abbruch(weg="c0 c0 c1")
        self.abbruch(fremd=[[punkt(n) for n in ("b0", "a0", "a2")]])

    def test_andere_hoehe_bricht_ab(self):
        self.abbruch(dy=.1)

    def test_geteilte_ecken_brechen_ab(self):
        self.abbruch(teilen=True)

    def test_quelle_ist_nicht_ziel(self):
        klotz().write(self.dst / b.BLOCK)
        with self.assertRaises(ValueError):
            b.anwenden(self.dst, self.dst)

    def test_huelle_wird_nachgefuehrt(self):
        _, neu = self.lauf()
        for m in neu:
            lo, hi = m["v"][:, :3].min(0), m["v"][:, :3].max(0)
            np.testing.assert_allclose(m["center"], (lo + hi) / 2, atol=2e-3)
            self.assertAlmostEqual(m["radius"], float(np.linalg.norm(hi - lo) / 2) + .01, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
