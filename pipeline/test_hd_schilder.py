"""Prüfungen der Stufe hd_schilder an einer kleinen selbst geschriebenen signs.kn5, ohne Kartendateien."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import hd_schilder as h
import kn5_read


def _s(t):
    b = t.encode()
    return struct.pack("<I", len(b)) + b


def _netz(name, v, i):
    v, i = np.asarray(v, np.float32), np.asarray(i, np.uint16)
    lo, hi = v[:, :3].min(0), v[:, :3].max(0)
    return (struct.pack("<I", 2) + _s(name) + struct.pack("<I?", 0, True) + struct.pack("<???I", False, True, False, len(v)) + v.tobytes()
            + struct.pack("<I", i.size) + i.tobytes()
            + struct.pack("<IIff3ff?", 0, 0, 0, 350, *((lo + hi) / 2).tolist(), float(np.linalg.norm(hi - lo) / 2) + .01, True))


def _kn5(netze):
    kopf = b"sc6969" + struct.pack("<I", 5) + struct.pack("<ii", 0, 0)
    return kopf + struct.pack("<I", 1) + _s("wurzel") + struct.pack("<I?", len(netze), True) + np.eye(4, dtype=np.float32).tobytes() + b"".join(netze)


ORTE = [((-9000.3, 3000.2), (.6, .8)), ((-8990.1, 3010.7), (1., 0.)), ((-8980.4, 3020.9), (0., -1.)), ((-8970.0, 3030.0), (-.8, .6)),
        ((-8960.0, 3040.0), (1., 0.))]                     # der letzte bleibt unberührt
Y0 = 5.4


def _bau():
    """Je Ort eine Tafel (14 Ecken) in sign_nav und ein Mast in sign_pole, dazu ein Schild aus sign_speed und Mast."""
    nv, ni, pv, pi = [], [], [], []
    for q, t in ORTE:
        a, b = h.muster(q, t)
        n = np.array([t[1], 0, -t[0]])
        hoch = [(0, .5), (0, .5), (0, .5), (0, .5), (.25,), (.25,)]
        o = len(nv)
        for k, p in enumerate(a):
            for y in hoch[k] + ((0, .5) if 2 <= k < 4 else ()):
                nv.append([p[0], Y0 + 2.9 + y, p[1], *n, 0, 0, t[0], 0, t[1]])
        ni += [[o + x for x in d] for d in ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (11, 12, 13))]
        o = len(pv)
        pv += [[p[0], Y0 + y, p[1], *n, 0, 0, t[0], 0, t[1]] for p in b for y in (0, 3.4)]
        pi += [[o + x for x in d] for d in ((0, 1, 2), (2, 3, 4), (4, 5, 6), (5, 6, 7))]
    m = np.array([-8950., 3050.])
    sv = [[m[0] + x, Y0 + y, m[1], 0, 0, 1, 0, 0, 1, 0, 0] for x, y in ((-.4, 2), (.4, 2), (.4, 2.8), (-.4, 2.8))]
    o = len(pv)
    pv += [[m[0] + x, Y0 + y, m[1] + z, 0, 0, 1, 0, 0, 1, 0, 0] for x in (-.03, .03) for z in (-.03, .03) for y in (0, 3)]
    pi += [[o + x for x in d] for d in ((0, 1, 2), (2, 3, 4), (4, 5, 6), (5, 6, 7))]
    return _kn5([_netz("sign_nav_0_c0", nv, ni), _netz("sign_pole_c0", pv, pi), _netz("sign_speed_c0", sv, [[0, 1, 2], [0, 2, 3]]),
                 _netz("anderes", sv, [[0, 1, 2]])])


def _daten():
    s = [dict(nr=i, q=list(q), t=list(t), tafeln=1, y0=Y0) for i, (q, t) in enumerate(ORTE[:4])]
    s[0].update(massnahme="verschieben", d=[1.2, .3, -2.5])
    s[1].update(massnahme="verschieben", d=[.5, 0, .7], drehen=20)
    s[2].update(massnahme="entfernen")
    s[3].update(massnahme="mast_tief", d=[0, -1.9, 0])
    return dict(wegweiser_gesamt=5, schilder=s, teile=[dict(nr=-1, massnahme="verschieben", d=[-.2, -1.6, .2], teile=[
        ["sign_speed", 4, [-8950, Y0 + 2.4, 3050]], ["sign_pole", 8, [-8950, Y0 + 1.5, 3050]]])])


class SchilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _bau()
        cls.neu, cls.bericht = h.aendern(cls.raw, _daten())
        cls.tmp = tempfile.TemporaryDirectory()
        cls.p = Path(cls.tmp.name)
        for n, b in (("alt", cls.raw), ("neu", cls.neu)):
            (cls.p / n).mkdir()
            (cls.p / n / h.DATEI).write_bytes(b)
        cls.a, cls.b = (kn5_read.read(cls.p / n / h.DATEI)[2] for n in ("alt", "neu"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_aufbau_gleich(self):
        self.assertEqual(len(self.raw), len(self.neu))
        for x, y in zip(self.a, self.b):
            self.assertEqual((x["name"], len(x["v"])), (y["name"], len(y["v"])))
            self.assertTrue((x["i"] == y["i"]).all())
            self.assertLessEqual(np.linalg.norm(y["v"][:, :3] - y["center"], axis=1).max(), y["radius"])
        self.assertTrue((self.a[3]["v"] == self.b[3]["v"]).all())
        self.assertTrue((self.a[0]["v"][56:] == self.b[0]["v"][56:]).all())       # fünfter Wegweiser
        self.assertTrue((self.a[1]["v"][32:40] == self.b[1]["v"][32:40]).all())

    def test_verschieben(self):
        d = self.b[0]["v"][:14] - self.a[0]["v"][:14]
        self.assertLess(abs(d[:, :3] - [1.2, .3, -2.5]).max(), .002)
        self.assertFalse(d[:, 3:].any())
        self.assertLess(abs((self.b[2]["v"] - self.a[2]["v"])[:, :3] - [-.2, -1.6, .2]).max(), .002)

    def test_drehen(self):
        s = _daten()["schilder"][1]
        q, t = h.ziel_ort(s)
        soll = h.muster(q, t)[0]
        v = self.b[0]["v"][14:28]
        self.assertLess(max(np.hypot(*(soll - p).T).min() for p in v[:, [0, 2]].astype(float)), .002)
        self.assertAlmostEqual(float(t[1]), np.sin(np.radians(20)), 6)
        self.assertLess(abs(v[:, [8, 10]] - t).max(), 1e-6)
        self.assertLess(abs((v[:, 3:6] * v[:, 8:11]).sum(1)).max(), 1e-6)

    def test_entfernen(self):
        for v in (self.b[0]["v"][28:42], self.b[1]["v"][16:24]):
            self.assertEqual(len(np.unique(v[:, :3], axis=0)), 1)
            self.assertAlmostEqual(float(v[0, 1]), Y0, 4)

    def test_mast_tief(self):
        self.assertTrue((self.a[0]["v"][42:56] == self.b[0]["v"][42:56]).all())
        d = (self.b[1]["v"] - self.a[1]["v"])[24:32, 1]
        self.assertEqual(int((abs(d + 1.9) < .001).sum()), 4)
        self.assertEqual(int((d == 0).sum()), 4)

    def test_zweiter_lauf(self):
        self.assertIsNone(h.aendern(self.neu, _daten())[0])
        self.assertEqual(h.anwenden(self.p / "neu", self.p / "leer", _daten(), self.p / "fehlt.json"), [])
        self.assertFalse((self.p / "leer").exists())

    def test_zweiter_lauf_zwei_meter_laengs(self):
        d = _daten()                                       # Tafelecken landen auf dem alten Muster
        d["schilder"][0]["d"] = [1.2, 0, 1.6]
        neu = h.aendern(self.raw, d)[0]
        self.assertIsNone(h.aendern(neu, d)[0])

    def test_anwenden(self):
        self.assertEqual(h.anwenden(self.p / "alt", self.p / "ziel", _daten(), self.p / "fehlt.json"), [h.DATEI])
        self.assertEqual((self.p / "ziel" / h.DATEI).read_bytes(), self.neu)
        self.assertEqual((self.p / "alt" / h.DATEI).read_bytes(), self.raw)

    def test_abbruch(self):
        d = _daten()
        d["schilder"][0]["q"][0] += .05                    # Standort passt nicht
        self.assertRaises(ValueError, h.aendern, self.raw, d)
        d = _daten()
        d["schilder"][0]["tafeln"] = 2
        self.assertRaises(ValueError, h.aendern, self.raw, d)
        d = _daten()
        d["schilder"][0]["y0"] += .1
        self.assertRaises(ValueError, h.aendern, self.raw, d)
        d = _daten()
        d["teile"][0]["teile"][0][1] = 5
        self.assertRaises(ValueError, h.aendern, self.raw, d)
        d = _daten()                                       # halb bearbeitet: nur ein Schild vorab verschoben
        halb = h.aendern(self.raw, dict(d, schilder=d["schilder"][:1], teile=[]))[0]
        self.assertRaises(ValueError, h.aendern, halb, d)

    def test_breite_tafel(self):
        v = [[-8950 + x, Y0 + y, 3050, 0, 0, 1, 0, 0, 1, 0, 0] for x, y in ((-1.5, 2), (1.5, 2), (1.5, 2.75), (-1.5, 2.75))]
        raw = _kn5([_netz("sign_nav_0_c0", v, [[0, 1, 2], [0, 2, 3]]), _netz("sign_pole_c0", v, [[0, 1, 2]])])
        d = dict(schilder=[], teile=[dict(nr=1, massnahme="verschieben", d=[2, 0, 0], teile=[["sign_nav", 4, [-8950, Y0 + 2.375, 3050]]])])
        neu, bericht = h.aendern(raw, d)                   # Ecken 1,55 m von der Mitte (Entfernungstafel 3034)
        self.assertEqual(bericht["ecken"], 4)
        self.assertIsNone(h.aendern(neu, d)[0])

    def test_teil_entfernen(self):
        t = [["sign_speed", 4, [-8950, Y0 + 2.4, 3050]], ["sign_pole", 8, [-8950, Y0 + 1.5, 3050]]]
        d = dict(schilder=[], teile=[dict(nr=1, massnahme="entfernen", mast=[-8950, 3050], y0=Y0, teile=t)])
        neu, bericht = h.aendern(self.raw, d)
        self.assertEqual((len(neu), bericht["ecken"], bericht["entfernen"]), (len(self.raw), 12, 1))
        (self.p / "weg.kn5").write_bytes(neu)
        b = kn5_read.read(self.p / "weg.kn5")[2]
        for v in (b[2]["v"], b[1]["v"][40:]):
            self.assertLess(abs(v[:, :3] - [-8950, Y0, 3050]).max(), .001)
            self.assertEqual(len(np.unique(v[:, :3], axis=0)), 1)
        self.assertTrue((b[1]["v"][:40] == self.a[1]["v"][:40]).all())
        self.assertTrue((b[0]["v"] == self.a[0]["v"]).all())
        self.assertIsNone(h.aendern(neu, d)[0])
        d["teile"][0]["teile"] = t + t[1:]                 # nach dem Entfernen nicht unterscheidbar
        self.assertRaises(ValueError, h.aendern, self.raw, d)

    def test_dreizehn_ecken(self):
        v = self.a[0]["v"].copy()
        v[3, 0] += .1
        o = self.a[0]["vertex_offset"]
        kaputt = self.raw[:o] + v.tobytes() + self.raw[o + v.nbytes:]
        self.assertRaises(ValueError, h.aendern, kaputt, _daten())

    def test_standortliste(self):
        s = _daten()["schilder"]
        nav = [["wegweiser", x["q"][0] + 476000, 5469000 - x["q"][1], x["t"][0], -x["t"][1], ""] for x in s] + [["wegweiser", 0, 0, 1, 0, ""]]
        h.pruefe_liste(_daten(), nav)
        self.assertRaises(ValueError, h.pruefe_liste, _daten(), nav[:-1])
        nav[1][1] += 1
        self.assertRaises(ValueError, h.pruefe_liste, _daten(), nav)

    def test_datendatei(self):
        d = json.loads(h.DATEN.read_text(encoding="utf-8"))
        nr = [s["nr"] for s in d["schilder"] + d["teile"]]
        self.assertEqual(len(nr), len(set(nr)))
        self.assertEqual(sorted(s["nr"] for s in d["schilder"] if s["massnahme"] == "entfernen"), [1815, 2279, 2412, 2413, 2529, 3241, 3535, 3636])
        self.assertEqual(sum(s["massnahme"] == "verschieben" for s in d["schilder"]), 109)
        self.assertEqual(sorted(s["nr"] for s in d["teile"]), [-5, -4, -3, -2, -1, 1007, 3034, 4695])
        self.assertEqual([s["nr"] for s in d["teile"] if s["massnahme"] == "entfernen"], [-5])
        for s in d["schilder"]:
            self.assertLess(abs(np.hypot(*s["t"]) - 1), 1e-6)
            if s["massnahme"] == "verschieben":
                self.assertTrue(.3 < np.hypot(s["d"][0], s["d"][2]) < 6)


if __name__ == "__main__":
    unittest.main()
