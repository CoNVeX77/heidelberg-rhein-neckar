"""Regressionstests der Paketstufe an kleinen künstlichen Modellen."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import hd_pakete as p
import kn5_merge as km

M = dict(name="x", mat=0, layer=0, active=True, cast=True, rend=True, vis=True, transp=False, lin=0.)


def modell(netze):
    """netze: [(Name, Punkte, Dreiecke, Sichtweite)] -> KN5 ohne Texturen und Materialien"""
    teile = [km._mesh_bytes(n, v, i, M, 0., lod) for n, v, i, lod in netze]
    return (b"sc6969" + struct.pack("<4I", 5, 0, 0, 1) + km._s("g") + struct.pack("<I?", len(teile), True) + bytes(64) +
            b"".join(teile))


def streifen(n, laenge):
    """n Dreiecke gleichmäßig entlang x"""
    v = np.zeros((3 * n, 11), "<f4")
    x = np.repeat(np.linspace(0, laenge, n), 3)
    v[:, 0] = x + np.tile([0, 1, 0], n)
    v[:, 2] = np.tile([0, 0, 1], n)
    v[:, 4] = 1
    return v, np.arange(3 * n).reshape(-1, 3)


def dreiecke(b, a=0):
    return sorted(m["v"][t].tobytes() for m in km.parse(b)[2] for t in m["i"])


class PaketTests(unittest.TestCase):
    def test_gleise_teilen_ohne_dreiecke_zu_verlieren(self):
        b = modell([("rail_steel_block_1", *streifen(9000, 1900), 900.), ("anderes", *streifen(5, 9), 100.)])
        neu = p.gleise(b)
        namen = [n for n, *_ in p.netze(neu)]
        self.assertGreater(sum("_nah17_" in n for n in namen), 2)
        self.assertEqual(namen[-1], "anderes")
        self.assertEqual(dreiecke(b), dreiecke(neu))
        self.assertEqual(p.gleise(neu), neu)

    def test_kleine_gleise_bleiben(self):
        b = modell([("rail_steel_block_1", *streifen(500, 1900), 900.)])
        self.assertEqual(p.gleise(b), b)

    def test_waende_nach_zellen(self):
        b = modell([("1WALL_portal_c0", *streifen(40, 7900), 0.)])
        neu = p.waende(b, {"1WALL_portal_c0"}, 2500.)
        self.assertEqual(len(p.netze(neu)), 4)
        self.assertEqual(dreiecke(b), dreiecke(neu))
        with self.assertRaises(ValueError):
            p.waende(b, {"1WALL_fehlt"})

    def test_ebenes_fernraster_wird_kleiner(self):
        ij = np.arange(6561)
        v = np.zeros((6561, 11), "<f4")
        v[:, 0], v[:, 2], v[:, 4] = ij % 81 * 25, -(ij // 81) * 25, 1
        q = ij.reshape(81, 81)[:-1, :-1].ravel()
        t = np.concatenate([np.c_[q, q + 1, q + 82], np.c_[q, q + 82, q + 81]])
        b = modell([("far_1_2", v, t, 0.)])
        neu = p.fernraster(b, "far_1_2")
        self.assertEqual(len(km.parse(neu)[2][0]["i"]), 12800 - 2 * 1600)
        self.assertEqual(p.fernraster(neu, "far_1_2"), neu)

    def test_geaendertes_modell_bricht_ab(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "zoo.kn5"
            f.write_bytes(b"neu gebaut")
            with self.assertRaisesRegex(ValueError, "neu abgleichen"):
                p.modell(f, Path(tmp) / "z.kn5", p.stand()["modelle"]["zoo.kn5"])

    def test_ablage_vollstaendig(self):
        if not p.ablage().is_dir():
            self.skipTest("build/abschluss/pakete fehlt")
        s = p.stand()
        for n, e in s["modelle"].items():
            self.assertEqual(p.sha((p.ablage() / n).read_bytes()), e["nachher"], n)
        for d in s["masken"].values():
            for _, nach in d.values():
                self.assertTrue((p.ablage() / f"{nach}.dds").is_file())
        self.assertEqual(sum(n for _, n in s["trees"]["stellen"]), (p.ablage() / "trees_p24.bin").stat().st_size)

    def test_navi_korrektur(self):
        import navi
        liste = json.loads((p.DATEN / "navi26.json").read_text(encoding="utf-8"))
        punkte, linien, enden = [], [], []
        for k in liste:
            alt = [tuple(q) for q in k["alt"]]
            enden.append((len(punkte), len(punkte) + 1))
            punkte += [alt[0], alt[-1]]
            linien.append((alt, 1))
        neu = navi.korrigieren(punkte, linien, enden)
        for (l, _), (_, b), k in zip(neu, enden, liste):
            self.assertEqual(l, [tuple(q) for q in k["neu"]])
            self.assertEqual(punkte[b], l[-1])
        with self.assertRaises(ValueError):
            navi.korrigieren(punkte, linien[1:], enden[1:])


if __name__ == "__main__":
    unittest.main()
