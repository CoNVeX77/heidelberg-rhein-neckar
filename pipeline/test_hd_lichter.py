"""Lichtpunkte versetzter Laternen: hd_lichter und die Stufen Reichartshausen und L 590 (python -m unittest test_hd_lichter)."""
import json
import unittest

import numpy as np

import hd_l590
import hd_lichter
import hd_reichartshausen


class Lichter(unittest.TestCase):
    TEXT = "[LIGHT_SERIES_...]\r\nPOSITION_0 = 1.00, 2.00, 3.00\r\nPOSITION_1 = 50.00, 2.50, -3.00\r\n[X]\nA = 1\n"

    def test_nur_die_hoehe(self):
        t = hd_lichter.versetzen(self.TEXT, [(50.01, 2.5, -3., 2.75)], "Probe")
        self.assertEqual(t, self.TEXT.replace("50.00, 2.50, -3.00", "50.00, 2.75, -3.00"))
        self.assertEqual(hd_lichter.versetzen(t, [(50.01, 2.5, -3., 2.75)], "Probe"), t)

    def test_fehlendes_licht_bricht_ab(self):
        with self.assertRaises(SystemExit):
            hd_lichter.versetzen(self.TEXT, [(50., 2.5, -3., 2.75), (90., 2.5, -3., 2.75)], "Probe")

    def test_stufen_ohne_doppelte(self):
        """alte Lichter beider Stufen -> versetzt, neue angehängt, keine zwei Lichter an einer Laterne, zweiter Lauf gleich"""
        v = json.loads((hd_reichartshausen.ORDNER / "versetzt.json").read_text())
        l5 = json.loads((hd_l590.ORDNER / "laternen_versetzt.json").read_text())
        neu = json.loads((hd_reichartshausen.ORDNER / "laternen.json").read_text())["neu"]
        t = "".join(f"POSITION_{i} = {x:.2f}, {y:.2f}, {z:.2f}\r\n" for i, (x, y, z) in enumerate([q["alt"] for q in v] + [q[:3] for q in l5]))
        a = hd_l590.ext_config(hd_reichartshausen.ext_config(t))
        self.assertEqual(hd_l590.ext_config(hd_reichartshausen.ext_config(a)), a)
        p = hd_lichter.punkte(a)[1]
        d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 99
        self.assertGreater(d.min(), 1.)
        for x, y, z in [q["neu"] for q in v] + neu + [(x, y + d, z) for x, y, z, d in l5]:
            self.assertLess(np.linalg.norm(p - [x, y, z], axis=1).min(), .02)


if __name__ == "__main__":
    unittest.main()
