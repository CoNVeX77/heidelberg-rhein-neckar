"""Prüfungen der B-36-Anhebung an den mitgelieferten Daten, ohne Kartendateien."""
import unittest

import numpy as np

import hd_b36 as b


class B36Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = np.load(b.DATEN)
        cls.f = b.Feld(cls.d["dreiecke"])

    def test_aussen_unveraendert(self):
        for k in self.d.files:
            if k.startswith("p_"):
                p = self.d[k]
                r = np.hypot(p[:, 0] - b.MITTE[0], p[:, 2] - b.MITTE[1])
                self.assertLess(abs(p[r > b.RADIUS - 5, 3] - p[r > b.RADIUS - 5, 1]).max(initial=0), .01, k)

    def test_zwei_ebenen(self):
        x, z = 464582.3 - 476000, 5469000 - 5477027.9        # Südende des Decks, darunter die Casterfeldstraße
        self.assertGreater(self.f.an(x, 0.0, z)[0], 1.4)
        self.assertLess(abs(self.f.an(x, -5.3, z)[0]), .01)

    def test_deckhoehe(self):
        p = self.d["p_1ROAD_br"]
        s = np.hypot(p[:, 0] - (464579.3 - 476000), p[:, 2] - (5469000 - 5477022.9)) < 6
        oben = p[s & (p[:, 1] > -1.0), 3]
        self.assertTrue(len(oben))
        self.assertLess(abs(oben.max() - 1.62), .06)

    def test_schilder_getrennt(self):
        v = np.array([[0, 0, 0], [0, 3, .1], [9, 0, 0], [9, 3, 0.]])
        self.assertEqual(sorted(map(len, b._gruppen(v))), [2, 2])


if __name__ == "__main__":
    unittest.main()
