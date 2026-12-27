"""Prüfungen der Asphalt-Reliefkarte an einer künstlichen, schiefen Vorlage."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import dds
import hd_asphalt as h


class AsphaltTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        s = rng.normal((.7, 0), .8, (64, 64, 2))
        self.vorlage = Image.fromarray(h.bild(s))

    def test_zentriert_und_flacher(self):
        n = h.normalen(self.vorlage)
        s = h.steigung(n)
        self.assertGreater(n[..., 0].mean(), .3)
        self.assertLess(np.abs(s.mean((0, 1))).max(), 1e-9)
        self.assertLess(s.std(), .5 * (n[..., :2] / n[..., 2:]).std())

    def test_datei_mit_allen_stufen(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.dds", Path(tmp) / "b.dds"
            a.write_bytes(dds.dds_bc1(self.vorlage))
            h.anwenden(a, b)
            self.assertEqual(a.stat().st_size, b.stat().st_size)
            self.assertEqual(a.read_bytes()[:128], b.read_bytes()[:128])
            with Image.open(b) as bild:
                m = h.normalen(bild).mean((0, 1))
            self.assertLess(np.abs(m[:2]).max(), .03)


if __name__ == "__main__":
    unittest.main()
