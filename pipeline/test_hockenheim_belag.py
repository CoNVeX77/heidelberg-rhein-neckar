"""Belag auf fertigen Hockenheim-Modellen: nur Textur, Material und UV, nie Lage oder Dreiecke."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import hockenheim_belag as hb
import kn5
import kn5_read


class Belag(unittest.TestCase):
    def modell(self, ordner):
        k = kn5.KN5("kurs")
        for n in ("hhr_asphalt.dds", "hhr_race.dds", "hhr_race_nm.dds", "hhr_dop_469_5464.dds", "hhr_gravel.dds"):
            k.add_texture(n, n.encode())
        for n in ("hhr_asphalt", "hhr_race", "hhr_dop_469_5464", "hhr_gravel"):
            k.add_material(n, "ksPerPixel", {"ksAmbient": .48}, {"txDiffuse": n + ".dds"})
        p, t = np.float32([[0, 1, 0], [0, 1, 48], [48, 2, 0]]), np.array([[0, 1, 2]])
        for name, mat in (("1ROAD_hhr", "hhr_race"), ("1DIRT_hhr_shoulder", "hhr_asphalt"),
                          ("1DIRT_hhr_runoff_0_469_5464", "hhr_dop_469_5464"), ("1DIRT_hhr_runoff_1_469_5464", "hhr_dop_469_5464")):
            k.add_mesh(name, p, t, mat, uv=p[:, [0, 2]] / 4)
        k.write(Path(ordner) / "a.kn5")
        return (Path(ordner) / "a.kn5").read_bytes()

    def test_nur_belag(self):
        with tempfile.TemporaryDirectory() as o:
            alt = self.modell(o)
            neu = hb.belag(alt, b"rand")
            (Path(o) / "b.kn5").write_bytes(neu)
            (_, _, a, _), (tex, mat, b, _) = kn5_read.read(Path(o) / "a.kn5"), kn5_read.read(Path(o) / "b.kn5")
        self.assertEqual(dict(tex)["hhr_asphalt.dds"], b"rand")
        self.assertFalse([n for n, _ in tex if "dop" in n] + [m["name"] for m in mat if "dop" in m["name"]])
        art = {}
        for x, y in zip(a, b):
            self.assertEqual(x["name"], y["name"])
            np.testing.assert_array_equal(x["v"][:, :6], y["v"][:, :6])
            np.testing.assert_array_equal(x["i"], y["i"])
            art[y["name"]] = (mat[y["mat"]]["name"], float(y["v"][:, 6].max()))
        self.assertEqual(sorted(art.values()), [("hhr_asphalt", 3.0), ("hhr_asphalt", 3.0), ("hhr_gravel", 16.0), ("hhr_race", 12.0)])
        self.assertEqual(hb.belag(neu, b"rand"), neu)

    def test_unbekannte_datei(self):
        k = kn5.KN5("x")
        with tempfile.TemporaryDirectory() as o:
            k.write(Path(o) / "x.kn5")
            with self.assertRaises(ValueError):
                hb.belag((Path(o) / "x.kn5").read_bytes(), b"rand")


if __name__ == "__main__":
    unittest.main()
