"""Regressionstests für die Reproduzierbarkeit von Fassaden im KN5-Blockbau."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import kn5
import kn5_read


class FassadenTest(unittest.TestCase):
    def write(self, coords, *, negative=False, group='walls_block_461_5482_res_1', lod=1600.):
        obj = kn5.KN5('block_461_5482')
        obj.add_material('fac_res_1')
        p = np.array(coords, dtype=np.float32)
        nz = -0.0 if negative else 0.0
        p[p == 0] = nz
        uv = np.full((len(p), 2), nz, dtype=np.float32)
        uv[0] = [-1.e-10, 0.33751]
        normals = np.tile(np.float32([nz, 1., nz]), (len(p), 1))
        obj.add_mesh('walls', p, np.arange(len(p)).reshape(-1, 3), 'fac_res_1',
                     group=group, normals=normals, uv=uv, lod_out=lod)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/'probe.kn5'
            obj.write(f)
            self.assertEqual(bool(np.signbit(normals[0, 0])), negative)
            return f.read_bytes(), kn5_read.read(f)[2]

    def test_eindeutige_farbe(self):
        import build
        # Derselbe Gebäudeumriss liegt mehrfach mit verschiedenen Farben vor.
        ids = np.array([4, 2, 4, 2, 4])
        hits = np.array([18, 12, 9, 16, 8])
        for step in (1, -1):
            rows, src = build._fassaden_treffer(ids[::step], hits[::step])
            self.assertEqual(list(zip(rows, src)), [(2, 12), (4, 8)])
        self.assertEqual(len(build._fassaden_treffer(ids[:0], hits[:0])[0]), 0)

    def test_signed_zero(self):
        points = [[0,0,0],[1,0,0],[0,0,1]]
        a, ms = self.write(points)
        b, _ = self.write(points, negative=True)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(ms[0]['v'][0,6:8], np.float32([-1.e-10, 0.33751]))

    def test_range_before_split(self):
        left = [[-1000,0,-1000],[-999,0,-1000],[-999,1,-999]] * 2
        right = [[1000,0,1000],[999,0,1000],[999,1,999]] * 2
        with patch.object(kn5, 'VERT_LIMIT', 6), patch.object(kn5, 'TRI_LIMIT', 2):
            for points in (left+right, right+left):
                _, meshes = self.write(points)
                self.assertEqual(len(meshes), 2)
                for m in meshes:
                    self.assertAlmostEqual(m['lod_out'], 300 + 1000*2**0.5, places=3)
                for group, distance in [('1WALL_block_461_5482', 0.), ('roofs_block_461_5482', 1600.)]:
                    _, others = self.write(points, group=group, lod=distance)
                    self.assertEqual([m['lod_out'] for m in others], [distance]*2)

    def test_existing_range_preserved(self):
        _, meshes = self.write([[0,0,0],[1,0,0],[0,0,1]], lod=1800.)
        self.assertEqual(meshes[0]['lod_out'], 1800.)


if __name__ == '__main__':
    unittest.main()
