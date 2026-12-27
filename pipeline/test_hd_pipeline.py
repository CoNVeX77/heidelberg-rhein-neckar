"""Lokale Regressionstests ohne Zugriff auf eine Spielinstallation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hd_export as io


class ExportTests(unittest.TestCase):
    def test_cli_rejects_unpaired_source(self):
        import sys
        import io as streams
        with patch.object(sys, 'argv', ['make_track.py', '--quelle', 'lauf']), patch.object(sys, 'stderr', streams.StringIO()):
            with self.assertRaises(SystemExit):
                io.stage_cli()

    def test_stage_and_handoff(self):
        import config, hd_build_paths, json, os, sys
        with tempfile.TemporaryDirectory() as tmp, patch.object(hd_build_paths, 'project', return_value=Path(tmp)), \
                patch.object(config, 'AC_ROOT', None), patch.object(config, 'HD_MONTAGE', None, create=True), \
                patch.dict(os.environ), patch.object(sys, 'argv', ['make_track.py','--ausgabe=lauf_123','--quelle=basis_123']):
            io.stage_cli()
            with self.assertRaises(FileExistsError):
                io.stage_cli()
            base = Path(tmp).resolve()/'Builds/lauf_123'
            self.assertEqual(config.AC_ROOT, base/'Testspiel')
            with self.assertRaises(FileNotFoundError):
                io.complete(base, 'basis_123', None)
            self.assertFalse((base/'strassen.json').exists())
            track = config.AC_ROOT/'content/tracks'/config.TRACK_NAME
            (track/'extension').mkdir(parents=True)
            for name in ('models_komplett.ini','models_autobahn.ini','models_heidelberg.ini',
                         'extension/navi_netz.txt','extension/ext_config.ini'):
                (track/name).write_bytes(b'x'*32)
            io.complete(base, 'basis_123', None)
            self.assertEqual(json.loads((base/'strassen.json').read_bytes()),
                             dict(source='basis_123', output='lauf_123', pakete=None))

    def test_real_layout(self):
        names = ['logic_komplett.kn5', 'block_1_2.kn5', 'block_3_4.kn5', 'far_5_6.kn5', 'far_other.kn5']
        self.assertEqual(io.counts(names), (2,1))

    def test_duplicates(self):
        for names in (['block_1_2.kn5']*2, ['block_1_2.kn5','far_1_2.kn5']):
            with self.assertRaises(ValueError):
                io.counts(names)

    def test_acl(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'src', Path(tmp)/'dst'
            src.write_bytes(b'new')
            dst.write_bytes(b'old')
            with patch.object(io,'shared',return_value=True), patch('shutil.copystat',side_effect=PermissionError()):
                io.copy(src,dst)
            self.assertEqual(dst.read_bytes(),b'new')

    def test_preserve_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'src', Path(tmp)/'dst'
            src.write_bytes(b'new')
            dst.write_bytes(b'old')
            with patch.object(io,'shared',return_value=True), patch('shutil.copyfile', side_effect=OSError('full')):
                with self.assertRaises(OSError):
                    io.copy(src,dst)
            self.assertEqual(dst.read_bytes(),b'old')
            self.assertEqual(len(list(dst.parent.iterdir())),2)

class PipelineTests(unittest.TestCase):
    def test_baseline_chain(self):
        from hd_paketbau import compatible
        stages = [{'block_1_2.kn5': ['a','b']}, {'block_1_2.kn5':['b','c'], 'block_3_4.kn5':['d','e']}]
        self.assertTrue(compatible({'block_1_2.kn5':'a', 'block_3_4.kn5':'d'}, stages))
        self.assertFalse(compatible({'block_1_2.kn5':'b', 'block_3_4.kn5':'d'}, stages))
        self.assertFalse(compatible({'block_1_2.kn5':'a'}, stages))

    def test_missing_manifest(self):
        from hd_paketbau import check_manifests
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                check_manifests(Path(tmp), {'13':'only'})

    def test_nav_cache_released_after_abort(self):
        import geo
        with patch.object(geo,'_read_tile',return_value=42) as load:
            with self.assertRaises(InterruptedError):
                with geo.navi_tiles() as cache:
                    for _ in range(2):
                        self.assertEqual(geo._raw_tile(1,2),42)
                    self.assertEqual(load.call_count,1)
                    self.assertEqual(cache.cache_info().hits,1)
                    raise InterruptedError()
            self.assertIsNone(geo._nav_tiles.get())
            self.assertEqual(cache.cache_info().currsize,0)

    def test_target_paths(self):
        from hd_build_paths import run_name
        for bad in ['..','x/../y','CON',r'\\fileserver\share','a:b']:
            with self.assertRaises(ValueError):
                run_name(bad)

    def test_share_only(self):
        import hd_build_paths
        with patch.object(hd_build_paths, 'FREIGABE', Path('/freigabe')):
            self.assertTrue(io.shared('/freigabe/Builds/test'))
            self.assertFalse(io.shared('/freigabe_kopie'))
            self.assertFalse(io.shared('/freigabe/../outside'))
        with patch.object(hd_build_paths, 'FREIGABE', None):
            self.assertFalse(io.shared('/freigabe/Builds/test'))

    def test_real_light_must_match(self):
        from hd_zusatz import light
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'config'
            p.write_text('base\n; HD34 - local fixtures and existing signs\nlight')
            with patch('hd_zusatz.source',return_value=p):
                self.assertEqual(light('base\n'),p.read_text())
                with self.assertRaises(ValueError):
                    light('other')

    def test_exact_far_count(self):
        b = [f'block_{i}_0.kn5' for i in range(463)]
        self.assertEqual(io.counts(b),(463,0))
        self.assertEqual(io.counts(b[:56]+[n.replace('block_','far_') for n in b[56:]]),(56,407))

if __name__ == '__main__':
    unittest.main()
