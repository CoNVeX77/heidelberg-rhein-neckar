"""Freigaberegeln der P36/P37-Endstufe mit kleinen Ersatzdateien testen."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hd_fahrbahn_export as stage


class RoadExportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root/'out'
        self.out.mkdir()
        self.src = {name: root/name for name in stage.bridges.FILES}
        self.src['block_473_5472.kn5'] = root/'block_473_5472.kn5'
        for p in self.src.values():
            p.write_bytes(b'input')
        self.original = {name: stage.digest(p) for name,p in self.src.items()}
        ref = root/'expected'
        ref.write_bytes(b'road')
        self.road = dict.fromkeys(self.src,stage.digest(ref))
        ref.write_bytes(b'bridge')
        self.target = {n:stage.digest(ref) if n in stage.bridges.FILES else self.road[n]
                       for n in self.src}
        self.enterContext(patch.object(stage,'plan',return_value=(
            'Export', self.original, self.road, self.target)))
        self.build = self.enterContext(patch.object(stage.roads,'build',
            side_effect=lambda src,dst: dst.write_bytes(b'road')))
        self.bridge = self.enterContext(patch.object(stage.bridges,'build',
            side_effect=lambda src,dst: dst.write_bytes(b'bridge')))

    def test_repeat_and_repair(self):
        stage.export(self.src,self.out)
        self.assertEqual(self.bridge.call_count,3)
        self.build.reset_mock()
        stage.export(self.src,self.out)
        self.build.assert_not_called()
        (self.out/next(iter(self.src))).write_bytes(b'bad')
        stage.export(self.src,self.out)
        self.assertEqual(self.build.call_count,1)
        self.assertEqual({n:stage.digest(self.out/n) for n in self.src},self.target)

    def test_bad_output_keeps_previous(self):
        p = self.out/next(iter(self.src))
        p.write_bytes(b'old')
        self.bridge.side_effect = lambda src,dst: dst.write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            stage.export(self.src,self.out)
        self.assertEqual(list(self.out.iterdir()),[p])
        self.assertEqual(p.read_bytes(),b'old')

    def test_source_change_stops_publication(self):
        def modify(src,dst):
            src.write_bytes(b'other')
            dst.write_bytes(b'road')
        self.build.side_effect = modify
        with self.assertRaises(ValueError):
            stage.export(self.src,self.out)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_same_file_rejected(self):
        with self.assertRaises(ValueError):
            stage.export(self.src,self.out.parent)
        self.build.assert_not_called()
