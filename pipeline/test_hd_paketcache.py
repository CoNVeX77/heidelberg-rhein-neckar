"""Isolierte Prüfungen des Paketcache ohne Spiel- oder Netzwerkzugriff."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hd_paketcache as pc


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = pc.Store(self.root/'Cache')
        self.source = self.root/'ExportA'
        folder = self.source/'13'
        folder.mkdir(parents=True)
        self.block = folder/'block_1_2.kn5'
        self.block.write_bytes(b'gepruefter Block')
        self.digest = pc.digest(self.block)
        self.key = pc.key(['Test', 1])
        self.gkey = pc.key(['Wald', 1])
        self.stand = self.block.with_name('stand.json')
        self.stand.write_text(json.dumps({self.block.name:[self.key,self.digest]}))
        self.extra = folder/'hd12_grass.dds'
        self.extra.write_bytes(b'dds')
        self.dest = self.root/'ExportB'

    def publish(self):
        self.store.publish(self.key, self.source, ['13'], {self.block.name:self.gkey})

    def test_isolated_copy(self):
        self.publish()
        self.block.write_bytes(b'geaendert')
        self.assertTrue(self.store.restore(self.key, self.dest, ['13']))
        copy = self.dest/'13'/self.block.name
        self.assertEqual(pc.digest(copy),self.digest)
        self.assertEqual((self.dest/'13'/self.extra.name).read_bytes(),b'dds')
        copy.write_bytes(b'x')
        self.assertEqual(pc.digest(self.store.blob(self.digest)),self.digest)

    def test_changed_version(self):
        self.publish()
        self.assertFalse(self.store.restore(pc.key(['Test',2]),self.dest,['13']))
        self.assertFalse(self.dest.exists())

    def test_corrupt_blob(self):
        self.publish()
        self.store.blob(self.digest).write_bytes(b'x'*self.block.stat().st_size)
        self.assertFalse(self.store.restore(self.key,self.dest,['13']))
        self.assertFalse(self.dest.exists())
        self.assertIsNone(self.store.ground(self.gkey,self.root/'defekt.kn5'))
        self.publish()
        self.assertTrue(self.store.restore(self.key,self.dest,['13']))

    def test_partial_hit(self):
        self.publish()
        dst = self.root/'reuse.kn5'
        self.assertEqual(self.store.ground(self.gkey,dst),self.digest)
        self.assertEqual(dst.read_bytes(),self.block.read_bytes())
        self.assertIsNone(self.store.ground(pc.key(['Wald',2]),self.root/'miss.kn5'))

    def test_corrupt_index(self):
        self.publish()
        self.store.index('sets',self.key).write_bytes(b'{')
        self.assertFalse(self.store.restore(self.key,self.dest,['13']))
        self.assertFalse(self.dest.exists())

    def test_invalid_source_no_publication(self):
        self.block.write_bytes(b'andere Daten')
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.store.index('sets',self.key).exists())

    def test_bad_path(self):
        self.stand.write_text(json.dumps({'../evil.kn5':[None,self.digest]}))
        with self.assertRaises(ValueError):
            self.publish()
        with self.assertRaises(ValueError):
            self.store.blob('../bad')

    def test_incomplete_publication(self):
        with patch.object(self.store,'put',side_effect=OSError('voll')):
            with self.assertRaises(OSError):
                self.publish()
        self.assertFalse(self.store.index('sets',self.key).exists())

    def test_input_key(self):
        inputs = ['cover', 'a', 'b', 'c', 'd']
        original = pc.block_key('v1',self.block.name,self.digest,inputs)
        for i in range(len(inputs)):
            changed = inputs.copy()
            changed[i] += '!'
            self.assertNotEqual(original,pc.block_key('v1',self.block.name,self.digest,changed))
        self.assertNotEqual(original,pc.block_key('v2',self.block.name,self.digest,inputs))
        self.assertNotEqual(original,pc.block_key('v1',self.block.name,self.key,inputs))


if __name__ == '__main__':
    unittest.main()
