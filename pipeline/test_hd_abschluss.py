"""Regressionstests der Abschlussstufe ohne Kartendaten."""
from pathlib import Path
import tempfile
import unittest

import hd_abschluss as ab


class AbschlussTests(unittest.TestCase):
    def test_campbell_nur_mit_beiden_bloecken(self):
        for blocks, soll in (({(475, 5470), (477, 5470)}, 1), ({(477, 5470)}, 0), (set(), 0)):
            names = ["block_477_5470.kn5"]
            ab.add(names, blocks)
            ab.add(names, blocks)
            self.assertEqual(names.count(ab.CAMPBELL), soll)

    def test_uebernehmen_ersetzt_und_raeumt(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, z = Path(tmp) / "q", Path(tmp) / "z"
            q.mkdir()
            z.mkdir()
            (z / "a.kn5").write_bytes(b"alt")
            (z / "b.kn5").write_bytes(b"bleibt")
            (q / "a.kn5").write_bytes(b"neu")
            self.assertEqual(ab._uebernehmen(q, z), ["a.kn5"])
            self.assertEqual(((z / "a.kn5").read_bytes(), (z / "b.kn5").read_bytes()), (b"neu", b"bleibt"))
            self.assertFalse(list(q.iterdir()))

    def test_arbeitsordner_muss_neu_sein(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                ab.anwenden(tmp, tmp, {})

    def test_licht_prueft_inhalt_nicht_leerzeilen(self):
        import hd_zusatz
        if not (hd_zusatz.BUILD / "abschluss/ext_config.ini").is_file():
            self.skipTest("build/abschluss/ext_config.ini fehlt")
        marker = "; HD34 - local fixtures and existing signs"
        basis = hd_zusatz.source("extension/ext_config.ini").read_text(encoding="utf-8-sig").split(marker)[0]
        self.assertIn(marker, hd_zusatz.light(basis.replace("\n\n\n", "\n\n")))
        with self.assertRaises(ValueError):
            hd_zusatz.light(basis.replace("ns_kronen", "ns_anders", 1))


if __name__ == "__main__":
    unittest.main()
