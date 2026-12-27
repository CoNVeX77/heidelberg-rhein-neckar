"""Tiefburg und Straßennamen. Ausschließlich visuelle Ergänzungen hinter dem Esso-Bau."""
import json
import shutil
import hd_export
from config import BUILD
from paket78 import digest
AKTIV = BUILD / 'hd14' / 'aktiv'

def quelle(name):
    stand = json.loads((AKTIV/'stand.json').read_text(encoding="utf-8"))
    src = AKTIV/name
    if src.parent != AKTIV or digest(src) != stand[name][1]:
        raise RuntimeError(f'HD14 – Quelle für {name} überprüfen')
    return src

def vorbereiten(dst):
    layouts = json.loads(quelle('layout.json').read_text(encoding='utf8'))
    for name in sorted({f for lst in layouts.values() for f in lst}):
        hd_export.copy(quelle(name), dst/name)

def ergaenzen(lid, names, dst):
    for name in json.loads(quelle('layout.json').read_text(encoding='utf8')).get(lid, []):
        if not (dst/name).is_file():
            raise RuntimeError(f'HD14 – {name} fehlt')
        if name == 'hd_tiefburg.kn5' and 'block_477_5474.kn5' not in names:
            raise RuntimeError('Tiefburg ohne zugehörigen Block')
        if name not in names:
            names.append(name)

def licht():
    return '\n'+quelle('licht.ini').read_text(encoding='utf8')
