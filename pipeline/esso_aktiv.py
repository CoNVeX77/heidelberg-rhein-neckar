"""Freigegebene Fotostation auf den gepackten Modellen von Paket 13.
Neubau der Quelldaten erfordert erneuten Abgleich der Dachstützen.
"""
import json
import shutil
import hd_export
from config import BUILD
from paket78 import digest

AKTIV = BUILD / 'esso_hd' / 'v2' / 'aktiv'
BLOCK = 'block_475_5474.kn5'
SITE = 'sites.kn5'
MODEL = 'esso_hd.kn5'

def quelle(name, basis=None):
    stand = json.loads((AKTIV/'stand.json').read_text(encoding='utf8'))
    vorher, nachher = stand[name]
    if basis is not None and digest(basis) != vorher:
        raise RuntimeError(f'Esso für veränderte Quelle {name} neu abgleichen')
    src = AKTIV/name
    if digest(src) != nachher:
        raise RuntimeError(f'Esso fehlt oder ist beschädigt: {name}')
    return src

def vorbereiten(blk, merged, dst):
    for p in blk:
        if p.name == BLOCK:
            merged[p] = quelle(BLOCK, merged[p])
    if BUILD / SITE in merged:
        s = BUILD / SITE
        merged[s] = quelle(SITE, merged[s])
        hd_export.copy(quelle(MODEL), dst/MODEL)
    else:
        raise RuntimeError('Esso benötigt zusammengefasste sites.kn5')

def ergaenzen(names, dst):
    if SITE in names and MODEL not in names:
        if not (dst/MODEL).is_file():
            raise RuntimeError('Esso-Modell fehlt')
        names.append(MODEL)

def licht():
    return '\n'+quelle('esso.ini').read_text(encoding='utf8')
