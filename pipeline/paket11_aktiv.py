"""Freigegebene Feld-, Fassaden- und Lichtmodelle für den regulären Neubau."""
import json
import shutil
import hd_export
from config import BUILD
from paket78 import digest

AKTIV = BUILD / 'paket11' / 'aktiv'
LAND = 'p11_felder.kn5'
STADT = 'p11_fassaden.kn5'
LAND_BASIS = {'block_469_5472.kn5', 'block_471_5480.kn5', 'block_475_5466.kn5', 'block_469_5460.kn5'}
STADT_BASIS = {'block_475_5472.kn5', 'block_477_5472.kn5', 'block_477_5474.kn5'}


def quelle(name, basis=None):
    stand = json.loads((AKTIV / 'stand.json').read_text(encoding='utf-8'))
    alt, neu = stand[name]
    if basis is not None and digest(basis) not in (alt, neu):
        raise RuntimeError(f'Paket 11 für geänderte Basis neu prüfen – {name}')
    if digest(AKTIV / name) != neu:
        raise RuntimeError(f'Paket 11 unvollständig – {name}')
    return AKTIV / name


def vorbereiten(blk, merged, dst):
    for p in blk:
        if p.name in STADT_BASIS:
            merged[p] = quelle(p.name, merged[p])
    for name in (LAND, STADT):
        hd_export.copy(quelle(name), dst / name)


def licht(dst, name):
    if name in ('fensterlicht.kn5', 'fensterlicht_heidelberg.kn5'):
        path = dst / name
        hd_export.copy(quelle(name, path), path)


def ergaenzen(names, dst):
    for name, basis in ((LAND, LAND_BASIS), (STADT, STADT_BASIS)):
        if basis.issubset(names) and name not in names:
            if not (dst / name).is_file():
                raise RuntimeError(f'Komplettbau erforderlich – {name} fehlt')
            names.append(name)


def winter():
    return '\n' + quelle('p11_winter.ini').read_text(encoding='utf-8')

