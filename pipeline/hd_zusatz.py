"""Separat freigegebene Detailmodelle und zugehörige Lichtdefinitionen."""
from config import BUILD
from paket78 import digest
import hd_export

DATA = {'extras': {'models_heidelberg.ini': ['hd18_fronten.kn5', 'hd18_hang.kn5'],
            'models_komplett.ini': ['hd18_fronten.kn5',
                                    'hd18_hang.kn5',
                                    'hd28_detail.kn5',
                                    'hd29_detail.kn5',
                                    'hd34_licht.kn5']},
 'sources': {'extension/ext_config.ini': ['abschluss/ext_config.ini',   # Stand 2026.12.22.1834 + Hockenheim-Asphalt bei Regen
                                          '774c570735639c3b684ac67147b7ecca12b809ba1c0071186e78a9934eaee056'],
             'hd18_fronten.kn5': ['paket1718/kandidat/hd18_fronten.kn5',
                                  '813d528a6e9a48e1ab769ba3466770a94d4aef32ce800eb34504a8428eefba2d'],
             'hd18_hang.kn5': ['paket1718/kandidat/hd18_hang.kn5',
                               '9872a4ae78376a41b4c15d60dc43ffdbb2834ff3150f750a82326fb483066dd0'],
             'hd28_detail.kn5': ['paket26_32/28/track/hd28_detail.kn5',
                                 '32afd2e5c5e1f3419b812bd1408b318abbb140c47d32349e112e3efd6da44a80'],
             'hd29_detail.kn5': ['paket26_32/29/track/hd29_detail.kn5',
                                 'e0a94807ec4e14dfaf646944b12b9165b49c0108cfd3d8d87ce07bd08da2d13e'],
             'hd34_licht.kn5': ['paket33_35/34/track/hd34_licht.kn5',
                                '06fc59315b2507562f7fed64d7a3f0786581a7cefca65b3ee6b56585f972e9e1']}}


def source(name):
    rel, expected = DATA['sources'][name]
    path = BUILD / rel
    if digest(path) != expected:
        raise ValueError(f'Zusatzmodell oder Lichtquelle geändert: {path}')
    return path


def install(dst):
    for name in DATA['sources']:
        if name.endswith('.kn5'):
            hd_export.copy(source(name), dst/name)


def add(lid, names, dst):
    for name in DATA['extras'].get(f'models_{lid}.ini', []):
        if not (dst/name).is_file() or digest(dst/name) != DATA['sources'][name][1]:
            raise RuntimeError(f'Komplettbau benötigt: {name}')
        if name not in names:
            names.append(name)


def light(cfg):
    text = source('extension/ext_config.ini').read_text(encoding="utf-8-sig")
    marker = '; HD34 - local fixtures and existing signs'
    if text.count(marker) != 1 or marker in cfg:
        raise ValueError('HD34-Lichtkonfiguration mehrdeutig')
    base, section = text.split(marker)
    zeilen = lambda t: [z.rstrip() for z in t.splitlines() if z.strip()]     # Leerzeilen zählen nicht
    if zeilen(base) != zeilen(cfg):
        raise ValueError('Geänderte Lichtbasis vor HD34 prüfen')
    return base + marker + section
