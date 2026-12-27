"""Freigegebener Waldboden und Bewuchs nach Anwendung der Pakete 7 bis 11."""
from pathlib import Path
import json
import shutil
import hd_export
from config import BUILD
from paket78 import digest

AKTIV = BUILD / 'paket13voll' / 'aktiv'

def stand():
    return json.loads((AKTIV/'stand.json').read_text(encoding='utf8'))

def quelle(name, manifest):
    alt, neu = manifest[name]
    if Path(name).name != name or digest(AKTIV/name) != neu:
        raise RuntimeError(f'Paket 12/13 beschädigt oder unvollständig – {name}')
    return AKTIV/name

def vorbereiten(blk, merged, dst):
    manifest = stand()
    ersetzt = {}
    for p in blk:
        if p.name not in manifest or digest(merged[p]) not in manifest[p.name]:
            raise RuntimeError(f'Paket 12/13 für geänderte Basis neu bauen – {p.name}')
        ersetzt[p] = quelle(p.name,manifest)
    for name in manifest:
        if name.startswith('p13_saeume_'):
            hd_export.copy(quelle(name,manifest),dst/name)
    merged.update(ersetzt)

def ergaenzen(names, dst):
    manifest = stand()
    for item in json.loads(quelle('pflanzen.json',manifest).read_text(encoding='utf8')):
        name = item['file']
        if name not in names and set(item['blocks']).issubset(names):
            if not (dst/name).is_file():
                raise RuntimeError(f'Paket 13 fehlt – {name}')
            names.append(name)

def bewuchs():
    text = '\n'+quelle('grass.ini',stand()).read_text(encoding='utf8')
    # ohne Wintermodus. Die Winterregel hielt auch die Sommerwerte (VALUE_OFF), diese bleiben fest.
    kopf, winter = text.split('[MATERIAL_ADJUSTMENT_...]\nMATERIALS = p13_kraeuter\n')
    assert winter.rstrip().endswith('CONDITION = HD_WINTER') and '[' not in winter
    return kopf+('[MATERIAL_ADJUSTMENT_...]\nMATERIALS = p13_kraeuter\n'
                 'KEY_0 = ksAmbient\nVALUE_0 = 0.175\nKEY_1 = ksDiffuse\nVALUE_1 = 0.145\n')

def fern(text, names=None):
    if names is None:
        names=json.loads(quelle('gruppen.json',stand()).read_text())
    lines=[]
    for name in sorted(names):
        e,n=map(int,name.split('_')[1:])
        x,z=e*1000-476000,5469000-n*1000
        lines.append(f"  {{ '{name}', {x}, {x+2000}, {z-2000}, {z}, 420 }},")
    assert text.count('local B = {')==1 and text.count('local phase = {')==1
    assert 'saum_' not in text
    text=text.replace('local B = {','local B = {\n'+'\n'.join(lines),1)
    return text.replace('local phase = {','local phase = {saum=6, ',1)

