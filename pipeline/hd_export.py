"""Dateiausgabe für Assetto Corsa und den gemeinsamen Bauordner."""
from pathlib import Path
import os
import re
import shutil
import uuid


def shared(path):
    import hd_build_paths as paths
    return paths.FREIGABE is not None and Path(os.path.abspath(path)).is_relative_to(os.path.abspath(paths.FREIGABE))


def copy(src, dst):
    """Im gemeinsamen Bauordner die Rechte des Ziels erben. Nie halbe Dateien veröffentlichen."""
    src, dst = Path(src), Path(dst)
    if dst.is_dir():
        dst /= src.name
    if not shared(dst):
        return shutil.copy2(src, dst)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(src, tmp)
        if tmp.stat().st_size != src.stat().st_size:
            raise OSError(f"Unvollständige Kopie von {src}")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def counts(names):
    """Nur die wirklich geladenen Blockmodelle zählen, ohne zusätzliche Objekte."""
    used = {}
    for name in names:
        hit = re.fullmatch(r"(block|far)_(\d+)_(\d+)\.kn5", name)
        if hit:
            key = int(hit[2]), int(hit[3])
            if key in used:
                raise ValueError(f"Doppelter Kartenblock {key}: {name}")
            used[key] = hit[1]
    near = sum(kind == "block" for kind in used.values())
    return near, len(used) - near

def stage_cli():
    """Nur beim expliziten isolierten Export das Spielziel vor den Imports setzen."""
    import argparse
    import config
    import sys
    import hd_build_paths as paths
    if sys.argv[1:] in ([], ['logic']):
        return
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--ausgabe', required=True)
    parser.add_argument('--quelle')
    args = parser.parse_args()
    base = paths.project().resolve()/'Builds'/paths.run_name(args.ausgabe)
    if base.resolve() != base:
        raise ValueError('Ausgabe darf keine Umleitung sein')
    if args.quelle:
        paths.run_name(args.quelle)
    base.mkdir(exist_ok=False, parents=True)
    config.AC_ROOT = base/'Testspiel'
    config.AC_ROOT.mkdir(exist_ok=False)
    if args.quelle:
        os.environ['HD_INPUT_RUN'] = paths.run_name(args.quelle)
    config.HD_MONTAGE = base/'Montage'
    config.HD_MONTAGE.mkdir(exist_ok=False)
    print('Isolierter Export', config.AC_ROOT, flush=True)


def navi_output(navi, folder):
    navi.NETZ = folder/'navi_netz.txt'
    navi.SKRIPT = folder/'navi.lua'
    navi.APP = folder/'navi_app'/'heidelberg_navi'
    navi.APP_AA = folder/'navi_aa'/'heidelberg_navi'
    navi.VERBOTE_PKL = folder/'abbiegeverbote.pkl'

def complete(root, source, packages):
    """Erst nach erfolgreichem Navi- und App-Export den PC-Teil freigeben."""
    import config
    import json
    from hd_build_paths import run_name
    track = root/'Testspiel/content/tracks'/config.TRACK_NAME
    for name in ('models_komplett.ini','models_autobahn.ini','models_heidelberg.ini',
                 'extension/navi_netz.txt','extension/ext_config.ini'):
        if (track/name).stat().st_size < 16:
            raise ValueError(f'Unvollständiger Export: {name}')
    details = dict(source=run_name(source) if source else None,output=root.name,
                   pakete=packages.name if packages else None)
    tmp = root/'strassen.tmp'
    tmp.write_text(json.dumps(details,indent=2),encoding='utf-8')
    tmp.replace(root/'strassen.json')
