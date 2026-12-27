"""L 590 mit geglätteten Einmündungen in einen fertigen Export einsetzen.

Kein Zusatzmodell: Die alten Dreiecke werden wie in hd_emmertsgrund.py über die Indexlisten ausgeblendet, die neuen kommen in dasselbe Netz
derselben Datei. So bleiben Texturen, Materialien und Zahl der Netze gleich; zwei Zusatzmodelle hätten 282 MB Texturen doppelt geladen.
Läuft nach hd_campus und hd_reichartshausen und vor planke_weg und hd_bruecken. Ein zweiter Lauf ändert nichts mehr.

  python hd_l590.py KARTENORDNER ZIEL    nur geänderte Dateien nach ZIEL
Erzeugt wird alles von l590_feld.py und l590_weg.py."""
import os
import hashlib
import json
import lzma
import pickle
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import kn5_read
from hd_emmertsgrund import ausblenden

ORDNER = Path(__file__).resolve().parent / "l590"
DATEN = ("weg.pkl.xz", "neu.pkl.xz")
GRENZE = 65535                          # Eckpunkte je Netz, die Indexlisten sind 16 Bit breit


def laden(name):
    return pickle.loads(lzma.decompress((ORDNER / name).read_bytes()))


def drin(netze, neu):
    """stehen die neuen Eckpunkte schon am Ende ihrer Netze? Die Brückenstufe darf einzelne davon bewegt haben."""
    for nr, name, v, _ in neu:
        if nr >= len(netze) or netze[nr]["name"] != name:
            raise SystemExit(f"L 590: Netz {nr} {name} fehlt, Stufe neu rechnen")
        alt = netze[nr]["v"]
        if len(alt) < len(v) or (np.abs(alt[-len(v):, :3] - v[:, :3]).max(1) < 1e-3).mean() < .98:
            return False
    return True


def anfuegen(datei, neu):
    """neue Dreiecke an die Netze hängen, Datei an Ort und Stelle -> Zahl der Dreiecke"""
    datei = Path(datei)
    roh = datei.read_bytes()
    netze = kn5_read.read(datei)[2]
    stueck, pos, n = [], 0, 0
    for nr, name, v, i in sorted(neu, key=lambda x: x[0]):
        m = netze[nr]
        av, ai = m["v"], m["i"].astype(np.int64)
        if len(ai) == 1 and (ai == ai[0, 0]).all():                             # ganz ausgeblendetes Netz: das entartete Dreieck weg
            ai = ai[:0]
        if len(av) + len(v) > GRENZE:                                           # Platz schaffen: Eckpunkte ohne Dreieck weg
            da = np.zeros(len(av), bool)
            da[ai.ravel()] = True
            ai = (np.cumsum(da) - 1)[ai]
            av = av[da]
        if len(av) + len(v) > GRENZE:
            raise SystemExit(f"L 590: {datei.name} {name} hat zu viele Eckpunkte ({len(av)} + {len(v)})")
        vo = m["vertex_offset"]
        ende = vo + len(m["v"]) * 44 + 4 + m["i"].size * 2
        mat, lage, ein, aus, cx, cy, cz, r = struct.unpack_from("<IIffffff", roh, ende)
        r = max(r, float(np.linalg.norm(v[:, :3] - [cx, cy, cz], axis=1).max()) + .01)
        nv, ni = np.concatenate([av, v]).astype("<f4"), np.concatenate([ai, i + len(av)]).astype("<u2")
        stueck += [roh[pos:vo - 4], struct.pack("<I", len(nv)), nv.tobytes(), struct.pack("<I", ni.size), ni.tobytes(), struct.pack("<IIffffff", mat, lage, ein, aus, cx, cy, cz, r)]
        pos = ende + 32
        n += len(i)
    datei.write_bytes(b"".join([*stueck, roh[pos:]]))
    return n


def ext_config(text):
    """Lichter der mit dem Boden versetzten Laternen nachziehen, ein zweiter Lauf ändert nichts"""
    import hd_lichter
    return hd_lichter.versetzen(text, [(x, y, z, y + d) for x, y, z, d in json.loads((ORDNER / "laternen_versetzt.json").read_text())], "L 590")


def _auftrag(a):
    quelle, ordner, weg, neu = a
    if drin(kn5_read.read(quelle)[2], neu):
        return quelle.name, None
    b = ausblenden(quelle, ordner, weg)
    if all(x[0] >= x[1] for x in b.values()):
        anfuegen(ordner / quelle.name, neu)
    return quelle.name, b


def anwenden(dst, ordner, modelle=None, procs=4):
    """Geänderte Kopien nach ORDNER -> {Datei: {Material: (gefunden, gesucht)}}; schon eingesetzte Dateien fehlen darin. modelle wird nicht gebraucht."""
    dst, ordner = Path(dst), Path(ordner)
    summen = json.loads((ORDNER / "zusatz.json").read_text(encoding="utf-8"))
    for n in DATEN:
        if hashlib.sha256((ORDNER / n).read_bytes()).hexdigest() != summen[n]:
            raise SystemExit(f"L 590: {n} passt nicht zu l590/zusatz.json")
    weg, neu = (laden(n) for n in DATEN)
    auf = sorted(((dst / d, ordner, weg[d], neu[d]) for d in weg if (dst / d).is_file()), key=lambda a: -a[0].stat().st_size)
    with ProcessPoolExecutor(procs) as p:
        bericht = {d: b for d, b in p.map(_auftrag, auf) if b is not None}
    fehlt = {d: {k: v for k, v in g.items() if v[0] < v[1]} for d, g in bericht.items()}
    fehlt = {d: g for d, g in fehlt.items() if g}
    if fehlt:
        for d in bericht:
            (ordner / d).unlink(missing_ok=True)
        raise SystemExit(f"L 590: nicht gefunden, Stufe neu rechnen: {fehlt}")
    return bericht


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    b = anwenden(*sys.argv[1:3], procs=int(os.environ.get("L590_PROZESSE", 4)))
    for d, g in b.items():
        print(f"{d}: {sum(v[0] for v in g.values())} von {sum(v[1] for v in g.values())} Dreiecken ersetzt")
    print(len(b), "Dateien geändert")
    x = Path(sys.argv[1]) / "extension/ext_config.ini"
    if x.is_file():
        (Path(sys.argv[2]) / "extension").mkdir(exist_ok=True)
        (Path(sys.argv[2]) / "extension/ext_config.ini").write_bytes(ext_config(x.read_bytes().decode("utf-8")).encode("utf-8"))
