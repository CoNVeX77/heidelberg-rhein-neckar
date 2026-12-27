"""Emmertsgrund und Boxberg in einen fertigen Export einsetzen.

- drei Zusatzmodelle: emmertsgrund_strassen.kn5 (Wohnstraßen, Gehwege, Rinnen, Gelände, Kollision), emmertsgrund.kn5 (181 Häuser
  mit Fenstern und Balkonen), emmertsgrund_ausstattung.kn5 (Bäume, Laternen, Autos, Parkplatzbelag, Kanaldeckel)
- blendet in den vorhandenen Modellen aus, was sie ersetzen. Dort ändern sich nur Indexlisten: Eckpunkte und Netze bleiben,
  hd_bruecken.py und andere Stufen finden ihre Punkte weiter. Ein zweiter Lauf ändert nichts mehr.
- Lichtpunkte der neuen Laternen für ext_config.ini, zwei Teleportziele

  python hd_emmertsgrund.py KARTENORDNER ZIEL [ZUSATZMODELLE]    nur geänderte und neue Dateien nach ZIEL
Erzeugt wird alles von emmertsgrund_bau.py, _unterschied.py, _bauten.py, _ausstattung.py und _weg.py."""
import hashlib
import json
import lzma
import pickle
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import kn5_read

HIER = Path(__file__).resolve().parent
ORDNER = HIER / "emmertsgrund"
MODELLE = ("emmertsgrund_strassen", "emmertsgrund", "emmertsgrund_ausstattung")
LAYOUTS = ("heidelberg", "komplett")
TOL = .03


def merkmal(t):
    """Dreiecke (n, 3, 3) -> Schwerpunkt und sortierte Seitenlängen"""
    t = np.asarray(t, float)
    e = np.sort(np.stack([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], 1), 1)
    return np.c_[t.mean(1), e]


def ausblenden(datei, ziel, weg):
    """weg: {(Material, sichtbar): Dreiecke}. Nur die Indexlisten ändern sich -> {Material: (gefunden, gesucht)}"""
    from scipy.spatial import cKDTree
    datei = Path(datei)
    roh = datei.read_bytes()
    _, M, netze, _ = kn5_read.read(datei)
    such = {k: (cKDTree(merkmal(t)), [], t.min((0, 1)) - 1, t.max((0, 1)) + 1) for k, t in weg.items()}
    stueck, pos = [], 0
    for m in netze:
        k = M[m["mat"]]["name"], m["renderable"]
        i = m["i"]
        if k not in such or not len(i) or (i == i[:1, :1]).all():
            continue
        b, da, lo, hi = such[k]
        t = m["v"][i][:, :, :3]
        n = np.flatnonzero(((t.max(1) >= lo) & (t.min(1) <= hi)).all(1))
        if not len(n):
            continue
        f = merkmal(t[n])
        w = b.query(f, distance_upper_bound=TOL)[0] <= TOL
        if not w.any():
            continue
        da.append(f[w])
        raus = np.zeros(len(i), bool)
        raus[n[w]] = True
        io, ni = m["vertex_offset"] + len(m["v"]) * 44, len(i) * 3
        if struct.unpack_from("<I", roh, io)[0] != ni:
            raise ValueError(f"{datei.name}: Indexliste von {m['name']}")
        neu = (np.zeros((1, 3)) if raus.all() else i[~raus]).astype(np.uint16)      # leeres Netz: ein entartetes Dreieck
        stueck += [roh[pos:io], struct.pack("<I", neu.size), neu.tobytes()]
        pos = io + 4 + ni * 2
    if stueck:
        (Path(ziel) / datei.name).write_bytes(b"".join([*stueck, roh[pos:]]))
    aus = {}
    for k, (b, da, _, _) in such.items():                                            # doppelseitige Flächen haben dasselbe Merkmal
        n = int((cKDTree(np.concatenate(da)).query(b.data, distance_upper_bound=TOL)[0] <= TOL).sum()) if da else 0
        aus[f"{k[0]}{'' if k[1] else ' (Kollision)'}"] = n, b.n
    return aus


def _auftrag(a):
    return Path(a[0]).name, ausblenden(*a)


def eintragen(text, name):
    if re.search(rf"(?m)^FILE={re.escape(name)}\.kn5\r?$", text):
        return text
    nl = "\r\n" if "\r\n" in text else "\n"
    i = max(map(int, re.findall(r"\[MODEL_(\d+)\]", text))) + 1
    return text.rstrip() + nl * 2 + nl.join([f"[MODEL_{i}]", f"FILE={name}.kn5", "POSITION=0,0,0", "ROTATION=0,0,0", ""])


def listen(quelle, ziel=None):
    """Zusatzmodelle in die Modelllisten eintragen (ziel None: an Ort und Stelle)"""
    for l in LAYOUTS:
        p = Path(quelle) / f"models_{l}.ini"
        if p.is_file():
            t = p.read_bytes().decode("utf-8")
            for n in MODELLE:
                t = eintragen(t, n)
            (Path(ziel or quelle) / p.name).write_bytes(t.encode("utf-8"))


MARKE = "; Emmertsgrund und Boxberg: Laternen (hd_emmertsgrund.py)"


def ext_config(text):
    """Lichtkegel der neuen Laternen anhängen, einmalig"""
    if MARKE in text:
        return text
    import lamps
    p = json.loads((ORDNER / "laternen.json").read_text())["neu"]
    nl = "\r\n" if "\r\n" in text else "\n"
    s = f"\n{MARKE}\n[LIGHT_SERIES_...]\nACTIVE = 1\nDESCRIPTION = Strassenlaternen Emmertsgrund und Boxberg, {len(p)} Lichter\n{lamps._LIGHT_PARAMS}"
    s += "".join(f"POSITION_{i} = {x:.2f}, {y:.2f}, {z:.2f}\n" for i, (x, y, z) in enumerate(p))
    return text.rstrip() + nl + s.replace("\n", nl)


def teleports(text):
    """Zwei Ziele an teleports_csp_extra_options.ini anhängen, einmalig"""
    nl = "\r\n" if "\r\n" in text else "\n"
    i = max([-1, *map(int, re.findall(r"(?m)^POINT_(\d+) *=", text))])
    neu = []
    for z in json.loads((ORDNER / "teleports.json").read_text(encoding="utf-8")):
        if f"= {z['name']}" not in text:
            i += 1
            neu += [f"POINT_{i} = {z['name']}", f"POINT_{i}_POS = " + ", ".join(f"{w:.2f}" for w in z["pos"]),
                    f"POINT_{i}_HEADING = {z['heading']}", f"POINT_{i}_GROUP = Orte", ""]
    return text.rstrip() + nl * 2 + nl.join(neu) if neu else text


def anwenden(dst, ordner, modelle=None, procs=4):
    """Geänderte Kopien und Zusatzmodelle nach ORDNER -> {Datei: {Material: (gefunden, gesucht)}}"""
    dst, ordner = Path(dst), Path(ordner)
    if modelle is None:
        from config import BUILD
        modelle = BUILD / "abschluss"
    weg = pickle.loads(lzma.decompress((ORDNER / "weg.pkl.xz").read_bytes()))
    fertig = all((dst / f"{n}.kn5").is_file() for n in MODELLE)
    with ProcessPoolExecutor(procs) as p:
        auf = sorted(((dst / d, ordner, g) for d, g in weg.items() if (dst / d).is_file()), key=lambda a: -a[0].stat().st_size)
        bericht = dict(p.map(_auftrag, auf))
    fehlt = {d: {k: v for k, v in g.items() if v[0] < v[1]} for d, g in bericht.items()}
    fehlt = {d: g for d, g in fehlt.items() if g}
    if fehlt and not fertig:
        raise SystemExit(f"Emmertsgrund: nicht gefunden, Stufe neu rechnen: {fehlt}")      # sonst stünde altes und neues doppelt
    summen = json.loads((ORDNER / "zusatz.json").read_text(encoding="utf-8"))
    for n in MODELLE:
        q = Path(modelle) / f"{n}.kn5"
        if hashlib.sha256(q.read_bytes()).hexdigest() != summen[n]:
            raise SystemExit(f"Emmertsgrund: {q} passt nicht zu emmertsgrund/weg.pkl.xz")
        shutil.copyfile(q, ordner / f"{n}.kn5")
    return bericht


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    b = anwenden(*sys.argv[1:4])
    for d, g in b.items():
        a, n = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
        print(f"{d}: {a} von {n} Dreiecken ausgeblendet", {k: v for k, v in g.items() if v[0] < v[1]} or "")
    listen(sys.argv[1], sys.argv[2])
    for d, f in (("extension/ext_config.ini", ext_config), ("teleports_csp_extra_options.ini", teleports)):
        z = Path(sys.argv[2]) / d
        z.parent.mkdir(exist_ok=True)
        z.write_bytes(f((Path(sys.argv[1]) / d).read_bytes().decode("utf-8")).encode("utf-8"))
