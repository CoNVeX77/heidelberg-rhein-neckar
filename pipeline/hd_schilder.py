"""Wegweiser aus der Fahrbahn: setzt auf der fertigen signs.kn5 auf.

nav_signs.py prüft beim Aufstellen nur den Mastpunkt, die 2,30 m lange Tafel ragt an kurzen Verbindungsarmen über die nächste
Fahrbahn. hd_schilder.json nennt je Schild Erkennungsort und Maßnahme (AC-Koordinaten x, z; y = Höhe - 100):

  verschieben   Mast und Tafeln als starres Paket um d = (dx, dy, dz), vorher um drehen Grad um den Mast (x nach z)
  entfernen     alle Ecken auf den Mastfuß legen, die Dreiecke haben dann keine Fläche mehr
  mast_tief     nur die vier unteren Mastecken um d[1] senken

"schilder" sind Wegweiser aus build/paket78/schilder/nav_signs.json (Nummer = Zeile), erkannt an 14 Ecken je Tafel und 8 je Mast.
"teile" sind andere Schilder und Leitpfosten, erkannt als zusammenhängende Netzteile (Netzart, Eckenzahl, Mitte).
Geschrieben werden nur Eckpunkte (bei Drehung auch Normale und Tangente) und center/radius der berührten Netze; Dateigröße,
Netzzahl und Indexlisten bleiben. Passt ein Schild nicht genau, bricht die Stufe ab. Ist die Datei schon bearbeitet, schreibt
sie nichts. Nach einem Neubau mit anderen Standorten muss hd_schilder.json neu gerechnet werden.

  python -B hd_schilder.py QUELLORDNER ZIELORDNER"""
from collections import defaultdict
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

import kn5_read

DATEI = "signs.kn5"
DATEN = Path(__file__).with_name("hd_schilder.json")
TOL = .006                                                 # m: Fangradius je Ecke (float32 bei 15 km: 1 mm)
TAFEL, MAST = 14, 8                                        # Ecken je Tafel und je Mast
STELLEN = (.05, 2.05, 2.35)                                # Tafelecken längs t ab dem Standort, quer +-0,02
MASTMITTE = .07


def muster(q, t):
    """Soll-Lage der Tafel- und Mastecken in x/z."""
    q, t = np.asarray(q, float), np.asarray(t, float)
    r = np.array([-t[1], t[0]])
    m = q + MASTMITTE * t
    return (np.array([q + a * t + s * r for a in STELLEN for s in (.02, -.02)]),
            np.array([m + a * t + b * r for a in (-.035, .035) for b in (-.035, .035)]))


def drehung(grad):
    w = np.radians(grad)
    return np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])


def fusspunkt(s):
    """Mitte des Mastfußes: dorthin fallen beim Entfernen alle Ecken."""
    m = np.array(s["mast"], float) if "mast" in s else np.array(s["q"], float) + MASTMITTE * np.array(s["t"], float)
    return np.array([m[0], s["y0"], m[1]])


def ziel_ort(s):
    """Standort und Richtung nach der Maßnahme."""
    q, t = np.array(s["q"], float), np.array(s["t"], float)
    if s["massnahme"] != "verschieben":
        return q, t
    t2 = drehung(s.get("drehen", 0)) @ t
    return q + MASTMITTE * t + [s["d"][0], s["d"][2]] - MASTMITTE * t2, t2


class Ecken:
    """Alle Ecken einer Netzart mit Rückweg zu Netz und Eckennummer."""

    def __init__(self, meshes, art):
        ids = [j for j, m in enumerate(meshes) if m["name"].startswith(art) and len(m["v"])]
        self.v = np.concatenate([meshes[j]["v"][:, :3] for j in ids] or [np.zeros((0, 3))]).astype(float)
        self.netz = np.concatenate([np.full(len(meshes[j]["v"]), j) for j in ids] or [np.zeros(0, int)])
        self.nr = np.concatenate([np.arange(len(meshes[j]["v"])) for j in ids] or [np.zeros(0, int)])
        self.baum = cKDTree(self.v[:, [0, 2]])

    def fang(self, orte):
        return np.array(sorted({i for h in self.baum.query_ball_point(orte, TOL) for i in h}), int)

    def paare(self, i):
        return [(int(a), int(b)) for a, b in zip(self.netz[i], self.nr[i])]


def _wegweiser(nav, pole, s):
    """-> (Zustand "alt" | "neu", Ecken [(Netz, Nr)], davon Mastfuß)"""
    n, y0, art = TAFEL * s["tafeln"], s["y0"], s["massnahme"]

    def suche(q, t, y):
        a, b = muster(q, t)
        i, j = nav.fang(a), pole.fang(b)
        if art == "entfernen" or len(j) == 0:
            pass
        elif abs(pole.v[j, 1].min() - y) > TOL:
            return None
        return i, j
    alt = suche(s["q"], s["t"], y0)
    if art == "entfernen":
        m = np.array(s["q"], float) + MASTMITTE * np.array(s["t"], float)
        i, j = nav.fang(m[None]), pole.fang(m[None])
        if len(i) == n and len(j) == MAST and not len(alt[0]) and np.ptp(np.r_[nav.v[i, 1], pole.v[j, 1], y0]) < TOL:
            return "neu", [], []
    else:
        q2, t2 = ziel_ort(s)
        neu = suche(q2, t2, y0 + s["d"][1])
        if neu and len(neu[0]) == n and len(neu[1]) == MAST and (art == "mast_tief" or alt is None or not len(alt[1])):
            # 2 m längs verschoben liegen neue Tafelecken auf dem alten Muster, nur der Mast entscheidet
            return "neu", [], []
    if alt is None or len(alt[0]) != n or len(alt[1]) != MAST or abs(pole.v[alt[1], 1].min() - y0) > TOL:
        raise ValueError(f"Schild {s['nr']}: {None if alt is None else (len(alt[0]), len(alt[1]))} statt {(n, MAST)} Ecken, "
                         "hd_schilder.json passt nicht zur signs.kn5")
    i, j = alt
    fuss = j[pole.v[j, 1] < y0 + TOL]
    if len(fuss) != 4:
        raise ValueError(f"Schild {s['nr']}: {len(fuss)} Ecken am Mastfuß")
    return "alt", nav.paare(i) + pole.paare(j), pole.paare(fuss)


def _komponenten(m):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i, n = m["i"].astype(int), len(m["v"])
    return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (n, n)), False)[1]


def _teile(meshes, s, merk):
    """Schild ohne festes Eckenmuster: jedes Teil genau einmal mit Eckenzahl und Mitte, am alten oder am neuen Ort."""
    funde, weg = {"alt": [], "neu": []}, s["massnahme"] == "entfernen"
    if weg and len({(a, n) for a, n, _ in s["teile"]}) < len(s["teile"]):
        raise ValueError(f"Schild {s['nr']}: gleiche Teile sind nach dem Entfernen nicht unterscheidbar")
    for art, anzahl, mitte in s["teile"]:
        mitte = np.array(mitte, float)
        for lage, soll in (("alt", mitte), ("neu", fusspunkt(s) if weg else mitte + s["d"])):
            treffer = []
            for j, m in enumerate(meshes):
                if not m["name"].startswith(art) or not len(m["i"]) or np.linalg.norm(soll - m["center"]) > m["radius"] + 1:
                    continue
                if j not in merk:
                    merk[j] = _komponenten(m)
                v = m["v"][:, :3].astype(float)
                nah = np.unique(merk[j][np.linalg.norm(v - soll, axis=1) < 2 + 3 * art.startswith("sign_pole")])
                for c in nah:
                    k = np.flatnonzero(merk[j] == c)
                    if len(k) == anzahl and np.linalg.norm((v[k].min(0) + v[k].max(0)) / 2 - soll) < TOL and (
                            not weg or (np.ptp(v[k], 0).max() < TOL) == (lage == "neu")):
                        treffer.append([(j, int(x)) for x in k])
            if len(treffer) == 1:
                funde[lage].append(treffer[0])
            elif treffer:
                raise ValueError(f"Schild {s['nr']}: Teil {art} mehrfach gefunden")
    voll = len(s["teile"])
    if len(funde["alt"]) == voll and not funde["neu"]:
        return "alt", [p for t in funde["alt"] for p in t], []
    if len(funde["neu"]) == voll and not funde["alt"]:
        return "neu", [], []
    raise ValueError(f"Schild {s['nr']}: {len(funde['alt'])} von {voll} Teilen gefunden, hd_schilder.json passt nicht zur signs.kn5")


def pruefe_liste(daten, nav):
    """hd_schilder.json gegen die Standortliste des Kartenbaus."""
    if sum(a[0] == "wegweiser" for a in nav) != daten["wegweiser_gesamt"]:
        raise ValueError("nav_signs.json: andere Zahl Wegweiser, hd_schilder.json neu rechnen")
    for s in daten["schilder"]:
        a = nav[s["nr"]] if s["nr"] < len(nav) else [None]
        if a[0] != "wegweiser" or max(abs(a[1] - 476000 - s["q"][0]), abs(5469000 - a[2] - s["q"][1]),
                                      abs(a[3] - s["t"][0]), abs(-a[4] - s["t"][1])) > .001:
            raise ValueError(f"nav_signs.json: Zeile {s['nr']} passt nicht zu hd_schilder.json")


def kugel_offset(m):
    """Stelle von center/radius: Ecken, Indexzahl, Indizes, dann mat, layer, lod_in, lod_out."""
    return m["vertex_offset"] + len(m["v"]) * 44 + 4 + m["i"].size * 2 + 16


def aendern(raw, daten):
    """-> (neue Bytes | None, wenn schon bearbeitet, Bericht)"""
    import tempfile
    if isinstance(raw, (bytes, bytearray)):                # kn5_read liest nur Dateien
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / DATEI
            f.write_bytes(raw)
            meshes = kn5_read.read(f)[2]
    else:
        raw, meshes = Path(raw).read_bytes(), kn5_read.read(raw)[2]
    nav, pole = Ecken(meshes, "sign_nav"), Ecken(meshes, "sign_pole")
    merk, liste, besitzer = {}, [], {}
    for s in daten["schilder"]:
        liste.append((s, *_wegweiser(nav, pole, s)))
    for s in daten["teile"]:
        liste.append((s, *_teile(meshes, s, merk)))
    neu = sum(x[1] == "neu" for x in liste)
    if neu == len(liste):
        return None, dict(schon_bearbeitet=neu)
    if neu:
        raise ValueError(f"signs.kn5 halb bearbeitet: {neu} von {len(liste)} Schildern am neuen Ort")
    for k, (s, _, ecken, _) in enumerate(liste):
        for p in ecken:
            if p in besitzer:
                raise ValueError(f"Schild {s['nr']}: Ecke gehört auch zu {liste[besitzer[p]][0]['nr']}")
            besitzer[p] = k
    netze = defaultdict(dict)
    for (j, i), k in besitzer.items():
        netze[j][i] = k
    werte = {}
    for j, e in netze.items():
        m = meshes[j]
        w = np.full(len(m["v"]), -1)
        w[list(e)] = list(e.values())
        d = w[m["i"].astype(int)]
        if (d != d[:, :1]).any():
            raise ValueError(f"{m['name']}: Dreieck mit fremden Ecken")
        if struct.unpack_from("<4f", raw, kugel_offset(m)) != (*m["center"], m["radius"]):
            raise ValueError(f"{m['name']}: center/radius nicht gefunden")
        werte[j] = m["v"].copy()
    for s, _, ecken, fuss in liste:
        art, d = s["massnahme"], s.get("d")
        for j, i in fuss if art == "mast_tief" else ecken:
            v = werte[j][i]
            p = v[:3].astype(float)
            if art == "entfernen":
                v[:3] = fusspunkt(s)
                continue
            if art == "mast_tief":
                v[1] = p[1] + d[1]
                continue
            if s.get("drehen"):
                R = drehung(s["drehen"])
                m = np.array(s["q"], float) + MASTMITTE * np.array(s["t"], float)
                p[[0, 2]] = R @ (p[[0, 2]] - m) + m
                for a in ([3, 5], [8, 10]):
                    v[a] = R @ v[a].astype(float)
            v[:3] = p + d
    out, mitte_neu = bytearray(raw), 0
    for j, v in werte.items():
        m = meshes[j]
        out[m["vertex_offset"]:m["vertex_offset"] + v.nbytes] = v.tobytes()
        lo, hi = v[:, :3].min(0), v[:, :3].max(0)          # wie kn5.py
        kugel = struct.pack("<4f", *((lo + hi) / 2).tolist(), float(np.linalg.norm(hi - lo) / 2) + .01)
        o = kugel_offset(m)
        mitte_neu += kugel != raw[o:o + 16]
        out[o:o + 16] = kugel
    n = defaultdict(int)
    for s, *_ in liste:
        n[s["massnahme"]] += 1
    return bytes(out), dict(n, netze=len(werte), ecken=len(besitzer), kugeln=mitte_neu)


def anwenden(dst, ziel, daten=None, nav=None):
    """dst/signs.kn5 lesen, geänderte Datei nach ziel/ schreiben. -> [Dateinamen], leer, wenn schon bearbeitet."""
    dst, ziel = Path(dst), Path(ziel)
    if dst.resolve() == ziel.resolve():
        raise ValueError("Quelle und Ziel gleich")
    daten = json.loads(DATEN.read_text(encoding="utf-8")) if daten is None else daten
    if nav is None:
        from config import BUILD
        nav = Path(BUILD) / "paket78" / "schilder" / "nav_signs.json"
        if not nav.is_file():
            raise ValueError(f"Standortliste fehlt: {nav}")
    if Path(nav).is_file():
        pruefe_liste(daten, json.loads(Path(nav).read_text(encoding="utf-8")))
    neu, bericht = aendern(dst / DATEI, daten)
    print("  Schilder", bericht, flush=True)
    if neu is None:
        return []
    if len(neu) != (dst / DATEI).stat().st_size:
        raise ValueError("Dateigröße geändert")
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / DATEI).write_bytes(neu)
    return [DATEI]


if __name__ == "__main__":
    print(anwenden(*sys.argv[1:3]))
