"""B 36 über die Casterfeldstraße in Mannheim: Deck und Rampen auf die Höhe des Oberflächenmodells heben
.

Der Brückenweg endet in den Kartendaten 7 m vor dem Widerlager, das Anschlussstück nahm die Höhe der Unterführung an. Das Deck
fiel nach Süden 1,6 m zu tief ab, dahinter kippten zwei Äste gegeneinander. Die Pakete P36 bis P38 prüfen ihren Eingangsblock
per Prüfsumme und bleiben unverändert, die Anhebung sitzt deshalb hinter dem fertigen Block (hd_abschluss.py).

fahrbahn36/b36.npz enthält für die Umgebung alle Punkte zweier Blockbauten ohne und mit HOEHEN. Beide haben dieselben Punkte,
nur andere Höhen. Punkte des fertigen Blocks bekommen die Höhe des Baus mit HOEHEN; Teile aus P37/P38 und Modelle, die auf der
Fläche stehen, wandern um den Unterschied mit. Dateigrößen ändern sich nicht.

  python hd_b36.py daten ALT.kn5 NEU.kn5       npz neu erzeugen (zwei Bauten von block_463_5476 aus build._job)
  python hd_b36.py anwenden QUELLORDNER ZIELORDNER
  python hd_b36.py ki ALT.aip NEU.aip          nur einmal je KI-Paket; ein neu gerechnetes Netz hat die Höhen schon (hoehen())"""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

import kn5_read

DATEN = Path(__file__).with_name("fahrbahn36") / "b36.npz"
BLOCK = "block_463_5476.kn5"
NEBEN = ("signs.kn5", "guardrails.kn5", "p13_saeume_0.kn5", "zaeune_463_5476.kn5", "fahrbahndetails_463_5476.kn5")
MITTE, RADIUS = np.array([464585.0 - 476000, 5469000 - 5477035.0]), 80.0
# Höhen aus dem Oberflächenmodell. Gelten für das KI-Netz und für die Probebauten zu b36.npz, nicht für den normalen Blockbau.
DECK = {149877981: (101.33, 101.62, 0.0)}
KNOTEN = {26168340: (None, 101.33, -25.0), 447916557: (101.62, 101.63, 0.0), 7990570: (101.63, None, -34.0),
          156559002: (101.63, None, 0.0)}


def hoehen():
    """Straßenprofile auf die neue Höhe stellen (vor dem ersten Profilabruf aufrufen)."""
    import bridges
    import roads
    bridges.DECK_FIX.update(DECK)
    roads._NODE_FIX.update(KNOTEN)


def art(name):
    for a in ("1ROAD_sw", "1ROAD_br", "1ROAD_trk", "1ROAD", "1GRASS", "gutter", "markings", "bridge", "1WALL"):
        if name.startswith(a):
            return a
    return None


def _nah(v):
    return np.hypot(v[:, 0] - MITTE[0], v[:, 2] - MITTE[1]) < RADIUS


def daten(alt, neu):
    punkte, dreiecke = {}, []
    a, b = kn5_read.read(Path(alt))[2], kn5_read.read(Path(neu))[2]
    assert len(a) == len(b)
    for m, n in zip(a, b):
        va, vn = m["v"], n["v"]
        assert m["name"] == n["name"] and np.array_equal(va[:, [0, 2]], vn[:, [0, 2]]) and np.array_equal(m["i"], n["i"])
        dy, k = vn[:, 1].astype(float) - va[:, 1], art(m["name"])
        assert np.all(_nah(va)[abs(dy) > 2e-3]), m["name"]
        if k is None or not _nah(va).any():
            assert not np.any(abs(dy) > 2e-3), m["name"]
            continue
        w = _nah(va)
        punkte.setdefault(k, []).append(np.c_[va[w, :3], vn[w, 1], vn[w, 3:6], va[w, 3:6]])
        if k.startswith("1ROAD") or k == "1GRASS":
            t = m["i"].astype(int)
            t = t[w[t].all(1)]
            dreiecke.append(np.concatenate([va[t][:, :, :3], dy[t][:, :, None]], 2))
    np.savez_compressed(DATEN, dreiecke=np.concatenate(dreiecke).astype("f4"),
                        **{"p_" + k: np.concatenate(v).astype("f4") for k, v in punkte.items()})


class Feld:
    """Höhenunterschied der Fläche, zu der ein Punkt gehört (unter der Brücke liegt eine zweite Ebene)."""

    def __init__(self, dreiecke):
        self.t = dreiecke.astype(float)
        self.lo, self.hi = self.t[:, :, [0, 2]].min(1) - 1e-4, self.t[:, :, [0, 2]].max(1) + 1e-4
        p = self.t.reshape(-1, 4)
        self.p, self.kd = p, cKDTree(p[:, [0, 2]])

    def an(self, x, y, z):
        """-> (Höhenunterschied, Abstand zur Fläche in der Höhe)"""
        k = np.flatnonzero((self.lo[:, 0] <= x) & (self.hi[:, 0] >= x) & (self.lo[:, 1] <= z) & (self.hi[:, 1] >= z))
        best = None
        for a, b, c in self.t[k]:
            det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
            if abs(det) < 1e-9:
                continue
            u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det
            v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det
            if min(u, v, 1 - u - v) < -1e-6:
                continue
            q = u * a + v * b + (1 - u - v) * c
            if best is None or abs(q[1] - y) < abs(best[1]):
                best = (q[3], y - q[1])
        if best is None:
            d, i = self.kd.query([x, z], k=8)
            q = self.p[i[np.argmin(abs(self.p[i, 1] - y) + d)]]
            best = (q[3] * float(np.clip((3 - d[0]) / 2, 0, 1)), y - q[1])
        return best


# Südliches Widerlager: Achse vom Deckende nach Norden, Bereich längs und quer. Dort blieben im Probebau die Außenkanten stehen.
FUSS = np.array([464582.3 - 476000, 5469000 - 5477027.9])
LAENGS = np.array([17.7, -40.1]) / np.hypot(17.7, 40.1)
FLUEGEL = (-19.5, 48.0), (-9.7, 5.9)              # das Deck biegt nach Norden um 12 % ab


def rand(feld, alt, v, neu, hoch):
    """Brüstung, Flügelmauer und Gehwegrand am Widerlager so weit heben wie die Straße daneben, höchstens hoch m darüber"""
    quer = np.array([-LAENGS[1], LAENGS[0]])
    p = v[:, [0, 2]] - FUSS
    s, q = p @ LAENGS, p @ quer
    neu, n = neu.copy(), 0
    bogen = .12 * np.maximum(s, 0)
    q = q - bogen
    for j in np.flatnonzero((s > FLUEGEL[0][0]) & (s < FLUEGEL[0][1]) & (q > np.where(s < 0, FLUEGEL[1][0], -6.0)) & (q < FLUEGEL[1][1])):
        x, z = FUSS + s[j] * LAENGS + (np.clip(q[j], -4.8, 1.0) + bogen[j]) * quer
        dz, h = feld.an(x, .6, z)
        vorher = .6 - alt.an(x, .6, z)[1]               # Straße im fertigen Block, P36 hat sie gegenüber dem Probebau geglättet
        dz += .6 - h - vorher
        if not 0 < dz < 1.75:                           # Vergleichspunkt liegt neben dem Deck
            continue
        ziel = v[j, 1] + dz * float(np.clip((v[j, 1] - vorher + 1.0) / .6, 0, 1))
        ziel = min(ziel, vorher + dz + hoch)
        if ziel > neu[j] + .004:
            neu[j], n = ziel, n + 1
    return neu, n


def _schreiben(raw, m, ids, y, normalen=None):
    v = np.frombuffer(raw, "<f4", count=m["v"].size, offset=m["vertex_offset"]).reshape(-1, 11)
    v[ids, 1] = y
    if normalen is not None:
        v[ids, 3:6] = normalen


def block(quelle):
    """-> (Bytes des angehobenen Blocks, Bericht)"""
    d = np.load(DATEN)
    feld = Feld(d["dreiecke"])
    raw, bericht = bytearray(quelle.read_bytes()), {}
    meshes, strasse = kn5_read.read(quelle)[2], []
    for m in meshes:
        if art(m["name"]) in ("1ROAD", "1ROAD_br"):
            t = m["v"][:, :3][m["i"].astype(int)]
            t = t[np.hypot(t[:, 0, 0] - FUSS[0], t[:, 0, 2] - FUSS[1]) < 40]
            strasse.append(np.concatenate([t, np.zeros((len(t), 3, 1))], 2))
    alt = Feld(np.concatenate(strasse))
    for m in meshes:
        k = art(m["name"])
        if k is None:
            continue
        ids = np.flatnonzero(_nah(m["v"]))
        if not len(ids):
            continue
        v = m["v"][ids].astype(float)
        neu, nrm, offen = v[:, 1].copy(), v[:, 3:6].copy(), np.ones(len(ids), bool)
        roh = [d["p_" + x] for x in ({"1ROAD": ("1ROAD", "1ROAD_trk")}.get(k, (k,))) if "p_" + x in d]
        if roh:
            p = np.concatenate(roh).astype(float)
            kr = cKDTree(p[:, [0, 2]])
            kl = cKDTree(v[:, [0, 2]])
            for j, (r, l) in enumerate(zip(kr.query_ball_point(v[:, [0, 2]], .004), kl.query_ball_point(v[:, [0, 2]], .004))):
                if not r:
                    continue
                er, el = np.unique(np.round(p[r, 1], 2)), np.unique(np.round(v[l, 1], 2))
                if len(er) == len(el):                  # gleich viele Ebenen übereinander: der Reihe nach zuordnen
                    ziel = er[np.argmin(abs(el - v[j, 1]))]
                    c = [i for i in r if abs(p[i, 1] - ziel) < .011]
                else:
                    c = r
                # P36 hat die Straße bis 1,6 m verschoben, an doppelten Punkten entscheidet zuletzt die Normale
                i = min(c, key=lambda i: abs(p[i, 1] - v[j, 1]) + .3 * np.linalg.norm(p[i, 7:10] - v[j, 3:6]))
                if abs(p[i, 1] - v[j, 1]) > 1.75:
                    continue
                offen[j] = False
                if abs(p[i, 3] - v[j, 1]) > 1e-4:
                    neu[j], nrm[j] = p[i, 3], p[i, 4:7]
        lose = 0
        for j in np.flatnonzero(offen):                 # Betonteile aus P37/P38: mit der Fläche daneben, Fuß bleibt stehen
            dz, _ = feld.an(*v[j, :3])
            fuss = float(np.clip((v[j, 1] + 5.2) / 3.5, 0, 1))
            if abs(dz * fuss) > 1e-3:
                neu[j] += dz * fuss
                lose += 1
        kante = 0
        if k in ("bridge", "1ROAD_sw"):
            neu, kante = rand(feld, alt, v, neu, 1.05 if k == "bridge" else .05)
        w = np.flatnonzero((abs(neu - v[:, 1]) > 1e-4) | (abs(nrm - v[:, 3:6]).max(1) > 1e-3))
        if len(w):
            _schreiben(raw, m, ids[w], neu[w], nrm[w])
            bericht[m["name"]] = dict(punkte=len(w), max=round(float(abs(neu - v[:, 1]).max()), 3), frei=lose, kante=kante, ohne=int(offen.sum()))
    return bytes(raw), bericht


def neben(quelle):
    """Modelle auf der Fläche. Schilder als Ganzes, alles andere je Punkt."""
    feld = Feld(np.load(DATEN)["dreiecke"])
    raw, bericht = bytearray(quelle.read_bytes()), {}
    meshes = [m for m in kn5_read.read(quelle)[2]]
    schilder = quelle.name == "signs.kn5"
    masten = []
    if schilder:
        for m in meshes:
            if "pole" in m["name"]:
                v = m["v"][_nah(m["v"])][:, :3].astype(float)
                for g in _gruppen(v):
                    f = v[g][np.argmin(v[g][:, 1])]
                    masten.append([f[0], f[2], feld.an(*f)[0]])
        masten = np.array(masten).reshape(-1, 3)
    for m in meshes:
        ids = np.flatnonzero(_nah(m["v"]))
        if not len(ids):
            continue
        v = m["v"][ids, :3].astype(float)
        dz = np.zeros(len(ids))
        if schilder:
            for g in _gruppen(v):
                c = v[g].mean(0)
                e = np.hypot(masten[:, 0] - c[0], masten[:, 1] - c[2]) if len(masten) else np.array([9.])
                dz[g] = masten[e.argmin(), 2] if e.min() < 2.5 else 0
        else:
            for j, p in enumerate(v):
                w, h = feld.an(*p)
                dz[j] = w if -1.5 < h < 2.5 else 0
        w = np.flatnonzero(abs(dz) > .004)
        if len(w):
            _schreiben(raw, m, ids[w], v[w, 1] + dz[w])
            bericht[m["name"]] = dict(punkte=len(w), min=round(float(dz.min()), 3), max=round(float(dz.max()), 3))
    return bytes(raw), bericht


def _gruppen(v, abstand=1.3):
    """Punkte eines Netzes nach Standort trennen (Schilder stehen einzeln)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(v):
        return []
    q = cKDTree(v[:, [0, 2]]).query_pairs(abstand, output_type="ndarray")
    n, g = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(v), len(v))), directed=False)
    return [np.flatnonzero(g == i) for i in range(n)]


def anwenden(src, dst):
    """Alle betroffenen Dateien aus src nach dst schreiben. src bleibt unverändert."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("Quelle und Ziel gleich")
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in (BLOCK,) + NEBEN:
        if not (src / name).exists():
            continue
        raw, bericht = (block if name == BLOCK else neben)(src / name)
        if not bericht:
            raise ValueError(f"B 36: {name} ohne Änderung, Eingang prüfen")
        if len(raw) != (src / name).stat().st_size:
            raise ValueError(f"B 36: Dateigröße {name}")
        (dst / name).write_bytes(raw)
        out[name] = bericht
    return out


def ki(quelle, ziel):
    """Verkehrsspuren im fertigen KI-Paket mit anheben -> {Spur: (Punkte, größte Änderung)}. Alles andere bleibt bytegleich."""
    import re
    import zipfile
    feld, bericht = Feld(np.load(DATEN)["dreiecke"]), {}
    with zipfile.ZipFile(quelle) as src, zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED) as out:
        inhalt = {i.filename: src.read(i) for i in src.infolist()}
        for n, b in inhalt.items():
            if not n.endswith(".ai"):
                continue
            r = np.frombuffer(b, "<f4", offset=8).reshape(-1, 5).copy()
            ids = np.flatnonzero(_nah(r))
            werte = [feld.an(*map(float, r[j, :3])) for j in ids]
            if not any(abs(h) < 2 and abs(dz) > .02 for dz, h in werte):
                continue
            for j, (dz, h) in zip(ids, werte):          # Spur auf die neue Fläche legen, zum Rand der Umgebung auslaufend
                w = np.clip((RADIUS - np.hypot(r[j, 0] - MITTE[0], r[j, 2] - MITTE[1])) / 15, 0, 1)
                d = float(w * (dz - h)) if abs(h) < 2 else 0.0
                r[j, 1] += d
                a = bericht.get(n, (0, 0.0))
                bericht[n] = a[0] + 1, max(a[1], round(abs(d), 3))
            if n in bericht:
                inhalt[n] = b[:8] + r.tobytes()
        text = inhalt["config.yml"].decode("utf-8")
        inhalt["config.yml"] = re.sub(r"(?m)^Version: (\d+)", lambda m: f"Version: {int(m[1]) + 1}", text, count=1).encode("utf-8")
        for i in src.infolist():
            out.writestr(i, inhalt[i.filename], zipfile.ZIP_DEFLATED)
    return bericht


if __name__ == "__main__":
    if sys.argv[1] == "daten":
        daten(*sys.argv[2:4])
    elif sys.argv[1] == "ki":
        print(ki(*sys.argv[2:4]))
    else:
        for datei, b in anwenden(*sys.argv[2:4]).items():
            print(datei)
            for n, x in b.items():
                print("  ", n, x)
