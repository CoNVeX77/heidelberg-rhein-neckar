"""Campbell Barracks in einen fertigen Export einsetzen (aufgerufen von hd_abschluss.py).

modell():  baut campbell.kn5 auf dem Gelände des exportierten Blocks 477_5470
koerper(): entfernt die ersetzten LoD2-Körper dreiecksgenau aus den Blockmodellen
lichter(): entfernt Fensterlichter und Dachaufbauten der ersetzten Bauten
Die Quelle wird nie geändert. Ein zweiter Lauf findet nichts mehr und lässt die Dateien, wie sie sind."""
import struct
from pathlib import Path

import numpy as np

import campbell as C
import kn5_read

BLOECKE = ("block_475_5470.kn5", "block_477_5470.kn5")
LICHT = ("fensterlicht.kn5", "fensterlicht_heidelberg.kn5", "dachaufbauten_475_5470.kn5", "dachaufbauten_477_5470.kn5")


def _hoehe(block):
    """Geländehöhe (NHN) in den örtlichen Achsen des Torhauses."""
    c = np.array(C.TOR["c"])
    tri = []
    for m in kn5_read.read(block)[2]:
        if m["name"].startswith(("1ROAD", "1GRASS", "1DIRT")):
            t = m["v"][m["i"]][:, :, :3]
            e = np.stack([t[:, :, 0] + 476000, 5469000 - t[:, :, 2]], -1) - c
            k = (abs(e).min(1) < 90).all(1)
            tri.append(np.dstack([e[k] @ C.V, e[k] @ C.D, t[k][:, :, 1] + 100]))
    tri = np.concatenate(tri).astype(float)
    a, b, d = tri[:, 0], tri[:, 1], tri[:, 2]
    den = (b[:, 1] - d[:, 1]) * (a[:, 0] - d[:, 0]) + (d[:, 0] - b[:, 0]) * (a[:, 1] - d[:, 1])

    def gelaende(o, n):
        with np.errstate(all="ignore"):
            u = ((b[:, 1] - d[:, 1]) * (o - d[:, 0]) + (d[:, 0] - b[:, 0]) * (n - d[:, 1])) / den
            v = ((d[:, 1] - a[:, 1]) * (o - d[:, 0]) + (a[:, 0] - d[:, 0]) * (n - d[:, 1])) / den
            w = 1 - u - v
            k = (u > -1e-6) & (v > -1e-6) & (w > -1e-6)
        if not k.any():
            raise ValueError(f"Campbell: kein Gelände bei {o}, {n}")
        return float((u[k] * a[k, 2] + v[k] * b[k, 2] + w[k] * d[k, 2]).max())
    return gelaende


def modell(quelle, ziel):
    C.schreiben(C.modell(_hoehe(Path(quelle) / "block_477_5470.kn5")), Path(ziel) / "campbell.kn5")


def _ziele():
    """Dreiecke der ersetzten LoD2-Körper in Kartenkoordinaten."""
    import lod2
    P = []
    for ke, kn in C.LOD2:
        b = lod2.parse(ke, kn)
        m = C.lod2_mask(ke, kn, np.asarray(b["centers"]))
        if m.sum() != len(C.LOD2[ke, kn]):
            raise ValueError(f"Campbell: LoD2-Körper in {ke}_{kn} geändert")
        cl = lod2.closures(ke, kn)
        for q, i in ((b["walls"], b["wall_bid"]), (b["roofs"], b["roof_bid"]), (cl["walls"], cl["wall_bid"])):
            if not len(q):
                continue
            for x in np.flatnonzero(m):
                t = q[i == x]
                t = t[~C.verbinder(t)]
                P.append(t)
                z = b["walls"][b["wall_bid"] == x][:, :, 2].min()
                for d in t:                                # Kartenbau verlängert Wände unter das Gelände
                    u = d[d[:, 2] < z + 1.6]
                    if len(u) == 2 and np.hypot(*(u[0] - u[1])[:2]) > .05:
                        w = u - [0, 0, 4]
                        P.append(np.array([[u[0], u[1], w[1]], [u[0], w[1], w[0]]]))
    t = np.concatenate(P)
    return np.stack([t[..., 0] - 476000, t[..., 2] - 100, 5469000 - t[..., 1]], -1)


def _ohne(datei, ziel, wahl):
    """Dreiecke entfernen, wahl(mesh) -> Maske oder None. Nur die Indexlisten ändern sich. -> entfernte Dreiecke"""
    roh = Path(datei).read_bytes()
    netze = kn5_read.read(datei)[2]
    stueck, pos, weg = [], 0, {}
    for m in netze:
        if not len(m["i"]):
            continue
        raus = wahl(m)
        if raus is None or not raus.any():
            continue
        io = m["vertex_offset"] + len(m["v"]) * 44
        ni = len(m["i"]) * 3
        if struct.unpack_from("<I", roh, io)[0] != ni:
            raise ValueError(f"{datei}: Indexliste von {m['name']}")
        # ganz geleertes Netz: ein entartetes Dreieck als Platzhalter
        neu = (np.zeros((1, 3)) if raus.all() else m["i"][~raus]).astype(np.uint16)
        stueck += [roh[pos:io], struct.pack("<I", neu.size), neu.tobytes()]
        pos = io + 4 + ni * 2
        weg[m["name"]] = int(raus.sum())
    if not weg:
        return 0
    stueck.append(roh[pos:])
    aus = Path(ziel) / Path(datei).name
    aus.write_bytes(b"".join(stueck))
    if len(kn5_read.read(aus)[2]) != len(netze):
        raise ValueError(f"{aus}: Netzanzahl geändert")
    return sum(weg.values())


def koerper(quelle, ziel):
    Z = _ziele()
    nn = np.cross(Z[:, 1] - Z[:, 0], Z[:, 2] - Z[:, 0])
    A = np.linalg.norm(nn, axis=1)
    g = A > 1e-4
    Z, nn = Z[g], nn[g] / A[g][:, None]
    lo, hi = Z.min(1) - .12, Z.max(1) + .12

    def auf(p, n):                                         # Punkt liegt auf einem Zieldreieck gleicher Richtung
        for j in np.flatnonzero(((p >= lo) & (p <= hi)).all(1) & (np.abs(nn @ n) > .985)):
            a, b, c = Z[j]
            h = (p - a) @ nn[j]
            if abs(h) > .12:
                continue
            q = p - nn[j] * h
            if min(np.cross(v - u, q - u) @ nn[j] / max(np.linalg.norm(v - u), 1e-6) for u, v in ((a, b), (b, c), (c, a))) > -.1:
                return True
        return False
    lo_, hi_ = Z.min((0, 1)) - 1, Z.max((0, 1)) + 1

    def wahl(m):
        if not m["name"].startswith(("walls_", "roof_", "1WALL_block", "canopy", "1WALL_level")):
            return None
        t = m["v"][m["i"]][:, :, :3].astype(float)
        raus = np.zeros(len(t), bool)
        for j in np.flatnonzero(((t >= lo_) & (t <= hi_)).all((1, 2))):
            n = np.cross(t[j, 1] - t[j, 0], t[j, 2] - t[j, 0])
            l = np.linalg.norm(n)
            if l >= 1e-7:
                raus[j] = all(auf(p, n / l) for p in (t[j].mean(0), *(t[j].mean(0) * .25 + t[j] * .75)))
        return raus
    return {f: _ohne(Path(quelle) / f, ziel, wahl) for f in BLOECKE}


def lichter(quelle, ziel):
    nord, sued, halle = C.STALL["stall_nord"]["c"], C.STALL["stall_sued"]["c"], C.HALLE["c"]
    K = [(b["c"], b["o"], b["n"]) for b in C.BAUTEN.values()] + [
        (C.TOR["c"], (-11, 9), C.TOR["n"]), (nord, (-35.3, 60.9), (2.3, 13.9)), (nord, (-35.3, -23.6), (-39.6, 3)),
        (sued, (-38.2, 56.8), (-10.2, 1.5)), (sued, (-38.2, -26.5), (0, 28.6)), (halle, (-19.8, 27.2), (-61.3, 61.9))]
    aus = {}
    for f in LICHT:
        if not (Path(quelle) / f).is_file():
            continue

        def wahl(m, zonen=K[:-1] if f.startswith("dach") else K):
            i = m["i"]
            if (i == i[:1, :1]).all():                     # schon geleertes Netz
                return None
            t = m["v"][i][:, :, :3]
            e = np.stack([t[:, :, 0] + 476000, 5469000 - t[:, :, 2]], -1).mean(1)
            r = np.zeros(len(e), bool)
            for a, o, l in zonen:
                q = e - np.array(a)
                x, y = q @ C.V, q @ C.D
                r |= (x > o[0] - .5) & (x < o[1] + .5) & (y > l[0] - .5) & (y < l[1] + .5)
            q = e - np.array(C.BAUTEN["west"]["c"])        # moderner Verbindungsbau behält seine Lichter
            x, y = q @ C.V, q @ C.D
            return r & ~((abs(x) < 18.0) & (y > -12) & (y < 10.8))
        aus[f] = _ohne(Path(quelle) / f, ziel, wahl)
    return aus
