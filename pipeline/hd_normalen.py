"""Fehlende Normalen in fertigen KN5 an Ort und Stelle eintragen.

Ursache: Vorder- und Rueckseite teilen sich die Eckpunkte, die Flaechennormalen heben sich auf (0,0,0) und die Flaeche
wird schwarz. Hier werden nur diese Null-Normalen ersetzt. Dateigroesse, Positionen, Dreiecke, UV, Materialien und
Kollision bleiben bytegleich. Aussenseite je zusammenhaengendem Bauteil (Ecken auf 1 mm verschweisst):
  koerper  Drehsinn ueber gemeinsame Kanten vereinheitlicht, aussen = positives umschlossenes Volumen
  flach    ebene Einzelflaechen: Normale nach oben, von beiden Seiten gleich hell
  band     Planken und Zaeune: seitliche Flaechennormale, zur Strasse hin (Bezug: Pfosten, Gegenplanke, Planke vor Zaun)
"""
import re
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

BAND = re.compile(r"guardrail_beam|hhr_rail_beam|hhr_fence|ns_planke_[LR]")


def normalen(v, t, bezug=None, trog=0):
    """v (n,11) float32, t (m,3) -> (Index der Null-Ecken, neue Normalen, Anzahl Ecken je Art)"""
    null = np.einsum("ij,ij->i", v[:, 3:6], v[:, 3:6]) < .25
    out = np.zeros((len(v), 3))
    out[:, 1] = 1.0
    stat = dict(koerper=0, flach=0, lose=0)
    t = t.astype(np.int64)
    t = t[null[t].any(1)]
    if len(t):
        s = np.sort(t, 1)                                  # Gegenseite desselben Dreiecks nur einmal
        _, erst = np.unique(s, axis=0, return_index=True)
        t = t[np.sort(erst)]
    p = v[:, :3].astype(float)
    mitte = p.mean(0)
    p = p - mitte
    duenn = bezug is not None
    c = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) if len(t) else np.zeros((0, 3))
    g = np.linalg.norm(c, axis=1) > 1e-8
    t, c = t[g], c[g]
    if len(t):
        _, w = np.unique(np.round(p * 1000).astype(np.int64), axis=0, return_inverse=True)
        w = w.reshape(-1)[t]
        m, n = len(t), int(w.max()) + 1
        a = np.concatenate([w[:, 0], w[:, 1], w[:, 2]])
        b = np.concatenate([w[:, 1], w[:, 2], w[:, 0]])
        d = np.tile(np.arange(m), 3)
        k = np.minimum(a, b) * n + np.maximum(a, b)
        o = np.argsort(k, kind="stable")
        k, r, d = k[o], (a < b)[o], d[o]
        # nur Kanten mit genau zwei Dreiecken verbinden
        st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        z = np.diff(np.r_[st, len(k)])
        e = st[z == 2]
        i, j, gleich = d[e], d[e + 1], r[e] == r[e + 1]     # gleicher Kantensinn = entgegengesetzter Drehsinn
        # Vorzeichen ueber die doppelte Ueberdeckung: Knoten x = Drehsinn wie erstes Dreieck, x + m = umgekehrt
        nk, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(m, m)), directed=False)
        jp, jn = np.where(gleich, j + m, j), np.where(gleich, j, j + m)
        _, l2 = connected_components(coo_matrix((np.ones(2 * len(i), np.int8),
                                                 (np.r_[i, i + m], np.r_[jp, jn])), shape=(2 * m, 2 * m)), directed=False)
        wurzel = np.unique(lab, return_index=True)[1]
        sg = np.where(l2[:m] == l2[wurzel[lab]], 1.0, -1.0)
        c = c * sg[:, None]
        A = np.linalg.norm(c, axis=1) / 2
        ctr = p[t].mean(1)
        F = np.bincount(lab, A, nk)
        M = np.stack([np.bincount(lab, A * ctr[:, x], nk) for x in range(3)], 1) / F[:, None]
        V = np.bincount(lab, ((ctr - M[lab]) * c).sum(1) / 6, nk)
        S = np.stack([np.bincount(lab, c[:, x] / 2, nk) for x in range(3)], 1)
        dicke = 3 * np.abs(V) / F                           # mittlerer Abstand der Flaechen von der Mitte
        flach = duenn | (dicke < .01)
        # Flaechen, die ueberwiegend waagrecht und offen sind (Daecher, Platten): oben ist aussen
        dach = (np.abs(S[:, 1]) > .6 * F) & flach
        vz = np.where(dach, np.sign(S[:, 1]), np.sign(V))
        # Einseitig offene Profile: die Summe der Flaechen zeigt zur geschlossenen Seite. Schienen und Daecher
        # sind unten offen (Summe nach oben), Bruecken oben (Seiten + Unterseite, Summe nach unten).
        profil = np.abs(S[:, 1]) > (.05 if trog else .3) * F
        if duenn:
            profil[:] = False
        else:
            flach = flach & ~profil
            dach = dach & ~profil
        vz = np.where(profil, np.sign(S[:, 1]) * (-1 if trog < 0 else 1), vz)
        vz[vz == 0] = 1
        c = c * vz[lab][:, None]
        nutz = (~flach | dach)[lab]
        if duenn:
            nutz[:] = True
        su = np.zeros((len(v), 3))
        for x in range(3):
            np.add.at(su, t[nutz, x], c[nutz])
        ln = np.linalg.norm(su, axis=1)
        ok = ln > 1e-9
        out[ok] = su[ok] / ln[ok, None]
        if duenn and ok.any():
            punkte, zu = bezug                             # zu = +1: Normale zum Bezug hin, -1: vom Bezug weg
            _, nb = punkte.query(p[ok] + mitte, k=min(16, punkte.n))
            weg = punkte.data[nb.reshape(ok.sum(), -1)].mean(1) - p[ok] - mitte
            out[ok] *= np.where((weg * out[ok]).sum(1) * zu < 0, -1.0, 1.0)[:, None]
        fl = np.zeros(len(v), bool)
        fl[t[~nutz].ravel()] = True
        stat = dict(koerper=int((null & ok).sum()), flach=int((null & ~ok & fl).sum()), lose=int((null & ~ok & ~fl).sum()))
    ix = np.flatnonzero(null)
    return ix, out[ix].astype(np.float32), stat


def betroffen(m):
    return m["visible"] and m["renderable"]


def flicken(daten, meshes, mats):
    """-> (neue Bytes oder None, Bericht je Mesh)"""
    neu, ber = None, []

    baum = {}

    def punkte(teil):
        if teil in baum:
            return baum[teil]
        L = [m["v"][:, :3].astype(float) for m in meshes if m["name"].startswith(teil)]
        baum[teil] = cKDTree(np.concatenate(L)) if L else None
        return baum[teil]

    def bezug(name):
        if not BAND.match(name):
            return None
        if name.startswith("ns_planke_"):
            teil, zu = ("ns_planke_R" if name[10] == "L" else "ns_planke_L"), 1
        elif name.startswith("hhr_fence"):
            teil, zu = "hhr_rail_beam", 1
        else:
            teil, zu = name.split("_beam")[0] + "_posts", -1
        q = punkte(teil)
        return None if q is None else (q, zu)
    for m in meshes:
        if not betroffen(m) or mats[m["mat"]]["name"].startswith("far_"):
            continue
        v = m["v"]
        if (np.einsum("ij,ij->i", v[:, 3:6], v[:, 3:6]) >= .25).all():
            continue
        name = m["name"]
        trog = 1 if name.startswith("rail_steel") else -1 if name.startswith("bridge_block") else 0
        ix, n, st = normalen(v, m["i"], bezug(name), trog)
        if not sum(st.values()) or st['koerper'] + st['flach'] == 0:
            continue                                       # nur entartete Dreiecke, unsichtbar
        neu = bytearray(daten) if neu is None else neu
        o = m["vertex_offset"]
        z = np.frombuffer(neu, np.float32, len(v) * 11, o).reshape(-1, 11) if o % 4 == 0 else None
        if z is None:
            z = np.frombuffer(bytes(neu[o:o + len(v) * 44]), np.float32).reshape(-1, 11).copy()
        z[ix, 3:6] = n
        if "NM" in mats[m["mat"]]["shader"] or "Multi" in mats[m["mat"]]["shader"]:
            # Normalmap braucht eine Tangente quer zur Normalen; nur ersetzen, wo sie nahezu parallel steht
            tg = z[ix, 8:11].astype(float)
            nn = n.astype(float)
            q = tg - (tg * nn).sum(1)[:, None] * nn
            par = np.linalg.norm(q, axis=1) < .4 * np.maximum(np.linalg.norm(tg, axis=1), 1e-9)
            ers = np.cross(nn, np.where(abs(nn[:, 1:2]) > .9, [[1., 0, 0]], [[0, 1., 0]]))
            ers /= np.linalg.norm(ers, axis=1)[:, None]
            z[ix[par], 8:11] = ers[par]
        neu[o:o + len(v) * 44] = z.tobytes()
        ber.append((m["name"], mats[m["mat"]]["name"], st))
    return neu, ber


def ordner(quelle, ziel):
    """Alle KN5 aus quelle pruefen, reparierte nach ziel schreiben (nie an Ort und Stelle)."""
    from pathlib import Path
    import kn5_read
    quelle, ziel = Path(quelle).resolve(), Path(ziel).resolve()
    if quelle == ziel:
        raise ValueError("Ziel muss ein eigener Ordner sein")
    ziel.mkdir(parents=True, exist_ok=False)
    anzahl = 0
    for f in sorted(quelle.glob("*.kn5")):
        _, mats, meshes, _ = kn5_read.read(f)
        neu, _ = flicken(f.read_bytes(), meshes, mats)
        if neu is not None:
            (ziel / f.name).write_bytes(neu)
            anzahl += 1
            print(f.name, flush=True)
    print(anzahl, "Dateien repariert")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        raise SystemExit("Aufruf: hd_normalen.py <Quellordner> <neuer Zielordner>")
    ordner(sys.argv[1], sys.argv[2])
