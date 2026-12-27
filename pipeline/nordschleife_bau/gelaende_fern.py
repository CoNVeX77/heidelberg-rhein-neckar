"""Fernstufe für das Gelände der Nordschleife.

    python -B pipeline/nordschleife_bau/gelaende_fern.py [RASTER_M] [WECHSEL_M]

Liest build/nordschleife/karte/nordschleife_gelaende.kn5 (1,34 Mio. Dreiecke, alle bis 9 km gezeichnet) und schreibt
build/nordschleife_fern/nordschleife_gelaende.kn5:
  nah    alle Originalnetze, Ecken und Dreiecke unverändert (Physik bleibt), nur Sichtweite bis WECHSEL
  fern   je Originalnetz ein vereinfachtes Netz „ns_fern_…“ ohne Physik und ohne Schatten, sichtbar ab WECHSEL
Vereinfachung: Ecken im Inneren einer Geländezelle fallen je Rasterfeld auf einen Punkt zusammen. Ecken auf der Grenze
zwischen zwei Zellen bleiben exakt, damit nahe und ferne Zellen lückenlos aneinanderstoßen. Alle Netze einer Zelle
bekommen dieselbe Bezugskugel (wie beim Michaelskloster in paket78.py), damit die Zelle als Ganzes wechselt.
Eingeschaltet wird über nordschleife.GELAENDE_FERN_AN und make_track; dieses Skript installiert nichts.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BUILD
import kn5_merge as km

QUELLE = BUILD / "nordschleife" / "karte" / "nordschleife_gelaende.kn5"
OUT = BUILD / "nordschleife_fern"
RASTER = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
WECHSEL = float(sys.argv[2]) if len(sys.argv) > 2 else 1500.0
SICHT = 9000.0


def schreiben(dst, model, meshes):
    head, root, _ = model
    with dst.open("wb") as f:
        f.write(head)
        f.write(struct.pack("<I", 1) + km._s(root["name"]) + struct.pack("<I?", len(meshes), root["active"]) + root["mat"])
        for m in meshes:
            assert len(m["v"]) <= 65000 and m["i"].size <= 180000 and m["i"].max() < len(m["v"])
            assert np.isfinite(m["v"]).all()
            b = km._mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"])
            b = b[:-25] + struct.pack("<ff", m["lin"], m["lout"]) + struct.pack("<4f", *m["sphere"]) + b[-1:]
            f.write(b)


def main():
    OUT.mkdir(exist_ok=True)
    model = km.parse(QUELLE.read_bytes())
    nah = model[2]
    zelle = np.array([m["name"].rsplit("_", 1)[1] for m in nah])
    zid = {z: n for n, z in enumerate(sorted(set(zelle)))}

    # Alle Ecken der Datei auf Millimeter zusammenführen
    pos = np.vstack([m["v"][:, :3] for m in nah]).astype(np.float64)
    netz = np.concatenate([np.full(len(m["v"]), n) for n, m in enumerate(nah)])
    start = np.cumsum([0] + [len(m["v"]) for m in nah])
    _, erst, gid = np.unique(np.round(pos, 3), axis=0, return_index=True, return_inverse=True)
    gid = gid.ravel()
    gpos = pos[erst]
    gz = np.array([zid[z] for z in zelle])[netz]
    zmin = np.full(len(gpos), 10**9)
    zmax = np.full(len(gpos), -1)
    np.minimum.at(zmin, gid, gz)
    np.maximum.at(zmax, gid, gz)
    grenze = zmin != zmax                                         # Ecke gehört zu mehreren Zellen -> bleibt exakt

    # Offene Ränder (Aussparung der Strecke, Außenrand): Kanten mit nur einem Dreieck
    alle = np.vstack([gid[start[n] + m["i"].reshape(-1, 3).astype(np.int64)] for n, m in enumerate(nah)])
    kanten = np.sort(np.r_[alle[:, [0, 1]], alle[:, [1, 2]], alle[:, [2, 0]]], 1)
    kanten, anz = np.unique(kanten, axis=0, return_counts=True)
    offen = np.zeros(len(gpos), bool)
    offen[np.unique(kanten[anz == 1])] = True

    # Zusammenfassen je Zelle und Rasterfeld, Randecken und innere Ecken getrennt. Zusätzlich nur, was innerhalb des
    # Feldes über Dreieckskanten zusammenhängt: so wächst nichts über die Fahrbahn oder über andere Lücken hinweg.
    feld = np.floor(gpos[:, [0, 2]] / RASTER).astype(np.int64)
    key = np.c_[np.where(grenze, -1, zmin), np.where(grenze, np.arange(len(gpos)), feld[:, 0]),
                np.where(grenze, 0, feld[:, 1]), np.where(grenze, 0, offen)]
    _, vor = np.unique(key, axis=0, return_inverse=True)
    vor = vor.ravel()
    gleich = kanten[vor[kanten[:, 0]] == vor[kanten[:, 1]]]
    # Randecken hängen nur über Randkanten zusammen (beide Fahrbahnseiten bleiben getrennte Ketten)
    rk = offen[gleich[:, 0]]
    if rk.any():
        randkante = np.zeros(len(kanten), bool)
        randkante[anz == 1] = True
        istrand = randkante[vor[kanten[:, 0]] == vor[kanten[:, 1]]]
        gleich = gleich[~rk | istrand]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(gleich), bool), (gleich[:, 0], gleich[:, 1])), shape=(len(gpos),) * 2)
    _, kid = connected_components(g, directed=False)
    # Exakt bleiben außerdem: der Rand zur Hauptkarte (z = -17000) und Randstücke mit mehr als 1 m Höhenspanne
    # (Böschungskanten, Tunnelmund). Danach so lange nachbessern, bis kein Dreieck mehr umklappt (sonst Löcher).
    fest = grenze | (offen & (gpos[:, 2] > -17000.5))
    hmin = np.full(kid.max() + 1, 1e9)
    hmax = np.full(kid.max() + 1, -1e9)
    np.minimum.at(hmin, kid, gpos[:, 1])
    np.maximum.at(hmax, kid, gpos[:, 1])
    fest |= offen & ((hmax - hmin)[kid] > 1.0)
    for runde in range(12):
        neu_id = np.where(fest, kid.max() + 1 + np.arange(len(gpos)), kid)
        _, kid = np.unique(neu_id, return_inverse=True)
        kid = kid.ravel()
        zahl = np.bincount(kid)
        fpos = np.zeros((len(zahl), 3))
        np.add.at(fpos, kid, gpos)
        fpos /= zahl[:, None]
        t = kid[alle]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        fn = np.cross(fpos[t[:, 1]] - fpos[t[:, 0]], fpos[t[:, 2]] - fpos[t[:, 0]])
        schlecht = np.unique(t[fn[:, 1] <= 1e-9])
        print("Runde", runde, "umgeklappt", int((fn[:, 1] <= 1e-9).sum()), "exakt gehalten", int(fest.sum()))
        if not len(schlecht):
            break
        fest |= np.isin(kid, schlecht)
    assert np.abs(fpos[kid[fest]] - gpos[fest]).max() == 0

    # Dreiecke umhängen, entartete und umgeklappte weg, Normalen über alle Netze gemeinsam
    tris, falten, weg = [], 0, 0
    nrm = np.zeros_like(fpos)
    for n, m in enumerate(nah):
        t = kid[gid[start[n] + m["i"].reshape(-1, 3).astype(np.int64)]]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        weg += int((~ok).sum())
        t = t[ok]
        fn = np.cross(fpos[t[:, 1]] - fpos[t[:, 0]], fpos[t[:, 2]] - fpos[t[:, 0]])
        oben = fn[:, 1] > 1e-9
        falten += int((~oben).sum())
        t, fn = t[oben], fn[oben]
        for k in range(3):
            np.add.at(nrm, t[:, k], fn)
        tris.append(t)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    nrm[~np.isfinite(nrm).all(1) | (np.abs(nrm).sum(1) == 0)] = (0, 1, 0)

    # Bezugskugel je Zelle aus den Originalecken
    kugel = {}
    for z in zid:
        p = np.vstack([m["v"][:, :3] for m, zz in zip(nah, zelle) if zz == z]).astype(np.float64)
        mid = (p.min(0) + p.max(0)) / 2
        kugel[z] = (*mid, float(np.linalg.norm(p - mid, axis=1).max()) + 0.02)

    raus, fern_n, bericht = [], 0, []
    for n, m in enumerate(nah):
        raus.append(dict(m, lin=0.0, lout=WECHSEL, sphere=kugel[zelle[n]]))
    for n, m in enumerate(nah):
        t = tris[n]
        if not len(t):
            bericht.append((m["name"], m["i"].size // 3, 0))
            continue
        us, iv = np.unique(t, return_inverse=True)
        p = fpos[us]
        # Texturlage: in jedem Originalnetz linear in x und z, daraus neu berechnen
        v0 = m["v"].astype(np.float64)
        mitte = v0[:, [0, 2]].mean(0)
        a = np.c_[v0[:, [0, 2]] - mitte, np.ones(len(v0))]
        if len(v0) >= 3 and np.linalg.matrix_rank(a) == 3:
            x = np.linalg.lstsq(a, v0[:, 6:8], rcond=None)[0]
            assert np.abs(a @ x - v0[:, 6:8]).max() < 0.01, m["name"]
            uv = np.c_[p[:, [0, 2]] - mitte, np.ones(len(p))] @ x
        else:
            uv = np.tile(v0[:, 6:8].mean(0), (len(p), 1))
        vb = np.c_[p, nrm[us], uv, np.tile([1.0, 0.0, 0.0], (len(p), 1))].astype(np.float32)
        name = "ns_fern_" + m["name"][len("1GRASS_ns_"):]
        raus.append(dict(m, name=name, v=vb, i=iv.reshape(-1, 3).astype(np.uint16), cast=False,
                         lin=WECHSEL, lout=SICHT, sphere=kugel[zelle[n]]))
        fern_n += len(t)
        bericht.append((m["name"], m["i"].size // 3, len(t)))
    ziel = OUT / QUELLE.name
    schreiben(ziel, model, raus)
    alt = sum(m["i"].size // 3 for m in nah)
    info = dict(raster=RASTER, wechsel=WECHSEL, netze_nah=len(nah), netze_fern=len(raus) - len(nah), dreiecke_nah=alt,
                dreiecke_fern=fern_n, grenzecken=int(grenze.sum()), ecken=len(gpos), entartet=weg, umgeklappt=falten,
                quelle_bytes=QUELLE.stat().st_size, quelle_mtime=QUELLE.stat().st_mtime)
    (OUT / "stand.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    np.save(OUT / "bericht.npy", np.array(bericht, dtype=object), allow_pickle=True)
    print(json.dumps(info, indent=1))
    print("geschrieben:", ziel, ziel.stat().st_size, "Byte")


if __name__ == "__main__":
    main()
