"""Virtuelle Probefahrt über das ganze Straßennetz – ohne Spiel.

in Echtzeit nicht, aber rechnerisch: Jede Straße wird auf drei
Linien (Achse, ±1,8 m) alle 0,5 m gegen die INSTALLIERTE Fahrbahn abgetastet. Gemeldet werden
  LUECKE    keine Fahrbahn unter der Spur (ab 2 m Länge)
  STUFE     Höhensprung zwischen zwei Nachbarpunkten (über das Profilgefälle hinaus)
  ABWEICHUNG gebaute Fahrbahn liegt deutlich neben dem Profil (Senke, Buckel, falsche Ebene)
  HINDERNIS Kollisionswand oder Ausstattung (Laterne, Schild, Bank, Leitplanke, Blitzer, Brückenmodell) in der Spur
So wurden am 1.12. Weinheim (3,8 m Stufe), die Römerstraße und Neckargemünd gefunden – bisher je Straße von Hand.

    python probefahrt.py [PROZESSE=9] [haupt|alle]     -> build/probefahrt.json, Liste der Stellen (größte zuerst)
    python probefahrt.py block E N                      nur ein Block (zum Nachprüfen)
„haupt“ (Standard): Autobahn bis Kreisstraße samt Rampen und alle Wege der großen Runde; „alle“: dazu Nebenstraßen.
Brücken liegen im Block ihres Mittelpunkts (wie im Bau) und werden dort abgetastet. Tunnel werden ausgelassen.
"""
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

T = __import__("config").AC_ROOT / "content" / "tracks" / "heidelberg_rhein_neckar"
HAUPT = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
         "tertiary", "tertiary_link"}
NEBEN = {"unclassified", "residential", "living_street"}
STEP, OFF = 0.5, 1.8
TH_STUFE, TH_AB, TH_LUECKE = 0.07, 0.30, 2.0
END_SKIP = 4.0                        # m an Brückenknoten nicht werten
EBENE = 2.5                           # m: Fläche weiter weg vom Profil gilt als andere Ebene
HIND_LO, HIND_HI = 0.25, 2.2          # Höhe über der Fahrbahn, in der ein Hindernis zählt
EXTRA_KN5 = ("lamps.kn5", "signs.kn5", "benches.kn5", "guardrails.kn5", "blitzer.kn5", "motorway_details.kn5",
             "theodor_heuss.kn5", "ernst_walz.kn5", "parks.kn5", "sites.kn5")
_W = {}


def _init(mode):
    import bridges
    import chains
    import roads as R
    import shapely
    rl = R.load_roads()
    bridges.init_ground_ends(rl)
    chains.build(rl, use_cache=True)
    runde = set()
    try:
        from config import BUILD
        runde = {k[0] for k in __import__("runden").kanten()}
    except FileNotFoundError:
        pass
    want = HAUPT | (NEBEN if mode == "alle" else set())
    ways = [r for r in rl if (r["hw"] in want or r["id"] in runde) and not r.get("tunnel") and r["line"].length >= 2]
    bn = set()                                           # Knoten, an denen eine Brücke beginnt/endet
    for r in rl:
        if r["bridge"]:
            bn.update((r["nodes"][0], r["nodes"][-1]))
    _W.update(ways=ways, tree=shapely.STRtree([r["line"] for r in ways]), runde=runde, R=R, bridges=bridges, prof={}, bnodes=bn)


def _profile(r):
    p = _W["prof"].get(r["id"])
    if p is None:
        if r["bridge"]:
            s, xy, z, _ = _W["bridges"].profile(r)
        else:
            xy, z = _W["R"].road_profile(r)[:2]
            xy = np.asarray(xy, float)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        p = _W["prof"][r["id"]] = (np.asarray(s, float), np.asarray(xy, float), np.asarray(z, float))
    return p


def _blk(e, n):
    ke, kn = int(e // 1000), int(n // 1000)
    return ke - (ke + 1) % 2, kn - kn % 2


def scan_block(blk):
    import shapely
    import kn5_read
    from config import ORIGIN_E, ORIGIN_N
    be, bn = blk
    f = T / f"block_{be}_{bn}.kn5"
    if not f.exists():
        return blk, [], 0
    box = shapely.box(be * 1000, bn * 1000, be * 1000 + 2000, bn * 1000 + 2000)
    W, LI, SS, X, Y, Z, HW = [], [], [], [], [], [], []
    for i in _W["tree"].query(box, predicate="intersects"):
        r = _W["ways"][i]
        try:
            s, xy, z = _profile(r)
        except Exception:  # noqa: BLE001
            continue
        if len(s) < 2 or s[-1] < 2:
            continue
        ss = np.arange(0, s[-1], STEP)
        # Übergang Brücke/Boden: Das Deck liegt im Block des Brückenmittelpunkts, die Bodenfahrbahn endet dort mit der
        # Böschung -> die letzten END_SKIP m vor/nach einem Brückenknoten nicht werten (sonst Fehlalarme wie Hirschhorn).
        a0 = END_SKIP if (r["bridge"] or r["nodes"][0] in _W["bnodes"]) else 0.0
        a1 = END_SKIP if (r["bridge"] or r["nodes"][-1] in _W["bnodes"]) else 0.0
        ss = ss[(ss >= a0) & (ss <= s[-1] - a1)]
        if len(ss) < 3:
            continue
        px, py, pz = np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1]), np.interp(ss, s, z)
        t = np.gradient(np.column_stack([px, py]), axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        off = min(OFF, max(0.0, r["w"] / 2 - 0.8))
        if r["bridge"]:                                  # ganze Brücke im Block ihres Mittelpunkts
            m = r["line"].interpolate(0.5, normalized=True)
            if _blk(m.x, m.y) != blk:
                continue
        for li, o in enumerate((0.0, off, -off) if off > 0.5 else (0.0,)):
            x, y = px + nrm[:, 0] * o, py + nrm[:, 1] * o
            k = np.ones(len(ss), bool) if r["bridge"] else ((x >= be * 1000) & (x < be * 1000 + 2000) & (y >= bn * 1000) & (y < bn * 1000 + 2000))
            if not k.any():
                continue
            W.append(np.full(k.sum(), r["id"])); LI.append(np.full(k.sum(), li)); SS.append(ss[k])
            X.append(x[k]); Y.append(y[k]); Z.append(pz[k]); HW.append(np.full(k.sum(), r["w"] / 2))
    if not W:
        return blk, [], 0
    W, LI, SS, X, Y, Z, HW = (np.concatenate(a) for a in (W, LI, SS, X, Y, Z, HW))
    S = np.column_stack([X, Y])
    zb = np.full(len(S), np.nan)
    from scipy.spatial import cKDTree
    tr = cKDTree(S)
    tex, mats, meshes, _ = kn5_read.read(str(f))
    walls = []
    for m in meshes:
        n = m["name"]
        v = m["v"]
        P = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2], v[:, 1] + 100.0])
        if n.startswith("1WALL"):
            walls.append(P)
            continue
        if not n.startswith(("1ROAD_block", "1ROAD_br", "1ROAD_deck", "1ROAD_trk")):
            continue
        tt = P[m["i"].astype(int).reshape(-1, 3)]
        c = tt[:, :, :2].mean(1)
        rad = np.linalg.norm(tt[:, :, :2] - c[:, None, :], axis=2).max(1) + 0.01
        d, _ = tr.query(c, k=1, distance_upper_bound=float(rad.max()) + 0.01)
        for tri, cc, rr in zip(tt[d <= rad], c[d <= rad], rad[d <= rad]):
            idx = tr.query_ball_point(cc, rr)
            if not idx:
                continue
            idx = np.asarray(idx)
            a, b, c3 = tri
            den = (b[1] - c3[1]) * (a[0] - c3[0]) + (c3[0] - b[0]) * (a[1] - c3[1])
            if abs(den) < 1e-9:
                continue
            p = S[idx]
            l1 = ((b[1] - c3[1]) * (p[:, 0] - c3[0]) + (c3[0] - b[0]) * (p[:, 1] - c3[1])) / den
            l2 = ((c3[1] - a[1]) * (p[:, 0] - c3[0]) + (a[0] - c3[0]) * (p[:, 1] - c3[1])) / den
            l3 = 1 - l1 - l2
            ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if not ins.any():
                continue
            j = idx[ins]
            zz = l1[ins] * a[2] + l2[ins] * b[2] + l3[ins] * c3[2]
            better = np.isnan(zb[j]) | (np.abs(zz - Z[j]) < np.abs(zb[j] - Z[j]))
            zb[j[better]] = zz[better]
    out = []
    order = np.lexsort((SS, LI, W))
    Wo, Lo, So, Xo, Yo, Zo, Bo = W[order], LI[order], SS[order], X[order], Y[order], Z[order], zb[order]
    brk = np.r_[True, (Wo[1:] != Wo[:-1]) | (Lo[1:] != Lo[:-1]) | (np.diff(So) > STEP * 1.5)]
    starts = np.nonzero(brk)[0]
    ends = np.r_[starts[1:], len(Wo)]
    for a, b in zip(starts, ends):
        if b - a < 3:
            continue
        w, li = int(Wo[a]), int(Lo[a])
        s_, x_, y_, zp, zq = So[a:b], Xo[a:b], Yo[a:b], Zo[a:b], Bo[a:b]
        zq = np.where(np.abs(zq - zp) > EBENE, np.nan, zq)       # nur eine andere Ebene (Brücke darüber/Straße darunter) = keine Fahrbahn
        nan = np.isnan(zq)
        if nan.any():                                             # Lücken: zusammenhängende Stücke ohne Fahrbahn
            e = np.diff(np.r_[0, nan.astype(int), 0])
            for i0, i1 in zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]):
                if (i1 - i0) * STEP >= TH_LUECKE:
                    out.append(("LUECKE", w, li, float(s_[i0]), float(x_[i0]), float(y_[i0]), float((i1 - i0) * STEP)))
        ok = ~nan
        if ok.sum() < 3:
            continue
        ab = zq - zp
        dz = np.diff(ab)
        pair = ok[1:] & ok[:-1]
        for i in np.nonzero(pair & (np.abs(dz) > TH_STUFE))[0]:
            out.append(("STUFE", w, li, float(s_[i]), float(x_[i]), float(y_[i]), float(dz[i])))
        bad = ok & (np.abs(ab) > TH_AB)
        if bad.any():
            i = int(np.nanargmax(np.where(bad, np.abs(ab), -1)))
            out.append(("ABWEICHUNG", w, li, float(s_[i]), float(x_[i]), float(y_[i]), float(ab[i])))
    # Kollisionswände in der Spur (nur gegen die Achse, Korridor halbe Breite − 0,6 m)
    ax = LI == 0
    if walls and ax.any():
        ta = cKDTree(S[ax])
        za = np.where(np.isnan(zb[ax]), Z[ax], zb[ax])
        ha, wa, sa = HW[ax] - 0.6, W[ax], SS[ax]
        V = np.vstack(walls)
        d, j = ta.query(V[:, :2], k=1, distance_upper_bound=12.0)
        k = np.isfinite(d)
        k[k] = (d[k] < ha[j[k]]) & (V[k, 2] > za[j[k]] + HIND_LO) & (V[k, 2] < za[j[k]] + HIND_HI)
        if k.any():
            seen = {}
            for vi in np.nonzero(k)[0]:
                key = (int(wa[j[vi]]), int(sa[j[vi]] // 10))
                if key not in seen or d[vi] < seen[key][0]:
                    seen[key] = (float(d[vi]), float(V[vi, 0]), float(V[vi, 1]), float(V[vi, 2] - za[j[vi]]), float(sa[j[vi]]))
            for (w, _), (dd, x, y, h, s0) in seen.items():
                out.append(("HINDERNIS", w, 0, s0, x, y, h, "Kollisionswand", dd))
    return blk, out, int(len(S))


def extras(mode):
    """Ausstattung in der Spur: Eckpunkte der Zusatzmodelle gegen die Achsen (alle 2 m) des ganzen Netzes."""
    import kn5_read
    from config import ORIGIN_E, ORIGIN_N
    from scipy.spatial import cKDTree
    if not _W:
        _init(mode)
    P, ZZ, HH, WW, SSs = [], [], [], [], []
    for r in _W["ways"]:
        try:
            s, xy, z = _profile(r)
        except Exception:  # noqa: BLE001
            continue
        ss = np.arange(0, s[-1], 2.0)
        P.append(np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])]))
        ZZ.append(np.interp(ss, s, z)); HH.append(np.full(len(ss), r["w"] / 2 - 0.6)); WW.append(np.full(len(ss), r["id"])); SSs.append(ss)
    P, ZZ, HH, WW, SSs = np.vstack(P), np.concatenate(ZZ), np.concatenate(HH), np.concatenate(WW), np.concatenate(SSs)
    tr = cKDTree(P)
    out = []
    for name in EXTRA_KN5:
        f = T / name
        if not f.exists():
            continue
        tex, mats, meshes, _ = kn5_read.read(str(f))
        seen = {}
        for m in meshes:
            if "light" in m["name"].lower() or "draht" in m["name"] or "glow" in m["name"].lower():
                continue
            v = m["v"]
            V = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2], v[:, 1] + 100.0])
            d, j = tr.query(V[:, :2], k=1, distance_upper_bound=10.0)
            k = np.isfinite(d)
            k[k] = (d[k] < HH[j[k]]) & (V[k, 2] > ZZ[j[k]] + HIND_LO) & (V[k, 2] < ZZ[j[k]] + HIND_HI)
            for vi in np.nonzero(k)[0]:
                key = (int(WW[j[vi]]), int(SSs[j[vi]] // 10))
                if key not in seen or d[vi] < seen[key][0]:
                    seen[key] = (float(d[vi]), float(V[vi, 0]), float(V[vi, 1]), float(V[vi, 2] - ZZ[j[vi]]), float(SSs[j[vi]]), m["name"].split("_c")[0][:28])
        for (w, _), (dd, x, y, h, s0, mn) in seen.items():
            out.append(("HINDERNIS", w, 0, s0, x, y, h, f"{name}:{mn}", dd))
        print(f"  {name}: {len(seen)} Stellen in der Spur", flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from config import BUILD, tiles_2km
    args = sys.argv[1:]
    if args[:1] == ["block"]:
        _init("alle")
        blk, out, n = scan_block((int(args[1]), int(args[2])))
        print(n, "Punkte,", len(out), "Befunde")
        for o in sorted(out, key=lambda o: -abs(o[6]))[:60]:
            print("  ", o)
        return
    nproc = int(args[0]) if args and args[0].isdigit() else 9
    mode = "alle" if "alle" in args else "haupt"
    blocks = sorted(set(tiles_2km()))
    t0 = time.time()
    res, npts = [], 0
    with Pool(nproc, initializer=_init, initargs=(mode,)) as pool:
        for i, (blk, out, n) in enumerate(pool.imap_unordered(scan_block, blocks), 1):
            res += out
            npts += n
            if i % 25 == 0 or i == len(blocks):
                print(f"[{i}/{len(blocks)}] {npts / 1e6:.1f} Mio. Punkte, {len(res)} Befunde, {time.time() - t0:.0f} s", flush=True)
    res += extras(mode)
    _init(mode) if not _W else None
    info = {r["id"]: r for r in _W["ways"]}
    rows = []
    for o in res:
        r = info.get(o[1], {})
        rows.append(dict(art=o[0], weg=int(o[1]), linie=int(o[2]), s=round(o[3], 1), e=round(o[4], 1), n=round(o[5], 1),
                         wert=round(o[6], 3), was=o[7] if len(o) > 7 else "", quer=round(o[8], 2) if len(o) > 8 else None,
                         hw=r.get("hw", ""), name=(r.get("ref") or r.get("name") or ""), bruecke=bool(r.get("bridge")),
                         runde=o[1] in _W["runde"]))
    (BUILD / "probefahrt.json").write_text(json.dumps(dict(punkte=npts, modus=mode, befunde=rows), ensure_ascii=False), encoding="utf-8")
    km = npts * STEP / 3 / 1000
    print(f"{npts / 1e6:.1f} Mio. Punkte (rund {km:.0f} km Straße auf drei Linien), {len(rows)} Befunde in {time.time() - t0:.0f} s -> build/probefahrt.json")
    stellen(rows)


def stellen(rows, limit=60):
    """Befunde zu Stellen bündeln (40 m), je Art die größte zuerst."""
    by = defaultdict(list)
    for r in rows:
        by[r["art"]].append(r)
    for art in ("LUECKE", "ABWEICHUNG", "STUFE", "HINDERNIS"):
        rs = sorted(by.get(art, []), key=lambda r: -abs(r["wert"]))
        seen = []
        for r in rs:
            if any(abs(r["e"] - q["e"]) < 40 and abs(r["n"] - q["n"]) < 40 for q in seen):
                continue
            seen.append(r)
        print(f"{art}: {len(rs)} Befunde an {len(seen)} Stellen" + (f", davon auf der Runde {sum(1 for r in seen if r['runde'])}" if seen else ""))
        for r in seen[:limit]:
            print(f"   E{r['e']:.0f} N{r['n']:.0f}  {r['wert']:+7.2f}  {r['hw']:14s} {r['name'][:22]:22s} Weg {r['weg']} s={r['s']:.0f}"
                  f"{' BRÜCKE' if r['bruecke'] else ''}{' RUNDE' if r['runde'] else ''} {r['was']}")


if __name__ == "__main__":
    main()
