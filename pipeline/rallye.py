"""Rallye-Strecken auf Waldwegen.

Ausgangslage: Waldwege (data/osm/tracks.pkl) sind als 2,6 m schmaler Schotterstreifen gebaut, die Höhe folgt dem
Gelände (2 m geglättet), Bäume stehen bis 1,3 m an der Achse. Für Rallye-Autos zu eng und quer zu schief.

Eine Rallye-Strecke ist eine durchgehende Linie über mehrere Waldwege:
  Breite      eigener Schotterstreifen W m über die ganze Länge (build._tracks nimmt wege() dazu; asphaltierte
              Wegstücke bleiben in der Mitte Asphalt mit Schotterrand).
  Profil      Querschnitt eben, Längsprofil aus dem DGM entlang der Achse, geglättet (apply() in build.build_tile).
              An öffentlichen Straßen (Anfang, Ende, Querungen) läuft das Profil auf 20 m in den Bestand aus.
  Bäume       build_trees hält frei_flaeche() frei (halbe Breite + FREI).
  Zeitnahme   Flaggenlinien + Tafeln -> build/rallye.kn5, Server-Skript build/rallye.lua (aus zeitstrecke_vorlage.lua,
              eigene Speicher-/Ereignisnamen; die Chat-Zeile beginnt mit „Rallye“, die Bestenliste in ac-stats liest
              sie noch nicht).
  Teleports   teleports.DESTINATIONS: je ein Ziel auf der Straße an beiden Enden.

    python rallye.py scan     sucht den Weg je Strecke im Wegenetz -> data/osm/rallye.pkl
    python rallye.py          -> build/rallye.kn5 + build/rallye.lua + Bericht
Danach die Blöcke aus bloecke() neu bauen, build_trees.py, einspielen. Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR

FILE = OSM_DIR / "rallye.pkl"
W = 4.2                      # m Fahrbahnbreite
FREI = 1.6                   # m baumfrei neben der Fahrbahn
GLATT = 6.0                  # m Glättung des Längsprofils (Sigma)
AUSLAUF = 20.0               # m Übergang in den Bestand an Straßen
TOR_AB = 80.0                # m von den Enden bis zur Flaggenlinie
KP_ABSTAND = 400.0
KP_BREITE = 8.0
# name: (Titel, Knoten unten, Knoten oben, Suchkasten) – Knoten = OSM-Knoten, an denen der Waldweg auf die Straße trifft
STRECKEN = {
    "koenigstuhl": dict(titel="Königstuhl", unten=(482899.0, 5469890.0), oben=247269727,
                        kasten=(478800, 5468200, 483600, 5473000),
                        ziele=("Hilsbacher Weg → Königstuhl", "Königstuhl → Hilsbacher Weg")),
}


def scan():
    import collections
    import heapq
    from scipy.ndimage import gaussian_filter1d
    from geo import sample
    from roads import load_roads
    tr = pickle.load(open(OSM_DIR / "tracks.pkl", "rb"))
    rn = set()
    for r in load_roads():
        rn.update(r["nodes"])
    out = {}
    for key, S in STRECKEN.items():
        b = S["kasten"]
        G, pos = collections.defaultdict(list), {}
        for t in tr:
            xy = np.asarray(t["xy"], float)[:, :2]
            if not ((xy[:, 0] > b[0]) & (xy[:, 0] < b[2]) & (xy[:, 1] > b[1]) & (xy[:, 1] < b[3])).all():
                continue
            n = t["nodes"]
            for i in range(len(n) - 1):
                d = float(np.linalg.norm(xy[i + 1] - xy[i]))
                G[n[i]].append((n[i + 1], d, t["id"]))
                G[n[i + 1]].append((n[i], d, t["id"]))
                pos[n[i]], pos[n[i + 1]] = xy[i], xy[i + 1]

        def knoten(k):
            if isinstance(k, int):
                return k
            return min((n for n in G if n in rn), key=lambda n: np.hypot(pos[n][0] - k[0], pos[n][1] - k[1]))
        a, z = knoten(S["unten"]), knoten(S["oben"])
        D, P, h = {a: 0.0}, {}, [(0.0, a)]
        while h:
            dd, u = heapq.heappop(h)
            if dd > D.get(u, 1e18):
                continue
            for v, w, i in G[u]:
                if dd + w < D.get(v, 1e18):
                    D[v], P[v] = dd + w, (u, i)
                    heapq.heappush(h, (dd + w, v))
        p, ids = [z], []
        while p[-1] != a:
            u, i = P[p[-1]]
            p.append(u)
            ids.append(i)
        p = p[::-1]
        xy = np.array([pos[n] for n in p])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        kontakt = [float(si) for n, si in zip(p, s) if n in rn]          # Stationen an Straßen (inkl. beider Enden)
        # Achse alle 1 m, Höhe = Median aus Achse und ±1 m quer, längs geglättet
        st = np.linspace(0, s[-1], int(np.ceil(s[-1])) + 1)
        X, Y = np.interp(st, s, xy[:, 0]), np.interp(st, s, xy[:, 1])
        tx, ty = np.gradient(X), np.gradient(Y)
        ln = np.maximum(np.hypot(tx, ty), 1e-9)
        nx, ny = -ty / ln, tx / ln
        zz = np.median([np.asarray(sample(X + nx * o, Y + ny * o), float) for o in (-1.0, 0.0, 1.0)], axis=0)
        zg = gaussian_filter1d(zz, GLATT / (st[1] - st[0]), mode="nearest")
        dk = np.min(np.abs(st[:, None] - np.array(kontakt)[None, :]), axis=1)
        g = np.clip(dk / AUSLAUF, 0.0, 1.0)
        g = g * g * (3 - 2 * g)
        out[key] = dict(xy=xy, s=s, nodes=p, wege=sorted(set(ids)), kontakt=kontakt, st=st, axy=np.stack([X, Y], 1), z=zg, g=g, roh=zz)
        print(f"{key}: {s[-1]:.0f} m, {len(set(ids))} Wege, {zg[0]:.0f} -> {zg[-1]:.0f} m ü. NN, Straßenkontakt bei "
              + ", ".join(f"{k:.0f}" for k in kontakt) + f" m; Glättung ändert die Höhe um max. {np.abs(zg - zz).max():.2f} m")
    with open(FILE, "wb") as f:
        pickle.dump(out, f)


_D = None


def _daten():
    global _D
    if _D is None:
        _D = pickle.load(open(FILE, "rb")) if FILE.exists() else {}
        for d in _D.values():
            from scipy.spatial import cKDTree
            d["tree"] = cKDTree(d["axy"])
            d["box"] = (d["axy"].min(0) - 20, d["axy"].max(0) + 20)
    return _D


def wege():
    """Zusätzliche Wegstreifen für build._tracks()."""
    return [dict(id=-9000 - i, xy=[tuple(q) for q in d["xy"]], w=W, tracktype="grade2", surface="compacted", rallye=k)
            for i, (k, d) in enumerate(_daten().items())]


def frei_flaeche():
    """Baumfreie Fläche (oder None)."""
    g = [shapely.LineString(d["xy"]).buffer(W / 2 + FREI) for d in _daten().values()]
    return shapely.union_all(g) if g else None


def bloecke():
    """2-km-Blöcke (E ungerade, N gerade), die neu gebaut werden müssen."""
    out = set()
    for d in _daten().values():
        for x, y in d["axy"][::5]:
            for dx in (-6, 6):
                for dy in (-6, 6):
                    ke, kn = int((x + dx) // 1000), int((y + dy) // 1000)
                    out.add((ke if ke % 2 else ke - 1, kn if kn % 2 == 0 else kn - 1))
    return sorted(out)


def far_cap(x, y, grid):
    """Die Fernstufe der Blöcke (25-m-Raster,
    im Wald auf Kronenhöhe angehoben, sichtbar ab 450 m zur Blockmitte) kannte die Schneise nicht und lag über dem Weg.
    -> (Maske im Korridor, Höchsthöhe dort = Längsprofil); wie hhr_trasse.far_cap."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.zeros(len(x), bool)
    cap = np.full(len(x), np.inf)
    p = np.column_stack([x, y])
    for d in _daten().values():
        dist, i = d["tree"].query(p, distance_upper_bound=W / 2 + FREI + 1.5 * grid)
        ok = np.isfinite(dist)
        m |= ok
        cap = np.where(ok, np.minimum(cap, d["z"][np.where(ok, i, 0)]), cap)
    return m, cap


def apply(xy, z, in_trk, in_road):
    """Querschnitt eben: Wegpunkte im Streifen bekommen die Höhe des Längsprofils (build.build_tile)."""
    D = _daten()
    if not D or not in_trk.any():
        return z
    z = np.asarray(z, float).copy()
    idx = np.flatnonzero(in_trk & ~in_road)
    n = 0
    for d in D.values():
        lo, hi = d["box"]
        m = (xy[idx, 0] >= lo[0]) & (xy[idx, 0] <= hi[0]) & (xy[idx, 1] >= lo[1]) & (xy[idx, 1] <= hi[1])
        if not m.any():
            continue
        j = idx[m]
        dist, i = d["tree"].query(xy[j], distance_upper_bound=W / 2 + 1.0)
        ok = np.isfinite(dist)
        j, i = j[ok], i[ok]
        g = d["g"][i]
        z[j] = z[j] * (1 - g) + d["z"][i] * g
        n += len(j)
    return z


def tore(key):
    """Wie zeitstrecke.tore(): Flaggenlinien TOR_AB vor den Enden, Kontrollpunkte dazwischen (bergauf = wachsende Station)."""
    d = _daten()[key]
    st, axy, z = d["st"], d["axy"], d["z"]

    def tor(at):
        i = int(np.clip(round(at), 3, len(st) - 4))
        t = axy[i + 3] - axy[i - 3]
        return dict(p=axy[i], t=t / np.linalg.norm(t), z=float(z[i]), hw=W / 2, s=float(st[i]))
    a, b = TOR_AB, st[-1] - TOR_AB
    n = int(round((b - a) / KP_ABSTAND))
    return dict(laenge=b - a, tore=[tor(a), tor(b)], kp=[tor(a + (b - a) * i / n) for i in range(1, n)])


def _start(key, d, abstand=60.0):
    """Versetzpunkte 60 m vor den Linien (auf dem Waldweg, Höhe Längsprofil + 0,5 m) für „Zum Start“."""
    D = _daten()[key]
    out = []
    for g, vz in ((d["tore"][0], -1.0), (d["tore"][1], 1.0)):
        i = int(np.clip(round(g["s"] + vz * abstand), 3, len(D["st"]) - 4))
        t = D["axy"][i + 3] - D["axy"][i - 3]
        t = t / np.linalg.norm(t)
        out.append((D["axy"][i], float(D["z"][i]) + 0.5, -vz * t, False))
    return out


def _skript(key):
    """Zeitnahme-Skript aus der Vorlage der Zeitstrecke
    ."""
    import zeitstrecke
    S = STRECKEN[key]
    titel = "Rallye " + S["titel"]
    d = tore(key)
    Sz = dict(name=f"Waldwege am {S['titel']}, Schotter", kurz=titel, chat=titel, speicher=f"hd_rl_{key}_", ziele=S["ziele"])
    eintrag = zeitstrecke.lua_strecke(key, Sz, d, _start(key, d), kp_hw=KP_BREITE)
    kopf = ("-- %s – Server-Skript, erzeugt von\n"
            "-- pipeline/rallye.py aus zeitstrecke_vorlage.lua – nicht auf dem Server ändern. Zeitnahme wie bei der Zeitstrecke.\n" % titel)
    return zeitstrecke.lua_skript(kopf, f"hd_rallye_{key}_2", f"hdRallye_{key}", titel,
                                  "Fertige Zeiten stehen als Chat-Zeile im Server-Chat, die Bestenliste aller Fahrer im Server-Dashboard.",
                                  eintrag)


def build():
    import zeitstrecke
    from kn5 import KN5
    aus = zeitstrecke.ausgabe()                  # ZS_AUSGABE für Probeläufe
    k = KN5("rallye")
    zeitstrecke.materialien(k, "rl", "RALLYE")
    alle = []
    for key in _daten():
        d = tore(key)
        zeitstrecke.tor_meshes(k, d["tore"], "rl", len(alle))
        alle += d["tore"]
        (aus / "rallye.lua").write_text(_skript(key), encoding="utf-8", newline="\n")
        dd = _daten()[key]
        print(f"{key}: Wertung {d['laenge']:.0f} m, {len(d['kp'])} Kontrollpunkte, {d['tore'][1]['z'] - d['tore'][0]['z']:.0f} m Höhenunterschied")
        for nm, g in zip(("unten", "oben"), d["tore"]):
            print(f"  Tor {nm}: E {g['p'][0]:.1f} N {g['p'][1]:.1f} z {g['z']:.1f}")
        print(f"  Enden an der Straße: unten {np.round(dd['xy'][0]).tolist()}, oben {np.round(dd['xy'][-1]).tolist()}")
    assert len(_daten()) == 1, "rallye.lua trägt bisher genau eine Strecke"
    out = aus / "rallye.kn5"
    k.write(out)
    print(f"-> {out} ({out.stat().st_size / 1e3:.0f} kB), {aus / 'rallye.lua'}; Blöcke neu bauen: {bloecke()}")


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else build()
