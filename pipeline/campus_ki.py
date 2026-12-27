"""Verkehrsspuren im Campusgebiet auf den neuen Belag legen: campus_ki.py EIN.aip AUS.aip KARTENORDNER
Nur die Höhe (y) der Netzpunkte über Campus-Belag oder über Belag, den die Stufe hd_campus ausblendet, ändert sich. Alles andere bleibt Byte für Byte gleich.
War das Netz schon einmal an die erste Fassung des Campus angepasst (24.12., Belag dort bis 25 cm neben der alten Straße), kommt es auch dort zurück auf den
Belag, wo die geglättete Fassung die alte Fahrbahn stehen lässt (campus/ki_gebiet.wkb, nur Abschnitte, die mehr als RUECK neben dem Belag liegen).
KARTENORDNER: fertiger Stand mit den gekürzten Blöcken, bruecken*.kn5 und campus*.kn5."""
import lzma
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.optimize import lsq_linear

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import kn5_read  # noqa: E402

BLOECKE = "block_477_5470.kn5", "block_479_5470.kn5"
GRENZE = .028                                                                        # so weit darf eine geglättete Spur vom Belag weg
RUECK = .03
GLATT = 4.                                                                           # Gewicht der Knicke gegen den Abstand zum Belag
FENSTER = 2.                                                                         # Belag weiter über oder unter der Spur ist eine andere Ebene
VERSATZ = .0013, .0029                                                               # nicht genau auf Dreieckskanten messen


def belag(datei):
    _, _, netze, _ = kn5_read.read(datei)
    t = [m["v"][m["i"]][:, :, :3].astype(float) for m in netze if m["name"].startswith("1ROAD") and len(m["i"])]
    return np.concatenate(t) if t else np.zeros((0, 3, 3))


class Flaeche:
    """Belagsdreiecke (n, 3, 3) mit Suche von oben"""
    def __init__(self, t):
        a = t[:, 1] - t[:, 0]
        b = t[:, 2] - t[:, 0]
        self.t = t[abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]) > 1e-9]
        self.baum = shapely.STRtree(shapely.polygons(self.t[:, :, [0, 2]]))

    def treffer(self, xz):
        """-> Punktnummern, Höhen (ein Punkt kann mehrere Flächen treffen)"""
        p = np.asarray(xz, float) + VERSATZ
        pi, ti = self.baum.query(shapely.points(p), predicate="intersects")
        a, b, c = (self.t[ti, i] for i in range(3))
        p = p[pi] - a[:, [0, 2]]
        b, c = b - a, c - a
        d = b[:, 0] * c[:, 2] - c[:, 0] * b[:, 2]
        return pi, a[:, 1] + (p[:, 0] * c[:, 2] - c[:, 0] * p[:, 1]) / d * b[:, 1] + (b[:, 0] * p[:, 1] - p[:, 0] * b[:, 2]) / d * c[:, 1]

    def oben(self, xyz):
        """oberster Belag höchstens FENSTER über oder unter dem Punkt, sonst nan"""
        aus = np.full(len(xyz), np.nan)
        pi, h = self.treffer(xyz[:, [0, 2]])
        k = abs(h - xyz[pi, 1]) < FENSTER
        np.fmax.at(aus, pi[k], h[k])
        return aus


def lesen(datei):
    with zipfile.ZipFile(datei) as z:
        infos = z.infolist()
        roh = {i.filename: z.read(i) for i in infos}
    return infos, roh, {n: np.frombuffer(b, "<f4", offset=8).reshape(-1, 5).copy() for n, b in roh.items() if n.endswith(".ai")}


def anpassen(p, soll, frei, flaeche):
    """Höhen der freien Punkte so, dass die Spur auch zwischen den Punkten dem Belag folgt und wenig knickt; höchstens GRENZE neben dem Belag unter dem Punkt"""
    n = len(p)
    y = np.where(frei, soll, p[:, 1])
    if n < 3:
        return y
    s = np.maximum(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1), 1e-3)
    i = np.flatnonzero(frei[:-1] | frei[1:])
    zeilen, ziel = [], []
    for f in (.2, .4, .6, .8):
        q = p[i] * (1 - f) + p[i + 1] * f
        q[:, 1] = y[i] * (1 - f) + y[i + 1] * f
        h = flaeche.oben(q)
        g = np.isfinite(h) & (abs(h - q[:, 1]) < .3)
        zeilen.append(sparse.csr_matrix((np.r_[np.full(g.sum(), 1 - f), np.full(g.sum(), f)], (np.tile(np.arange(g.sum()), 2), np.r_[i[g], i[g] + 1])), (g.sum(), n)))
        ziel.append(h[g])
    j = np.flatnonzero(frei)
    zeilen.append(sparse.csr_matrix((np.ones(len(j)), (np.arange(len(j)), j)), (len(j), n)))
    ziel.append(soll[j])
    k = np.flatnonzero(frei[:-2] | frei[1:-1] | frei[2:]) + 1                         # Knick: Unterschied der Steigungen
    r = np.arange(len(k))
    zeilen.append(sparse.csr_matrix((GLATT * np.r_[1 / s[k - 1], -1 / s[k - 1] - 1 / s[k], 1 / s[k]], (np.tile(r, 3), np.r_[k - 1, k, k + 1])), (len(k), n)))
    ziel.append(np.zeros(len(k)))
    m = sparse.vstack(zeilen).tocsc()
    b = np.concatenate(ziel) - m[:, np.flatnonzero(~frei)] @ y[~frei]
    g = np.where((j == 0) | (j == n - 1), .005, GRENZE)                               # Enden genau: dort schließt eine andere Spur an
    y[j] = lsq_linear(m[:, j], b, (soll[j] - g, soll[j] + g)).x
    return y


def main(ein, aus, karte):
    karte = Path(karte)
    fehlt = [n for n in (*BLOECKE, "campus_strassen.kn5", "campus.kn5") if not (karte / n).exists()]
    if fehlt:
        raise SystemExit(f"fehlt in {karte}: {fehlt}")
    if Path(ein).resolve() == Path(aus).resolve():
        raise SystemExit("EIN und AUS sind dieselbe Datei")
    with lzma.open(HIER / "campus/weg.pkl.xz") as f:
        weg = pickle.load(f)
    neu = np.concatenate([belag(p) for p in sorted(karte.glob("campus*.kn5"))])
    gebiet = Flaeche(np.concatenate([neu, *(np.asarray(t, float) for n in BLOECKE for k, t in weg[n].items() if k[0] in ("road", "sidewalk"))]))
    fertig = Flaeche(np.concatenate([neu, *(belag(p) for p in [*(karte / n for n in BLOECKE), *sorted(karte.glob("bruecken*.kn5"))])]))
    p = HIER / "campus/ki_gebiet.wkb"
    frueher = shapely.from_wkb(p.read_bytes()) if p.exists() else shapely.Polygon()
    shapely.prepare(frueher)
    infos, roh, netz = lesen(ein)
    lo, hi = gebiet.t.min((0, 1)) - 1, gebiet.t.max((0, 1)) + 1
    if not frueher.is_empty:
        a, b, c, d = frueher.bounds
        lo, hi = np.minimum(lo, [a, lo[1], b]), np.maximum(hi, [c, hi[1], d])
    betroffen = ohne = geaendert = 0
    groesste = 0.
    for name, r in netz.items():
        p = r[:, :3].astype(float)
        if not ((p >= lo) & (p <= hi))[:, [0, 2]].all(1).any():
            continue
        frei = np.isfinite(gebiet.oben(p))
        alt = ~frei & shapely.contains_xy(frueher, p[:, 0], p[:, 2])
        if not frei.any() and not alt.any():
            continue
        soll = fertig.oben(p)
        k = np.flatnonzero(alt)
        for j in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):                    # zusammenhängende Abschnitte ganz oder gar nicht
            if len(j) and np.nanmax(abs(p[j, 1] - soll[j]), initial=0) > RUECK:
                frei[j] = True
        if not frei.any():
            continue
        ohne += int((frei & np.isnan(soll)).sum())
        frei &= np.isfinite(soll)
        betroffen += int(frei.sum())
        y = anpassen(p, soll, frei, fertig)
        r[frei, 1] = y[frei]
        d = abs(r[:, 1] - p[:, 1])
        geaendert += int((d > 0).sum())
        groesste = max(groesste, d.max())
        roh[name] = roh[name][:8] + r.tobytes()
    Path(aus).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(aus, "w", zipfile.ZIP_DEFLATED) as z:
        for i in infos:
            z.writestr(i, roh[i.filename])
    print(f"Netzpunkte über Campus-Belag oder ersetztem Belag {betroffen}, Höhe geändert {geaendert}, größte Änderung {groesste * 100:.1f} cm, ohne Belag im fertigen Stand {ohne}")
    return ohne


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
