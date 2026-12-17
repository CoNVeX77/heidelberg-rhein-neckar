"""Sichtschneisen.

An der Straße „Auf dem Heiligenberg“ und am Chaisenweg lässt das Gelände den Blick zum Schloss frei
(build/perf/sicht_schloss.py), aber
  - die Fernstufe (ab 450 m zur Blockmitte sichtbar, Wald um die Kronenhöhe angehoben) ragte bis 22 m in die Sichtlinie
    -> build.add_far_block lässt sie in der Schneise am Boden (maske),
  - die Bäume am Hang standen davor -> trees.tile_geometry lässt in einem schmalen Fächer nur Bäume stehen, deren
    Spitze unter der Sichtlinie bleibt (baeume_bleiben).
"""
import numpy as np

# (Standpunkt E/N, Ziel E/N, halbe Breite Fernstufe, halbe Breite Bäume am Standpunkt, Zuwachs je m Entfernung)
ACHSEN = [((478667.0, 5474428.0), (479330.0, 5473060.0), 60.0, 14.0, 0.07),      # Auf dem Heiligenberg -> Schloss
          ((478505.0, 5474120.0), (479330.0, 5473060.0), 45.0, 12.0, 0.07)]      # Chaisenweg -> Schloss
AUGE, ZIEL_UEBER = 1.2, 20.0


def maske(x, y, rand):
    """Punkte in den Schneisen der Fernstufe (halbe Breite + rand)."""
    import shapely
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.zeros(len(x), bool)
    for a, b, w, _, _ in ACHSEN:
        ln = shapely.LineString([a, b])
        x0, y0, x1, y1 = ln.buffer(w + 2 * rand).bounds
        if x.max() < x0 or x.min() > x1 or y.max() < y0 or y.min() > y1:
            continue
        m |= shapely.contains_xy(ln.buffer(w + rand), x, y)
    return m


def baeume_bleiben(x, y, spitze):
    """True für Bäume, die stehen bleiben; spitze = Höhe der Baumspitze in m ü. NN."""
    import geo
    x, y, spitze = np.asarray(x, float), np.asarray(y, float), np.asarray(spitze, float)
    bleibt = np.ones(len(x), bool)
    for a, b, _, w0, zu in ACHSEN:
        a, b = np.asarray(a), np.asarray(b)
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L
        d = np.column_stack([x, y]) - a
        t, q = d @ u, np.abs(d @ np.array([-u[1], u[0]]))
        nah = (t > -3.0) & (t < L) & (q < w0 + zu * np.clip(t, 0, None))
        if not nah.any():
            continue
        za = float(geo.sample(a[:1], a[1:])[0]) + AUGE
        zb = float(geo.sample(b[:1], b[1:])[0]) + ZIEL_UEBER
        linie = za + (zb - za) * np.clip(t, 0, L) / L
        bleibt &= ~(nah & (spitze > linie - 1.5))
    return bleibt
