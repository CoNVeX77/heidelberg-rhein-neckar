"""Steigung befestigter Zusatzflächen an Straßen begrenzen.

Anlass (Replay 18:22): Parkplätze, Plätze
und Zufahrten aus paved.py liegen außerhalb der Straßenbreite (+ zpad) direkt auf dem DGM (roads.make_road_z fällt dort
auf das Gelände zurück, Glättung 1,5 m). Am Hang entstehen so Asphaltschanzen: Parkfläche an der Klingenteichstraße
124 → 135 m auf 30 m (37 %), im Block 479_5472 sind 26 % der Zusatzflächen steiler als 15 % (OSM-Straßen: 2 %).

Jetzt: Jede Zusatzfläche, die an eine ebenerdige Straße grenzt, beginnt an deren Rand auf Fahrbahnhöhe und steigt/fällt
davon höchstens MAX_GRADE (Abstand zum Fahrbahnrand, euklidisch); die Fläche selbst folgt einem stärker geglätteten
Gelände (SMOOTH m). Liegt die Fläche schon am Rand deutlich anders als die Straße (Damm, Tiefgarage, andere Ebene:
Median > LEVEL m, 4 m), bleibt sie unverändert. Alles hängt nur von der globalen Geometrie ab (gleich in allen Kacheln).

Schalter: Umgebungsvariable RAMPEN=0 schaltet die Begrenzung ab (Standard: an).
"""
import os

import numpy as np
import shapely
from scipy.spatial import cKDTree

ACTIVE = os.environ.get("RAMPEN", "1") == "1"    # nach Test: „Besser, übernehmen“ -> Standard an
MAX_GRADE = 0.12          # höchstens 12 % vom Fahrbahnrand weg
SMOOTH = 4.0              # m Glättung des Geländes unter Zusatzflächen (statt 1,5 m)
LEVEL = 4.0               # m; am Rand größere Abweichung -> andere Ebene (Damm, Mauer), nicht angleichen
#                           (Klingenteichstraße: Parkbuchten am Hang 2,1–2,6 m über/unter der Fahrbahn -> angleichen)
RING = (1.0, 3.0)         # m hinter dem Straßenrand: Prüfstreifen für LEVEL
SEARCH = 80.0             # m; weiter entfernte Stationen begrenzen nicht


def _half(r):
    return r["w"] / 2 + r.get("zpad", 1.5)


AT_GRADE = 0.6            # m; nur Stationen, deren Profil so nah am Gelände liegt, setzen den Bezug (keine
#                           Tiefgaragenrampen ohne tunnel-Tag, z. B. Sofienstraße 27619483 bis 3,4 m unter dem DGM)
SURROUND = 1.0            # m; Median Gelände ringsum - Station (Einschnitt/Damm -> kein Bezug)
STEEP, STEEP_SHARE = 0.15, 0.4  # Fläche gilt als steil, wenn >= 40 % ihres Geländes steiler als 15 % sind
#                           (Terrasse Friesenweg 26 % -> bleibt; Parkbuchten Klingenteichstraße 100 %, Molkenkurweg 49–100 %)
EDGE = 1.5                # m Saum um die Fläche, in dem auch das Gelände angeglichen wird
ISLAND_MAX = 150.0        # m²; Löcher (Grünstreifen) in einer Zusatzfläche bis zu dieser Größe auf Flächenhöhe


def apply(V, zr, zg, sel, ter, ex, roads, tree, field_smooth, field_road, road_profile):
    """V: (n,2) Ecken, zr/zg: Fahrbahn-/Geländehöhen, sel: Ecken der Fahrbahnfläche (attr 1), ter: reine Geländeecken.
    ex: befestigte Zusatzflächen (global genug zugeschnitten), roads/tree: alle Straßen + STRtree,
    field_smooth: stärker geglättetes DGM, field_road: DGM wie für Straßen (1,5 m), road_profile: roads.road_profile.
    -> (zr neu, zg neu, Zahl geänderter Ecken)"""
    if not ACTIVE or ex is None or ex.is_empty or not sel.any():
        return zr, zg, 0
    zr, zg = zr.copy(), zg.copy()
    changed = 0
    idx_sel = np.nonzero(sel)[0]
    idx_ter = np.nonzero(ter)[0]
    for P in getattr(ex, "geoms", [ex]):
        if P.is_empty or P.area < 5.0:
            continue
        holes = [shapely.Polygon(h) for h in P.interiors]
        isl = [h for h in holes if h.area <= ISLAND_MAX]
        Pf = shapely.union_all([P] + isl) if isl else P
        inP = idx_sel[shapely.contains_xy(P.buffer(0.05), V[idx_sel, 0], V[idx_sel, 1])]
        # Geländeecken in Grüninseln und im Saum (EDGE m) um die Fläche mit angleichen – sonst bleibt zwischen Fahrbahn
        # und Parkbucht ein Grasbuckel stehen (Klingenteichstraße: 0,8 m hoher Streifen am Fahrbahnrand)
        inI = idx_ter[shapely.contains_xy(shapely.union_all([P.buffer(EDGE, quad_segs=2)] + isl), V[idx_ter, 0], V[idx_ter, 1])]
        if not len(inP) and not len(inI):
            continue
        # Nur steile Flächen angleichen: ebene Plätze/Terrassen (auch neben tieferen Straßen) bleiben, wie sie sind
        # (Friesenweg 479265/5472704: ebene Terrasse 4 m über der Straße wäre sonst 5–7 m abgesenkt worden).
        b = Pf.bounds
        gx, gy = np.meshgrid(np.arange(b[0] + 1, b[2], 2.0), np.arange(b[1] + 1, b[3], 2.0))
        g = np.column_stack([gx.ravel(), gy.ravel()])
        g = g[shapely.contains_xy(Pf, g[:, 0], g[:, 1])]
        if len(g) < 2:
            g = np.array(shapely.get_coordinates(Pf.representative_point()))
        sx = field_smooth(g[:, 0] + 1, g[:, 1]) - field_smooth(g[:, 0] - 1, g[:, 1])
        sy = field_smooth(g[:, 0], g[:, 1] + 1) - field_smooth(g[:, 0], g[:, 1] - 1)
        if (np.hypot(sx, sy) / 2 > STEEP).mean() < STEEP_SHARE:
            continue
        near = [roads[i] for i in tree.query(Pf.buffer(8.0))]
        touch = [r for r in near if not r["bridge"] and not r.get("tunnel") and (r.get("layer") or 0) == 0
                 and r["line"].distance(Pf) <= _half(r) + 0.5]
        if not touch:
            continue
        # Straßenbereich wie in roads.make_road_z: Abstand zur nächsten Profilstation <= Reichweite (nicht die OSM-Linie –
        # die Stationen liegen bis ~0,1 m daneben; Klingenteichstraße 4,55 m zur Linie, aber außerhalb der Stationen)
        a_st, a_h = [], []
        for r in near:
            if not r["bridge"]:
                xy = np.asarray(road_profile(r)[0], float)
                a_st.append(xy); a_h.append(np.full(len(xy), _half(r)))
        a_kd, a_h = cKDTree(np.vstack(a_st)), np.concatenate(a_h)

        def in_reach(ii):
            if not len(ii):
                return np.zeros(0, bool)
            d, j = a_kd.query(V[ii], k=min(12, len(a_h)), distance_upper_bound=12.0)
            d, j = np.atleast_2d(d), np.atleast_2d(j)
            return (np.isfinite(d) & (d <= a_h[np.where(np.isfinite(d), j, 0)])).any(1)
        # Stationen der angrenzenden Straßen, nur ebenerdige (Profil ~ Gelände)
        st, zz, hh = [], [], []
        for r in touch:
            xy, z = road_profile(r)
            xy, z = np.asarray(xy, float), np.asarray(z, float)
            ok = np.abs(z - field_road(xy[:, 0], xy[:, 1])) <= AT_GRADE
            # Umgebungstest: Gelände auf einem Kreis (Rand + 3 m) im Median nicht deutlich über/unter der Station
            # (offene Tiefgaragenrampe im Einschnitt, z. B. 131478146 Sofienstraße: DGM folgt der Rampe, ringsum +3 m)
            a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            rr = _half(r) + 3.0
            cx = xy[:, None, 0] + rr * np.cos(a)[None, :]
            cy = xy[:, None, 1] + rr * np.sin(a)[None, :]
            ring_z = field_road(cx.ravel(), cy.ravel()).reshape(cx.shape)
            ok &= np.abs(np.median(ring_z - z[:, None], axis=1)) <= SURROUND
            if ok.any():
                st.append(xy[ok]); zz.append(z[ok]); hh.append(np.full(int(ok.sum()), _half(r)))
        if not st:
            continue
        st, zz, hh = np.vstack(st), np.concatenate(zz), np.concatenate(hh)
        kd = cKDTree(st)
        # Ebenen-Prüfung: Streifen 1–3 m hinter dem Rand, Gelände dort gegen die nächste Station
        rib = shapely.union_all([shapely.Point(x, y).buffer(h, quad_segs=2) for (x, y), h in zip(st, hh)])
        ring = Pf.intersection(rib.buffer(RING[1]).difference(rib.buffer(RING[0])))
        if ring.is_empty:
            continue
        b = ring.bounds
        gx, gy = np.meshgrid(np.arange(b[0], b[2] + 1, 1.0), np.arange(b[1], b[3] + 1, 1.0))
        q = np.column_stack([gx.ravel(), gy.ravel()])
        q = q[shapely.contains_xy(ring, q[:, 0], q[:, 1])]
        if len(q) < 3:
            q = np.array(shapely.get_coordinates(ring.representative_point()))
        _, j = kd.query(q)
        if np.median(np.abs(field_smooth(q[:, 0], q[:, 1]) - zz[j])) > LEVEL:
            continue
        # Ecken der Fläche (und ihrer Grüninseln) außerhalb aller Straßenbereiche
        # Fahrbahnecken im Straßenbereich behalten das Straßenprofil; Geländeecken dort (Grasstreifen zwischen
        # Fahrbahnrand und Fläche) werden mit angeglichen (Abstand <= Reichweite -> genau Fahrbahnhöhe)
        v = np.concatenate([inP[~in_reach(inP)], inI])
        if not len(v):
            continue
        k = min(64, len(st))
        d, j = kd.query(V[v], k=k, distance_upper_bound=SEARCH)
        d, j = np.atleast_2d(d), np.atleast_2d(j)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        reach = np.maximum(d - hh[jj], 0.0) * MAX_GRADE
        hi = np.where(ok, zz[jj] + reach, np.inf).min(1)
        lo = np.where(ok, zz[jj] - reach, -np.inf).max(1)
        z0 = field_smooth(V[v, 0], V[v, 1])
        lo = np.minimum(lo, hi)          # widersprüchliche Ränder (Straßen auf verschiedener Höhe): obere Grenze gilt
        zn = np.clip(z0, lo, hi)
        isroad = sel[v]
        old = np.where(isroad, zr[v], zg[v])
        zn = np.where(np.isfinite(zn), zn, old)
        changed += int((np.abs(zn - old) > 0.05).sum())
        zr[v[isroad]] = zn[isroad]
        zg[v[~isroad]] = zn[~isroad]
    return zr, zg, changed
