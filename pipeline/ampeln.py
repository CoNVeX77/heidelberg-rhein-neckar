"""Schaltende Ampeln.

signs.py setzt je Ampel drei Lampenscheiben (Fußgängersignal: zwei) vor die dunkle Signaltafel. Die Scheiben liegen in
Netzen `amp_<gruppe><versatz>_<lampe>_c<n>` mit je einem eigenen Material; das Streckenskript `ampeln.lua` schaltet deren
ksEmissive nach einem festen Umlauf. Zeitbasis ist die Sitzungszeit (auf allen Clients gleich).

Gruppen:  a = Hauptrichtung einer Kreuzung, b = Querrichtung, p = Fußgängerüberweg ohne Kreuzung
Versatz:  0…VERSATZ-1, je Kreuzung fest (benachbarte Kreuzungen schalten nicht alle gleichzeitig)
Lampen:   cr/cy/cg = Rot/Gelb/Grün für Fahrzeuge, pr/pg = Rot/Grün des Fußgängersignals

Umlauf 60 s:  Grün 24 s, Gelb 3 s, Rot 32 s, Rot-Gelb 1 s; Querrichtung um 30 s versetzt (je 3 s alles Rot).
Überweg:      Grün 42 s, Gelb 3 s, Rot 14 s, Rot-Gelb 1 s.
Der KI-Verkehr des Servers kennt keine Ampeln und fährt unabhängig davon.
"""
import numpy as np

VERSATZ = 3
UMLAUF = 60.0
CLUSTER_M = 40.0                       # Signalknoten näher beieinander gehören zu einer Kreuzung
LAMPEN = ("cr", "cy", "cg", "pr", "pg")
FARBE = {"cr": (255, 45, 30), "cy": (255, 185, 30), "cg": (50, 255, 140), "pr": (255, 45, 30), "pg": (50, 255, 140)}
# Lage der Lampenmitten auf der Signaltafel (Höhe über Tafelunterkante), passend zum Atlas in signs.sign_atlas()
KFZ_B = {"cr": 0.656, "cy": 0.400, "cg": 0.144}      # Tafel 0,30 × 0,80 m
KFZ_R = 0.10
FUSS_B = {"pr": 0.360, "pg": 0.134}                  # Tafel 0,24 × 0,48 m
FUSS_R = 0.08


def name(g, k, lampe):
    return f"amp_{g}{k}_{lampe}"


def scheibe(b, rad, n=12):
    """Kreisscheibe als Polygon (rechts, hoch) um die Höhe b."""
    return [(rad * np.cos(2 * np.pi * i / n), b + rad * np.sin(2 * np.pi * i / n)) for i in range(n)]


def gruppen(sig, richtungen):
    """sig: Signalknoten (dict mit id, kind, x, y); richtungen(n) -> [(Fahrtrichtung t, Gewicht)] der Zufahrten.
    -> {id: (programm 'j'|'p', versatz, achse)}; achse = Winkel der Hauptrichtung (mod 180°)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if not sig:
        return {}
    xy = np.array([[n["x"], n["y"]] for n in sig])
    pr = cKDTree(xy).query_pairs(CLUSTER_M, output_type="ndarray")
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sig), len(sig)))
    _, lab = connected_components(g, directed=False)
    out = {}
    for c in np.unique(lab):
        idx = np.nonzero(lab == c)[0]
        s2 = c2 = 0.0
        th = []
        for i in idx:
            for t, w in richtungen(sig[i]):
                a = float(np.arctan2(t[1], t[0]))
                th.append(a)
                s2 += w * np.sin(2 * a)
                c2 += w * np.cos(2 * a)
        phi = 0.5 * float(np.arctan2(s2, c2)) if th else 0.0
        quer = any(abs(np.cos(a - phi)) < np.cos(np.pi / 4) for a in th)
        nur_ueberweg = all(sig[i]["kind"] == "signals_crossing" for i in idx)
        prog = "p" if nur_ueberweg and not quer else "j"
        cx, cy = xy[idx].mean(0)
        k = int(round(cx / 250.0) + 2 * round(cy / 250.0)) % VERSATZ
        for i in idx:
            out[sig[i]["id"]] = (prog, k, phi)
    return out


def gruppe(info, t):
    """-> (Gruppe 'a'|'b'|'p', Versatz) für eine Zufahrt mit Fahrtrichtung t."""
    if info is None:
        return "a", 0
    prog, k, phi = info
    if prog == "p":
        return "p", k
    a = float(np.arctan2(t[1], t[0]))
    return ("a" if abs(np.cos(a - phi)) >= np.cos(np.pi / 4) else "b"), k


LUA = r'''-- Ampelschaltung - erzeugt von pipeline/ampeln.py (nicht von Hand ändern)
-- Schaltet die Leuchtstärke der Lampennetze amp_<gruppe><versatz>_<lampe>. Zeitbasis: Sitzungszeit (bei allen gleich).
local K = %(k)d             -- Versatzklassen
local T = %(t)d            -- Umlauf in Sekunden
local GRUPPEN = { %(gruppen)s }
local AN = {
  cr = rgb(60, 5, 3), cy = rgb(60, 36, 3), cg = rgb(4, 55, 22),
  pr = rgb(40, 4, 2), pg = rgb(3, 40, 15),
}
local AUS = rgb(0, 0, 0)

local netze, zustand = {}, {}
local sim = ac.getSim()
local warte = 0

local function setze(gruppe, lampe, an)
  local key = gruppe .. '_' .. lampe
  if zustand[key] == an then return end
  zustand[key] = an
  pcall(function()
    if netze[key] == nil then netze[key] = ac.findMeshes(key .. '_?') end
    netze[key]:setMaterialProperty('ksEmissive', an and AN[lampe] or AUS)
  end)
end

-- t: Sekunden seit Grünbeginn der Gruppe. Grün -> Gelb 3 s -> Rot -> Rot-Gelb 1 s.
local function schalte(gruppe, t, gruen, gehVon, gehBis)
  local g = t < gruen
  local y = not g and t < gruen + 3
  local ry = t >= T - 1
  setze(gruppe, 'cg', g)
  setze(gruppe, 'cy', y or ry)
  setze(gruppe, 'cr', not g and not y)
  local geh = t >= gehVon and t < gehBis
  setze(gruppe, 'pg', geh)
  setze(gruppe, 'pr', not geh)
end

function script.update(dt)
  warte = warte - dt
  if warte > 0 then return end
  warte = 0.1
  local jetzt = sim.currentSessionTime / 1000
  if jetzt ~= jetzt then jetzt = os.preciseClock() end
  for i = 1, #GRUPPEN do
    local g = GRUPPEN[i]
    local t = (jetzt + g[3] * T / K) %% T
    if g[2] == 'a' then
      schalte(g[1], t, 24, 29, 53)
    elseif g[2] == 'b' then
      schalte(g[1], (t + T / 2) %% T, 24, 29, 53)
    else
      schalte(g[1], t, 42, 47, 55)
    end
  end
end
'''


def write_lua(build, gruppen_da):
    """gruppen_da: sortierte Liste (gruppe, versatz), für die es Lampennetze gibt."""
    gr = ", ".join(f"{{ 'amp_{g}{k}', '{g}', {k} }}" for g, k in gruppen_da)
    out = build / "ampeln.lua"
    out.write_text(LUA % {"k": VERSATZ, "t": int(UMLAUF), "gruppen": gr}, encoding="utf-8")
    return out


def ext_config():
    return """
[SCRIPT_...]
; Ampelschaltung (ampeln.py); Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
SCRIPT = ampeln.lua
"""
