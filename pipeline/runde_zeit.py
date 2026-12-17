"""Zeitnahme für die große Runde.

Erzeugt aus build/rundkurs/runde.json (rundkurs.py runde) Kontrollpunkte und das Streckenskript build/runde.lua
(CSP-Abschnitt [SCRIPT_...] in ext_config.ini, wie blitzer.lua). Kein Start-/Zielpunkt: die Uhr startet am ersten
Kontrollpunkt, den man überfährt, und stoppt, wenn man denselben Punkt nach allen anderen in Reihenfolge wieder
erreicht - in beiden Fahrtrichtungen. Bestzeiten je Richtung bleiben gespeichert (ac.storage).

Kontrollpunkte: etwa alle GATE_KM km, nur dort, wo beide Fahrtrichtungen dieselbe Straße benutzen, nicht an
Kreuzungen, Kreisverkehren, Brücken oder Tunneln. Tor = Linie quer zur Fahrbahn, halbe Breite = Fahrbahn + Zuschlag.

python runde_zeit.py           -> build/runde.lua, build/rundkurs/tore.json
python runde_zeit.py pruefen   -> zusätzlich: beide Richtungen als Probefahrt durch die Torlogik
"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

import bridges
import chains
from config import BUILD, ORIGIN_E, ORIGIN_N
from roads import load_roads, road_profile

GATE_KM = 5.0
JUNCTION_FREE = 90.0        # m: Abstand der Tore zu Knoten mit drei oder mehr Ästen
SIDE = 6.0                  # m Zuschlag neben der Fahrbahn
OUT = BUILD / "rundkurs"


def _dense(L, step=5.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, L[:, 0]), np.interp(t, s, L[:, 1])]), t, s[-1]


def path_of(K, byid, step=5.0):
    """Kantenliste (rundkurs.py) -> dichte Punktfolge entlang der echten Straßengeometrie."""
    pts = []
    for wid, sa, sb, *_ in K:
        r = byid[wid]
        n = max(2, int(abs(sb - sa) / step) + 1)
        for st in np.linspace(sa, sb, n)[:-1]:
            q = r["line"].interpolate(float(st))
            pts.append((q.x, q.y))
    return np.array(pts)


def gates(quelle=None, tore=None):
    """quelle/tore: andere Runde; Vorgabe = build/rundkurs/runde.json -> tore.json."""
    D = json.loads((quelle or OUT / "runde.json").read_text(encoding="utf-8"))
    roads = load_roads()
    bridges.init_ground_ends(roads)
    chains.build(roads, use_cache=True)
    byid = {r["id"]: r for r in roads}
    # Vorwärtsverlauf als Folge (Weg, Station) mit laufender Entfernung
    pts, meta = [], []
    run = 0.0
    for wid, sa, sb, deg_b, main_b, deg_a, main_a in D["kanten"]:
        r = byid[wid]
        n = max(2, int(abs(sb - sa) / 5.0) + 1)
        for st in np.linspace(sa, sb, n)[:-1]:
            p = r["line"].interpolate(float(st))
            pts.append((p.x, p.y))
            meta.append((wid, float(st), run + abs(st - sa), 1 if sb > sa else -1,
                         min(abs(st - sa) if deg_a >= 3 else 1e9, abs(sb - st) if deg_b >= 3 else 1e9)))
        run += abs(sb - sa)
    P = np.array(pts)
    total = run
    Rv = path_of(D["kanten_r"], byid)
    d_rev = cKDTree(Rv).query(P)[0]
    n_g = int(round(total / 1000 / GATE_KM))
    out = []
    zc = {}
    for g in range(n_g):
        target = (g + 0.5) * total / n_g
        best = None
        for i, (wid, st, dist, sgn, dj) in enumerate(meta):
            if abs(dist - target) > 1800:
                continue
            r = byid[wid]
            if r["bridge"] or r["tunnel"] or r["junction"] == "roundabout" or dj < JUNCTION_FREE:
                continue
            if d_rev[i] > 25.0:                              # Gegenrichtung fährt hier woanders
                continue
            score = abs(dist - target) + 40.0 * d_rev[i]
            if best is None or score < best[0]:
                best = (score, i)
        if best is None:
            print(f"kein geeigneter Punkt bei km {target / 1000:.1f} - Tor entfällt")
            continue
        i = best[1]
        wid, st, dist, sgn, dj = meta[i]
        r = byid[wid]
        a, b = r["line"].interpolate(max(0.0, st - 2.0)), r["line"].interpolate(min(r["line"].length, st + 2.0))
        t = np.array([b.x - a.x, b.y - a.y]) * sgn
        t /= max(np.linalg.norm(t), 1e-9)
        if wid not in zc:
            xy, z = road_profile(r)
            zc[wid] = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))], z)
        z = float(np.interp(st, *zc[wid]))
        hw = float(min(r["w"] / 2 + SIDE + d_rev[i], 32.0))
        out.append(dict(km=round(dist / 1000, 2), e=round(float(P[i, 0]), 1), n=round(float(P[i, 1]), 1), z=round(z, 2),
                        tx=round(float(t[0]), 4), ty=round(float(t[1]), 4), hw=round(hw, 1),
                        name=(r.get("ref") or r.get("name") or r["hw"])))
    (tore or OUT / "tore.json").write_text(json.dumps(dict(km=total / 1000, tore=out), ensure_ascii=False, indent=0), encoding="utf-8")
    return out, total, D, byid


LUA = r'''-- Zeitnahme große Runde - erzeugt von pipeline/runde_zeit.py (nicht von Hand ändern)
-- Start am ersten überfahrenen Kontrollpunkt, Ziel am selben Punkt nach allen anderen in Reihenfolge.
-- Beide Fahrtrichtungen; Bestzeiten bleiben gespeichert. Teleport oder ausgelassener Punkt = Abbruch.
local LAP_KM = %KM%
local GATES = {
%GATES%
}
local N = #GATES
local stored = ac.storage({ best1 = 0, best2 = 0 }, '%SPEICHER%')

local prevS = {}            -- letzter Längsabstand je Tor (nil = außer Reichweite)
local running = false
local dir = 0               -- 1 = in Listenrichtung, -1 = Gegenrichtung
local startGate, nextGate, passed = 0, 0, 0
local elapsed, lastSplit = 0, 0
local lastPos = nil
local cooldown = 0

local function fmt(t)
  local m = math.floor(t / 60)
  local s = t - m * 60
  if m >= 60 then
    return string.format('%d:%02d:%04.1f', math.floor(m / 60), m % 60, s)
  end
  return string.format('%d:%04.1f', m, s)
end

local function msg(title, text, time)
  pcall(ac.setMessage, title, text, nil, time or 6)
end

local function stop(reason)
  if running then msg('%TITEL% abgebrochen', reason, 6) end
  running = false
  dir = 0
end

local function step(i, d)
  local j = i + d
  if j > N then j = 1 elseif j < 1 then j = N end
  return j
end

local function onGate(i, d)
  if cooldown > 0 then return end
  if not running then
    running, dir, startGate, nextGate, passed = true, d, i, step(i, d), 0
    elapsed, lastSplit = 0, 0
    cooldown = 2
    local best = d == 1 and stored.best1 or stored.best2
    local text = string.format('%.0f km, %d Kontrollpunkte, Richtung %s', LAP_KM, N, d == 1 and 'A' or 'B')
    if best > 0 then text = text .. ' - Bestzeit ' .. fmt(best) end
    msg('%TITEL% gestartet', text, 7)
    return
  end
  if d ~= dir then return end                       -- Tor in Gegenrichtung überfahren: zählt nicht
  if i == nextGate then
    passed = passed + 1
    cooldown = 2
    if i == startGate and passed >= N then
      local best = dir == 1 and stored.best1 or stored.best2
      local text = string.format('Zeit %s, Schnitt %.0f km/h', fmt(elapsed), LAP_KM / (elapsed / 3600))
      if best <= 0 or elapsed < best then
        if dir == 1 then stored.best1 = elapsed else stored.best2 = elapsed end
        text = text .. (best > 0 and (' - neue Bestzeit (vorher ' .. fmt(best) .. ')') or ' - erste Bestzeit')
      else
        text = text .. string.format(' - Bestzeit %s (+%s)', fmt(best), fmt(elapsed - best))
      end
      msg('%TITEL% geschafft', text, 15)
      running = false
      dir = 0
      return
    end
    local sector = elapsed - lastSplit
    lastSplit = elapsed
    msg(string.format('%KP% %d/%d', passed, N),
        string.format('%s  (Abschnitt %s) - %s', fmt(elapsed), fmt(sector), GATES[i].name), 5)
    nextGate = step(i, dir)
  elseif i ~= step(nextGate, -dir) then             -- weder der erwartete noch der zuletzt passierte Punkt
    stop('Kontrollpunkt ausgelassen')
  end
end

function script.update(dt)
  local sim = ac.getSim()
  if sim.isReplayActive then return end
  local car = ac.getCar(0)
  if not car then return end
  local p = car.position
  if cooldown > 0 then cooldown = cooldown - dt end
  if lastPos then
    local jx, jz = p.x - lastPos.x, p.z - lastPos.z
    if jx * jx + jz * jz > 90000 then                -- Sprung über 300 m: Teleport oder Boxenrückkehr
      stop('Teleport')
      prevS = {}
    end
  end
  lastPos = vec3(p.x, p.y, p.z)
  if running then elapsed = elapsed + dt end
  for i = 1, N do
    local g = GATES[i]
    local dx, dz = p.x - g.x, p.z - g.z
    if dx * dx + dz * dz < 6400 and math.abs(p.y - g.y) < 9 then
      local s = dx * g.tx + dz * g.tz
      local last = prevS[i]
      if last and math.abs(dx * g.tz - dz * g.tx) < g.hw then
        if last < 0 and s >= 0 then onGate(i, 1) elseif last > 0 and s <= 0 then onGate(i, -1) end
      end
      prevS[i] = s
    else
      prevS[i] = nil
    end
  end
end
'''


def write_lua(G, total, ziel=None, titel="Große Runde", speicher="runde_"):
    """ziel/titel/speicher: andere Runde; Vorgabe = build/runde.lua wie bisher."""
    rows = []
    for g in G:
        x, zz, y = g["e"] - ORIGIN_E, -(g["n"] - ORIGIN_N), g["z"] - 100.0
        # Tangente in AC-Koordinaten: x = Ost, z = -Nord
        rows.append(f'  {{ x = {x:.2f}, y = {y:.2f}, z = {zz:.2f}, tx = {g["tx"]:.4f}, tz = {-g["ty"]:.4f}, hw = {g["hw"]:.1f}, '
                    f'name = "{g["name"].replace(chr(34), "")}" }},  -- km {g["km"]}')
    lua = LUA.replace("%KM%", f"{total / 1000:.1f}").replace("%GATES%", "\n".join(rows))
    lua = lua.replace("%TITEL%", titel).replace("%SPEICHER%", speicher)
    lua = lua.replace("%KP%", "Kontrollpunkt" if speicher == "runde_" else f"{titel}: Kontrollpunkt")   # zwei Runden zugleich unterscheidbar
    ziel = ziel or BUILD / "runde.lua"
    ziel.write_text(lua, encoding="utf-8")
    return ziel


def ext_config(lua="runde.lua"):
    return """
[SCRIPT_...]
; Zeitnahme große Runde (runde_zeit.py)
ACTIVE = 1
SCRIPT = """ + lua + """
"""


def simulate(G, line, label):
    """Probefahrt: dieselbe Torlogik wie im Lua-Skript, Schrittweite 3 m."""
    L = np.asarray(line, float)
    N = len(G)
    gx = np.array([[g["e"], g["n"]] for g in G])
    gt = np.array([[g["tx"], g["ty"]] for g in G])
    hw = np.array([g["hw"] for g in G])
    prev = [None] * N
    events = []
    for k, p in enumerate(np.vstack([L, L[:int(12000 / 3)]])):       # eine Runde und 12 km darüber hinaus
        for i in range(N):
            d = p - gx[i]
            if d @ d < 6400:
                s = float(d @ gt[i])
                lat = abs(float(d[0] * gt[i][1] - d[1] * gt[i][0]))
                if prev[i] is not None and lat < hw[i]:
                    if prev[i] < 0 <= s:
                        events.append((k * 3.0, i, 1))
                    elif prev[i] > 0 >= s:
                        events.append((k * 3.0, i, -1))
                prev[i] = s
            else:
                prev[i] = None
    order = [e[1] for e in events]
    dirs = {e[2] for e in events}
    ok = len(events) >= N + 1 and len(set(order[:N])) == N and order[N] == order[0] and len(dirs) == 1
    seq_ok = all((order[j + 1] - order[j]) % N in (1, N - 1) for j in range(min(len(order) - 1, N)))
    print(f"  Probefahrt {label}: {len(events)} Tordurchfahrten, Richtung {dirs}, alle {N} Tore in Folge: {ok and seq_ok}; "
          f"Start-Tor wieder erreicht nach {events[N][0] - events[0][0]:.0f} m" if len(events) > N else
          f"  Probefahrt {label}: nur {len(events)} Tordurchfahrten von {N} - FEHLER")
    return ok and seq_ok


if __name__ == "__main__":
    # --runde KENNUNG (runden.py) -> eigene Tore/Lua; --aus ORDNER = Probe, schreibt nur dorthin
    rr = dict(datei=None, tore=None, lua=None, titel="Große Runde", speicher="runde_")
    if "--runde" in sys.argv:
        import runden
        e = runden.finde(sys.argv[sys.argv.index("--runde") + 1])
        rr = dict(datei=e["datei"], tore=e["tore"], lua=BUILD / e["lua"], titel=e["titel"], speicher=e["speicher"])
    if "--aus" in sys.argv:
        from pathlib import Path
        aus = Path(sys.argv[sys.argv.index("--aus") + 1])
        aus.mkdir(parents=True, exist_ok=True)
        rr["tore"] = aus / (rr["tore"].name if rr["tore"] else "tore.json")
        rr["lua"] = aus / (rr["lua"].name if rr["lua"] else "runde.lua")
    G, total, D, byid = gates(rr["datei"], rr["tore"])
    p = write_lua(G, total, rr["lua"], rr["titel"], rr["speicher"])
    hw = [g["hw"] for g in G]
    print(f"{len(G)} Kontrollpunkte auf {total / 1000:.1f} km (Abstand im Mittel {total / 1000 / len(G):.1f} km), "
          f"Torbreite {2 * min(hw):.0f}-{2 * max(hw):.0f} m -> {p}")
    if "pruefen" in sys.argv:
        simulate(G, path_of(D["kanten"], byid, 3.0), "Richtung A")
        simulate(G, path_of(D["kanten_r"], byid, 3.0), "Richtung B")
