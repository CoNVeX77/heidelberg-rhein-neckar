"""Feuerwerk bei Nacht von der Alten Brücke.

Vorbild: Feuerwerk der Heidelberger Schlossbeleuchtung.
Nutzt das eingebaute CSP-Feuerwerk (extension/lua/fireworks/holidays). Dessen Standard-Einstellung ist
„nur an Feiertagen“ (particles_fx.ini, BEHAVIOUR=2). Deshalb meldet das Streckenskript feuerwerk.lua seine
Abschussorte bei Nacht über das Ereignis „csp.fireworksCustomEmit“ mit eigener Stärke an. So zündet es bei jedem
Spieler nachts, unabhängig von dessen Einstellung. Bei Tag meldet es die Orte wieder ab. Voraussetzung beim Spieler:
Feuerwerk in CSP nicht ganz ausgeschaltet (Standard: an). CSP zündet nur, wenn die Kamera 50–1500 m entfernt ist.

Die Abschussorte stehen zusätzlich als [PARTICLES_FX] FIREWORKS_POS_..., damit CSP sein Feuerwerk auf dieser
Strecke überhaupt lädt; an Feiertagen zündet es dann dort doppelt.

    python feuerwerk.py      -> build/feuerwerk.lua (Abschussorte aus dem Deckprofil der Alten Brücke)
make_track kopiert feuerwerk.lua nach extension/ und hängt ext_config() an.
"""
import json

import numpy as np

from config import BUILD, ORIGIN_E, ORIGIN_N

WAY = 5209247                        # Alte Brücke (wie alte_bruecke.WAY)
ANTEILE = (0.3, 0.5, 0.7)            # Abschussorte entlang der Brücke (Anteil der Länge von Süd nach Nord)
UEBER_DECK = 1.2                     # m
STAERKE = 0.8                        # 1 = dichte Folge; darunter längere Pausen zwischen den Salven
SICHT = 2500                         # m: nur rechnen, wenn die Kamera so nah an der Brücke ist
HELL = 2.2                             # Leuchtkraft der Sterne (im Spiel eingestellt)
GROESSE = 0.8                        # m Halbmesser eines Sterns
ORTE_JSON = BUILD / "feuerwerk_orte.json"
LUA = BUILD / "feuerwerk.lua"


def orte():
    """Abschussorte in AC-Koordinaten (x, y, z)."""
    import bridges
    import roads
    w = next(r for r in roads.load_roads() if r["id"] == WAY)
    s, xy, z, _ = bridges.profile(w)
    out = []
    for a in ANTEILE:
        i = int(round(a * (len(s) - 1)))
        out.append([round(float(xy[i, 0] - ORIGIN_E), 2), round(float(z[i] + UEBER_DECK - 100.0), 2),
                    round(float(-(xy[i, 1] - ORIGIN_N)), 2)])
    return out


LUA_VORLAGE = r"""-- Stummes Feuerwerk von der Alten Brücke - erzeugt von pipeline/feuerwerk.py (nicht von Hand ändern)
-- Eigene Leuchtpunkte statt des CSP-Feuerwerks: kein Ton.
local ORTE = { @ORTE@ }
local STAERKE = @STAERKE@
local SICHT = @SICHT@          -- m: weiter weg wird nichts gerechnet und gezeichnet
local HELL = @HELL@            -- Leuchtkraft
local GROESSE = @GROESSE@      -- m Halbmesser eines Sterns

local nachtBed = nil
pcall(function() nachtBed = ac.TrackCondition('NIGHT_SMOOTH', 0, 0) end)
local function istNacht()
  if nachtBed ~= nil then
    local ok, v = pcall(function() return nachtBed:get() end)
    if ok and type(v) == 'number' then return v > 0.5 end
  end
  return ac.getSunPitchAngle() < -4
end

local FARBEN = { { 1, 0.22, 0.10 }, { 1, 0.62, 0.18 }, { 0.30, 0.55, 1 }, { 0.3, 1, 0.35 }, { 1, 0.35, 0.85 }, { 1, 0.95, 0.8 } }
local raketen, sterne = {}, {}
local MAX_STERNE = 1200

local function start()
  local p = ORTE[math.random(#ORTE)]
  raketen[#raketen + 1] = {
    x = p.x + (math.random() - 0.5) * 4, y = p.y, z = p.z + (math.random() - 0.5) * 4,
    vx = (math.random() - 0.5) * 10, vy = 58 + math.random() * 18, vz = (math.random() - 0.5) * 10,
    zeit = 1.7 + math.random() * 0.7, farbe = math.random(#FARBEN) }
end

local function platzen(r)
  local f = FARBEN[r.farbe]
  local f2 = math.random() < 0.3 and FARBEN[math.random(#FARBEN)] or f     -- manchmal zweifarbig
  local v = 34 + math.random() * 20
  local n = 90
  for i = 1, n do                                   -- Richtungen gleichmäßig auf der Kugel
    if #sterne >= MAX_STERNE then break end
    local cy = 1 - 2 * (i - 0.5) / n
    local rad = math.sqrt(1 - cy * cy)
    local phi = i * 2.399963
    local vv = v * (0.9 + math.random() * 0.2)
    local c = (i % 2 == 0) and f or f2
    local lang = 2.2 + math.random() * 1.0
    sterne[#sterne + 1] = { x = r.x, y = r.y, z = r.z,
      vx = math.cos(phi) * rad * vv + r.vx * 0.3, vy = cy * vv + 2, vz = math.sin(phi) * rad * vv + r.vz * 0.3,
      r = c[1], g = c[2], b = c[3], t = lang, lang = lang }
  end
end

local pause, salve, sichtbar = 2, 0, false
function script.update(dt)
  if dt > 0.2 then dt = 0.2 end
  for i = #raketen, 1, -1 do
    local r = raketen[i]
    r.vy = r.vy - 7 * dt
    r.x, r.y, r.z = r.x + r.vx * dt, r.y + r.vy * dt, r.z + r.vz * dt
    r.zeit = r.zeit - dt
    if r.zeit <= 0 then
      platzen(r)
      table.remove(raketen, i)
    end
  end
  local brems = math.max(0, 1 - 1.15 * dt)
  for i = #sterne, 1, -1 do
    local s = sterne[i]
    s.t = s.t - dt
    if s.t <= 0 then
      sterne[i] = sterne[#sterne]
      sterne[#sterne] = nil
    else
      s.vx, s.vy, s.vz = s.vx * brems, s.vy * brems - 5 * dt, s.vz * brems
      s.x, s.y, s.z = s.x + s.vx * dt, s.y + s.vy * dt, s.z + s.vz * dt
    end
  end
  pause = pause - dt
  if pause > 0 then return end
  if not istNacht() then pause = 10 return end
  local c = ac.getCameraPosition()
  local o = ORTE[1]
  local dx, dz = c.x - o.x, c.z - o.z
  if dx * dx + dz * dz > SICHT * SICHT then pause = 5 return end
  start()
  if salve > 0 then
    salve = salve - 1
    pause = 0.15 + math.random() * 0.35
  else
    salve = math.random(2, 6)
    pause = (0.8 + math.random() * 3.5) / STAERKE
  end
end

local P, D, F = vec3(), vec3(), rgbm(1, 1, 1, 1)
local function punkt(cam, x, y, z, rad, r, g, b, hell)
  P:set(x, y, z)
  D:set(cam.x - x, cam.y - y, cam.z - z)
  local l = math.sqrt(D.x * D.x + D.y * D.y + D.z * D.z)
  if l < 1 then return end
  D:set(D.x / l, D.y / l, D.z / l)
  if l > 250 then rad = rad * math.min(3, math.sqrt(l / 250)) end      -- aus der Ferne nicht zu Punkten schrumpfen
  F.rgb:set(r, g, b)
  F.mult = hell
  render.circle(P, D, rad, F)
end

render.on('main.root.transparent', function()
  if #sterne == 0 and #raketen == 0 then return end
  local cam = ac.getCameraPosition()
  render.setBlendMode(render.BlendMode.BlendAdd)
  render.setCullMode(render.CullMode.None)
  render.setDepthMode(render.DepthMode.ReadOnly)
  for i = 1, #raketen do
    local r = raketen[i]
    for k = 0, 3 do
      punkt(cam, r.x - r.vx * k * 0.03, r.y - r.vy * k * 0.03, r.z - r.vz * k * 0.03, GROESSE * (0.5 - k * 0.1), 1, 0.7, 0.35, HELL * (0.5 - k * 0.1))
    end
  end
  for i = 1, #sterne do
    local s = sterne[i]
    local a = s.t / s.lang
    local h = HELL * math.min(1, a * 2.2)
    if a < 0.35 and (math.floor(s.t * 24) + i) % 2 == 0 then h = h * 0.25 end      -- Flimmern beim Verlöschen
    for k = 0, 3 do
      local q = k * 0.05
      punkt(cam, s.x - s.vx * q, s.y - s.vy * q, s.z - s.vz * q, GROESSE * (1 - k * 0.22), s.r, s.g, s.b, h * (1 - k * 0.27))
    end
  end
  render.setBlendMode(render.BlendMode.AlphaBlend)      -- Zeichenzustand zurückstellen (sonst zeichnet das Spiel damit weiter)
  render.setCullMode(render.CullMode.Back)
  render.setDepthMode(render.DepthMode.Normal)
end)
"""


def write_lua(pos):
    """Das eingebaute CSP-Feuerwerk spielt Knall und Zischen selbst ab (fireworks_audio.lua) und lässt sich von der Strecke aus nicht stumm schalten; seine
    Leuchtteilchen (ac.Firework) stehen Track-Skripten nicht offen, und ac.Particles.Sparks ist aus der Ferne unsichtbar.
    Deshalb rechnet dieses Skript die Sterne selbst und zeichnet sie als leuchtende Scheiben (render.circle) – ohne Ton."""
    vs = ", ".join(f"vec3({x}, {y}, {z})" for x, y, z in pos)
    lua = LUA_VORLAGE
    for k, v in (("ORTE", vs), ("STAERKE", STAERKE), ("SICHT", SICHT), ("HELL", HELL), ("GROESSE", GROESSE)):
        lua = lua.replace(f"@{k}@", str(v))
    LUA.write_text(lua, encoding="utf-8")


def build():
    pos = orte()
    ORTE_JSON.write_text(json.dumps(pos), encoding="utf-8")
    write_lua(pos)
    print(f"{len(pos)} Abschussorte -> {LUA}")
    for p in pos:
        print("  ", p)


def ext_config():
    if not ORTE_JSON.exists():
        return ""
    # keine [PARTICLES_FX] FIREWORKS_POS mehr – sonst zündet dort an Feiertagen das CSP-Feuerwerk mit Ton.
    return """
[SCRIPT_...]
; stummes Feuerwerk bei Nacht von der Alten Brücke (feuerwerk.py); Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
SCRIPT = feuerwerk.lua
"""


if __name__ == "__main__":
    build()
