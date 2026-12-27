"""Feste Blitzer.

Standorte: echte OSM-Blitzer im Kartengebiet (osm_blitzer.py -> data/osm/blitzer.pkl).
- Modell: Blitzersäule (anthrazit, dunkle Glasringe, ~2,9 m) neben der Fahrbahn + Kollisionskörper `1WALL_blitzer`
  -> build/blitzer.kn5
- Funktion: CSP-Streckenskript build/blitzer.lua (make_track kopiert es nach extension/ und trägt [SCRIPT_...] ein):
  Messlinie quer zur Fahrbahn, überwachte Richtung(en) aus der OSM-Relation (from -> to), Limit = Tempolimit der
  Straße wie bei Schildern und KI (build_ai_traffic.speed_limits). Roter Blitz (Lichtquelle + leuchtender Ring) für
  jedes zu schnelle Auto, Meldung mit Messwert/Bußgeld nur für den eigenen Wagen.

python osm_blitzer.py && python blitzer.py
"""
import pickle

import numpy as np
import shapely

from config import BUILD, OSM_DIR, ORIGIN_E, ORIGIN_N

DRIVE_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link",
            "tertiary", "tertiary_link", "unclassified", "residential", "living_street"}
SNAP_MAX = 35.0           # m: Blitzer weiter weg von jeder Fahrstraße werden ausgelassen
SIDE_GAP = 1.0            # m neben dem Fahrbahnrand
HEIGHT = 2.9
RADIUS = 0.21
BANDS = [(0.0, 0.95, "blitzer_body"), (0.95, 1.25, "blitzer_flash"), (1.25, 1.65, "blitzer_body"),
         (1.65, 1.95, "blitzer_glass"), (1.95, 2.3, "blitzer_body"), (2.3, 2.6, "blitzer_glass"), (2.6, HEIGHT, "blitzer_body")]


def place(roads=None):
    """-> Liste dict(P0, t, r, dirs {+1/-1: limit}, col (Säulenfuß UTM), z_road, z_col, urban, half)"""
    import teleports
    from build_ai_traffic import speed_limits
    from roads import load_roads
    roads = roads or load_roads()
    drv = [r for r in roads if r["hw"] in DRIVE_HW and not r["tunnel"]]
    tree = shapely.STRtree([r["line"] for r in drv])
    ort = shapely.from_wkb((OSM_DIR.parent / "bdlm" / "ortslage.wkb").read_bytes())
    out = []
    for c in pickle.load(open(OSM_DIR / "blitzer.pkl", "rb")):
        p = shapely.Point(*c["xy"])
        near = [drv[i] for i in tree.query(p.buffer(SNAP_MAX))]
        near = [r for r in near if r["line"].distance(p) <= SNAP_MAX]
        if not near:
            print(f"  ausgelassen (keine Straße in {SNAP_MAX:.0f} m): {c['xy'][0]:.0f} {c['xy'][1]:.0f}")
            continue
        r = min(near, key=lambda q: q["line"].distance(p))
        line = r["line"]
        s = line.project(p)
        s = min(max(s, 1.0), line.length - 1.0)
        P0 = np.array(line.interpolate(s).coords[0])
        t = np.array(line.interpolate(min(s + 1, line.length)).coords[0]) - np.array(line.interpolate(max(s - 1, 0)).coords[0])
        t /= np.linalg.norm(t)
        nl = np.array([-t[1], t[0]])                                   # links der Wegrichtung
        oneway_f = r["oneway"] in ("yes", "1") or r["hw"].startswith("motorway") or r["junction"] == "roundabout"
        allowed = [1] if oneway_f else [-1] if r["oneway"] == "-1" else [1, -1]
        want = set()
        for rel in c["rel"]:
            if "from" in rel and "to" in rel:
                v = np.subtract(rel["to"], rel["from"])
                if np.linalg.norm(v) > 1:
                    want.add(1 if float(v @ t) > 0 else -1)
        signs = [d for d in allowed if d in want] or allowed
        dirs = {d: float(speed_limits([r], [d > 0], [P0])[0]) for d in signs}
        half = r["w"] / 2
        off = float((np.array(c["xy"]) - P0) @ nl)
        side = np.sign(off) if abs(off) > half + 0.3 else (-1.0 if signs[0] > 0 else 1.0)   # sonst rechts der Messrichtung
        col = None
        for sd in (side, -side):
            for along in (0.0, 4.0, -4.0, 8.0, -8.0):
                q = P0 + t * along + nl * sd * (half + SIDE_GAP)
                clear = min(o["line"].distance(shapely.Point(*q)) - o["w"] / 2 for o in near)
                if clear >= 0.6:
                    col = q
                    break
            if col is not None:
                break
        if col is None:
            print(f"  ausgelassen (kein freier Platz neben der Fahrbahn): {P0[0]:.0f} {P0[1]:.0f}")
            continue
        z_road = teleports._road_height(r, P0)
        z_col = teleports.surface_any(col, z_road)
        if z_col is None or abs(z_col - z_road) > 2.5:
            z_col = z_road
        out.append(dict(P0=P0, t=t, r=r, dirs=dirs, col=col, z_road=float(z_road), z_col=float(z_col), half=float(half),
                        urban=bool(shapely.contains_xy(ort, P0[0], P0[1])), name=r["name"] or r["ref"] or r["hw"]))
    return out


def _column(base, z):
    """Säule als Ringe je Band -> {material: (V_utm, T)}; Dreiecke zeigen nach außen (Rechte-Hand-Regel, UTM)."""
    n = 14
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([np.cos(ang), np.sin(ang)]) * RADIUS
    parts = {}
    for lo, hi, mat in BANDS:
        V, T = parts.setdefault(mat, ([], []))
        b = len(V)
        rr = ring * (1.03 if mat != "blitzer_body" else 1.0)           # Glasringe stehen minimal vor
        for zz in (lo, hi):
            V += [(base[0] + x, base[1] + y, z + zz) for x, y in rr]
        for i in range(n):
            j = (i + 1) % n
            T += [(b + i, b + j, b + n + j), (b + i, b + n + j, b + n + i)]
    V, T = parts["blitzer_body"]
    b = len(V)
    V += [(base[0] + x, base[1] + y, z + HEIGHT) for x, y in ring] + [(base[0], base[1], z + HEIGHT + 0.04)]
    T += [(b + i, b + (i + 1) % n, b + n) for i in range(n)]
    return {m: (np.array(v, float), np.array(t)) for m, (v, t) in parts.items()}


def fine_table():
    """Bußgeldkatalog Pkw (Stand 2021 ff.): (bis km/h zu schnell, Euro, Punkte, Monate Fahrverbot)."""
    inner = [(10, 30, 0, 0), (15, 50, 0, 0), (20, 70, 0, 0), (25, 115, 1, 0), (30, 180, 1, 0), (40, 260, 2, 1),
             (50, 400, 2, 1), (60, 560, 2, 2), (70, 700, 2, 3), (9999, 800, 2, 3)]
    outer = [(10, 20, 0, 0), (15, 40, 0, 0), (20, 60, 0, 0), (25, 100, 1, 0), (30, 150, 1, 0), (40, 200, 1, 0),
             (50, 320, 2, 1), (60, 480, 2, 1), (70, 600, 2, 2), (9999, 700, 2, 3)]
    return inner, outer


LUA = r'''-- Blitzer - erzeugt von pipeline/blitzer.py (nicht von Hand ändern)
-- Messlinie quer zur Fahrbahn; blitzt jedes zu schnelle Auto, Meldung nur für den eigenen Wagen.
local CAMS = {
%(cams)s
}
local FINES_IN = { %(fin)s }
local FINES_OUT = { %(fout)s }
local TRIGGER_OVER = 4      -- km/h über dem Limit nach Toleranzabzug, ab denen es blitzt
local FLASH_TIME = 0.12
local TRIGGER_AHEAD = 25    -- Messlinie so viele Meter vor der Säule (je Fahrtrichtung)
local TRIGGER_SIDE = 3      -- Querzuschlag, weil die Straße bis zur vorgezogenen Linie kurven kann

local prev = {}
local cooldown = {}
local flashes = {}
local lensLit = false
local lens = nil
local photos, total, points = 0, 0, 0

local function fine(over, urban)
  local tab = urban and FINES_IN or FINES_OUT
  for i = 1, #tab do
    if over <= tab[i][1] then return tab[i] end
  end
  return tab[#tab]
end

local function setLens(on)
  if lensLit == on then return end
  lensLit = on
  pcall(function()
    if lens == nil then lens = ac.findMeshes('blitzer_flash_?') end
    lens:setMaterialProperty('ksEmissive', on and rgb(90, 5, 3) or rgb(0, 0, 0))
  end)
end

local function flash(c, carIndex, speed, limit)
  local ok, light = pcall(function()
    local l = ac.LightSource(ac.LightType.Regular)
    l.position = vec3(c.lx, c.ly, c.lz)
    l.color = rgb(70, 5, 3)
    l.range = 45
    l.fadeAt = 300
    l.fadeSmooth = 50
    l.specularMultiplier = 1
    return l
  end)
  flashes[#flashes + 1] = { t = FLASH_TIME, light = ok and light or nil }
  setLens(true)
  if carIndex ~= 0 then return end
  local tol = speed <= 100 and 3 or math.ceil(speed * 0.03)
  local over = math.floor(speed) - tol - limit
  local f = fine(over, c.urban)
  photos = photos + 1
  total = total + f[2]
  points = points + f[3]
  local text = string.format('%%d km/h bei erlaubten %%d km/h, nach Toleranz %%d km/h zu schnell: %%d Euro', math.floor(speed), limit, over, f[2])
  if f[3] > 0 then text = text .. string.format(', %%d Punkt%%s', f[3], f[3] > 1 and 'e' or '') end
  if f[4] > 0 then text = text .. string.format(', %%d Monat%%s Fahrverbot', f[4], f[4] > 1 and 'e' or '') end
  text = text .. string.format('  (bisher %%d Foto%%s, %%d Euro, %%d Punkt%%s)', photos, photos > 1 and 's' or '', total, points, points == 1 and '' or 'e')
  pcall(ac.setMessage, 'Geblitzt!', text, 'illegal', 7)
end

local present = nil

function script.update(dt)
  if present == nil then                      -- Layout ohne blitzer.kn5: nichts tun
    local ok, m = pcall(ac.findMeshes, 'blitzer_body_?')
    present = ok and m ~= nil and m:size() > 0
  end
  if not present then return end
  for i = #flashes, 1, -1 do
    local f = flashes[i]
    f.t = f.t - dt
    if f.t <= 0 then
      if f.light then pcall(function() f.light:dispose() end) end
      table.remove(flashes, i)
    end
  end
  if #flashes == 0 then setLens(false) end
  for k, v in pairs(cooldown) do
    v = v - dt
    cooldown[k] = v > 0 and v or nil
  end

  local sim = ac.getSim()
  if sim.isReplayActive then return end
  local cam = sim.cameraPosition
  for ci = 1, #CAMS do
    local c = CAMS[ci]
    local cx, cz = cam.x - c.x, cam.z - c.z
    if cx * cx + cz * cz < 640000 then
      for i = 0, sim.carsCount - 1 do
        local car = ac.getCar(i)
        local key = ci * 512 + i
        if car and car.isActive then
          local p = car.position
          local dx, dz = p.x - c.x, p.z - c.z
          if dx * dx + dz * dz < 3600 and math.abs(p.y - c.y) < 6 then
            local s = dx * c.tx + dz * c.tz
            local last = prev[key]
            if last and math.abs(dx * c.tz - dz * c.tx) < c.hw + TRIGGER_SIDE and not cooldown[key] then
              local limit = 0
              if last < -TRIGGER_AHEAD and s >= -TRIGGER_AHEAD then limit = c.fwd
              elseif last > TRIGGER_AHEAD and s <= TRIGGER_AHEAD then limit = c.back end
              if limit > 0 then
                local speed = car.speedKmh
                local tol = speed <= 100 and 3 or math.ceil(speed * 0.03)
                if math.floor(speed) - tol - limit >= TRIGGER_OVER then
                  cooldown[key] = 3
                  flash(c, i, speed, limit)
                end
              end
            end
            prev[key] = s
          else
            prev[key] = nil
          end
        else
          prev[key] = nil
        end
      end
    end
  end
end
'''


def build():
    import collide
    import textures
    from build import to_ac
    from kn5 import KN5
    cams = place()
    k = KN5("blitzer")
    for name, col, spec, exp in (("blitzer_body", (54, 56, 60), 0.15, 25.0), ("blitzer_glass", (14, 15, 18), 0.6, 90.0),
                                 ("blitzer_flash", (46, 10, 10), 0.6, 90.0)):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.4, "ksDiffuse": 0.4, "ksSpecular": spec, "ksSpecularEXP": exp,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    rows, runs = [], []
    for i, c in enumerate(cams):
        for mat, (V, T) in _column(c["col"], c["z_col"] - 0.05).items():
            nm = f"blitzer_flash_{i}" if mat == "blitzer_flash" else f"blitzer_{mat[8:]}_{i}"
            k.add_mesh(nm, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, cast_shadows=(mat == "blitzer_body"),
                       lod_out=500.0)   # 237 Netze lagen ohne Grenze ständig im Bild
        a = to_ac(*[np.array([v]) for v in (c["col"][0] - c["t"][0] * 0.21, c["col"][1] - c["t"][1] * 0.21, c["z_col"])])[0]
        b = to_ac(*[np.array([v]) for v in (c["col"][0] + c["t"][0] * 0.21, c["col"][1] + c["t"][1] * 0.21, c["z_col"])])[0]
        runs.append(np.array([a, b], float))
        p0 = to_ac(np.array([c["P0"][0]]), np.array([c["P0"][1]]), np.array([c["z_road"]]))[0]
        lens = to_ac(np.array([c["col"][0]]), np.array([c["col"][1]]), np.array([c["z_col"] + 1.1]))[0]
        toward = c["P0"] - c["col"]
        toward = toward / max(np.linalg.norm(toward), 1e-6) * 0.6           # Lichtquelle etwas vor der Säule
        rows.append("  { x = %.2f, y = %.2f, z = %.2f, tx = %.4f, tz = %.4f, hw = %.1f, fwd = %d, back = %d, urban = %s, "
                    "lx = %.2f, ly = %.2f, lz = %.2f },  -- %s" % (
                        p0[0], p0[1], p0[2], c["t"][0], -c["t"][1], c["half"] + 0.8, int(c["dirs"].get(1, 0)),
                        int(c["dirs"].get(-1, 0)), "true" if c["urban"] else "false",
                        lens[0] + toward[0], lens[1], lens[2] - toward[1], c["name"].replace("--", "-")))
    n_wall = collide.add_walls(k, "1WALL_blitzer", runs, "blitzer_body", thick=0.42, lo=0.0, hi=HEIGHT)
    out = BUILD / "blitzer.kn5"
    k.write(out)
    fin, fout = fine_table()
    fmt = lambda tab: ", ".join("{ %d, %d, %d, %d }" % row for row in tab)
    lua = LUA % dict(cams="\n".join(rows), fin=fmt(fin), fout=fmt(fout))
    (BUILD / "blitzer.lua").write_text(lua, encoding="utf-8")
    pickle.dump([dict(P0=c["P0"], col=c["col"], dirs=c["dirs"], name=c["name"], urban=c["urban"]) for c in cams],
                open(BUILD / "blitzer_placed.pkl", "wb"))
    print(f"{len(cams)} Blitzer, {n_wall} Kollisionskörper -> {out} ({out.stat().st_size / 1e3:.0f} kB), blitzer.lua")
    for c in cams:
        lim = "/".join(f"{'vor' if d > 0 else 'rück'} {int(v)}" for d, v in sorted(c["dirs"].items(), reverse=True))
        print(f"  {c['name'][:34]:34s} {c['P0'][0]:.0f} {c['P0'][1]:.0f}  {lim:18s} {'innerorts' if c['urban'] else 'außerorts'}"
              f"  Säule {np.linalg.norm(c['col'] - c['P0']) - c['half']:.1f} m neben dem Rand, Höhe {c['z_col'] - c['z_road']:+.2f} m")


def ext_config():
    return """
[SCRIPT_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
SCRIPT = blitzer.lua
"""


if __name__ == "__main__":
    build()
