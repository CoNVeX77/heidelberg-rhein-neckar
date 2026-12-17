-- Heidelberg Navi – erzeugt von pipeline/navi.py aus navi_vorlage.lua, nicht von Hand ändern.
-- Navi wie im Auto: Ziel aus der Ortsliste, Straßensuche,
-- Klick auf die Luftbildkarte oder ein anderer Fahrer; Route über das Straßennetz der Karte (OSM, ODbL) mit Einbahnstraßen,
-- Abbiegeverboten, Abbiegehinweisen, Kreisverkehren und Minikarte; neue Route beim Verfahren. Fahrbahnhöhen im Netz:
-- auf einer Brücke rastet das Navi nicht auf die Straße darunter ein.
-- MODUS 'online': Server-Skript (nach <Server>/wwwroot kopieren), Zielwahl im Menü der Chat-App, Anzeige als HUD.
-- MODUS 'app': apps/lua/heidelberg_navi, offline und online, Fenster „Heidelberg Navi“ und „Navi – Ziel wählen“.
-- MODUS 'android': extension/lua/cars/android_auto/apps/heidelberg_navi
-- Modul für app.lua/service.lua/status.lua; solange es läuft,
-- meldet es sich per Shared Event „hdNavi.aa“ und das Fenster „Heidelberg Navi“ blendet sich aus. Ziele werden zwischen
-- App-Fenster und Fahrzeugdisplay per „hdNavi.ziel“ geteilt (nicht mit dem Server-Skript).
local MODUS = '%MODUS%'
local NETZ_VERSION = '%NETZ_VERSION%'
local TRACK = 'heidelberg_rhein_neckar'
local sim = ac.getSim()
local LAYOUT_BIT = { heidelberg = 1, autobahn = 2, komplett = 4 }
local layoutBit = LAYOUT_BIT[ac.getTrackLayout() or ''] or 0
local aktiv = ac.getTrackID() == TRACK and layoutBit > 0

-- ───────────────────────────── Straßennetz ─────────────────────────────
local NX, NZ, NY, ADJ = {}, {}, {}, {}
local NAMEN, NAMEN_KANTEN = {}, {}
local EA, EB, EK, ER, EN, EL, EC, EM, EG, EGN = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
local GX, GZ, GY = {}, {}, {}
local VERBOT = {}                    -- [ein * 65536 + aus] = true: Abbiegen von Kante ein nach Kante aus verboten
local ZIELE = {}
local GRID, ZELLE = {}, 100
local nKanten = 0
local zustand, meldung = 'warte', 'Straßennetz wird geladen …'
local ladeJob = nil
local frischBereit = false           -- Netz gerade fertig geladen: wartendes Ziel berechnen
local TEMPO = { [0] = 33, 25, 16, 14, 12, 9, 5, 5 }   -- m/s je Klasse (Autobahn … Zufahrt)

local function nutzbar(e) return math.floor(EM[e] / layoutBit) % 2 == 1 end
local function zkey(cx, cz) return cx * 4096 + cz end

-- Punkt k einer Kante (0 = Knoten A, EGN+1 = Knoten B)
local function kp(e, k)
  if k == 0 then local a = EA[e]; return NX[a], NZ[a] end
  if k > EGN[e] then local b = EB[e]; return NX[b], NZ[b] end
  local j = EG[e] + k - 1
  return GX[j], GZ[j]
end
local function ky(e, k)               -- Fahrbahnhöhe (AC-y) am Punkt k
  if k == 0 then return NY[EA[e]] end
  if k > EGN[e] then return NY[EB[e]] end
  return GY[EG[e] + k - 1]
end

local uhr = os.preciseClock
local function parse(s)
  local pos = 1
  local function zeile()
    local e = s:find('\n', pos, true)
    if not e then return nil end
    local l = s:sub(pos, e - 1)
    pos = e + 1
    if l:byte(-1) == 13 then l = l:sub(1, -2) end
    return l
  end
  local t0 = uhr()
  local function pause(i)
    if i % 400 == 0 and uhr() - t0 > 0.005 then coroutine.yield(); t0 = uhr() end
  end
  local kopf = zeile() or ''
  local h, nn, nm, ne, nz, nv = kopf:match('^NAVI 2 (%x+) (%d+) (%d+) (%d+) (%d+) (%d+)')
  if not h then error('Straßennetz unlesbar') end
  nn, nm, ne, nz, nv = tonumber(nn), tonumber(nm), tonumber(ne), tonumber(nz), tonumber(nv)
  for i = 1, nn do
    local x, z, y = zeile():match('^(%-?%d+) (%-?%d+) (%-?%d+)')
    NX[i], NZ[i], NY[i], ADJ[i] = tonumber(x) / 10, tonumber(z) / 10, tonumber(y) / 10, {}
    pause(i)
  end
  for i = 1, nm do NAMEN[i] = zeile(); NAMEN_KANTEN[i] = {} end
  local gn = 0
  for i = 1, ne do
    local it = zeile():gmatch('%-?%d+')
    local a, b = tonumber(it()) + 1, tonumber(it()) + 1
    EA[i], EB[i], EK[i], ER[i], EN[i] = a, b, tonumber(it()), tonumber(it()), tonumber(it()) + 1
    it(); EM[i] = tonumber(it())
    EG[i] = gn + 1
    local px, pz, py = NX[a] * 10, NZ[a] * 10, NY[a] * 10
    local c = 0
    for dx in it do
      local dz, dy = it(), it()
      px, pz, py = px + tonumber(dx), pz + tonumber(dz), py + tonumber(dy)
      gn, c = gn + 1, c + 1
      GX[gn], GZ[gn], GY[gn] = px / 10, pz / 10, py / 10
    end
    EGN[i] = c
    local l, ax, az = 0, NX[a], NZ[a]
    for k = 1, c + 1 do
      local bx, bz = kp(i, k)
      l = l + math.sqrt((bx - ax) ^ 2 + (bz - az) ^ 2)
      ax, az = bx, bz
    end
    EL[i] = math.max(l, 0.1)
    local v = TEMPO[EK[i] % 16] or 9
    if EK[i] % 32 >= 16 then v = math.min(v, 18) end
    EC[i] = EL[i] / v
    local la = ADJ[a]; la[#la + 1] = i
    if b ~= a then local lb = ADJ[b]; lb[#lb + 1] = i end
    local nk = NAMEN_KANTEN[EN[i]]; nk[#nk + 1] = i
    pause(i)
  end
  for i = 1, nz do
    local x, z, y, name = zeile():match('^(%-?%d+) (%-?%d+) (%-?%d+) (.*)$')
    ZIELE[i] = { name = name, x = tonumber(x) / 10, z = tonumber(z) / 10, y = tonumber(y) / 10 }
  end
  for i = 1, nv do
    local a, b = zeile():match('^(%d+) (%d+)')
    VERBOT[(tonumber(a) + 1) * 65536 + tonumber(b) + 1] = true
  end
  table.sort(ZIELE, function(p, q) return p.name < q.name end)
  -- Raster 100 m für die Suche der nächsten Straße und die Minikarte
  for e = 1, ne do
    local ax, az = kp(e, 0)
    for k = 1, EGN[e] + 1 do
      local bx, bz = kp(e, k)
      local n = math.max(1, math.ceil(math.sqrt((bx - ax) ^ 2 + (bz - az) ^ 2) / 40))
      for j = 0, n do
        local key = zkey(math.floor((ax + (bx - ax) * j / n) / ZELLE), math.floor((az + (bz - az) * j / n) / ZELLE))
        local l = GRID[key]
        if l == nil then GRID[key] = { e } elseif l[#l] ~= e then l[#l + 1] = e end
      end
      ax, az = bx, bz
    end
    pause(e)
  end
  nKanten = ne
  return h
end

local function netzLaden()
  local function verarbeiten(s, quelle)
    ladeJob = coroutine.create(function()
      local ok, h = pcall(parse, s)
      if ok then zustand, meldung, frischBereit = 'bereit', nil, true
      else zustand, meldung = 'fehler', 'Straßennetz fehlerhaft (' .. quelle .. '): ' .. tostring(h) end
    end)
    zustand = 'lade'
  end
  local lokal = io.load(ac.getFolder(ac.FolderID.ContentTracks) .. '/' .. TRACK .. '/extension/navi_netz.txt')
  if lokal == nil and MODUS == 'android' then
    -- Fahrzeugdisplay darf den Streckenordner nicht lesen: Kopie des Netzes liegt im App-Ordner
    lokal = io.load(__dirname .. '/apps/heidelberg_navi/navi_netz.txt')
  end
  if lokal ~= nil and lokal:sub(1, 16) == 'NAVI 2 ' .. NETZ_VERSION .. ' ' then return verarbeiten(lokal, 'Strecke') end
  if MODUS ~= 'online' then
    zustand, meldung = 'fehler', 'Straßennetz fehlt oder ist veraltet (extension/navi_netz.txt).'
    return
  end
  zustand = 'lade'
  local url = string.format('http://%s:%d/static/navi_netz.txt?v=%s', ac.getServerIP(), ac.getServerPortHTTP(), NETZ_VERSION)
  web.get(url, function(err, r)
    if err or r == nil or r.status ~= 200 or r.body == nil then
      zustand, meldung = 'fehler', 'Straßennetz nicht geladen: ' .. tostring(err or (r and r.status))
    else
      verarbeiten(r.body, 'Server')
    end
  end)
end

-- ───────────────────────────── Geometrie ─────────────────────────────
local stempel, stempelNr = {}, 0

-- Nächste nutzbare Straße zu (x, z); mit Richtung (dx, dz) werden quer liegende Straßen benachteiligt, mit Höhe y
-- Straßen auf einer anderen Ebene (Brücke über der Straße, Unterführung): ab 2,5 m Höhenunterschied 10 m je Meter.
local function naechsteKante(x, z, radius, dx, dz, y)
  stempelNr = stempelNr + 1
  local best, bscore = nil, math.huge
  local r = math.ceil(radius / ZELLE)
  local cx, cz = math.floor(x / ZELLE), math.floor(z / ZELLE)
  for i = cx - r, cx + r do
    for j = cz - r, cz + r do
      local l = GRID[zkey(i, j)]
      if l then
        for _, e in ipairs(l) do
          if stempel[e] ~= stempelNr and nutzbar(e) then
            stempel[e] = stempelNr
            local s, ax, az = 0, kp(e, 0)
            for k = 1, EGN[e] + 1 do
              local bx, bz = kp(e, k)
              local sx, sz = bx - ax, bz - az
              local ll = sx * sx + sz * sz
              local sl = math.sqrt(ll)
              if sl > 0.01 then
                local t = math.max(0, math.min(1, ((x - ax) * sx + (z - az) * sz) / ll))
                local px, pz = ax + sx * t, az + sz * t
                local d = math.sqrt((x - px) ^ 2 + (z - pz) ^ 2)
                local score = d
                if dx then score = d + 18 * (1 - math.abs((sx * dx + sz * dz) / sl)) end
                local ya = ky(e, k - 1)
                local hy = ya + (ky(e, k) - ya) * t
                if y then
                  local dy = math.abs(hy - y)
                  if dy > 2.5 then score = score + (dy - 2.5) * 10 end
                end
                if d <= radius and score < bscore then
                  bscore = score
                  best = { e = e, s = s + sl * t, x = px, z = pz, y = hy, d = d, tx = sx / sl, tz = sz / sl }
                end
                s = s + sl
              end
              ax, az = bx, bz
            end
          end
        end
      end
    end
  end
  return best
end

-- Punkte einer Kante zwischen den Bogenlängen s0 und s1 (rückwärts, wenn s0 > s1), an Liste px/pz anhängen
local function teilstueck(e, s0, s1, px, pz)
  local n = EGN[e] + 1
  local pts, s = { { kp(e, 0) } }, { 0 }
  for k = 1, n do
    local x, z = kp(e, k)
    s[k + 1] = s[k] + math.sqrt((x - pts[k][1]) ^ 2 + (z - pts[k][2]) ^ 2)
    pts[k + 1] = { x, z }
  end
  local L = s[n + 1]
  local f = EL[e] > 0 and L / EL[e] or 1
  s0, s1 = s0 * f, s1 * f
  local function bei(d)
    for k = 1, n do
      if d <= s[k + 1] or k == n then
        local seg = s[k + 1] - s[k]
        local t = seg > 0 and math.max(0, math.min(1, (d - s[k]) / seg)) or 0
        return pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t, pts[k][2] + (pts[k + 1][2] - pts[k][2]) * t
      end
    end
  end
  local function add(x, z)
    local m = #px
    if m > 0 and math.abs(px[m] - x) < 0.05 and math.abs(pz[m] - z) < 0.05 then return end
    px[m + 1], pz[m + 1] = x, z
  end
  add(bei(s0))
  if s0 <= s1 then
    for k = 2, n do if s[k] > s0 and s[k] < s1 then add(pts[k][1], pts[k][2]) end end
  else
    for k = n, 2, -1 do if s[k] < s0 and s[k] > s1 then add(pts[k][1], pts[k][2]) end end
  end
  add(bei(s1))
end

-- Richtung, in der eine Kante den Knoten n verlässt (über ~15 m gemittelt)
local function abgang(e, n)
  local x0, z0, x1, z1
  if EA[e] == n then
    x0, z0 = kp(e, 0)
    local k = 1
    x1, z1 = kp(e, k)
    while k <= EGN[e] and (x1 - x0) ^ 2 + (z1 - z0) ^ 2 < 225 do k = k + 1; x1, z1 = kp(e, k) end
  else
    local m = EGN[e] + 1
    x0, z0 = kp(e, m)
    local k = m - 1
    x1, z1 = kp(e, k)
    while k >= 1 and (x1 - x0) ^ 2 + (z1 - z0) ^ 2 < 225 do k = k - 1; x1, z1 = kp(e, k) end
  end
  local l = math.max(0.01, math.sqrt((x1 - x0) ^ 2 + (z1 - z0) ^ 2))
  return (x1 - x0) / l, (z1 - z0) / l
end

-- Abbiegewinkel in Grad: positiv = links (Blick von oben, Norden = −z)
local function winkel(ein, aus, n)
  local ix, iz = abgang(ein, n)
  ix, iz = -ix, -iz                       -- Ankunftsrichtung
  local ox, oz = abgang(aus, n)
  local cross = iz * ox - ix * oz
  local dot = ix * ox + iz * oz
  return math.deg(math.atan2(cross, dot))
end

local function anderer(e, n) if EA[e] == n then return EB[e] end return EA[e] end
local function erlaubtVon(e, n)          -- darf Kante e ab Knoten n befahren werden?
  if EA[e] == n and ER[e] ~= -1 then return true end
  if EB[e] == n and ER[e] ~= 1 then return true end
  return false
end

-- ───────────────────────────── Routensuche (A*) ─────────────────────────────
local function abbiegeKosten(n, ein, aus)
  if ein == nil or #ADJ[n] <= 2 then return 0 end
  local a = winkel(ein, aus, n)
  local b = math.abs(a)
  if b < 30 then return 0.5 end
  return 3 + b / 30 + (a > 0 and 4 or 0)  -- Linksabbiegen kostet mehr (Rechtsverkehr)
end

-- Zustand = gerichtete Kante (2·e: A→B, 2·e+1: B→A), g = Kosten bis zu ihrem Ende. So gelten Abbiegeverbote und
-- Abbiegekosten exakt (bei einer Suche über Knoten ginge verloren, über welche Kante man angekommen ist).
local function suche(start, ziel)
  local g, vor = {}, {}
  local hf, hn, hg, cnt = {}, {}, {}, 0
  local function push(f, n, gg)
    cnt = cnt + 1
    local i = cnt
    hf[i], hn[i], hg[i] = f, n, gg
    while i > 1 do
      local p = math.floor(i / 2)
      if hf[p] <= hf[i] then break end
      hf[p], hf[i] = hf[i], hf[p]; hn[p], hn[i] = hn[i], hn[p]; hg[p], hg[i] = hg[i], hg[p]
      i = p
    end
  end
  local function pop()
    local f, n, gg = hf[1], hn[1], hg[1]
    hf[1], hn[1], hg[1] = hf[cnt], hn[cnt], hg[cnt]
    hf[cnt], hn[cnt], hg[cnt] = nil, nil, nil
    cnt = cnt - 1
    local i = 1
    while true do
      local l, r, m = 2 * i, 2 * i + 1, i
      if l <= cnt and hf[l] < hf[m] then m = l end
      if r <= cnt and hf[r] < hf[m] then m = r end
      if m == i then break end
      hf[m], hf[i] = hf[i], hf[m]; hn[m], hn[i] = hn[i], hn[m]; hg[m], hg[i] = hg[i], hg[m]
      i = m
    end
    return f, n, gg
  end
  local zx, zz = ziel.x, ziel.z
  local function h(n) return math.sqrt((NX[n] - zx) ^ 2 + (NZ[n] - zz) ^ 2) / 34 end
  local function endeVon(st)
    local e = math.floor(st / 2)
    if st % 2 == 0 then return EB[e], e end
    return EA[e], e
  end
  local function relax(st, c, von)
    if c < (g[st] or math.huge) then
      g[st], vor[st] = c, von
      push(c + h((endeVon(st))), st, c)
    end
  end
  local se, ss, ze = start.e, start.s, ziel.e
  local sv, zv = EC[se] / EL[se], EC[ze] / EL[ze]
  local vorw = start.vorw
  local WENDE = 45
  local best, ende, endeSt, direkt = math.huge, nil, nil, nil
  if ze == se then
    if ER[se] ~= -1 and ziel.s >= ss then
      local c = (ziel.s - ss) * sv + (vorw and 0 or WENDE)
      if c < best then best, direkt = c, 1 end
    end
    if ER[se] ~= 1 and ziel.s <= ss then
      local c = (ss - ziel.s) * sv + (vorw and WENDE or 0)
      if c < best then best, direkt = c, -1 end
    end
  end
  if ER[se] ~= -1 then relax(2 * se, (EL[se] - ss) * sv + (vorw and 0 or WENDE), 0) end
  if ER[se] ~= 1 then relax(2 * se + 1, ss * sv + (vorw and WENDE or 0), 0) end
  local t0, schritte = uhr(), 0
  while cnt > 0 do
    local f, st, gg = pop()
    if f >= best then break end
    if gg == g[st] then
      local n, e = endeVon(st)
      if e ~= ze and not VERBOT[e * 65536 + ze] then
        if n == EA[ze] and ER[ze] ~= -1 then
          local c = gg + ziel.s * zv + abbiegeKosten(n, e, ze)
          if c < best then best, ende, endeSt, direkt = c, n, st, nil end
        end
        if n == EB[ze] and ER[ze] ~= 1 then
          local c = gg + (EL[ze] - ziel.s) * zv + abbiegeKosten(n, e, ze)
          if c < best then best, ende, endeSt, direkt = c, n, st, nil end
        end
      end
      local basis = e * 65536
      for _, e2 in ipairs(ADJ[n]) do
        if e2 ~= e and e2 ~= ze and not VERBOT[basis + e2] and nutzbar(e2) and erlaubtVon(e2, n) then
          if anderer(e2, n) ~= n then
            relax(2 * e2 + (EA[e2] == n and 0 or 1), gg + EC[e2] + abbiegeKosten(n, e, e2), st)
          end
        end
      end
    end
    schritte = schritte + 1
    if schritte % 300 == 0 and uhr() - t0 > 0.006 then coroutine.yield(); t0 = uhr() end
    if schritte > 900000 then break end
  end
  if direkt then return { direkt = direkt, zeit = best } end
  if not ende then return nil end
  local kette, st = {}, endeSt          -- Kanten vom Start bis zum Knoten vor der Zielkante
  while st ~= 0 do
    local n, e = endeVon(st)
    table.insert(kette, 1, { e = e, bis = n })
    st = vor[st]
  end
  return { kette = kette, ende = ende, zeit = best }
end

-- ───────────────────────────── Route und Hinweise ─────────────────────────────
local route = nil          -- { px, pz, pd, pt, laenge, hinweise, idx, ziel }
local ziel = nil           -- { name, x, z, folge = Wagenindex? }
local rechenJob, rechenGrund = nil, nil
local hinweisMeldung, hinweisBis = nil, 0
local abseitsZeit, falschZeit, letzteNeuberechnung = 0, 0, -100
local function jetzt() return uhr() end

local function nameVon(e) local s = NAMEN[EN[e]] or ''; return s end

-- Knoten im Kreisverkehr mit zählbarer Ausfahrt: keine Zufahrtswege (außer der eigenen Ausfahrt) und nicht die
-- Gegenfahrbahn der Straße, auf der man hereingekommen ist (getrennte Fahrbahnen, < 30 m von der Einfahrt)
local function hatAusfahrt(n, ein, aus, zuName, zuN)
  for _, e in ipairs(ADJ[n]) do
    if e ~= ein and EK[e] < 32 and nutzbar(e) and erlaubtVon(e, n) then
      if e == aus then return true end
      local gegen = EN[e] == zuName and (NX[n] - NX[zuN]) ^ 2 + (NZ[n] - NZ[zuN]) ^ 2 < 900
      if EK[e] % 16 ~= 7 and not gegen then return true end
    end
  end
  return false
end

local function hinweiseBauen(knoten, kanten, laenge)
  local out = {}
  local j = 1
  while j <= #knoten do
    local k = knoten[j]
    local ein, aus, n = k.ein, k.aus, k.n
    local inR, ausR = EK[ein] >= 32, EK[aus] >= 32
    local function zielName(ab)
      for q = ab, #kanten do
        local s = nameVon(kanten[q])
        if s ~= '' then return s end
      end
      return ''
    end
    if ausR and not inR then
      local nr, name, w = 0, '', 0
      for j2 = j + 1, #knoten do
        local k2 = knoten[j2]
        if hatAusfahrt(k2.n, k2.ein, k2.aus, EN[ein], n) then nr = nr + 1 end
        if EK[k2.aus] < 32 then name = zielName(k2.idx); j = j2; break end
      end
      out[#out + 1] = { d = k.d, typ = 'kreis', nr = math.max(nr, 1), name = name, w = 0 }
    elseif not inR then
      local opt = 0
      local gabel = false
      local a = winkel(ein, aus, n)
      for _, e in ipairs(ADJ[n]) do
        if e ~= ein and nutzbar(e) and erlaubtVon(e, n) and not VERBOT[ein * 65536 + e] then
          opt = opt + 1
          -- Gabel nur mit gleichwertiger Alternative (keine Zufahrt) und wenn man die Straße wechselt
          if e ~= aus and EK[e] % 16 <= 6 and math.abs(winkel(ein, e, n)) < 40
            and (EN[aus] ~= EN[ein] or EK[aus] % 32 >= 16) then gabel = true end
        end
      end
      local ki, ka = EK[ein] % 32, EK[aus] % 32
      local typ = nil
      if ki < 16 and ki % 16 <= 1 and ka >= 16 then
        typ = a > 0 and 'ausfahrt_l' or 'ausfahrt_r'
      elseif ki >= 16 and ka < 16 and ka <= 1 then
        typ = 'auffahren'
      elseif opt >= 2 then
        local b = math.abs(a)
        if b < 25 then
          if gabel then
            local andere = nil                 -- auf welcher Seite liegt die Alternative?
            for _, e in ipairs(ADJ[n]) do
              if e ~= ein and e ~= aus and nutzbar(e) and erlaubtVon(e, n) and EK[e] % 16 <= 6 then
                local wa = winkel(ein, e, n)
                if math.abs(wa) < 40 then andere = wa end
              end
            end
            typ = (andere ~= nil and andere < a) and 'links_halten' or 'rechts_halten'
          end
        elseif b < 60 then typ = a > 0 and 'halblinks' or 'halbrechts'
        elseif b < 135 then typ = a > 0 and 'links' or 'rechts'
        else typ = a > 0 and 'scharflinks' or 'scharfrechts' end
      end
      if typ then out[#out + 1] = { d = k.d, typ = typ, w = a, name = zielName(k.idx) } end
    end
    j = j + 1
  end
  out[#out + 1] = { d = laenge, typ = 'ziel', w = 0, name = ziel and ziel.name or '' }
  return out
end

local function routeBauen(start, zielPkt, erg)
  local px, pz, kanten, knoten = {}, {}, {}, {}
  local zeitAnteile = {}                 -- je Punkt: Sekunden pro Meter des folgenden Stücks
  local function mitZeit(e, f)
    local v = EC[e] / EL[e]
    local n0 = #px
    f()
    for i = n0 + 1, #px do zeitAnteile[i] = v end
  end
  local se, ze = start.e, zielPkt.e
  local wenden = false
  if erg.direkt then
    mitZeit(se, function() teilstueck(se, start.s, zielPkt.s, px, pz) end)
    kanten[1] = se
    wenden = (erg.direkt == 1) ~= start.vorw
  else
    local kette = erg.kette
    for i, st in ipairs(kette) do
      local e, bis = st.e, st.bis
      kanten[#kanten + 1] = e
      if i == 1 then
        local zuB = bis == EB[e]
        wenden = zuB ~= start.vorw
        mitZeit(e, function() teilstueck(e, start.s, zuB and EL[e] or 0, px, pz) end)
      else
        local vonA = EA[e] ~= bis
        mitZeit(e, function() teilstueck(e, vonA and 0 or EL[e], vonA and EL[e] or 0, px, pz) end)
      end
      knoten[#knoten + 1] = { n = bis, pi = #px, ein = e, idx = #kanten + 1 }
    end
    kanten[#kanten + 1] = ze
    local vonA = erg.ende == EA[ze]
    mitZeit(ze, function() teilstueck(ze, vonA and 0 or EL[ze], zielPkt.s, px, pz) end)
    for i, k in ipairs(knoten) do k.aus = kanten[i + 1] end
  end
  local pd, pt = { 0 }, { 0 }
  for i = 2, #px do
    local d = math.sqrt((px[i] - px[i - 1]) ^ 2 + (pz[i] - pz[i - 1]) ^ 2)
    pd[i] = pd[i - 1] + d
    pt[i] = pt[i - 1] + d * (zeitAnteile[i - 1] or 0.1)
  end
  for _, k in ipairs(knoten) do k.d = pd[k.pi] or 0 end
  if #px < 2 then px[2], pz[2], pd[2], pt[2] = (px[1] or zielPkt.x) + 0.1, pz[1] or zielPkt.z, 0.1, 0 end
  if px[1] == nil then px[1], pz[1] = zielPkt.x, zielPkt.z end
  local laenge = pd[#pd] or 0
  local h = hinweiseBauen(knoten, kanten, laenge)
  if wenden then table.insert(h, 1, { d = 0, typ = 'wenden', w = 180, name = '' }) end
  return { px = px, pz = pz, pd = pd, pt = pt, laenge = laenge, hinweise = h, idx = 1, fort = 0, hi = 1 }
end

local function eigenesAuto() return ac.getCar(0) end

local function berechnen(grund)
  if zustand ~= 'bereit' or ziel == nil then return end
  local car = eigenesAuto()
  if car == nil then return end
  local p, lk = car.position, car.look
  local ll = math.max(0.01, math.sqrt(lk.x * lk.x + lk.z * lk.z))
  local dx, dz = lk.x / ll, lk.z / ll
  local start = naechsteKante(p.x, p.z, 60, dx, dz, p.y) or naechsteKante(p.x, p.z, 400, nil, nil, p.y)
  if ziel.folge then
    local c = ac.getCar(ziel.folge)
    if c == nil or not c.isConnected then hinweisMeldung, hinweisBis = 'Fahrer nicht mehr verbunden', jetzt() + 6; ziel = nil; route = nil; return end
    ziel.x, ziel.z, ziel.y = c.position.x, c.position.z, c.position.y
  end
  local zp = naechsteKante(ziel.x, ziel.z, 400, nil, nil, ziel.y)
  if start == nil or zp == nil then
    hinweisMeldung, hinweisBis = (start == nil and 'Keine Straße beim Auto' or 'Keine befahrbare Straße am Ziel'), jetzt() + 6
    return
  end
  start.vorw = (start.tx * dx + start.tz * dz) >= 0
  if car.speedKmh < 3 and start.d > 20 then start.vorw = true end
  letzteNeuberechnung = jetzt()
  rechenGrund = grund
  rechenJob = coroutine.create(function()
    local erg = suche(start, zp)
    if erg == nil then
      hinweisMeldung, hinweisBis = 'Keine Route gefunden', jetzt() + 6
      return
    end
    route = routeBauen(start, zp, erg)
    route.zeit = erg.zeit
  end)
end

-- Ziel zwischen App-Fenster und Fahrzeugdisplay teilen (Text: Quelle|x|z|y|folge|Name bzw. Quelle|ende)
local QUELLE = tostring(math.floor((os.preciseClock() % 1) * 1e9)) .. tostring(math.random(1, 99999))
local function zielTeilen(z)
  if MODUS == 'online' then return end
  if z == nil then ac.broadcastSharedEvent('hdNavi.ziel', QUELLE .. '|ende'); return end
  ac.broadcastSharedEvent('hdNavi.ziel', string.format('%s|%.1f|%.1f|%.1f|%d|%s', QUELLE, z.x, z.z, z.y or 0, z.folge or -1, z.name or ''))
end

-- zuletzt gewählte Ziele (für die Schnellwahl am Fahrzeugdisplay)
local optZuletzt = ac.storage('hdNavi_zuletzt', '')
local function zuletzt()
  local l = {}
  for zeile in (optZuletzt:get() or ''):gmatch('[^\n]+') do
    local x, z, y, name = zeile:match('^(%-?[%d%.]+)|(%-?[%d%.]+)|(%-?[%d%.]+)|(.*)$')
    if x then l[#l + 1] = { name = name, x = tonumber(x), z = tonumber(z), y = tonumber(y) } end
  end
  return l
end
local function merken(z)
  if z.folge then return end
  local l, neu = zuletzt(), {}
  neu[1] = string.format('%.1f|%.1f|%.1f|%s', z.x, z.z, z.y or 0, z.name or '')
  for _, a in ipairs(l) do
    if #neu >= 8 then break end
    if a.name ~= z.name or (a.x - z.x) ^ 2 + (a.z - z.z) ^ 2 > 400 then
      neu[#neu + 1] = string.format('%.1f|%.1f|%.1f|%s', a.x, a.z, a.y, a.name)
    end
  end
  optZuletzt:set(table.concat(neu, '\n'))
end

local function zielSetzen(z, vonAussen)
  ziel = z
  route = nil
  abseitsZeit, falschZeit = 0, 0
  merken(z)
  if not vonAussen then zielTeilen(z) end
  berechnen('neu')
end

local function navigationBeenden(vonAussen)
  ziel, route, rechenJob = nil, nil, nil
  if not vonAussen then zielTeilen(nil) end
end

if MODUS ~= 'online' then
  ac.onSharedEvent('hdNavi.ziel', function(d)
    if type(d) ~= 'string' then return end
    local q, rest = d:match('^([^|]*)|(.*)$')
    if q == nil or q == QUELLE then return end
    if rest == 'ende' then navigationBeenden(true); return end
    local x, z, y, folge, name = rest:match('^(%-?[%d%.]+)|(%-?[%d%.]+)|(%-?[%d%.]+)|(%-?%d+)|(.*)$')
    if not x then return end
    folge = tonumber(folge)
    zielSetzen({ name = name, x = tonumber(x), z = tonumber(z), y = tonumber(y), folge = folge >= 0 and folge or nil }, true)
  end)
end

-- Fortschritt auf der Route: nächstes Stück im Fenster um den letzten Index
local function fortschritt(x, z)
  local r = route
  local bi, bd, bt = r.idx, math.huge, 0
  local von, bis = math.max(1, r.idx - 3), math.min(#r.px - 1, r.idx + 80)
  for i = von, bis do
    local ax, az, bx, bz = r.px[i], r.pz[i], r.px[i + 1], r.pz[i + 1]
    local sx, sz = bx - ax, bz - az
    local ll = sx * sx + sz * sz
    local t = ll > 0 and math.max(0, math.min(1, ((x - ax) * sx + (z - az) * sz) / ll)) or 0
    local d = (x - ax - sx * t) ^ 2 + (z - az - sz * t) ^ 2
    if d < bd - 1 then bi, bd, bt = i, d, t end
  end
  r.idx = bi
  r.fort = r.pd[bi] + (r.pd[bi + 1] - r.pd[bi]) * bt
  r.restZeit = r.pt[#r.pt] - (r.pt[bi] + (r.pt[bi + 1] - r.pt[bi]) * bt)
  while r.hi < #r.hinweise and r.hinweise[r.hi].d < r.fort - 8 do r.hi = r.hi + 1 end
  local sx, sz = r.px[bi + 1] - r.px[bi], r.pz[bi + 1] - r.pz[bi]
  local sl = math.max(0.01, math.sqrt(sx * sx + sz * sz))
  return math.sqrt(bd), sx / sl, sz / sl
end

local folgeTakt = 0
-- budget: so viele Sekunden dürfen Laden und Routensuche je Aufruf rechnen (nil = ein Schritt; das Fahrzeugdisplay
-- ruft seltener auf und rechnet dafür länger)
local function tick(dt, budget)
  if not aktiv then return end
  if zustand == 'warte' then netzLaden() end
  local bis = uhr() + (budget or 0)
  repeat
    if ladeJob ~= nil then
      local ok, err = coroutine.resume(ladeJob)
      if not ok then zustand, meldung = 'fehler', tostring(err) end
      if coroutine.status(ladeJob) == 'dead' then ladeJob = nil end
    end
    if rechenJob ~= nil then
      local ok, err = coroutine.resume(rechenJob)
      if not ok then hinweisMeldung, hinweisBis = 'Routenfehler: ' .. tostring(err), jetzt() + 8; ac.log('Navi: ' .. tostring(err)) end
      if coroutine.status(rechenJob) == 'dead' then rechenJob = nil end
    end
  until (ladeJob == nil and rechenJob == nil) or uhr() >= bis
  if frischBereit then
    frischBereit = false
    if ziel ~= nil and route == nil and rechenJob == nil then berechnen('neu') end
  end
  local car = eigenesAuto()
  if car == nil or sim.isInMainMenu then return end
  if ziel and ziel.folge then
    folgeTakt = folgeTakt + dt
    local c = ac.getCar(ziel.folge)
    if folgeTakt > 5 and c and rechenJob == nil and (c.position.x - ziel.x) ^ 2 + (c.position.z - ziel.z) ^ 2 > 80 * 80 then
      folgeTakt = 0
      berechnen('folge')
    end
  end
  if route == nil or rechenJob ~= nil then return end
  local p = car.position
  local d, sx, sz = fortschritt(p.x, p.z)
  if route.fort >= route.laenge - 20 and d < 40 then
    hinweisMeldung, hinweisBis = 'Ziel erreicht' .. (ziel and ziel.name ~= '' and (': ' .. ziel.name) or ''), jetzt() + 8
    if ziel and ziel.folge then route = nil; berechnen('folge') else navigationBeenden(true) end
    return
  end
  local v = car.velocity
  local sp = car.speedKmh
  if d > 30 then abseitsZeit = abseitsZeit + dt else abseitsZeit = 0 end
  if sp > 12 and (v.x * sx + v.z * sz) / math.max(0.1, math.sqrt(v.x * v.x + v.z * v.z)) < -0.6 and d < 30 then
    falschZeit = falschZeit + dt
  else
    falschZeit = 0
  end
  if (abseitsZeit > 2.5 or falschZeit > 4) and jetzt() - letzteNeuberechnung > 4 then
    abseitsZeit, falschZeit = 0, 0
    berechnen('neu')
  end
end

-- ───────────────────────────── Anzeige ─────────────────────────────
local WEISS, GRAU, DUNKEL = rgbm(1, 1, 1, 1), rgbm(0.75, 0.78, 0.82, 1), rgbm(0.07, 0.08, 0.1, 0.82)
local BLAU, BLAU_RAND, GRUEN, ROT, GELB = rgbm(0.2, 0.55, 1, 1), rgbm(0.05, 0.2, 0.45, 1), rgbm(0.3, 0.9, 0.45, 1), rgbm(1, 0.35, 0.3, 1), rgbm(1, 0.85, 0.2, 1)
local STR_FARBE = {
  [0] = rgbm(0.95, 0.6, 0.25, 1), rgbm(0.95, 0.7, 0.3, 1), rgbm(0.95, 0.85, 0.45, 1), rgbm(0.85, 0.85, 0.75, 1),
  rgbm(0.7, 0.72, 0.75, 1), rgbm(0.55, 0.57, 0.6, 1), rgbm(0.45, 0.47, 0.5, 1), rgbm(0.4, 0.42, 0.45, 1),
}
local STR_BREITE = { [0] = 6, 5, 4.5, 4, 3.5, 3, 2.5, 2 }
local TEXT = {
  links = 'Links abbiegen', rechts = 'Rechts abbiegen', halblinks = 'Halb links abbiegen', halbrechts = 'Halb rechts abbiegen',
  scharflinks = 'Scharf links abbiegen', scharfrechts = 'Scharf rechts abbiegen', links_halten = 'Links halten',
  rechts_halten = 'Rechts halten', ausfahrt_r = 'Ausfahrt rechts nehmen', ausfahrt_l = 'Ausfahrt links nehmen',
  auffahren = 'Auffahren', ziel = 'Ziel erreicht', wenden = 'Bitte wenden',
}

local function hinweisText(h)
  if h.typ == 'kreis' then return string.format('Im Kreisverkehr die %d. Ausfahrt nehmen', h.nr) end
  return TEXT[h.typ] or ''
end

local function entfText(m)
  if m < 0 then m = 0 end
  if m >= 10000 then return string.format('%.0f km', m / 1000) end
  if m >= 950 then return (string.format('%.1f km', m / 1000):gsub('%.', ',')) end
  if m >= 300 then return string.format('%d m', math.floor(m / 50 + 0.5) * 50) end
  return string.format('%d m', math.floor(m / 10 + 0.5) * 10)
end

local function ankunft(s)
  local ok, t = pcall(function() return os.date('%H:%M', os.time() + math.floor(s)) end)
  return ok and t or '–'
end

local function zeitText(s)
  local m = math.floor(s / 60 + 0.5)
  if m < 60 then return string.format('%d min', math.max(1, m)) end
  return string.format('%d h %02d min', math.floor(m / 60), m % 60)
end

-- Pfeil-Symbol für einen Hinweis, Mittelpunkt c, Größe s
local function symbol(h, c, s, farbe)
  local th = s * 0.11
  local function spitze(x, y, ax, ay)
    local px, py = -ay, ax
    ui.drawTriangleFilled(vec2(x + ax * s * 0.2, y + ay * s * 0.2), vec2(x + px * s * 0.17, y + py * s * 0.17), vec2(x - px * s * 0.17, y - py * s * 0.17), farbe)
  end
  if h.typ == 'ziel' then
    ui.drawCircleFilled(vec2(c.x, c.y - s * 0.12), s * 0.22, farbe, 24)
    ui.drawTriangleFilled(vec2(c.x - s * 0.19, c.y - s * 0.02), vec2(c.x + s * 0.19, c.y - s * 0.02), vec2(c.x, c.y + s * 0.38), farbe)
    ui.drawCircleFilled(vec2(c.x, c.y - s * 0.12), s * 0.09, DUNKEL, 16)
    return
  end
  if h.typ == 'wenden' then
    ui.pathClear()
    ui.pathLineTo(vec2(c.x + s * 0.18, c.y + s * 0.38))
    ui.pathLineTo(vec2(c.x + s * 0.18, c.y - s * 0.05))
    ui.pathArcTo(vec2(c.x, c.y - s * 0.05), s * 0.18, 0, -math.pi, 16)
    ui.pathLineTo(vec2(c.x - s * 0.18, c.y + s * 0.1))
    ui.pathStroke(farbe, false, th)
    spitze(c.x - s * 0.18, c.y + s * 0.14, 0, 1)
    return
  end
  if h.typ == 'kreis' then
    local r = s * 0.17
    local m = vec2(c.x, c.y - s * 0.02)
    ui.drawCircle(m, r, farbe, 24, th * 0.6)
    ui.drawLine(vec2(c.x, c.y + s * 0.42), vec2(c.x, m.y + r), farbe, th)
    local a = math.rad(math.min(270, ((h.nr or 1) - 1) * 90))   -- 1. Ausfahrt rechts, 2. geradeaus, 3. links
    local ex, ey = math.cos(a), -math.sin(a)
    local p1 = vec2(m.x + ex * r, m.y + ey * r)
    local p2 = vec2(m.x + ex * (r + s * 0.16), m.y + ey * (r + s * 0.16))
    ui.drawLine(p1, p2, farbe, th)
    spitze(p2.x, p2.y, ex, ey)
    return
  end
  local w = math.max(-150, math.min(150, h.w or 0))
  if h.typ == 'ausfahrt_r' or h.typ == 'rechts_halten' then w = math.min(w, -30)
  elseif h.typ == 'ausfahrt_l' or h.typ == 'links_halten' then w = math.max(w, 30)
  elseif h.typ == 'auffahren' then w = 0 end
  local a = math.rad(w)
  local ax, ay = -math.sin(a), -math.cos(a)
  local m = vec2(c.x, c.y + s * 0.02)
  local e = vec2(m.x + ax * s * 0.25, m.y + ay * s * 0.25)
  ui.pathClear()
  ui.pathLineTo(vec2(c.x, c.y + s * 0.42))
  ui.pathLineTo(m)
  ui.pathLineTo(e)
  ui.pathStroke(farbe, false, th)
  spitze(e.x, e.y, ax, ay)
end

-- Minikarte (Fahrtrichtung oben), o = linke obere Ecke, g = Größe
local radiusGlatt = 220
local function minikarte(o, g, car)
  local p, lk = car.position, car.look
  local ll = math.max(0.01, math.sqrt(lk.x * lk.x + lk.z * lk.z))
  local fx, fz = lk.x / ll, lk.z / ll
  local rx, rz = -fz, fx
  radiusGlatt = radiusGlatt + (math.max(160, math.min(520, 140 + car.speedKmh * 2.6)) - radiusGlatt) * 0.03
  local c = vec2(o.x + g.x / 2, o.y + g.y * 0.68)
  local sc = g.y * 0.68 / radiusGlatt
  local cx, cz = p.x, p.z
  local function sp(x, z)
    local dx, dz = x - cx, z - cz
    return vec2(c.x + (dx * rx + dz * rz) * sc, c.y - (dx * fx + dz * fz) * sc)
  end
  ui.drawRectFilled(o, o + g, rgbm(0.11, 0.12, 0.14, 0.88), 10)
  ui.pushClipRect(o, o + g, true)
  -- Straßen
  local reich = radiusGlatt * 1.6
  local r = math.ceil(reich / ZELLE)
  local zx, zz = math.floor(cx / ZELLE), math.floor(cz / ZELLE)
  stempelNr = stempelNr + 1
  local eimer = { {}, {}, {} }
  for i = zx - r, zx + r do
    for j = zz - r, zz + r do
      local l = GRID[zkey(i, j)]
      if l then
        for _, e in ipairs(l) do
          if stempel[e] ~= stempelNr and nutzbar(e) then
            stempel[e] = stempelNr
            local k = EK[e] % 16
            local b = k <= 2 and 3 or (k <= 4 and 2 or 1)
            local t = eimer[b]; t[#t + 1] = e
          end
        end
      end
    end
  end
  for b = 1, 3 do
    for _, e in ipairs(eimer[b]) do
      local k = EK[e] % 16
      ui.pathClear()
      for q = 0, EGN[e] + 1 do ui.pathLineTo(sp(kp(e, q))) end
      ui.pathStroke(STR_FARBE[k] or GRAU, false, (STR_BREITE[k] or 2) * math.min(1.3, 260 / radiusGlatt))
    end
  end
  -- Route
  if route ~= nil then
    local rr = route
    for durchgang = 1, 2 do
      ui.pathClear()
      ui.pathLineTo(sp(p.x, p.z))
      local n = 0
      for i = rr.idx + 1, #rr.px do
        ui.pathLineTo(sp(rr.px[i], rr.pz[i]))
        n = n + 1
        if rr.pd[i] - rr.fort > reich * 1.5 or n > 600 then break end
      end
      ui.pathStroke(durchgang == 1 and BLAU_RAND or BLAU, false, durchgang == 1 and 9 or 6)
    end
  end
  if ziel ~= nil then
    local zp = sp(ziel.x, ziel.z)
    ui.drawCircleFilled(zp, 7, ROT, 16)
    ui.drawCircleFilled(zp, 3, WEISS, 10)
  end
  -- andere Fahrer
  for i = 1, sim.carsCount - 1 do
    local cc = ac.getCar(i)
    if cc and cc.isConnected and not cc.isHidingLabels then
      ui.drawCircleFilled(sp(cc.position.x, cc.position.z), 5, ziel and ziel.folge == i and GELB or GRUEN, 12)
    end
  end
  -- eigenes Auto
  ui.drawTriangleFilled(vec2(c.x, c.y - 13), vec2(c.x + 9, c.y + 9), vec2(c.x - 9, c.y + 9), WEISS)
  ui.drawTriangleFilled(vec2(c.x, c.y - 8), vec2(c.x + 5, c.y + 5), vec2(c.x - 5, c.y + 5), BLAU)
  -- Norden
  local np = vec2(o.x + g.x - 22, o.y + 22)
  local ux, uy = -rz, fz                      -- Weltrichtung Norden (0, -1) auf dem Bildschirm
  local nl = math.max(0.01, math.sqrt(ux * ux + uy * uy))
  ux, uy = ux / nl, uy / nl
  ui.drawCircleFilled(np, 13, rgbm(0, 0, 0, 0.55), 16)
  ui.drawTriangleFilled(vec2(np.x + ux * 10, np.y + uy * 10), vec2(np.x - uy * 5 - ux * 5, np.y + ux * 5 - uy * 5), vec2(np.x + uy * 5 - ux * 5, np.y - ux * 5 - uy * 5), ROT)
  ui.popClipRect()
end

local optMini = ac.storage('hdNavi_minikarte', 1)
local optImmer = ac.storage('hdNavi_immerKarte', 0)
local optEcke = ac.storage('hdNavi_ecke', 1)

-- Navi-Anzeige; o = linke obere Ecke, b = Breite. Gibt die genutzte Höhe zurück.
local function hud(o, b, immer)
  local car = eigenesAuto()
  if car == nil then return 0 end
  local y = o.y
  local t = jetzt()
  if zustand == 'fehler' then
    ui.drawRectFilled(vec2(o.x, y), vec2(o.x + b, y + 44), DUNKEL, 10)
    ui.dwriteDrawText(meldung or 'Fehler', 14, vec2(o.x + 12, y + 12), ROT)
    return 44
  end
  if route ~= nil and rechenJob == nil then
    local h = route.hinweise[route.hi]
    local rest = h.d - route.fort
    ui.drawRectFilled(vec2(o.x, y), vec2(o.x + b, y + 112), DUNKEL, 10)
    ui.drawRectFilled(vec2(o.x + 8, y + 8), vec2(o.x + 96, y + 96), rgbm(0.2, 0.5, 0.95, 0.9), 8)
    symbol(h, vec2(o.x + 52, y + 52), 80, WEISS)
    ui.dwriteDrawText(h.typ == 'ziel' and entfText(rest) or entfText(rest), 30, vec2(o.x + 108, y + 6), WEISS)
    ui.dwriteDrawTextClipped(hinweisText(h), 15, vec2(o.x + 108, y + 46), vec2(o.x + b - 8, y + 66), ui.Alignment.Start, ui.Alignment.Center, false, WEISS)
    if h.name ~= nil and h.name ~= '' then
      ui.dwriteDrawTextClipped((h.typ == 'auffahren' and 'auf ' or (h.typ == 'ziel' and '' or (h.typ:sub(1, 8) == 'ausfahrt' and 'Richtung ' or 'auf '))) .. h.name,
        15, vec2(o.x + 108, y + 66), vec2(o.x + b - 8, y + 88), ui.Alignment.Start, ui.Alignment.Center, false, GELB)
    end
    local nach = route.hinweise[route.hi + 1]
    if nach and nach.d - h.d < 150 and h.typ ~= 'ziel' then
      ui.dwriteDrawText('dann', 11, vec2(o.x + b - 62, y + 8), GRAU)
      symbol(nach, vec2(o.x + b - 22, y + 22), 30, GRAU)
    end
    local restM = route.laenge - route.fort
    local rz = route.restZeit or 0
    ui.dwriteDrawText(string.format('%s  ·  %s  ·  Ankunft %s', entfText(restM), zeitText(rz), ankunft(rz)),
      13, vec2(o.x + 108, y + 92), GRAU)
    y = y + 118
  elseif ziel ~= nil or rechenJob ~= nil or zustand == 'lade' then
    ui.drawRectFilled(vec2(o.x, y), vec2(o.x + b, y + 44), DUNKEL, 10)
    local s = zustand == 'lade' and 'Straßennetz wird geladen …' or 'Route wird berechnet …'
    ui.dwriteDrawText(s, 15, vec2(o.x + 12, y + 12), WEISS)
    y = y + 50
  end
  if hinweisMeldung and t < hinweisBis then
    ui.drawRectFilled(vec2(o.x, y), vec2(o.x + b, y + 34), DUNKEL, 10)
    ui.dwriteDrawText(hinweisMeldung, 14, vec2(o.x + 12, y + 8), GELB)
    y = y + 40
  end
  if zustand == 'bereit' and optMini:get() == 1 and (route ~= nil or immer) then
    minikarte(vec2(o.x, y), vec2(b, b * 0.8), car)
    y = y + b * 0.8
  end
  return y - o.y
end

-- ───────────────────────────── Zielwahl ─────────────────────────────
local function klein(s)
  return (s:lower():gsub('\195\132', '\195\164'):gsub('\195\150', '\195\182'):gsub('\195\156', '\195\188'))
end

local function abstandZu(x, z)
  local car = eigenesAuto()
  if car == nil then return 0 end
  return math.sqrt((car.position.x - x) ^ 2 + (car.position.z - z) ^ 2)
end

local suchOrt, suchStr = '', ''
local strTreffer, strFuer = {}, nil

local function strassenSuchen(q)
  strTreffer = {}
  if #q < 2 then return end
  local qq = klein(q)
  local car = eigenesAuto()
  for i, name in ipairs(NAMEN) do
    if name ~= '' then
      local kn = klein(name)
      local f = kn:find(qq, 1, true)
      if f then
        local bd, be = math.huge, nil
        for _, e in ipairs(NAMEN_KANTEN[i]) do
          if nutzbar(e) then
            local mx, mz = kp(e, math.floor((EGN[e] + 1) / 2))
            local d = car and ((car.position.x - mx) ^ 2 + (car.position.z - mz) ^ 2) or 0
            if d < bd then bd, be = d, e end
          end
        end
        if be then strTreffer[#strTreffer + 1] = { name = name, e = be, d = math.sqrt(bd), vorne = f == 1 } end
      end
    end
  end
  table.sort(strTreffer, function(a, b)
    if a.vorne ~= b.vorne then return a.vorne end
    return a.d < b.d
  end)
  while #strTreffer > 80 do table.remove(strTreffer) end
end

-- Luftbildkarte (map_mini.png bzw. map.png der Strecke, Maße aus data/map.ini)
local karte = nil
local function karteLaden()
  if karte ~= nil then return karte end
  local ordner = ac.getFolder(ac.FolderID.CurrentTrackLayout)
  local ini = io.load(ordner .. '/data/map.ini') or ''
  local function wert(k) return tonumber(ini:match(k .. '%s*=%s*([%-%d%.]+)')) end
  karte = { bild = ordner .. '/map_mini.png', w = wert('WIDTH') or 1, h = wert('HEIGHT') or 1, sf = wert('SCALE_FACTOR') or 1,
            xo = wert('X_OFFSET') or 0, zo = wert('Z_OFFSET') or 0, mx = nil, mz = nil, m = 6, zieh = 0 }
  if not io.fileExists(karte.bild) then karte.bild = ordner .. '/map.png' end
  return karte
end

local function kartenAnsicht(groesse)
  local k = karteLaden()
  local car = eigenesAuto()
  if k.mx == nil and car then k.mx, k.mz = car.position.x, car.position.z end
  local o = ui.getCursor()
  ui.invisibleButton('##navikarte', groesse)
  local hover = ui.itemHovered()
  local function welt(p) return k.mx + (p.x - o.x - groesse.x / 2) * k.m, k.mz + (p.y - o.y - groesse.y / 2) * k.m end
  local function bild(x, z) return vec2(o.x + groesse.x / 2 + (x - k.mx) / k.m, o.y + groesse.y / 2 + (z - k.mz) / k.m) end
  local maus = ui.mouseLocalPos()
  if hover then
    local rad = ui.mouseWheel()
    if rad ~= 0 then
      local wx, wz = welt(maus)
      k.m = math.max(0.4, math.min(40, k.m * (rad > 0 and 0.8 or 1.25)))
      k.mx = wx - (maus.x - o.x - groesse.x / 2) * k.m
      k.mz = wz - (maus.y - o.y - groesse.y / 2) * k.m
    end
    if ui.mouseClicked(0) then k.zieh = 0 end
  end
  if ui.itemActive() and ui.mouseDown(0) then
    local d = ui.mouseDragDelta(0, 0)
    if d.x ~= 0 or d.y ~= 0 then
      k.mx, k.mz = k.mx - d.x * k.m, k.mz - d.y * k.m
      k.zieh = k.zieh + math.abs(d.x) + math.abs(d.y)
      ui.resetMouseDragDelta(0)
    end
  end
  if hover and ui.mouseReleased(0) and k.zieh < 5 then
    local wx, wz = welt(maus)
    zielSetzen({ name = 'Punkt auf der Karte', x = wx, z = wz })
  end
  -- Bild
  local x0, z0 = welt(o)
  local x1, z1 = welt(o + groesse)
  local function uv(x, z) return vec2((x + k.xo) / k.sf / k.w, (z + k.zo) / k.sf / k.h) end
  ui.pushClipRect(o, o + groesse, true)
  ui.drawRectFilled(o, o + groesse, rgbm(0.12, 0.13, 0.15, 1))
  ui.drawImage(k.bild, o, o + groesse, rgbm(1, 1, 1, 1), uv(x0, z0), uv(x1, z1))
  if route ~= nil then
    for durchgang = 1, 2 do
      ui.pathClear()
      local schritt = math.max(1, math.floor(#route.px / 1500))
      for i = 1, #route.px, schritt do ui.pathLineTo(bild(route.px[i], route.pz[i])) end
      ui.pathLineTo(bild(route.px[#route.px], route.pz[#route.pz]))
      ui.pathStroke(durchgang == 1 and BLAU_RAND or BLAU, false, durchgang == 1 and 7 or 4)
    end
  end
  for i = 1, sim.carsCount - 1 do
    local cc = ac.getCar(i)
    if cc and cc.isConnected and not cc.isHidingLabels then
      local q = bild(cc.position.x, cc.position.z)
      ui.drawCircleFilled(q, 6, GRUEN, 12)
      ui.dwriteDrawText(ac.getDriverName(i) or '', 12, q + vec2(8, -8), WEISS)
    end
  end
  if ziel ~= nil then
    local q = bild(ziel.x, ziel.z)
    ui.drawCircleFilled(q, 8, ROT, 16)
    ui.drawCircleFilled(q, 3, WEISS, 10)
  end
  if car then
    local q = bild(car.position.x, car.position.z)
    local lk = car.look
    local ll = math.max(0.01, math.sqrt(lk.x * lk.x + lk.z * lk.z))
    local fx, fy = lk.x / ll, lk.z / ll
    ui.drawTriangleFilled(q + vec2(fx * 12, fy * 12), q + vec2(-fy * 7 - fx * 6, fx * 7 - fy * 6), q + vec2(fy * 7 - fx * 6, -fx * 7 - fy * 6), BLAU)
  end
  ui.popClipRect()
  if hover then
    local wx, wz = welt(maus)
    local kante = zustand == 'bereit' and naechsteKante(wx, wz, 60) or nil
    if kante and nameVon(kante.e) ~= '' then ui.setTooltip(nameVon(kante.e)) end
  end
end

local function zielFenster()
  if not aktiv then
    ui.text('Das Navi gibt es nur auf der Strecke Heidelberg – Rhein-Neckar (Layouts Heidelberg, Autobahnen, Komplett).')
    return
  end
  if zustand ~= 'bereit' then
    ui.text(zustand == 'fehler' and (meldung or 'Fehler') or 'Straßennetz wird geladen …')
    return
  end
  if ziel ~= nil then
    local s = 'Ziel: ' .. ziel.name
    if route ~= nil then s = s .. string.format('   (%s, %s)', entfText(route.laenge - route.fort), zeitText(route.restZeit or route.zeit or 0)) end
    if rechenJob ~= nil then s = s .. '   – wird berechnet …' end
    ui.text(s)
    ui.sameLine(0, 12)
    if ui.button('Navigation beenden') then navigationBeenden() end
  else
    ui.text('Kein Ziel. Ort, Straße, Punkt auf der Karte oder Fahrer wählen.')
  end
  ui.separator()
  local breite = ui.availableSpaceX()
  ui.tabBar('hdNaviTabs', function()
    ui.tabItem('Orte', function()
      ui.setNextItemWidth(breite)
      suchOrt = ui.inputText('Ort suchen', suchOrt, ui.InputTextFlags.Placeholder)
      local q = klein(suchOrt)
      ui.childWindow('hdNaviOrte', vec2(breite, ui.availableSpaceY()), false, ui.WindowFlags.None, function()
        for i, z in ipairs(ZIELE) do
          if q == '' or klein(z.name):find(q, 1, true) then
            if ui.selectable(string.format('%s##o%d', z.name, i), ziel ~= nil and ziel.name == z.name) then
              zielSetzen({ name = z.name, x = z.x, z = z.z, y = z.y })
            end
            ui.sameLine(breite - 90)
            ui.textDisabled(entfText(abstandZu(z.x, z.z)))
          end
        end
      end)
    end)
    ui.tabItem('Straßen', function()
      ui.setNextItemWidth(breite)
      suchStr = ui.inputText('Straße suchen (mind. 2 Buchstaben)', suchStr, ui.InputTextFlags.Placeholder)
      if strFuer ~= suchStr then strFuer = suchStr; strassenSuchen(suchStr) end
      ui.childWindow('hdNaviStr', vec2(breite, ui.availableSpaceY()), false, ui.WindowFlags.None, function()
        if #suchStr >= 2 and #strTreffer == 0 then ui.textDisabled('keine Straße gefunden') end
        for i, t in ipairs(strTreffer) do
          if ui.selectable(string.format('%s##s%d', t.name, i), false) then
            local km = math.floor((EGN[t.e] + 1) / 2)
            local mx, mz = kp(t.e, km)
            zielSetzen({ name = t.name, x = mx, z = mz, y = ky(t.e, km) })
          end
          ui.sameLine(breite - 90)
          ui.textDisabled(entfText(t.d))
        end
      end)
    end)
    ui.tabItem('Karte', function()
      ui.textDisabled('Mausrad: Zoom  ·  Ziehen: verschieben  ·  Klick: Ziel setzen')
      ui.sameLine(breite - 120)
      if ui.button('Zu meinem Auto') then
        local car = eigenesAuto()
        local k = karteLaden()
        if car then k.mx, k.mz = car.position.x, car.position.z end
      end
      kartenAnsicht(vec2(breite, math.max(200, ui.availableSpaceY())))
    end)
    ui.tabItem('Fahrer', function()
      local n = 0
      for i = 1, sim.carsCount - 1 do
        local cc = ac.getCar(i)
        if cc and cc.isConnected and not cc.isHidingLabels then
          n = n + 1
          local name = ac.getDriverName(i) or ('Wagen ' .. i)
          if ui.selectable(string.format('%s  (%s)##f%d', name, ac.getCarName(i) or '', i), ziel ~= nil and ziel.folge == i) then
            zielSetzen({ name = name, x = cc.position.x, z = cc.position.z, y = cc.position.y, folge = i })
          end
          ui.sameLine(breite - 90)
          ui.textDisabled(entfText(abstandZu(cc.position.x, cc.position.z)))
        end
      end
      if n == 0 then ui.textDisabled('Keine anderen Fahrer verbunden.') end
      ui.textWrapped('Die Route folgt dem Fahrer und wird alle paar Sekunden neu berechnet, wenn er weiterfährt.')
    end)
    ui.tabItem('Einstellungen', function()
      if ui.checkbox('Minikarte zeigen', optMini:get() == 1) then optMini:set(1 - optMini:get()) end
      if ui.checkbox('Minikarte auch ohne Ziel zeigen', optImmer:get() == 1) then optImmer:set(1 - optImmer:get()) end
      if MODUS == 'online' then
        ui.text('Position der Anzeige:')
        local ecken = { 'rechts oben', 'rechts unten', 'links oben', 'links unten' }
        for i, s in ipairs(ecken) do
          if ui.radioButton(s, optEcke:get() == i) then optEcke:set(i) end
          if i < #ecken then ui.sameLine(0, 14) end
        end
      end
      ui.separator()
      ui.textWrapped('Route über das Straßennetz der Karte (OpenStreetMap-Daten © OpenStreetMap-Mitwirkende, ODbL) mit '
        .. 'Einbahnstraßen und Kreisverkehren. Verfährt man sich, wird die Route nach wenigen Sekunden neu berechnet.')
    end)
  end)
end

-- ───────────────────────────── Fenster nur ohne Fahrzeugdisplay ─────────────────────────────
-- Das Fahrzeugdisplay meldet sich alle 0,5 s („hdNavi.aa“). Solange es das tut, blendet das App-Fenster „Heidelberg Navi“
-- sich aus (nur beim Wechsel, danach darf man es von Hand wieder öffnen); verschwindet die Meldung, kommt es zurück.
local aaZeit, aaDa, aaVersteckt = -100, false, false
if MODUS == 'app' then ac.onSharedEvent('hdNavi.aa', function() aaZeit = jetzt() end) end
local function hauptFenster()
  local ok, liste = pcall(ac.getAppWindows)
  if not ok or type(liste) ~= 'table' then return nil end
  for _, w in ipairs(liste) do
    if type(w.name) == 'string' and w.name:find('Heidelberg Navi_main', 1, true) then return ac.accessAppWindow(w.name) end
  end
  return nil
end
local function aaPruefen()
  local da = jetzt() - aaZeit < 2.5
  if da == aaDa then return end
  aaDa = da
  local w = hauptFenster()
  if w == nil then return end
  if da then
    if w:visible() then w:setVisible(false); aaVersteckt = true end
  elseif aaVersteckt then
    w:setVisible(true); aaVersteckt = false
  end
end

-- ───────────────────────────── Fahrzeugdisplay (Android Auto) ─────────────────────────────
local function androidModul()
  local M = { aktiv = aktiv }
  local ansicht, reiter = 'karte', 'zuletzt'
  local nahListe = nil
  local letzterTick = nil
  local KNOPF = rgbm(0.16, 0.17, 0.2, 1)
  local AKZENT = rgbm(0.36, 0.84, 0.98, 1)

  local function aaTick(budget)
    local t = uhr()
    local d = letzterTick and math.min(1, t - letzterTick) or 0
    letzterTick = t
    tick(d, budget)
  end

  local function knopf(label, pos, size, farbe, fs)
    ui.setCursor(pos)
    return touchscreen.button(label, size, farbe or KNOPF, fs or 18)
  end

  local function zielWaehlen(z)
    zielSetzen(z)
    ansicht = 'karte'
  end

  -- linke Spalte bei aktiver Route
  local function anweisung(o, b, hoehe)
    local h = route.hinweise[route.hi]
    local rest = h.d - route.fort
    local T = math.min(96, hoehe * 0.3)
    ui.drawRectFilled(o, o + vec2(T, T), rgbm(0.2, 0.5, 0.95, 1), 10)
    symbol(h, o + vec2(T / 2, T / 2), T * 0.9, WEISS)
    ui.dwriteDrawText(entfText(rest), T * 0.42, o + vec2(T + 14, T * 0.12), WEISS)
    local nach = route.hinweise[route.hi + 1]
    if nach and nach.d - h.d < 150 and h.typ ~= 'ziel' then
      ui.dwriteDrawText('dann', 13, o + vec2(b - 74, 4), GRAU)
      symbol(nach, o + vec2(b - 20, 20), 36, GRAU)
    end
    local y = o.y + T + 10
    ui.dwriteDrawTextClipped(hinweisText(h), 24, vec2(o.x, y), vec2(o.x + b, y + 62), ui.Alignment.Start, ui.Alignment.Start, true, WEISS)
    y = y + 64
    if h.name ~= nil and h.name ~= '' then
      local vor = h.typ == 'ziel' and '' or (h.typ:sub(1, 8) == 'ausfahrt' and 'Richtung ' or 'auf ')
      ui.dwriteDrawTextClipped(vor .. h.name, 22, vec2(o.x, y), vec2(o.x + b, y + 30), ui.Alignment.Start, ui.Alignment.Center, false, GELB)
      y = y + 34
    end
    local restM = route.laenge - route.fort
    local rz = route.restZeit or 0
    ui.dwriteDrawText(string.format('%s  ·  %s  ·  %s Uhr', entfText(restM), zeitText(rz), ankunft(rz)), 18, vec2(o.x, y), GRAU)
  end

  local function karteAnsicht(dt, W, H, top)
    local car = eigenesAuto()
    local b = math.floor(math.min(W * 0.4, 380))
    local o = vec2(16, top + 10)
    local unten = H - 60
    if zustand == 'fehler' then
      ui.dwriteDrawTextClipped(meldung or 'Fehler', 18, o, vec2(o.x + b, unten), ui.Alignment.Start, ui.Alignment.Start, true, ROT)
    elseif zustand ~= 'bereit' then
      ui.dwriteDrawText('Straßennetz wird geladen …', 18, o, WEISS)
    elseif route ~= nil and rechenJob == nil then
      anweisung(o, b - 16, unten - o.y)
    elseif ziel ~= nil or rechenJob ~= nil then
      ui.dwriteDrawText('Route wird berechnet …', 24, o, WEISS)
      if ziel then ui.dwriteDrawTextClipped(ziel.name, 17, o + vec2(0, 34), o + vec2(b - 16, 60), ui.Alignment.Start, ui.Alignment.Center, false, GRAU) end
    else
      ui.dwriteDrawText('Wohin?', 30, o, WEISS)
      local l = zuletzt()
      local y = o.y + 46
      for i = 1, math.min(3, #l) do
        local z = l[i]
        if y + 46 > unten - 6 then break end
        ui.pushID('zl' .. i)
        local tap = knopf(z.name, vec2(o.x, y), vec2(b - 16, 44), KNOPF, 19)
        ui.popID()
        if tap then zielWaehlen(z) end
        y = y + 48
      end
      if #l == 0 then ui.dwriteDrawTextClipped('Noch keine Ziele. Über „Ziel wählen“ einen Ort aussuchen.', 15, vec2(o.x, y), vec2(o.x + b - 16, unten), ui.Alignment.Start, ui.Alignment.Start, true, GRAU) end
    end
    if hinweisMeldung and jetzt() < hinweisBis then
      ui.dwriteDrawTextClipped(hinweisMeldung, 16, vec2(o.x, unten - 30), vec2(o.x + b - 16, unten - 4), ui.Alignment.Start, ui.Alignment.Center, false, GELB)
    end
    -- Knöpfe unten
    if ziel ~= nil then
      local bw = (b - 24) / 2
      if knopf('Ziel ändern', vec2(o.x, H - 52), vec2(bw, 44), KNOPF, 20) then ansicht = 'ziele' end
      if knopf('Beenden', vec2(o.x + bw + 8, H - 52), vec2(bw, 44), rgbm(0.45, 0.14, 0.14, 1), 20) then navigationBeenden() end
    else
      if knopf('Ziel wählen', vec2(o.x, H - 52), vec2(b - 16, 44), rgbm(0.12, 0.38, 0.75, 1), 21) then ansicht = 'ziele' end
    end
    -- Minikarte rechts
    if car and zustand == 'bereit' then
      minikarte(vec2(b + 8, top + 6), vec2(W - b - 14, H - top - 12), car)
    end
  end

  local function zeile(i, name, rechts, breite)
    local c = ui.getCursor()
    local gross = vec2(breite, 58)
    local tap = touchscreen.listItem(gross)
    ui.dwriteDrawTextClipped(name, 22, c + vec2(30, 0), c + vec2(breite - 120, 58), ui.Alignment.Start, ui.Alignment.Center, false, WEISS)
    if rechts then ui.dwriteDrawTextClipped(rechts, 18, c + vec2(breite - 120, 0), c + vec2(breite - 12, 58), ui.Alignment.End, ui.Alignment.Center, false, GRAU) end
    ui.drawLine(c + vec2(26, 58), c + vec2(breite - 10, 58), rgbm(1, 1, 1, 0.08), 1)
    ui.dummy(gross)
    return tap
  end

  local function zieleAnsicht(dt, W, H, top)
    local tabs = { { 'zuletzt', 'Zuletzt' }, { 'nah', 'In der Nähe' }, { 'fahrer', 'Fahrer' } }
    local tw = math.floor((W - 32 - 130) / #tabs)
    for i, t in ipairs(tabs) do
      local an = reiter == t[1]
      if knopf(t[2], vec2(16 + (i - 1) * (tw + 6), top + 6), vec2(tw, 46), an and rgbm(0.12, 0.38, 0.75, 1) or KNOPF, 20) then
        reiter = t[1]
        if reiter == 'nah' then nahListe = nil end
      end
    end
    if knopf('Zurück', vec2(W - 16 - 124, top + 6), vec2(124, 46), KNOPF, 20) then ansicht = 'karte' end
    ui.setCursor(vec2(16, top + 60))
    local breite = W - 32
    ui.childWindow('hdNaviListe', vec2(breite, H - top - 64), function()
      local n = 0
      if reiter == 'zuletzt' then
        for i, z in ipairs(zuletzt()) do
          n = n + 1
          if zeile(i, z.name, entfText(abstandZu(z.x, z.z)), breite - 20) then zielWaehlen(z) end
        end
        if n == 0 then ui.dwriteText('Noch keine Ziele gewählt.', 20, GRAU) end
      elseif reiter == 'nah' then
        if nahListe == nil then
          nahListe = {}
          for _, z in ipairs(ZIELE) do nahListe[#nahListe + 1] = { z = z, d = abstandZu(z.x, z.z) } end
          table.sort(nahListe, function(a, c) return a.d < c.d end)
        end
        for i, t in ipairs(nahListe) do
          if zeile(i, t.z.name, entfText(t.d), breite - 20) then zielWaehlen({ name = t.z.name, x = t.z.x, z = t.z.z, y = t.z.y }) end
        end
      else
        for i = 1, sim.carsCount - 1 do
          local cc = ac.getCar(i)
          if cc and cc.isConnected and not cc.isHidingLabels then
            n = n + 1
            local name = ac.getDriverName(i) or ('Wagen ' .. i)
            if zeile(i, name, entfText(abstandZu(cc.position.x, cc.position.z)), breite - 20) then
              zielWaehlen({ name = name, x = cc.position.x, z = cc.position.z, y = cc.position.y, folge = i })
            end
          end
        end
        if n == 0 then ui.dwriteText('Keine anderen Fahrer verbunden.', 20, GRAU) end
      end
      system.scrolling(dt, 12 - (system.narrowMode and 40 or 120))   -- Laufleiste ganz links, neben den Namen
    end)
  end

  function M.app(dt)
    local W, H = ui.windowWidth(), ui.windowHeight()
    ui.drawRectFilled(0, vec2(W, H), rgbm(0.05, 0.05, 0.06, 1))
    if not aktiv then
      ui.dwriteDrawText('Nur auf der Strecke Heidelberg – Rhein-Neckar.', 18, vec2(20, 50), WEISS)
      return
    end
    aaTick(0.004)
    touchscreen.forceAwake()
    local top = system.topBarHeight or 24
    if ansicht == 'ziele' and zustand == 'bereit' then zieleAnsicht(dt, W, H, top) else karteAnsicht(dt, W, H, top) end
  end

  function M.service(dt)
    if not aktiv then return end
    aaTick(0.012)
    ac.broadcastSharedEvent('hdNavi.aa', 1)
    system.setStatusPriority(route ~= nil and 3 or 0)
  end

  function M.status(dt)
    if route == nil or rechenJob ~= nil then
      system.statusIcon(system.appIcon(), rgbm(1, 1, 1, 1))
      return false
    end
    local h = route.hinweise[route.hi]
    local s = ui.windowHeight()
    system.statusIconColor = rgbm(0.2, 0.5, 0.95, 1)
    local c = ui.getCursor()
    ui.drawCircleFilled(c + vec2(s / 2, s / 2), s / 2, rgbm(0.2, 0.5, 0.95, 1), 24)
    symbol(h, c + vec2(s / 2, s / 2), s * 0.85, WEISS)
    ui.invisibleButton('hdNaviPfeil', vec2(s, s))
    ui.sameLine(0, 12)
    ui.textAligned(entfText(h.d - route.fort) .. ' • ' .. hinweisText(h), 0.5, ui.availableSpace() - vec2(12, 0))
    return 'openonclick'
  end

  return M
end

-- ───────────────────────────── Einbindung ─────────────────────────────
if MODUS == 'android' then return androidModul() end

function script.update(dt)
  tick(dt)
  if MODUS == 'app' then aaPruefen() end
end

if MODUS == 'online' then
  local B = 360
  function script.drawUI()
    if not aktiv then return end
    local car = eigenesAuto()
    if car == nil or sim.isInMainMenu then return end
    local immer = optImmer:get() == 1
    if route == nil and ziel == nil and rechenJob == nil and not immer and zustand ~= 'fehler'
      and not (hinweisMeldung and jetzt() < hinweisBis) then return end
    local w = ac.getUI().windowSize
    local H = 118 + 40 + B * 0.8
    local e = optEcke:get()
    local x = (e <= 2) and (w.x - B - 24) or 24
    local y = (e == 1 or e == 3) and 110 or (w.y - H - 120)
    ui.transparentWindow('hdNavi', vec2(x, y), vec2(B, H), true, false, function()
      hud(vec2(0, 0), B, immer)
    end)
  end
  ui.registerOnlineExtra(ui.Icons.Navigation, 'Navigation', function() return aktiv end, function()
    zielFenster()
    return false
  end, nil, ui.OnlineExtraFlags.Tool, ui.WindowFlags.None, vec2(620, 640))
else
  function script.windowMain(dt)
    if not aktiv then ui.text('Nur auf der Strecke Heidelberg – Rhein-Neckar.'); return end
    if aaDa then
      ui.textWrapped('Das Navi läuft im Fahrzeugdisplay (Android Auto). Ziele lassen sich dort oder im Fenster „Navi – Ziel wählen“ setzen.')
      return
    end
    local b = ui.windowWidth()
    local h = hud(ui.getCursor(), b - 2, true)
    if h == 0 or (route == nil and ziel == nil) then
      ui.setCursor(vec2(8, h + 6))
      ui.textDisabled('Ziel im Fenster „Navi – Ziel wählen“ setzen.')
    end
  end
  function script.windowZiel(dt) zielFenster() end
end
