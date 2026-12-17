-- Zeitstrecken. Server-Skript, erzeugt von pipeline/zeitstrecke.py bzw. pipeline/rallye.py aus
-- zeitstrecke_vorlage.lua – nicht auf dem Server ändern. Fliegender Start: die Zeit läuft ab der Flaggenlinie am einen
-- Ende bis zur Linie am anderen Ende. Gültig nur, wenn alle Kontrollpunkte der Reihe nach durchfahren wurden;
-- Teleport/Zurücksetzen bricht ab. Bestzeiten je Strecke, Richtung und Auto liegen beim Spieler (ac.storage); jede
-- fertige Zeit geht als Chat-Zeile raus, das Dashboard (ac-stats) führt daraus die Bestenliste aller Fahrer.
-- Im Menü der Chat-App: Bestzeiten je Strecke und „Zum Start bergauf/bergab“ (60 m vor die Linie, bricht einen Lauf ab).
--@DATEN@

local sim = ac.getSim()
local NAMEN = { 'Bergauf', 'Bergab' }
local RICHTUNG = { 'bergauf', 'bergab' }
local function uhr() return os.preciseClock() end

local function zeitText(t)
  if t == nil or t <= 0 then return '–:––.–––' end
  local m = math.floor(t / 60)
  return string.format('%d:%06.3f', m, t - m * 60)
end
local function diffText(d) return string.format('%s%.3f', d < 0 and '−' or '+', math.abs(d)) end

-- Bestzeit und Zwischenzeiten je Strecke, Richtung und Auto (L 596: 'hd_zs_<r>_<auto>' wie seit 6.12.)
local function schluessel(S, r) return S.speicher .. r .. '_' .. (ac.getCarID(0) or 'auto') end
local function bestzeit(S, r) return tonumber(ac.storage(schluessel(S, r), 0):get()) or 0 end
local function bestSplits(S, r)
  local out = {}
  for v in string.gmatch(tostring(ac.storage(schluessel(S, r) .. '_kp', ''):get() or ''), '[^;]+') do out[#out + 1] = tonumber(v) end
  return out
end

-- Tor überfahren? -> Anteil des Schritts (0…1) bis zur Linie, sonst nil. richtung: 1 = bergauf, -1 = bergab
local function quert(g, a, b, richtung)
  local da = ((a.x - g.x) * g.tx + (a.z - g.z) * g.tz) * richtung
  local db = ((b.x - g.x) * g.tx + (b.z - g.z) * g.tz) * richtung
  if not (da < 0 and db >= 0) then return nil end
  local f = -da / (db - da)
  local px, py, pz = a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f
  if math.abs((px - g.x) * -g.tz + (pz - g.z) * g.tx) > g.hw then return nil end
  if math.abs(py - g.y) > 8 then return nil end
  return f
end

local lauf = nil          -- { k = Strecke, r = 1|2, t0 = Uhr, kp = nächster Kontrollpunkt, splits = {}, diff = nil }
local letzte = nil        -- { k, r, zeit, best, neu, bis }
local hinweis = nil       -- { text, bis }
local liste = {}          -- Zeiten dieser Sitzung (alle Fahrer)
local alt = nil

local function melde(text, sek) hinweis = { text = text, bis = uhr() + (sek or 6) } end

local zeitEvent = ac.OnlineEvent({
  ac.StructItem.key(EREIGNIS),
  zsStrecke = ac.StructItem.byte(),
  zsRichtung = ac.StructItem.byte(),
  zsMs = ac.StructItem.uint32(),
}, function(sender, data)
  if sender == nil or STRECKEN[data.zsStrecke] == nil or data.zsRichtung < 1 or data.zsRichtung > 2 or data.zsMs == 0 then return end
  local e = { k = data.zsStrecke, r = data.zsRichtung, zeit = data.zsMs / 1000, fahrer = ac.getDriverName(sender.index) or '?',
              auto = ac.getCarName(sender.index) or ac.getCarID(sender.index) or '?' }
  liste[#liste + 1] = e
  table.sort(liste, function(a, b)
    if a.k ~= b.k then return a.k < b.k end
    if a.r ~= b.r then return a.r < b.r end
    return a.zeit < b.zeit
  end)
  while #liste > 60 do table.remove(liste) end
end)

local function abbruch(grund)
  if lauf == nil then return end
  local S = STRECKEN[lauf.k]
  lauf = nil
  melde(S.chat .. ': Lauf abgebrochen – ' .. grund, 6)
end

ac.onCarJumped(0, function() abbruch('Teleport oder Zurücksetzen') end)

local function ziel(S, r, zeit)
  local best = bestzeit(S, r)
  local neu = best <= 0 or zeit < best
  if neu then
    ac.storage(schluessel(S, r), 0):set(zeit)
    ac.storage(schluessel(S, r) .. '_kp', ''):set(table.concat(lauf.splits, ';'))
  end
  letzte = { k = lauf.k, r = r, zeit = zeit, best = best, neu = neu, bis = uhr() + 20 }
  -- Bestenliste: die Chat-Zeile liest das Dashboard (ac-stats auf dem Server) über die Plugin-Schnittstelle mit und
  -- antwortet mit dem Platz in der Liste. Format „<chat> bergauf|bergab: M:SS.mmm“ nicht ändern (ac-stats, ZS_RE;
  -- build/zeitstrecken.json nennt das Präfix je Strecke).
  local ms = math.floor(zeit * 1000 + 0.5)
  local zeile = string.format('%s %s: %d:%06.3f', S.chat, RICHTUNG[r], math.floor(ms / 60000), (ms % 60000) / 1000)
  if not ac.sendChatMessage(zeile) then setTimeout(function() ac.sendChatMessage(zeile) end, 1.5) end
  local k = lauf.k
  setTimeout(function() zeitEvent({ zsStrecke = k, zsRichtung = r, zsMs = ms }) end, 3)
end

-- Versetzen 60 m vor die Linie in Fahrtrichtung; ein laufender Lauf endet damit (gewollt)
local function zumStart(k, r)
  local S = STRECKEN[k]
  local p = S.start and S.start[r]
  if p == nil then return end
  local abgebrochen = lauf ~= nil
  lauf = nil
  pcall(function() physics.setCarVelocity(0, vec3()) end)
  pcall(function() physics.setCarPosition(0, vec3(p[1], p[2], p[3]), vec3(p[4], 0, p[5])) end)
  alt = nil
  melde(S.chat .. ': ' .. (abgebrochen and 'Lauf abgebrochen, ' or '') .. 'Start ' .. S.ziele[r] .. ' – Flaggenlinie voraus', 6)
end

function script.update(dt)
  local car = ac.getCar(0)
  if car == nil or sim.isInMainMenu then alt = nil return end
  local p = car.position
  local jetzt = uhr()
  if alt ~= nil then
    local sx, sz = p.x - alt.x, p.z - alt.z
    if sx * sx + sz * sz > 60 * 60 then
      abbruch('Teleport oder Zurücksetzen')
    else
      local a = alt
      if lauf ~= nil then
        local S = STRECKEN[lauf.k]
        local richtung = lauf.r == 1 and 1 or -1
        local n = #S.kp
        -- Kontrollpunkte der Reihe nach (bergab von hinten)
        if lauf.kp <= n then
          local g = S.kp[lauf.r == 1 and lauf.kp or (n + 1 - lauf.kp)]
          local f = quert(g, a, p, richtung)
          if f ~= nil then
            local t = alt.t + (jetzt - alt.t) * f - lauf.t0
            lauf.splits[lauf.kp] = string.format('%.3f', t)
            local bs = lauf.best[lauf.kp]
            if bs ~= nil then lauf.diff = t - bs lauf.diffBis = jetzt + 6 end
            lauf.kp = lauf.kp + 1
          end
        end
        local zg = lauf.r == 1 and S.oben or S.unten
        local f = quert(zg, a, p, richtung)
        if f ~= nil then
          if lauf.kp <= n then
            abbruch(string.format('Kontrollpunkt %d von %d fehlt', lauf.kp, n))
          else
            ziel(S, lauf.r, alt.t + (jetzt - alt.t) * f - lauf.t0)
            lauf = nil
          end
        elseif quert(lauf.r == 1 and S.unten or S.oben, a, p, -richtung) ~= nil then
          lauf = nil                                   -- rückwärts wieder über die Startlinie: Lauf verwerfen
          melde(S.chat .. ': Lauf verworfen', 4)
        elseif jetzt - lauf.t0 > 1800 then
          abbruch('Zeitüberschreitung')
        end
      end
      if lauf == nil or (jetzt - lauf.t0 > 2) then
        for k, S in ipairs(STRECKEN) do                -- Startlinie in Laufrichtung überfahren -> (neuer) Lauf
          for r = 1, 2 do
            local f = quert(r == 1 and S.unten or S.oben, a, p, r == 1 and 1 or -1)
            if f ~= nil then
              lauf = { k = k, r = r, t0 = alt.t + (jetzt - alt.t) * f, kp = 1, splits = {}, best = bestSplits(S, r) }
              letzte = nil
              hinweis = nil
            end
          end
        end
      end
    end
  end
  alt = { x = p.x, y = p.y, z = p.z, t = jetzt }
end

local WEISS, GRAU, GRUEN, ROT, GELB = rgbm(1, 1, 1, 1), rgbm(0.8, 0.8, 0.8, 1), rgbm(0.3, 1, 0.4, 1), rgbm(1, 0.35, 0.3, 1), rgbm(1, 0.85, 0.2, 1)

function script.drawUI()
  local jetzt = uhr()
  if lauf == nil and (letzte == nil or jetzt > letzte.bis) and (hinweis == nil or jetzt > hinweis.bis) then return end
  local w = ac.getUI().windowSize
  ui.transparentWindow(FENSTER, vec2(w.x / 2 - 230, 70), vec2(460, 150), true, false, function()
    ui.drawRectFilled(vec2(0, 0), vec2(460, 150), rgbm(0, 0, 0, 0.45), 8)
    ui.setCursor(vec2(16, 8))
    if lauf ~= nil then
      local S = STRECKEN[lauf.k]
      ui.dwriteText(S.chat .. ' · ' .. S.ziele[lauf.r], 15, GRAU)
      ui.setCursor(vec2(16, 30))
      ui.dwriteText(zeitText(jetzt - lauf.t0), 44, WEISS)
      ui.setCursor(vec2(16, 92))
      local b = bestzeit(S, lauf.r)
      ui.dwriteText(string.format('Bestzeit %s   Kontrollpunkt %d/%d', zeitText(b), math.min(lauf.kp - 1, #S.kp), #S.kp), 15, GRAU)
      if lauf.diff ~= nil and jetzt < (lauf.diffBis or 0) then
        ui.setCursor(vec2(300, 44))
        ui.dwriteText(diffText(lauf.diff), 26, lauf.diff <= 0 and GRUEN or ROT)
      end
    elseif letzte ~= nil and jetzt <= letzte.bis then
      local S = STRECKEN[letzte.k]
      ui.dwriteText(S.chat .. ' · ' .. S.ziele[letzte.r] .. ' – Ziel', 15, GRAU)
      ui.setCursor(vec2(16, 30))
      ui.dwriteText(zeitText(letzte.zeit), 44, letzte.neu and GELB or WEISS)
      ui.setCursor(vec2(16, 92))
      if letzte.best > 0 then
        ui.dwriteText(string.format('%s   (%s zur alten Bestzeit %s)', letzte.neu and 'Neue Bestzeit' or 'Keine Verbesserung',
          diffText(letzte.zeit - letzte.best), zeitText(letzte.best)), 15, letzte.neu and GRUEN or GRAU)
      else
        ui.dwriteText('Erste Zeit mit diesem Auto', 15, GRUEN)
      end
      ui.setCursor(vec2(16, 118))
      ui.dwriteText('Zurück an den Start: Menü der Chat-App → „' .. MENUE .. '“', 13, GRAU)
    else
      ui.setCursor(vec2(16, 60))
      ui.dwriteText(hinweis.text, 17, WEISS)
    end
  end)
end

-- Übersicht im Menü der Chat-App: je Strecke eigene Bestzeiten und „Zum Start“, dazu die Zeiten dieser Sitzung
ui.registerOnlineExtra(ui.Icons.Stopwatch, MENUE, nil, function()
  for k, S in ipairs(STRECKEN) do
    if k > 1 then ui.separator() end
    ui.text(string.format('%s – %.1f km, fliegender Start an den Flaggenlinien.', S.name, S.laenge / 1000))
    for r = 1, 2 do ui.text(string.format('   %s (%s): %s', NAMEN[r], S.ziele[r], zeitText(bestzeit(S, r)))) end
    if S.start ~= nil then
      for r = 1, 2 do
        if r == 2 then ui.sameLine() end
        if ui.button('Zum Start ' .. RICHTUNG[r] .. '##' .. S.key) then zumStart(k, r) end
      end
    end
  end
  ui.separator()
  ui.text('Bestzeiten oben: eigene, mit diesem Auto. ' .. INFO)
  ui.text('Zeiten dieser Sitzung:')
  ui.childWindow(FENSTER .. 'Liste', vec2(520, 260), true, ui.WindowFlags.None, function()
    if #liste == 0 then ui.text('   noch keine') end
    for _, e in ipairs(liste) do
      ui.text(string.format('%-14s %-8s %s   %s   (%s)', STRECKEN[e.k].kurz, NAMEN[e.r], zeitText(e.zeit), e.fahrer, e.auto))
    end
  end)
  return false
end, function() end, ui.OnlineExtraFlags.None)
