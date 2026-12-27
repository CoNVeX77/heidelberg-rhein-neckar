"""Detailnetze eines Blocks unter einen eigenen Knoten hängen.

Anlass: Im Layout komplett kosten die ~9.200 Detailnetze ferner Blöcke rund 4 ms je Bild, obwohl sie wegen ihrer
Sichtweite (lod_out < 2 km) gar nicht gezeichnet werden (Test D: abgeschaltet 100 statt 70 fps). Abgeschaltete Netze
kosten nichts. Deshalb: Netze mit 0 < lod_out < DETAIL_MAX kommen unter den Knoten „blkd_E_N“; das Streckenskript
fern.lua schaltet diesen Knoten je nach Kameraabstand. Alles andere (Fernsicht far_/far2_, Brücken, Wasser, Mauern
ohne Sichtweite) bleibt direkt unter der Wurzel und immer sichtbar.

    python kn5_detailknoten.py QUELLE.kn5 ZIEL.kn5
"""
import struct
import sys
from pathlib import Path

import kn5_merge
from kn5_merge import _s

DETAIL_MAX = 2000.0
IDENT = struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)


def node_name(block_file):
    return "blkd_" + Path(block_file).stem[len("block_"):]


def convert(src, dst):
    """-> (Detailnetze, übrige Netze) oder None, wenn nicht flach (dann unverändert kopiert)."""
    b = Path(src).read_bytes()
    p = kn5_merge.parse(b)
    if p is None:
        Path(dst).write_bytes(b)
        return None
    head, root, ms = p
    det = [m for m in ms if 0 < m["lout"] < DETAIL_MAX]
    rest = [m for m in ms if not (0 < m["lout"] < DETAIL_MAX)]
    tmp = Path(dst).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(struct.pack("<I", 1) + _s(root["name"]) + struct.pack("<I?", len(rest) + (1 if det else 0), root["active"])
                + root["mat"])
        for m in rest:
            f.write(kn5_merge._mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"]))
        if det:
            f.write(struct.pack("<I", 1) + _s(node_name(src)) + struct.pack("<I?", len(det), True) + IDENT)
            for m in det:
                f.write(kn5_merge._mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"]))
    tmp.replace(dst)
    return len(det), len(rest)


def lua(blocks, radius=2300.0, zusatz=(), radius_zusatz=750.0):
    """Streckenskript: Detailknoten je Block nach Abstand der Kamera zur Blockkachel schalten.
    zusatz: Namen der Blockzusatzdateien (zaeune_E_N.kn5, bodenbelag_E_N.kn5 …, Wurzelknoten = Dateiname, Sichtweite
    <= 450 m).: deren ~83.000 Netze waren immer eingeschaltet und kosteten kartenweit Rechenzeit je Bild
    ; sie werden jetzt ab radius_zusatz ganz abgeschaltet."""
    rows = []
    for n in sorted(zusatz):
        st = Path(n).stem
        e, nn = map(int, st.split("_")[-2:])
        x0, x1 = e * 1000 - 476000, e * 1000 + 2000 - 476000
        z0, z1 = 5469000 - (nn * 1000 + 2000), 5469000 - nn * 1000
        rows.append(f"  {{ '{st}', {x0}, {x1}, {z0}, {z1}, {radius_zusatz:.0f} }},")
    import nordschleife                                          # Nordschleife in der Ferne ganz abschalten
    rows += nordschleife.fern_zeilen()
    for n in sorted(blocks):
        e, nn = map(int, Path(n).stem[len("block_"):].split("_"))
        x0, x1 = e * 1000 - 476000, e * 1000 + 2000 - 476000
        z0, z1 = 5469000 - (nn * 1000 + 2000), 5469000 - nn * 1000
        rows.append(f"  {{ '{node_name(n)}', {x0}, {x1}, {z0}, {z1}, {radius:.0f} }},")
    return f"""-- Detailnetze ferner Blöcke abschalten – erzeugt von pipeline/kn5_detailknoten.py (nicht von Hand ändern)
-- nicht gezeichnete, aber eingeschaltete Netze kosteten im Layout komplett ~4 ms je Bild.
local B = {{
{chr(10).join(rows)}
}}
-- Paket 9: Die sechs Zusatzgruppen einer Kachel auf getrennte Bilder legen.
local phase = {{bodenbelag=0, dachaufbauten=2, details=4, fahrbahndetails=5, parkautos=7, zaeune=9}}
local gruppen = {{}}
for i = 1, 10 do gruppen[i] = {{}} end
local list = {{}}
for _, b in ipairs(B) do
  local node = ac.findNodes(b[1])
  if node and #node > 0 then
    local typ, e, n = b[1]:match('^([%a_]+)_(%d+)_(%d+)$')
    local versatz = phase[typ]
    local r = b[6]
    local aus = r + (versatz and 30 or 0)
    local k = #list
    if versatz or typ == 'blkd' then
      k = math.floor(tonumber(e) / 2) * 3 + math.floor(tonumber(n) / 2) * 7 + (versatz or 1)
    end
    local g = gruppen[k % 10 + 1]
    local eintrag = {{ node = node, x0 = b[2], x1 = b[3], z0 = b[4], z1 = b[5],
                      r2 = r*r, aus2 = aus*aus, on = true }}
    list[#list + 1] = eintrag
    g[#g + 1] = eintrag
  end
end
ac.log('fern.lua: ' .. #list .. ' von ' .. #B .. ' Knoten gefunden')
-- Die KN5-Distanzen allein schalten dieses Landmark im Spiel nicht um.
-- Bei fehlendem Fernmodell bleibt die bisherige Nahfassung sichtbar.
local nah = ac.findMeshes('lm_michaelskloster_0_?')
local fern = ac.findMeshes('lm_michaelskloster_fern')
local klosterOK = nah:size() == 5 and fern:size() == 1
local stufe = nil
local function kloster(c)
  if not klosterOK then return end
  local x, y, z = c.x - 2700.08, c.y - 342.53, c.z + 5841.04
  local d2 = x*x + y*y + z*z
  local grenze = stufe == 1 and 1170 or (stufe == 0 and 1230 or 1200)
  local neu = d2 > 6000*6000 and 2 or (d2 >= grenze*grenze and 1 or 0)
  if neu ~= stufe then
    nah:setVisible(neu == 0)
    fern:setVisible(neu == 1)
    stufe = neu
  end
end
local frame = 0
local altX, altZ
function script.update(dt)
  local c = ac.getCameraPosition()
  kloster(c)
  -- Start, Teleport und harte Kameraschnitte im selben Bild abgleichen.
  local sprung = not altX or (c.x-altX)^2 + (c.z-altZ)^2 > 30*30
  altX, altZ = c.x, c.z
  frame = frame % 10 + 1
  local gruppe = sprung and list or gruppen[frame]
  for i = 1, #gruppe do
    local b = gruppe[i]
    local dx = math.max(b.x0 - c.x, 0, c.x - b.x1)
    local dz = math.max(b.z0 - c.z, 0, c.z - b.z1)
    local on = dx * dx + dz * dz < ((not sprung and b.on) and b.aus2 or b.r2)
    if on ~= b.on then
      b.on = on
      b.node:setVisible(on)
    end
  end
end
"""



def _job(a):
    convert(*a)
    return a[1].name


def cache_many(srcs, cache_dir, procs=6):
    """srcs: zusammengefasste Blockdateien -> {Quelle: Pfad mit Detailknoten}; nur Veraltetes wird neu erzeugt."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for s in map(Path, srcs):
        out = cache_dir / s.name
        res[s] = out
        if not out.exists() or out.stat().st_mtime < s.stat().st_mtime:
            todo.append((s, out))
    if todo:
        print(f"kn5_detailknoten: {len(todo)} Blöcke umbauen …", flush=True)
        from multiprocessing import Pool
        with Pool(procs) as pool:
            for _ in pool.imap_unordered(_job, todo):
                pass
    return res

if __name__ == "__main__":
    print(convert(sys.argv[1], sys.argv[2]))
