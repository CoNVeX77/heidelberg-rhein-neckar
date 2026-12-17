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
local list = {{}}
for _, b in ipairs(B) do
  local node = ac.findNodes(b[1])
  if node and #node > 0 then
    list[#list + 1] = {{ node = node, x0 = b[2], x1 = b[3], z0 = b[4], z1 = b[5], r2 = b[6] * b[6], on = true }}
  end
end
ac.log('fern.lua: ' .. #list .. ' von ' .. #B .. ' Knoten gefunden')
local frame = 0
function script.update(dt)
  frame = frame + 1
  if frame % 10 ~= 1 then return end      -- alle 10 Bilder reicht (auch bei Pause/Teleport)
  local c = ac.getCameraPosition()
  for i = 1, #list do
    local b = list[i]
    local dx = math.max(b.x0 - c.x, 0, c.x - b.x1)
    local dz = math.max(b.z0 - c.z, 0, c.z - b.z1)
    local on = dx * dx + dz * dz < b.r2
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
