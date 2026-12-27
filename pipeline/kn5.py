"""Minimaler KN5-Writer (Format-Version 5) für Assetto-Corsa-Strecken.

Koordinaten werden bereits in AC-Achsen erwartet: x = Ost, y = Höhe, z = -Nord.
Dreiecke: gegen den Uhrzeigersinn, von oben (+y) betrachtet.
"""
import struct

import numpy as np

HEADER = b"sc6969"
VERT_LIMIT = 65000
# AC wertet in einem Kollisionsnetz nur die ersten 65.536 Dreiecke aus. Beleg: Durchfaller Bergheimer
# Straße/Aral und Hbf-Kreuzung lagen beide im einzigen Fahrbahnnetz der Karte mit mehr Dreiecken
# (1ROAD_block_475_5472_c3: 85.012), der Sturz begann genau am ersten zusammenhängenden Bereich mit Dreieck-Nr. >= 65.536.
# Daher jedes Netz zusätzlich auf TRI_LIMIT Dreiecke begrenzen (gilt für alle Netze, schadet der Optik nicht).
TRI_LIMIT = 60000


def _s(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _matrix(m):
    # m: 4x4 row-major (Zeilenvektor-Konvention wie DirectX: Translation in Zeile 3)
    return struct.pack("<16f", *np.asarray(m, np.float32).ravel())


IDENTITY = np.eye(4, dtype=np.float32)


def translation(x, y, z, heading_deg=0.0):
    """Transform für Dummies. heading = Kompasskurs (0 = Nord, 90 = Ost).

    Vorwärts eines AC-Dummies ist lokal -Z; Nord ist in AC -Z.
    """
    a = np.radians(heading_deg)
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[3, :3] = (x, y, z)
    return m


class KN5:
    def __init__(self, root_name="root"):
        self.root_name = root_name
        self.textures = []      # (name, bytes)
        self._tex_names = set()
        self.materials = []     # dict
        self._mat_index = {}
        self.nodes = []         # bytes chunks (direct children of root)
        self.groups = {}        # zusammenzufassende Meshes

    # ---------------- Texturen / Materialien ----------------
    def add_texture(self, name, data: bytes):
        if name not in self._tex_names:
            self.textures.append((name, data))
            self._tex_names.add(name)

    def add_material(self, name, shader="ksPerPixel", props=None, textures=None,
                     blend=0, alpha_tested=False, depth=0):
        if name in self._mat_index:
            return self._mat_index[name]
        self._mat_index[name] = len(self.materials)
        self.materials.append(dict(name=name, shader=shader, props=props or {},
                                   textures=textures or {}, blend=blend,
                                   alpha_tested=alpha_tested, depth=depth))
        return self._mat_index[name]

    # ---------------- Knoten ----------------
    def add_dummy(self, name, matrix=IDENTITY):
        b = struct.pack("<I", 1) + _s(name) + struct.pack("<I?", 0, True) + _matrix(matrix)
        self.nodes.append(b)

    def add_mesh(self, name, pos, idx, material, normals=None, uv=None, tangents=None,
                 cast_shadows=True, visible=True, transparent=False, layer=0,
                 lod_in=0.0, lod_out=0.0, renderable=True, group=None):
        """group: Meshes mit gleichem group-Namen (+Material/Flags) werden beim Schreiben zusammengefasst."""
        pos = np.asarray(pos, np.float32)
        idx = np.asarray(idx, np.int64).reshape(-1, 3)
        if len(idx) == 0:
            return
        if normals is None:
            normals = vertex_normals(pos, idx)
        if group is not None:
            key = (group, material if isinstance(material, str) else int(material), cast_shadows, visible,
                   transparent, layer, lod_in, lod_out, renderable)
            g = self.groups.setdefault(key, [[], [], [], [], 0])
            g[0].append(pos)
            g[1].append(idx + g[4])
            g[2].append(np.asarray(normals, np.float32))
            g[3].append(np.zeros((len(pos), 2), np.float32) if uv is None else np.asarray(uv, np.float32))
            g[4] += len(pos)
            return
        if uv is None:
            uv = np.zeros((len(pos), 2), np.float32)
        if tangents is None:
            tangents = np.tile(np.float32([1, 0, 0]), (len(pos), 1))
        mat_id = self._mat_index[material] if isinstance(material, str) else material
        parts = list(_split(idx, len(pos)))
        for k, (vsel, sub) in enumerate(parts):
            nm = name if len(parts) == 1 else f"{name}_{k}"
            self.nodes.append(self._mesh_bytes(
                nm, pos[vsel], normals[vsel], uv[vsel], tangents[vsel], sub, mat_id,
                cast_shadows, visible, transparent, layer, lod_in, lod_out, renderable))

    @staticmethod
    def _mesh_bytes(name, p, n, uv, t, idx, mat_id, cast, vis, transp, layer,
                    lod_in, lod_out, renderable):
        out = [struct.pack("<I", 2), _s(name), struct.pack("<I????", 0, True, cast, vis, transp)]
        vb = np.empty((len(p), 11), np.float32)
        vb[:, 0:3] = p
        vb[:, 3:6] = n
        vb[:, 6:8] = uv
        vb[:, 8:11] = t
        if name.startswith(("walls_block_", "1WALL_block_")):
            # Nur das Bitmuster von -0.0 im eigenen Schreibpuffer ersetzen.
            # Die Eingaben sowie kleine, von null verschiedene Werte bleiben erhalten.
            bits = vb.view(np.uint32)
            bits[bits == 0x80000000] = 0
            p = vb[:, :3]  # Auch den Mittelpunkt aus den normalisierten Positionen bilden.
        out.append(struct.pack("<I", len(p)))
        out.append(vb.tobytes())
        flat = idx.astype(np.uint16).ravel()
        out.append(struct.pack("<I", len(flat)))
        out.append(flat.tobytes())
        lo, hi = p.min(0), p.max(0)
        center = (lo + hi) / 2
        radius = float(np.linalg.norm(hi - lo) / 2) + 0.01
        if lod_out > 0 and lod_in == 0:
            # Sichtweite nie kleiner als die eigene Ausdehnung (+300 m): wer auf der Fläche ist, sieht sie
            reach = float(np.max(np.hypot(p[:, 0] - center[0], p[:, 2] - center[2])))
            lod_out = max(lod_out, reach + 300.0)
        out.append(struct.pack("<IIff3ff?", mat_id, layer, lod_in, lod_out,
                               *center.tolist(), radius, renderable))
        return b"".join(out)

    # ---------------- Schreiben ----------------
    def flush_groups(self, cell=1000.0):
        """Gruppen räumlich in Zellen (AC x/z, Standard 1 km) zerlegen -> kompakte Teilstücke.

        Ohne Zerlegung entstehen Teilstücke, die über einen ganzen Block verstreut sind; deren LOD-Mittelpunkt
        liegt dann weit weg und AC blendet Flächen direkt unter der Kamera aus.
        """
        groups, self.groups = self.groups, {}
        for (name, mat, cast, vis, transp, layer, lin, lout, rend), (P, T, N, U, _) in groups.items():
            P, T, N, U = np.vstack(P), np.vstack(T), np.vstack(N), np.vstack(U)
            # Die Reichweite einer Blockfassade vor der KN5-Aufteilung bestimmen.
            # Andernfalls entscheidet der zufällige Zuschnitt über den Fernübergang.
            if (name.startswith("walls_block_") and lin == 0 and lout >= 1500
                    and (len(P) > VERT_LIMIT or len(T) > TRI_LIMIT)):
                center = (P.min(0) + P.max(0)) / 2
                reach = np.hypot(P[:, 0] - center[0], P[:, 2] - center[2]).max()
                lout = max(lout, float(reach) + 300.0)
            cen = P[T].mean(1)
            if 0 < lout < 1500 and lin == 0:
                key = np.floor(cen[:, 0] / cell).astype(np.int64) * 100003 + np.floor(cen[:, 2] / cell).astype(np.int64)
            else:
                key = np.zeros(len(T), np.int64)      # lange Sichtweite: kein Zerlegen nötig (weniger Meshes)
            for ci, kv in enumerate(np.unique(key)):
                sel = key == kv
                used = np.unique(T[sel])
                remap = np.full(len(P), -1, np.int64)
                remap[used] = np.arange(len(used))
                self.add_mesh(f"{name}_c{ci}", P[used], remap[T[sel]], mat, normals=N[used], uv=U[used],
                              cast_shadows=cast, visible=vis, transparent=transp, layer=layer,
                              lod_in=lin, lod_out=lout, renderable=rend)

    def write(self, path):
        self.flush_groups()
        with open(path, "wb") as f:
            f.write(HEADER + struct.pack("<I", 5))
            f.write(struct.pack("<i", len(self.textures)))
            for name, data in self.textures:
                f.write(struct.pack("<i", 1) + _s(name) + struct.pack("<I", len(data)) + data)
            f.write(struct.pack("<i", len(self.materials)))
            for m in self.materials:
                f.write(_s(m["name"]) + _s(m["shader"]))
                f.write(struct.pack("<B?i", m["blend"], m["alpha_tested"], m["depth"]))
                f.write(struct.pack("<I", len(m["props"])))
                for pname, val in m["props"].items():
                    a, b, c, d = 0.0, (0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
                    if isinstance(val, (int, float)):
                        a = float(val)
                    elif len(val) == 2:
                        b = tuple(val)
                    elif len(val) == 3:
                        c = tuple(val)
                    else:
                        d = tuple(val)
                    f.write(_s(pname) + struct.pack("<f2f3f4f", a, *b, *c, *d))
                f.write(struct.pack("<I", len(m["textures"])))
                for slot, (sname, tname) in enumerate(m["textures"].items()):
                    f.write(_s(sname) + struct.pack("<I", slot) + _s(tname))
            # Wurzelknoten
            f.write(struct.pack("<I", 1) + _s(self.root_name)
                    + struct.pack("<I?", len(self.nodes), True) + _matrix(IDENTITY))
            for nb in self.nodes:
                f.write(nb)


def _split(idx, nverts):
    """Teilt ein Mesh in Stücke mit <= VERT_LIMIT Vertices und <= TRI_LIMIT Dreiecken (Dreiecke in Reihenfolge)."""
    if nverts <= VERT_LIMIT and len(idx) <= TRI_LIMIT:
        yield np.arange(nverts), idx
        return
    start = 0
    ntri = len(idx)
    while start < ntri:
        # grob: Dreiecksblock wählen, dann verkleinern bis Vertexzahl passt
        step = max(1, VERT_LIMIT // 3)
        end = min(ntri, start + min(step * 2, TRI_LIMIT))
        while True:
            used = np.unique(idx[start:end])
            if len(used) <= VERT_LIMIT or end - start <= 1:
                break
            end = start + (end - start) * 3 // 4
        # so lange erweitern, wie es passt
        while end < ntri and end - start < TRI_LIMIT:
            nxt = min(ntri, end + 2000, start + TRI_LIMIT)
            u2 = np.unique(idx[start:nxt])
            if len(u2) > VERT_LIMIT:
                break
            end, used = nxt, u2
        remap = np.full(nverts, -1, np.int64)
        remap[used] = np.arange(len(used))
        yield used, remap[idx[start:end]]
        start = end


def vertex_normals(pos, idx):
    pos = np.asarray(pos, np.float64)
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return (n / ln).astype(np.float32)
