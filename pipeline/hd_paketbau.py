"""Neubau der abhängigen Heidelberg-Pakete im Exportprozess.

Die aktiven Pakete bleiben schreibgeschützt. Erst ein vollständig geprüfter
Lauf darf als Eingabe für den nächsten Export dienen.
"""
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import struct
import time
import uuid

import numpy as np
import config
import hd_export
import hd_paketcache as pc
import kn5_read as k
import paket78 as p
import paket10_aktiv as ten
import paket11_aktiv as eleven
import paket13_aktiv as thirteen
import esso_aktiv as petrol

P = config.ROOT
B = P / 'build'
A = None  # Nur im Hauptprozess eines einzelnen Exports.
ACTIVE = ('paket78/7', 'paket78/8', 'paket10/aktiv', 'paket11/aktiv',
          'paket13voll/aktiv', 'esso_hd/v2/aktiv')
FOLDERS = ('78/7','78/8','10','11','13','esso')


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_name(uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def copy(src, dst, h):
    if p.digest(src) != h:
        raise ValueError(f'Paketquelle geändert: {src}')
    if not dst.exists():
        hd_export.copy(src, dst)
    if p.digest(dst) != h:
        raise ValueError(f'Kopie unvollständig: {dst}')


def keep(old, new, name, manifest):
    if Path(name).name != name or '/' in name or '\\' in name:
        raise ValueError(name)
    copy(old/name, new/name, manifest[name][1])


def bind(root):
    global A
    A = root
    paths = [root/n for n in FOLDERS] if root else [B/n for n in ACTIVE]
    p.OUT = paths[0].parent
    ten.AKTIV, eleven.AKTIV, thirteen.AKTIV, petrol.AKTIV = paths[2:]


def compatible(hashes, stages):
    """Eingang jedes Blocks vor der ersten Änderung, einschließlich P7/8."""
    expected = {}
    for manifest in stages:
        for name, pair in manifest.items():
            if name.startswith('block_'):
                expected.setdefault(name, pair[0])
    return hashes == expected


def recipe():
    paths = [B/n/'stand.json' for n in ACTIVE]
    paths.extend([p.source('signs.kn5'), p.source('landmarks.kn5'), p.MERGED/'sites.kn5',
                  B/'paket11/roads.pkl', B/'fensterlicht.kn5', P/'data/osm/detail_tiles.json'])
    for name in load(B/'paket78/7/stand.json'):
        if name.startswith('fahrbahndetails_'):
            paths.append(p.source(name))
    paths.extend(sorted((B/'paket13voll/the').glob('*.dds')))
    for name in ['hd_paketbau', 'hd_giebel', 'paket78', 'paket10', 'paket10_feld',
                 'paket11_giebel', 'paket12_voll', 'kn5_detailknoten', 'textur_teilen']:
        source = Path(__file__).parent/(name+'.py')
        paths.append(source if source.is_file() else P/'pipeline'/source.name)
    return hashlib.sha256(''.join(map(p.digest, paths)).encode()).hexdigest()


def fingerprints(hashes, roads):
    """Erfasst alle zusätzlichen Eingaben, die aus den geteilten KN5 nicht hervorgehen."""
    from importlib.metadata import version
    import platform
    import sys
    import shapely
    import rasterio

    runtime = [sys.implementation.cache_tag, platform.system(), platform.machine(),
               platform.python_version(), shapely.geos_version_string, rasterio.__gdal_version__]
    runtime.extend((n, version(n)) for n in ('numpy', 'scipy', 'shapely', 'rasterio', 'Pillow'))
    modules = ('build', 'config', 'geo', 'dds', 'kn5_read', 'kn5', 'kn5_merge',
               'paket10_aktiv', 'paket11_aktiv', 'paket13_aktiv', 'esso_aktiv',
               'hd_paketcache', 'hd_export', 'paket12_voll', 'hd_paketbau')
    code = {n:p.digest(P/'pipeline'/(n+'.py')) for n in modules}
    assets = [B/'paket11/vor_1455/track'/n for n in
              ('fensterlicht.kn5','fensterlicht_heidelberg.kn5')]
    assets.extend(config.DOP_DIR/f'473_{n}.jpg' for n in (5470,5471))
    for group in ('paket78/7','paket78/8'):
        assets.extend(p.MERGED/n for n in load(B/group/'stand.json') if n.startswith('block_'))
    road_hash = hashlib.sha256()
    for road in roads:
        if not road['tunnel']:
            line = shapely.to_wkb(road['line'], byte_order=1)
            road_hash.update(len(line).to_bytes(8, 'big'))
            road_hash.update(line)
    layers = {f.name:p.digest(f) for f in sorted((B/'paket13voll/the').glob('*.dds'))}
    landscape = pc.key([pc.VERSION, runtime, layers, code['paket12_voll'], code['kn5_read'],
                        code['hd_paketbau'], code['hd_paketcache']])
    ground_inputs = {}
    for name in sorted(hashes):
        _, e, n = Path(name).stem.split('_')
        files = [B/'paket13voll/inputs'/(name+'.json')]
        files.extend(P/'data/dgm'/f'{i}_{j}.npy' for i in (int(e),int(e)+1)
                     for j in (int(n),int(n)+1))
        ground_inputs[name] = [p.digest(f) for f in files]
    value = pc.key([pc.VERSION, recipe(), hashes, runtime, code, road_hash.hexdigest(),
                    [p.digest(f) for f in assets], landscape, ground_inputs])
    return value, landscape, ground_inputs


def shared_store():
    if os.getenv('HD_PAKETCACHE') == '0':
        return None
    import hd_build_paths
    if hd_build_paths.FREIGABE is None:
        return None
    root = hd_build_paths.project().resolve()
    return pc.Store(root/'Cache'/'Pakete'/f'v{pc.VERSION}')


def prepare(blk, merged, cache, roads):
    if not __debug__:
        raise RuntimeError('Paketbau erfordert Python ohne -O')
    bind(None)
    started = time.monotonic()
    files = {f.name: merged[f] for f in blk}
    expected = {'block_%d_%d.kn5' % b for b in config.tiles_2km()}
    if set(files) != expected or len(files) != len(blk):
        raise ValueError('Unvollständige oder überlappende Paketbasis')
    hashes = {n:p.digest(f) for n,f in sorted(files.items())}
    active = [load(B/n/'stand.json') for n in ACTIVE]
    if compatible(hashes,active):
        print('Paketbasis entspricht aktivem Stand',flush=True)
        return
    cache.mkdir(parents=True,exist_ok=True)
    key, landscape, ground_inputs = fingerprints(hashes, roads)
    marker = cache/(key+'.json')
    stats = dict(version=pc.VERSION, key=key, waldboden_neu=0, waldboden_cache=0,
                 waldboden_aktiv=0, publiziert=False)

    def done(mode):
        stats.update(modus=mode, dauer_s=round(time.monotonic()-started,2), paket=A.name)
        save(cache.parent/'paketcache.json', stats)
        print('Paketcache',mode,stats['dauer_s'],'s',A.name,flush=True)

    if marker.is_file():
        try:
            state = load(marker)
            folder = cache/uuid.UUID(hex=state['id']).hex
            if state['key'] != key or folder.resolve().parent != cache.resolve():
                raise ValueError('Unerwarteter Paketpfad')
            check_manifests(folder,state['stands'],verify=True)
        except pc.FAULTS as exc:
            print('Lokaler Cache ungültig:',exc,flush=True)
        else:
            bind(folder)
            done('lokal')
            return
    try:
        store = shared_store()
    except pc.FAULTS as exc:
        print('Gemeinsamer Cache nicht verfügbar:',exc,flush=True)
        store = None
    candidate = cache/uuid.uuid4().hex
    hit = store is not None and store.restore(key,candidate,FOLDERS)
    bind(candidate)
    try:
        if not hit:
            candidate.mkdir()
            print('Neue Paketbasis',candidate,flush=True)
            p78(files)
            p10(files,roads)
            p11(files)
            block_keys = ground(files,store,landscape,ground_inputs,stats)
            station()
        stands = {n:p.digest(candidate/n/'stand.json') for n in FOLDERS}
        check_manifests(candidate,stands)
        if not hit and store is not None:
            # Keine Ergebnisse unter einem inzwischen veralteten Schlüssel veröffentlichen.
            current = {f.name:p.digest(merged[f]) for f in blk}
            if current != hashes or fingerprints(current, roads)[0] != key:
                raise RuntimeError('Paketquellen während des Baus verändert')
            try:
                store.publish(key,candidate,FOLDERS,block_keys)
                stats['publiziert'] = True
            except OSError as exc:
                print('Cache-Schreiben fehlgeschlagen, lokaler Stand bleibt nutzbar:',exc,flush=True)
        save(marker,dict(id=candidate.name, key=key, stands=stands))
        if hit:
            stats['waldboden_cache'] = len(hashes)
        done('gemeinsam' if hit else 'bau')
    except BaseException:
        bind(None)
        raise
    print('Abhängige Pakete fertig',candidate.name,flush=True)


def check_manifests(folder,stands,verify=False):
    if set(stands)!=set(FOLDERS):
        raise ValueError('Unvollständiger Paketindex')
    for n,h in stands.items():
        path=folder/n/'stand.json'
        if p.digest(path)!=h:
            raise ValueError(f'Geändertes Manifest: {path}')
        for name, pair in load(path).items():
            f = path.parent/pc.filename(name)
            if not f.is_file() or (verify and p.digest(f)!=pair[1]):
                raise ValueError(f'Paketdatei fehlt: {name}')
    # Die regulären _aktiv-Module prüfen die SHA-256 der verwendeten Dateien.

def p78(files):
    for n in (7,8):
        out=A/'78'/str(n)
        old=B/'paket78'/str(n)
        out.mkdir(exist_ok=True,parents=True)
        s=load(old/'stand.json')
        manifest={}
        for name,(bh,nh) in s.items():
            src=p.source(name)
            assert src.is_file(),src
            h=p.digest(src)
            if name.startswith('block_'):continue
            if name in ['landmarks.kn5','signs.kn5']:
                assert h in (bh,nh),(name,bh,h)
                keep(old,out,name,s)
                manifest[name]=[h,nh]
        for key in (p.SITES if n==7 else p.RAIL):
            for name in p.block(out,key,n==8):
                manifest[name]=[p.digest(p.source(name)),p.digest(out/name)]
        assert set(s)==set(manifest),(s.keys(),manifest.keys())
        save(out/'stand.json',manifest)
    files.update({n:f for n,f in p.replacements().items() if n in files})


def p10(files,roads):
    import paket10 as v, paket10_feld as feld, build, shapely
    folder=ten.AKTIV
    folder.mkdir(exist_ok=True)
    s=load(B/'paket10/aktiv/stand.json')
    v.OUT=feld.OUT=folder
    tree=shapely.STRtree([r["line"] for r in roads if not r["tunnel"]])
    protect=build.CORE_TILES|build.DOP_2048_EXTRA|set(map(tuple,load(P/'data/osm/detail_tiles.json')))
    m={}
    for name in s:
        if name==ten.FELD:
            keep(B/'paket10/aktiv',folder,name,s)
            m[name]=s[name]
            continue
        if name==ten.BLOCK:
            feld.TRACK=files[name].parent
            x=feld.upgrade()
        else:x=v.stage(files[name],tree,protect)
        assert x and x['block']==name,name
        m[name]=[x['before'],x['after']]
    save(folder/'stand.json',m)
    files.update({n:f for n,f in ten.varianten(files).items() if n in files})


def p11(files):
    folder=eleven.AKTIV
    old=B/'paket11/aktiv'
    folder.mkdir(exist_ok=True)
    s=load(old/'stand.json')
    t=A/'basis11'
    t.mkdir(exist_ok=True)
    for name in eleven.STADT_BASIS:copy(files[name],t/name,p.digest(files[name]))
    for name in ['fensterlicht.kn5','fensterlicht_heidelberg.kn5']:
        copy(B/'paket11/vor_1455/track'/name,t/name,s[name][0])
    import hd_giebel as g
    g.T=t
    g.W=A
    g.D=folder
    src=B/'paket11/roads.pkl'
    copy(src,A/src.name,p.digest(src))
    g.main()
    m=load(folder/'manifest.json')['hashes']
    for name in set(s)-set(m):
        assert name not in files and not name.startswith('fensterlicht')
        keep(old,folder,name,s)
        m[name]=s[name]
    assert set(m)==set(s)
    save(folder/'stand.json',m)
    for name in eleven.STADT_BASIS:files[name]=eleven.quelle(name,files[name])
def _worker(folder):
    import paket12_voll as v
    v.set_target(folder)


def _texture(job):
    import paket12_voll as v
    name, src, digest = job
    row = v.build(name, source=src)
    if row['old'] != digest or len(row['tiles'])!=4:
        raise ValueError(f'Waldbasis geändert: {name}')
    return name, [digest, row['new']]


def ground(files,store,landscape,ground_inputs,stats):
    import paket12_voll as v
    folder = thirteen.AKTIV
    folder.mkdir()
    old = B/'paket13voll/aktiv'
    s = load(old/'stand.json')
    src = A/'wald'
    src.mkdir()
    m = {}
    todo = []
    block_keys = {}
    for name,f in files.items():
        h = p.digest(f)
        if h == s[name][0]:
            keep(old, folder, name, s)
            m[name] = s[name]
            stats['waldboden_aktiv'] += 1
        else:
            block_keys[name] = pc.block_key(landscape,name,h,ground_inputs[name])
            cached = store.ground(block_keys[name],folder/name) if store else None
            if cached:
                m[name] = [h,cached]
                stats['waldboden_cache'] += 1
            else:
                todo.append((name, f.resolve(), h))
    stats['waldboden_neu'] = len(todo)
    print('Waldboden',len(todo),'neu',len(m),'unverändert, davon',
          stats['waldboden_cache'],'aus dem gemeinsamen Cache',flush=True)
    for f in (B/'paket13voll/the').glob('*.dds'):
        hd_export.copy(f, src/f.name)
    save(src/'pfade.json', ['.', str(B/'paket13voll/inputs'), str(P/'data/dgm')])
    original = v.OUT
    try:
        with contextlib.chdir(src):
            v.set_target(folder)
            v.layers()
            if todo:
                with mp.get_context('spawn').Pool(min(6,len(todo)),initializer=_worker,initargs=(folder,)) as pool:
                    for i,(name,record) in enumerate(pool.imap_unordered(_texture,todo),1):
                        m[name] = record
                        if i%50==0:
                            print('Waldboden',i,time.strftime('%T'),flush=True)
    finally:
        v.OUT = original
    for name in set(s)-set(m):
        if not (name.startswith('p13_saeume_') or name in ('pflanzen.json','grass.ini','gruppen.json')):
            raise ValueError(f'Unbekannte Paketdatei: {name}')
        keep(old,folder,name,s)
        m[name]=s[name]
    if set(m)!=set(s):
        raise ValueError('Waldboden unvollständig')
    save(folder/'stand.json',m)
    return block_keys


def station():
    import kn5_read as k
    old=B/'esso_hd/v2/aktiv'
    s=load(old/'stand.json')
    folder=petrol.AKTIV
    folder.mkdir(exist_ok=True)
    bb=petrol.BLOCK
    m={}
    for name in set(s)-{bb}:
        keep(old,folder,name,s)
        m[name]=s[name]
    # Identische Eingabe der ursprünglichen Station zuerst mit ihrem gespeicherten Ergebnis prüfen.
    u=np.array([.96755,-.25268])
    mat=np.array([u,[-u[1],u[0]]])
    def proj(v):return np.c_[(v[:,[0,2]]-[965,-6268])*[1,-1]@mat.T,v[:,1]]
    def ac(v):
        q=np.asarray(v)
        xy=q[...,:2]@mat
        return np.stack((xy[...,0]+965,q[...,2],-6268-xy[...,1]),axis=-1)
    def wall(corners,z,Z):return ac([(*pt,h) for h in (z,Z) for pt in corners])
    pumps=[]
    source=p.MERGED/'sites.kn5'
    assert p.digest(source)==s['sites.kn5'][0]
    for mesh in k.read(source)[2]:
        if mesh['name'].startswith('1WALL_pump'):
            for q in proj(mesh['v']).reshape(-1,8,3):
                if abs(q[:,:2]).max()<18:pumps.append(q[:,:2].mean(0))
    assert np.allclose(pumps,[(-4.635,-2.07),(-4.615,6.11),(-4.605,13.84),(1.365,-2.08)],atol=.02)
    # Geometrie aus station2.py. Nur Stützen im Block, die Zapfsäulen bleiben unverändert.
    def revise(f):
        # Beibehaltene Dreiecke und Materialien bleiben bytegleich. Vollständig entfernte
        # Einzelnetze am Wurzelknoten ausbuchen, keine degenerierten Ersatzdreiecke.
        data=src[f].read_bytes()
        _,_,meshes,ds=k.read(src[f])
        edits=[];drop=0;changes=[]
        for m in meshes:
            n=m['name']
            if not n.startswith('1WALL_canopy'):continue
            v=m['v'].copy();idx=m['i'].copy()
            q=proj(v)
            sel=(abs(q[:,0])<15)&(abs(q[:,1])<20)
            if not sel.any():continue
            if n.startswith('1WALL_canopy'):
                assert sel.sum()==56 and sel[idx].all(1).sum()==56
                assert np.array_equal(np.flatnonzero(sel),np.arange(3576,3632))
                # Vier Kerne vollständig innerhalb der neuen Verkleidungen.
                for j,(x,y) in enumerate(pumps):
                    st=3576+j*8
                    corners=[(x+.199*a,y+.204*b) for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
                    v[st:st+8,:3]=wall(corners,13.,17.54)
                    sel[st:st+8]=False
                changes.append(('Stützen',int(sel.sum())))
            else:changes.append((n,int(sel[idx].all(1).sum())))
            if not n.startswith('1WALL_fuelcol'):
                assert (sel[idx].all(1)==sel[idx].any(1)).all()
                idx=idx[~sel[idx].all(1)]
                remap=np.cumsum(~sel)-1
                idx=remap[idx].astype('<u2')
                v=v[~sel]
            vo=m['vertex_offset']
            end=vo+m['v'].nbytes+4+m['i'].nbytes
            assert data[vo:vo+m['v'].nbytes]==m['v'].tobytes()
            assert data[end-m['i'].nbytes:end]==m['i'].tobytes()
            if not len(idx):
                assert f==S and n=='site_fascia_esso_c12' and len(ds)==1
                start=vo-4-8-len(n.encode())-8
                assert data[start:start+8+len(n)]==struct.pack('<II',2,len(n))+n.encode()
                edits.append((start,end+33,b''))
                drop+=1
            else:
                assert len(v)<65536 and len(idx)<=60000 and idx.max()<len(v)
                assert np.max(np.linalg.norm(v[:,:3]-np.array(m['center']),axis=1))<m['radius']+.001
                edits.append((vo-4,end,struct.pack('<I',len(v))+v.tobytes()+struct.pack('<I',idx.size)+idx.tobytes()))
        if drop:
            header=struct.pack('<II',1,5)+b'sites'
            assert data.count(header)==1
            pos=data.index(header)+len(header)
            assert struct.unpack_from('<I',data,pos)[0]==len(meshes)
            edits.append((pos,pos+4,struct.pack('<I',len(meshes)-drop)))
        for a,b,c in sorted(edits,reverse=True):data=data[:a]+c+data[b:]
        assert sorted(cnt for name,cnt in changes)==([8,74,80,192,1514] if f==S else [24])
        (out/f).write_bytes(data)
        other=k.read(out/f)[2]
        assert len(other)==len(meshes)-drop
        print(f,changes)

    for initial,path in [(True,B/'paket13voll/aktiv'/bb),(False,thirteen.AKTIV/bb)]:
        out=A/'esso_kontrolle' if initial else folder
        out.mkdir(exist_ok=True)
        src = {bb:path}
        S = 'sites.kn5'
        revise(bb)
        h=[p.digest(path),p.digest(out/bb)]
        if initial:assert h==s[bb]
        else:m[bb]=h
    save(folder/'stand.json',m)
