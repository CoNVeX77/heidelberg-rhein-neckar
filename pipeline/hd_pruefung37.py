"""P37. Vergleich gegen P36 und Kontrolle der unveränderten Fahrflächen."""
import json
import numpy as np
from collections import Counter
import hd_bruecken37 as bridges
import hd_fahrbahn36 as road
from hd_fahrbahn36_messung import check
from hd_fahrbahn_export import DATA, export, digest, plan


def faces(m):
    # Einschließlich UV, Normale, Tangente und Wicklung. Der zweite B44-Puffer
    # darf exakt dieselben Dreiecke enthalten wie zuvor der erste.
    return Counter(t.tobytes() for t in m['v'][m['i']])


def compare(original, candidate):
    key = bridges.FILES[original.name]
    before = road.k.read(original)
    after = road.k.read(candidate)
    assert before[:2] == after[:2]
    assert len(before[2]) == len(after[2])
    old, new = Counter(), Counter()
    physical = 0
    for a,b in zip(before[2], after[2]):
        attrs = set(a) - {'vertex_offset','v','i'}
        assert all(a[k] == b[k] for k in attrs)
        name = a['name']
        if name == bridges.MESH[key] or (key=='B44' and name==bridges.MESH[key][:-1]+'1'):
            assert len(b['v']) <= 65000 and len(b['i']) <= 60000
            assert np.isfinite(b['v']).all() and b['i'].max()<len(b['v'])
            old.update(faces(a))
            new.update(faces(b))
        else:
            assert a['v'].tobytes() == b['v'].tobytes() and a['i'].tobytes()==b['i'].tobytes()
            physical += int(name[0].isdigit())
    assert not old-new
    extra = new-old
    assert len(extra) == {'B36':428,'B44':160,'Roter':936}[key]
    assert all(v==1 and k not in old for k,v in extra.items())
    tris = np.stack([np.frombuffer(k,'<f4').reshape(3,11) for k in extra])
    points = road.local({'v':tris.reshape(-1,11)},road.SITES[key]).reshape(-1,3,3)
    # Freier Fahrkorridor um die gemessene Linie, auch zwischen den Eckpunkten.
    with np.load(DATA/'spuren.npz',allow_pickle=False) as data:
        path = data[key]
        edge = np.linspace(0,1,51)
        samples = points[:,:,None,:]*(1-edge[None,None,:,None])+np.roll(points,1,axis=1)[:,:,None,:]*edge[None,None,:,None]
        s,t,z = samples.reshape(-1,3).T
        center = np.interp(s,path[:,1],path[:,2])
        clearance = abs(t-center)
        near = z-road.profile(key)(s)<4.30
        minimum = float(clearance[near].min())
        assert minimum>1.8, (key, minimum)
        overhead = (clearance < 1.8)
        headroom = round(float((z-road.profile(key)(s))[overhead].min()),3) if overhead.any() else None
    return dict(new_faces=len(extra),physics_meshes=physical,side_clearance=round(minimum,3),headroom=headroom)


def run(source, base, out, report):
    if not __debug__:
        raise RuntimeError("ohne -O starten")
    names = json.loads((DATA/'stand.json').read_bytes())
    sources = {n:source/n for n in names}
    version, _, stages, expected = plan(sources)
    assert all(digest(base/n)==stages[n] for n in names)
    out.mkdir(exist_ok=True)
    assert export(sources, out)==set(names)
    stamp = {n:(out/n).stat().st_mtime_ns for n in names}
    assert export(sources, out)==set(names)
    assert all((out/n).stat().st_mtime_ns==stamp[n] and digest(out/n)==expected[n] for n in names)
    comp = {k:compare(base/n, out/n) for n,k in bridges.FILES.items()}
    curves = {}
    with np.load(DATA/'spuren.npz',allow_pickle=False) as data:
        for n in names:
            keys = [k for k,s in road.SITES.items() if road.filename(*s)==n]
            curves.update(check(source/n,out/n,data,keys))
    assert set(curves)==set(road.SITES)
    for k,(before,after) in curves.items():
        assert after[0]==0 and after[1]<=6 and after[4]<before[4], k
    for bad in [{}, dict(sources,**{next(iter(names)):out/next(iter(names))})]:
        try:
            export(bad,out)
        except ValueError:
            continue
        raise AssertionError('Unvollständige oder gemischte Basis akzeptiert')
    assert all((out/n).stat().st_mtime_ns==stamp[n] for n in names)
    result = dict(basis=version,bridges=comp,profiles=curves,hashes=expected)
    report.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(version,comp,len(curves),'Profile')
