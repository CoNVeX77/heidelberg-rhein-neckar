"""Südzufahrt zum Ring als zusammenhängender Weg im regionalen Straßennetz."""
import heapq
import json
from collections import defaultdict
import numpy as np
from config import BUILD, DATA

CACHE = DATA/'osm/hockenheim_access.json'
OUT = BUILD/'hockenheim'


def prepare():
    ways=json.loads((OUT/'ways.json').read_text(encoding='utf-8'))
    graph=defaultdict(list)
    for key,w in ways.items():
        t=w['tags']
        if t.get('highway') not in {'residential','service','unclassified','primary','secondary','tertiary','living_street'} or t.get('area')=='yes':
            continue
        for a,b,d in zip(w['nodes'],w['nodes'][1:],np.linalg.norm(np.diff(w['xy'],axis=0),axis=1)):
            if t.get('oneway')!='-1':graph[a].append((b,d,key))
            if t.get('oneway') not in ('yes','1'):graph[b].append((a,d,key))
    def path(start,end):
        q=[(0,start)]; cost={start:0}; parents={}
        while q:
            d,a=heapq.heappop(q)
            if a==end:break
            if d!=cost[a]:continue
            for b,dist,key in graph[a]:
                if d+dist<cost.get(b,float('inf')):
                    cost[b]=d+dist;parents[b]=(a,key);heapq.heappush(q,(d+dist,b))
        edges=[]
        while end!=start:
            a,k=parents[end];edges.append((a,end,k));end=a
        return edges[::-1]
    # Gemeinsamer Knoten mit bereits gebauter Schwetzinger Straße.
    west=min(zip(ways['322378777']['xy'],ways['322378777']['nodes']),
             key=lambda pair:np.linalg.norm(np.array(pair[0])-[467046.48,5463613.4]))[1]
    pit=12833102178
    via=[west,60586691,60937620,60937622,60937612,2048107989,288542640,288542641,12059336425,pit]
    traces=[]; used=set()
    xy={n:p for w in ways.values() for n,p in zip(w['nodes'],w['xy'])}
    for checkpoints in (via,via[::-1]):
        edges=sum([path(a,b) for a,b in zip(checkpoints,checkpoints[1:])],[])
        used.update(k for _,_,k in edges)
        traces.append([xy[edges[0][0]]]+[xy[b] for _,b,_ in edges])
    assert '8584639' in used and '26336602' in used
    CACHE.write_text(json.dumps({k:ways[k] for k in sorted(used)}),encoding='utf-8')
    (OUT/'access_trace.json').write_text(json.dumps(traces))
    print(len(used),'OSM-Wege; Routendistanzen:',[round(sum(np.linalg.norm(np.diff(t,axis=0),axis=1))) for t in traces])


def extra_roads(existing):
    if not CACHE.exists():return []
    ids={r['id'] for r in existing}
    extras=[]
    for key,w in json.loads(CACHE.read_text(encoding='utf-8')).items():
        if int(key) in ids:continue
        t=w['tags']; hw=t['highway']
        extras.append(dict(id=int(key),xy=np.asarray(w['xy']),nodes=w['nodes'],hw=hw,
            name=t.get('name',''),ref=t.get('ref',''),lanes=t.get('lanes'),width=t.get('width') or
            (6.5 if hw=='service' else 7),oneway=t.get('oneway','no'),bridge=t.get('bridge','no')!='no',
            tunnel=t.get('tunnel','no')!='no',layer=int(t.get('layer',0)),surface=t.get('surface','asphalt'),
            junction=t.get('junction','')))
    return extras


if __name__=='__main__':
    prepare()
