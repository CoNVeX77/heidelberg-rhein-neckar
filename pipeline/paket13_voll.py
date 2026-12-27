"""P13 Vegetationsinseln nahe den untersuchten Straßen, keine Kollisionsgeometrie."""
from pathlib import Path
import json, io, struct
from collections import Counter
import shapely as sh
import numpy as np
from PIL import Image,ImageDraw
import kn5,kn5_read

ROOT=Path('result')
ORIGIN=np.array([476000.,5469000.])
def atlas():
    # Vier eigene Silhouetten. Mipmaps halten dünne Blätter bei Distanz zusammen.
    rng=np.random.default_rng(1326)
    im=Image.new('RGBA',(1024,512))
    d=ImageDraw.Draw(im)
    for slot,col in enumerate([(81,99,47),(127,121,63),(63,88,41),(94,113,51)]):
        def color(scale):
            return tuple(np.clip(np.array(col)*scale,0,255).astype(int))+(255,)
        x0=slot*256
        # Halme wachsen aus der Mitte des Büschels nach außen.
        for _ in range([177,89,42,109][slot]):
            x=rng.uniform(-74,74)
            foot=128+x
            lean=np.clip(.52*x+rng.normal(0,23),18-foot,236-foot)
            h=rng.uniform(118,486)*(1-.002*abs(x))
            if slot==2:h*=.66
            w=rng.uniform(1.7,4.2)
            v=rng.uniform(.65,1.35)
            def point(t):
                return x0+foot+lean*t*t,508-h*t
            last=point(0)
            for i in range(1,7):
                t=i/6
                new=point(t)
                d.line([last,new],fill=color(v*(.41+.84*t)),width=max(1,int(w*(1.-t*.8))))
                last=new
            if slot==1 and h>264:
                for t in np.arange(.83,.99,.023):
                    a,b=point(t)
                    d.line([(a,b),(a+rng.uniform(-6,6),b-12)],fill=color(v*1.35),width=3)
            if slot==3 and h>265 and rng.random()<.30:
                a,b=point(1)
                for angle in range(0,360,60):
                    c=a+np.cos(np.deg2rad(angle))*4
                    f=b+np.sin(np.deg2rad(angle))*4
                    d.ellipse((c-3,f-4,c+3,f+4),fill=(201,192,154,255))
                d.ellipse((a-2,b-2,a+2,b+2),fill=(201,157,48,255))
        if slot==2:
            for j in range(12):
                lean=(j-5.5)*16
                h=rng.uniform(302,464)*(1-.003*abs(lean))
                x0f=x0+128+rng.uniform(-12,12)
                for t in np.arange(.02,.985,.025):
                    a=x0f+lean*t**1.7
                    b=506-h*(1-(1-t)**1.42)
                    d.line([(a,b),(a-lean*.04,b+18)],fill=color(.89),width=3)
                    if t<.24:continue
                    span=min(32.,(1-t)*93)
                    for sg in (-1,1):
                        d.polygon([(a,b),(a+sg*span,b-12+sg*lean*.11),(a+sg*span*.55,b+2),(a,b+7)],fill=color(.46+t*.61+rng.uniform(.0,.32)))
    levels=[]
    while True:
        a=np.array(im)
        if levels:a[:,:,3]=np.clip(a[:,:,3].astype(float)*1.45,0,255)
        levels.append(a[:,:,[2,1,0,3]].tobytes())
        if im.size==(1,1):break
        im=im.resize((max(1,im.width//2),max(1,im.height//2)),Image.Resampling.BOX)
    return struct.pack('<4sIIIIIII44xIIIIIIIIIIIII',b'DDS ',124,0x2100f,512,1024,4096,0,len(levels),32,0x41,0,32,0xff0000,0xff00,0xff,0xff000000,0x401008,0,0,0,0)+b''.join(levels)

def borders(path,lines,num):
    rng=np.random.default_rng(1981+num)
    tex,materials,meshes,_=kn5_read.read(path)
    masks={tuple(map(int,t[5:-9].split('_'))):np.asarray(Image.open(io.BytesIO(b))) for t,b in tex if t.startswith('hd12_') and t.endswith('_mask.dds')}
    assert len(masks)==4
    def faces(cond):
        pieces=[m['v'][m['i'],:3].astype(float) for m in meshes if cond(m,materials[m['mat']]['name'])]
        if not pieces:return np.empty((0,3,3))
        p=np.concatenate(pieces)
        p[:,:,0]+=476000
        p[:,:,2]=5469000-p[:,:,2]
        return p
    surface=faces(lambda m,s:m['name'].startswith('1GRASS_') and s.startswith('terrain_'))
    if len(surface)==0:return []
    aa=surface[:,1:,[0,2]]-surface[:,:1,[0,2]]
    surface=surface[np.abs(aa[:,0,0]*aa[:,1,1]-aa[:,1,0]*aa[:,0,1])>.001]
    terrain=sh.STRtree(sh.polygons(surface[:,:,[0,2]]))
    paved=faces(lambda m,s:m['name'].startswith(('1ROAD','1DIRT')) or s in ['road','sidewalk','concrete','gutter','curb','track','track_gravel','water'])
    if not len(paved):return []
    roads=sh.STRtree(sh.polygons(paved[:,:,[0,2]]))
    wall=faces(lambda m,s:m['name'].startswith('walls'))
    walls=sh.STRtree(sh.linestrings(wall[:,:,[0,2]]))
    pts=[]
    for hw,width,coords in lines:
        ln=sh.LineString(coords)
        step=.64 if hw in ['secondary','tertiary','primary','trunk','unclassified'] else 1.15 if hw in ['motorway','primary_link','secondary_link','tertiary_link','trunk_link','motorway_link'] else 2.4
        dist=np.arange(.12,ln.length,step)
        if len(dist)<2:continue
        xy=sh.get_coordinates(sh.line_interpolate_point(ln,dist))
        n=np.gradient(xy,axis=0)[:,::-1]*[1,-1]
        n/=np.maximum(.001,np.linalg.norm(n,axis=1)[:,None])
        d=(max(1.7,min(width/2,10.)) + rng.uniform(.72,6.35,len(xy)))*rng.choice([-1,1],len(xy))
        pts.append(xy+n*d[:,None])
    if not pts:return []
    xy=np.concatenate(pts)
    p=sh.points(xy)
    ptids,idx=terrain.query(p,predicate='intersects')
    ii,first=np.unique(ptids,return_index=True)
    xy,a=xy[ii],surface[idx[first]]
    rgba=np.zeros((len(xy),4))
    for (x,y),mask in masks.items():
        valid=(xy[:,0]//1000==x)&(xy[:,1]//1000==y)
        sz=len(mask)
        u,v=np.minimum(sz-1,((xy[valid]%1000)*(sz/1000)).astype(int)).T
        rgba[valid]=mask[sz-1-v,u]/255.
    g,f,d,rock=rgba.T
    valid=(g+f>.54)&(rock<.3)
    xy,a,g,f=xy[valid],a[valid],g[valid],f[valid]
    p=sh.points(xy)
    if not len(xy):return []
    _,dist=roads.query_nearest(p,return_distance=True,all_matches=False)
    if len(wall):_,building=walls.query_nearest(p,return_distance=True,all_matches=False)
    else:building=np.full(len(p),1e4)
    vals=a[:,1:]-a[:,:1]
    slope=np.linalg.solve(vals[:,:,[0,2]],vals[:,:,1:2])[:,:,0]
    z=a[:,0,1]+np.sum((xy-a[:,0,[0,2]])*slope,axis=1)
    # Natürlich unregelmäßige Gruppen, dichter am Saum, Lücken an Einfahrten.
    clusters=np.sin(xy[:,0]*.37+xy[:,1]*.55)*np.sin(xy[:,1]*.76-xy[:,0]*.84)
    _,xx,yy=path.stem.split('_')
    local=xy-[int(xx)*1000,int(yy)*1000]
    keep=((local>.65)&(local<1999.35)).all(1)&(dist>.78)&(dist<6.2)&(building>1.8)&(np.linalg.norm(slope,axis=1)<.82)
    keep&=rng.random(len(xy))<np.clip(.40+clusters*.78-(dist-2)*.034,0,1)
    xy,z,slope,f,dist=xy[keep],z[keep],slope[keep],f[keep],dist[keep]
    return np.column_stack((xy-[476000,5469000],z,slope,f,dist)).astype('f4')

def run_one(job):
    path,roads,out,num=job
    dest=out/(path.stem+'.npy')
    if dest.exists():return len(np.load(dest))
    lines=json.loads(roads.read_text())
    values=np.asarray(borders(path,lines,num),dtype='f4').reshape(-1,7) if lines else np.empty((0,7),'f4')
    assert np.isfinite(values).all() and (values[:,6]>.77).all()
    np.save(dest,values)
    return len(values)

def mesh(k,pts,num):
    rng=np.random.default_rng(41387+num)
    if not len(pts):return 0
    e,n,z,sx,sy,woody,gap=pts.T
    count=len(z)
    kind=np.where(gap<1.38,0,np.where(woody>.28,2,rng.choice([0,1,3],size=count,p=[.44,.43,.13])))
    height=rng.uniform(.76,1.29,count)*np.take([.18,.39,.47,.29],kind)
    width=np.minimum(.55,rng.uniform(.7,1.05,count)*np.take([.39,.38,.55,.37],kind))
    a=rng.uniform(0,np.pi,count)[:,None]+np.array([0,np.pi*.5])
    x=width[:,None,None]*np.cos(a)[:,:,None]*[-1,1,1,-1]
    y=width[:,None,None]*np.sin(a)[:,:,None]*[-1,1,1,-1]
    h=z[:,None,None]-.035+sx[:,None,None]*x+sy[:,None,None]*y+height[:,None,None]*[0,0,1,1]
    vs=np.stack((e[:,None,None]+x,h,-n[:,None,None]-y),axis=-1).reshape(count,8,3)
    uv=np.empty((count,8,2))
    uv[:,:,0]=(kind[:,None]+[.01,.99,.99,.01]*2)/4.
    uv[:,:,1]=[.997,.997,.003,.003]*2
    cells=np.floor((e+30000)/200)*1000+np.floor((n+30000)/200)
    order=np.argsort(cells,kind='stable')
    groups=np.split(order,np.flatnonzero(np.diff(cells[order]))+1)
    for j,ids in enumerate(groups):
        assert len(ids)<8000
        pos=vs[ids].reshape(-1,3)
        tri=(np.arange(len(ids)*2)[:,None,None]*4+np.array([(0,1,2),(2,1,0),(2,3,0),(0,3,2)])).reshape(-1,3)
        k.add_mesh('P13_Saum_'+str(num)+'_'+str(j),pos,tri,'p13_kraeuter',normals=np.tile([0.,1.,0.],(len(pos),1)),uv=uv[ids].reshape(-1,2),lod_in=.05,lod_out=158.,cast_shadows=False)
    return len(groups)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import sys,time
    base,geo,dgm=map(Path,json.loads(Path('pfade.json').read_text()) if Path('pfade.json').exists() else ['.']*3)
    files=list(json.loads(Path('basis.json').read_text()))
    out=Path('plants')
    out.mkdir(exist_ok=True)
    t0=time.monotonic()
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        results=[]
        for i,file in enumerate(files):
            for _ in range(1200):
                if (ROOT/(file+'.json')).exists():break
                time.sleep(2)
            else:raise TimeoutError(file)
            results.append(pool.submit(run_one,(ROOT/file,geo/(file+'.roads'),out,int(file[6:9])*10000+int(file[10:14]))))
            if i%10==0 or i+1==len(files):print(i+1,len(files),sum(f.result() for f in results if f.done()),'Pflanzen',round(time.monotonic()-t0,1),flush=True)
        print('fertig',sum(q.result() for q in results))

