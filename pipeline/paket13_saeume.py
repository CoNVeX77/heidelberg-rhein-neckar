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

def borders(k,file,lines,num):
    rng=np.random.default_rng(1981+num)
    tex,materials,meshes,_=kn5_read.read(ROOT/file)
    masks={tuple(map(int,t[5:-9].split('_'))):np.asarray(Image.open(io.BytesIO(b))) for t,b in tex if t.startswith('hd12_') and t.endswith('_mask.dds')}
    assert len(masks)==4
    def faces(cond):
        pieces=[m['v'][m['i'],:3].astype(float) for m in meshes if cond(m,materials[m['mat']]['name'])]
        p=np.concatenate(pieces)
        p[:,:,0]+=476000
        p[:,:,2]=5469000-p[:,:,2]
        return p
    surface=faces(lambda m,s:m['name'].startswith('1GRASS_') and s.startswith('terrain_'))
    terrain=sh.STRtree(sh.polygons(surface[:,:,[0,2]]))
    paved=faces(lambda m,s:m['name'].startswith(('1ROAD','1DIRT')) or s in ['road','sidewalk','concrete','gutter','curb','track','track_gravel','water'])
    roads=sh.STRtree(sh.polygons(paved[:,:,[0,2]]))
    wall=faces(lambda m,s:m['name'].startswith('walls'))
    walls=sh.STRtree(sh.linestrings(wall[:,:,[0,2]]))
    pts=[]
    for coords in lines:
        ln=sh.LineString(coords)
        dist=np.arange(0,ln.length,.066)
        xy=sh.get_coordinates(sh.line_interpolate_point(ln,dist))
        n=np.gradient(xy,axis=0)[:,::-1]*[1,-1]
        n/=np.maximum(.001,np.linalg.norm(n,axis=1)[:,None])
        d=rng.uniform(2.95,12.5,len(xy))*rng.choice([-1,1],len(xy))
        pts.append(xy+n*d[:,None])
    xy=np.concatenate(pts)
    p=sh.points(xy)
    ptids,idx=terrain.query(p,predicate='intersects')
    ii,first=np.unique(ptids,return_index=True)
    xy,a=xy[ii],surface[idx[first]]
    rgba=np.zeros((len(xy),4))
    for (x,y),mask in masks.items():
        valid=(xy[:,0]//1000==x)&(xy[:,1]//1000==y)
        u,v=((xy[valid]%1000)*2.048).astype(int).T
        rgba[valid]=mask[2047-v,u]/255.
    g,f,d,rock=rgba.T
    valid=(g+f>.54)&(rock<.3)
    xy,a,g,f=xy[valid],a[valid],g[valid],f[valid]
    p=sh.points(xy)
    _,dist=roads.query_nearest(p,return_distance=True,all_matches=False)
    _,building=walls.query_nearest(p,return_distance=True,all_matches=False)
    vals=a[:,1:]-a[:,:1]
    slope=np.linalg.solve(vals[:,:,[0,2]],vals[:,:,1:2])[:,:,0]
    z=a[:,0,1]+np.sum((xy-a[:,0,[0,2]])*slope,axis=1)
    # Natürlich unregelmäßige Gruppen, dichter am Saum, Lücken an Einfahrten.
    clusters=np.sin(xy[:,0]*.37+xy[:,1]*.55)*np.sin(xy[:,1]*.76-xy[:,0]*.84)
    keep=(dist>.66)&(dist<6.2)&(building>1.8)&(np.linalg.norm(slope,axis=1)<.82)
    keep&=rng.random(len(xy))<np.clip(.47+clusters*.65-(dist-2)*.034,0,1)
    xy,z,slope,f,dist=xy[keep],z[keep],slope[keep],f[keep],dist[keep]
    assert len(xy)>0
    cells={}
    count=Counter()
    for (e,n),h,sl,woody,gap in zip(xy,z,slope,f,dist):
        kind=0 if gap<1.38 else 2 if woody>.28 else int(rng.choice([0,1,3],p=[.44,.43,.13]))
        count[kind]+=1
        height=rng.uniform(.76,1.29)*[.18,.39,.47,.29][kind]
        w=min(.55,rng.uniform(.7,1.05)*[.39,.38,.55,.37][kind])
        vs,uv,tri=cells.setdefault((int(e//100),int(n//100)),([],[],[]))
        angle=rng.uniform(0,np.pi)
        for ang in [angle,angle+np.pi*.5]:
            u=np.array([np.cos(ang),np.sin(ang)])*w
            bottom=h+np.array([-1,1])*(u@sl)-.035
            b,c=[e,n]-u,[e,n]+u
            ids=len(vs)
            vs.extend([(x-476000,y,5469000-zed) for (x,zed),y in zip([b,c,c,b],[*bottom,bottom[1]+height,bottom[0]+height])])
            uv.extend([((kind+s)/4,t) for s,t in [(0.01,.997),(.99,.997),(.99,.003),(.01,.003)]])
            tri.extend([[ids+i for i in ix] for ix in [(0,1,2),(2,1,0),(2,3,0),(0,3,2)]])
    for j,(vs,uv,tri) in enumerate(cells.values()):
        k.add_mesh('P13_Saum_'+str(num)+'_'+str(j),np.array(vs),np.array(tri),'p13_kraeuter',normals=np.tile([0.,1.,0.],(len(vs),1)),uv=np.array(uv),lod_in=.05,lod_out=158.,cast_shadows=False)
    return dict(block=file,clusters=len(xy),species={int(k):v for k,v in count.items()},clearance=float(dist.min()-.55),length=sum(sh.LineString(ln).length for ln in lines))

def main(root=ROOT, selection=Path('auswahl.json')):
    global ROOT
    ROOT=Path(root)
    k=kn5.KN5('P13_Saeume')
    k.add_texture('p13_kraut.dds',atlas())
    k.add_material('p13_kraeuter','ksPerPixelAT',dict(ksAmbient=.52,ksDiffuse=.40,ksSpecular=0.,ksAlphaRef=.47),{'txDiffuse':'p13_kraut.dds'},alpha_tested=True)
    roads=json.loads(selection.read_text(encoding='utf8'))
    groups={}
    for i in [0,1,2,3,5,7,8]:
        rec=roads[i]
        groups.setdefault(rec['name'],[]).append(rec['full'])
    report=[borders(k,file,lines,i) for i,(file,lines) in enumerate(groups.items())]
    file=ROOT/'p13_saeume.kn5'
    k.write(file)
    _,_,ms,_=kn5_read.read(file)
    for m in ms:
        assert m['name'].startswith('P13_') and not m['cast_shadows'] and m['lod_out']<=158.1 and m['radius']<92
        assert np.isfinite(m['v']).all() and m['i'].max()<len(m['v'])
    print(report)
    (ROOT/'saeume.json').write_text(json.dumps(report,indent=2))
    print(len(ms),'Netze',sum(len(m['i']) for m in ms),'Dreiecke',file.stat().st_size)
if __name__=='__main__':main()

