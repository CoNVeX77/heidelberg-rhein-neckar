"""Paket 12 und 13, flächendeckender Bau in getrennten Arbeitsordnern.
Die Modellknoten hinter der Materialtabelle bleiben vollständig bytegleich.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import shapely as sh
import rasterio.features as rf
from rasterio.transform import from_origin
from scipy import ndimage as ndi
import io, struct, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import kn5_read as k

N=2048
OUT=Path('result')
def digest(b):return hashlib.sha256(b).hexdigest()
def ui(n):return struct.pack('<I',n)
def string(s):
    b=s.encode()
    return ui(len(b))+b

def dds(a,mask=False,normal=False):
    mode='DXT5' if mask else 'DXT1'
    # Vier unabhängige Kanäle. Der vierte Kanal ist kein Deckkraftwert.
    cur=Image.fromarray(np.uint8(np.clip(a+.5,0,255)))
    # Nahdetail zu einem neutralen Mip ausblenden, damit keine Kachelstruktur
    # über ganze Felder läuft. Mip 0 bleibt scharf.
    if not mask:mean=np.array([128,128,255]) if normal else a.mean(axis=(0,1))
    levels=[]
    while True:
        buf=io.BytesIO()
        image=cur
        if not mask and len(levels)>=2:
            fade=max(.0,1.-(len(levels)-1)*.26)
            image=Image.fromarray(np.uint8(np.asarray(cur)*fade+mean*(1.-fade)))
        image.save(buf,format='DDS',pixel_format=mode)
        b=buf.getvalue()
        assert b[84:88]==mode.encode(),b[:90]
        if not levels:header=bytearray(b[:128])
        size=max(1,(cur.width+3)//4)*max(1,(cur.height+3)//4)*(16 if mask else 8)
        assert len(b)==128+size,(cur.size,len(b),size)
        levels.append(b[128:])
        if cur.width<=4:break
        if mask:
            f=np.asarray(cur).astype('f4')
            cur=Image.fromarray(np.uint8(f.reshape(cur.height//2,2,cur.width//2,2,4).mean(axis=(1,3))+.5))
        else:cur=cur.resize((cur.width//2,cur.height//2),Image.Resampling.BOX)
    levels.extend([levels[-1],levels[-1]])
    header[8:12]=ui(0x000a1007)
    header[20:24]=ui(len(levels[0]))
    header[28:32]=ui(len(levels))
    header[108:112]=ui(0x401008)
    return bytes(header)+b''.join(levels)

def layers():
    # Detailkontrast um neutrales Grau. Wald erhält eine eigene Farbbasis.
    for name in ['grass','forest','dirt','rock','gravel','concrete']:
        for ext in ['','_nm']:
            f=Path(name+ext+'.dds')
            im=Image.open(f).convert('RGB')
            sz=512 if name in ['grass','forest'] else 256
            a=np.asarray(im.resize((sz,sz),Image.Resampling.LANCZOS)).astype('f4')
            if not ext:
                y=(a@np.array([.27,.59,.14],dtype='f4'))
                gain={'forest':26,'grass':22,'rock':24,'gravel':21,'concrete':13,'dirt':23}[name]
                # Entferne großflächige Beleuchtung des gekachelten Materials.
                y-=ndi.gaussian_filter(y,6. if name!='dirt' else 3.)
                if name=='dirt':gain=13
                detail=np.clip((y-y.mean())/max(1,y.std()),-2.0,2.4)*gain
                hue={'grass':[.94,1.04,.91],'forest':[1.02,1,.93],'dirt':[1.06,1,.9]}.get(name,[1.,1.,1.])
                a=(127.+detail[:,:,None])*np.array(hue,dtype='f4')+.06*(a-a.mean(axis=2)[:,:,None])
            else:
                a=(a-127.5)/127.5
                a[:,:,:2]*=.48 if name in ['forest','grass'] else .62
                a[:,:,2]=np.sqrt(np.maximum(.001,1-(a[:,:,:2]**2).sum(axis=2)))
                a=127.5*(1+a)
            (OUT/('hd12_'+f.name)).write_bytes(dds(a,normal=bool(ext)))

def encode_mat(name,tx,names,mask):
    props=dict(ksAmbient=.45,ksDiffuse=.45,ksSpecular=0.,ksSpecularEXP=1.,ksEmissive=0.,ksAlphaRef=0.,
               fresnelC=0.,fresnelEXP=0.,fresnelMaxLevel=0.,multTilingFix=1.,magicMult=1.,tarmacSpecularMultiplier=0.)
    res={'txDiffuse':tx,'txMask':mask}
    for c,detail in zip('RGBA',names):
        props['tilingFix'+c]=float(c in 'RG')
        props['mult'+c]={'forest':.125,'grass':.20,'dirt':.25,'gravel':.25,'rock':.125,'concrete':.125}[detail]
        res['txDetail'+c]='hd12_'+detail+'.dds'
    for c,detail in zip('RGBA',names):res['txNormal'+c]='hd12_'+detail+'_nm.dds'
    b=string(name)+string('ksMultilayer_fresnel_nm4')+struct.pack('<B?i',0,False,0)+ui(len(props))
    for prop,val in props.items():b+=string(prop)+struct.pack('<f36x',val)
    b+=ui(len(res))
    for i,(sn,fn) in enumerate(res.items()):b+=string(sn)+ui(i)+string(fn)
    return b

def tables(raw):
    r=k.R(raw)
    assert r.take(6)==b'sc6969' and r.u('I')[0]==5
    count=r.u('I')[0]
    for _ in range(count):
        r.u('I');r.s();r.o+=4+struct.unpack_from('<I',raw,r.o)[0]
    endtextures=r.o
    n=r.u('I')[0]
    mats={}
    for _ in range(n):
        pos=r.o
        name=r.s();r.s();r.o+=6
        for _ in range(r.u('I')[0]):r.s();r.o+=40
        for _ in range(r.u('I')[0]):r.s();r.o+=4;r.s()
        mats[name]=raw[pos:r.o]
    assert len(mats)==n
    return count,endtextures,mats,r.o

def ground_noise(e,n,step):
    # Globale Gitterwerte, auch zwischen benachbarten Kilometerkacheln stetig.
    u=(np.arange(N)+.5)*(step/N)+1
    v=step+2-u
    x=np.arange(step+3,dtype=np.int64)[None,:]+e//1000*step
    y=np.arange(step+3,dtype=np.int64)[:,None]+n//1000*step
    rnd=np.sin(x*127.1+y*311.7)*43758.5453
    grid=((rnd-np.floor(rnd))-.5).astype('f4')*2.
    return ndi.map_coordinates(grid,np.broadcast_arrays(v[:,None],u[None,:]),order=1)

def forest_color(raw,weight,floor):
    """Ersetzt die Kronen im Wald. Unbeteiligte BC1-Blöcke bleiben bytegleich."""
    if not weight.any():return raw
    assert raw[84:88]==b'DXT1'
    src=Image.open(io.BytesIO(raw)).convert('RGB')
    w=src.width
    assert w==src.height
    mask=Image.fromarray(np.uint8(np.clip(weight*255+.5,0,255))).resize(src.size,Image.Resampling.BILINEAR)
    ground=Image.fromarray(np.uint8(np.clip(floor+.5,0,255))).resize(src.size,Image.Resampling.BICUBIC)
    cur=Image.composite(ground,src,mask)
    at=128
    out=bytearray(raw)
    for level in range(struct.unpack_from('<I',raw,28)[0]):
        size=cur.width
        if size<4:break
        buf=io.BytesIO()
        cur.save(buf,format='DDS',pixel_format='DXT1')
        enc=buf.getvalue()[128:]
        active=(np.asarray(mask).reshape(size//4,4,size//4,4).max(axis=(1,3))>0).ravel()
        assert len(enc)==len(active)*8
        target=np.frombuffer(out,dtype='<u8',offset=at,count=len(active))
        target[active]=np.frombuffer(enc,dtype='<u8')[active]
        at+=len(enc)
        if size==4:
            for i in range(2):
                if at+8<=len(out):out[at:at+8]=enc[:8];at+=8
            break
        cur=cur.resize((size//2,size//2),Image.Resampling.BOX)
        mask=mask.resize(cur.size,Image.Resampling.BOX)
    assert at==len(raw)
    return bytes(out)

def timber(cover,e,n,water,field,city):
    # Die Überblendung liegt außerhalb der Waldgrenze. Wasser, Äcker und
    # Bebauung nicht mit Waldboden überziehen. 8 m Überstand vermeiden Nähte.
    pad=16
    scale=1000/N
    tf=from_origin(e-pad*scale,n+1000+pad*scale,scale,scale)
    bb=sh.box(e-9,n-9,e+1009,n+1009)
    parts=[g for k in ('AX_Wald','AX_Gehoelz') for g in cover.get(k,[]) if g.intersects(bb)]
    if not parts:return np.zeros((N,N),'f4')
    f=rf.rasterize([(g,1) for g in parts],transform=tf,out_shape=(N+pad*2,N+pad*2),dtype='uint8')
    distances=ndi.distance_transform_edt(f==0)[pad:-pad,pad:-pad].astype('f4')*scale
    mask=np.clip(1.-distances/np.where(city,1.3,4.0),0,1).astype('f4')
    mask[water|field]=0.
    return mask*mask*(3.-2.*mask)

def set_target(path):
    global OUT
    OUT=Path(path)

def build(file, *, source=None):
    global N
    base,geo,dgm=map(Path,json.loads(Path('pfade.json').read_text()) if Path('pfade.json').exists() else ['.']*3)
    src = base/file if source is None else Path(source)
    tex,mats,ms,_=k.read(src)
    raw=src.read_bytes()
    cnt,offset,table,tail=tables(raw)
    name=Path(file).stem
    cover=json.loads((geo/(file+'.json')).read_text())
    cover={key:sh.from_wkb(np.array(v,dtype=object)) for key,v in cover.items()}
    xy=[]
    for mesh in ms:
        if mesh['name'].startswith(('1ROAD_block','1ROAD_trk','1DIRT','1ROAD_side')):
            p=mesh['v'][mesh['i'],:3].astype(float)
            xy.append(p[:,:,[0,2]]*[1,-1]+[476000,5469000])
    polys=sh.polygons(np.concatenate(xy)) if xy else np.array([],dtype=object)
    roads=sh.STRtree(polys)
    report=[]
    added={}
    changed={}
    for mat in mats:
        key=mat['name']
        if not key.startswith('terrain_'):continue
        tile=key[8:]
        e,n=[int(s)*1000 for s in tile.split('_')]
        size=struct.unpack_from('<I',dict(tex)[mat['tex']['txDiffuse']],16)[0]
        N=1024 if size>=2048 else 512
        transform=from_origin(e,n+1000,1000/N,1000/N)
        bounds=sh.box(e,n,e+1000,n+1000)
        def raster(gs):
            if not len(gs):return np.zeros((N,N),bool)
            return rf.rasterize([(g,1) for g in gs],out_shape=(N,N),transform=transform,dtype='uint8').astype(bool)
        def group(*keys):
            return raster([g for key in keys for g in cover.get(key,[]) if g.intersects(bounds)])
        road=raster(polys[roads.query(bounds)])
        dist=np.maximum(0,ndi.distance_transform_edt(~road).astype('f4')*(1000/N)-.38*(1000/N)) if road.any() else np.full((N,N),100.,'f4')
        forest=group('AX_Wald','AX_Gehoelz')
        meadow=group('meadow')
        field=group('field')
        city=group('AX_Ortslage')
        water=group('AX_StehendesGewaesser','AX_Fliessgewaesser')
        tx=mat['tex']['txDiffuse']
        im=Image.open(io.BytesIO(dict(tex)[tx])).convert('RGB')
        rgb=np.asarray(im.resize((N,N),Image.Resampling.BILINEAR),dtype='f4')
        r,g,b=rgb.transpose(2,0,1)
        green=ndi.gaussian_filter(np.clip((g-np.maximum(r,b)+3)/13,0,1),.85)
        z=np.load(dgm/(tile+'.npy')).astype('f4')
        assert z.shape==(1000,1000)
        sy,sx=np.gradient(ndi.gaussian_filter(z,1))
        slope=np.asarray(Image.fromarray(np.hypot(sx,sy)).resize((N,N),Image.Resampling.BILINEAR))
        wald=bool(forest.mean()>.28 or (slope>.42).mean()>.035)
        stadt=bool(city.mean()>.22)
        biome='A' if wald else 'C' if stadt else 'B'
        rng=np.random.default_rng(e*17+n)
        def noise(sz):
            return np.asarray(Image.fromarray(rng.normal(size=(sz,sz)).astype('f4')).resize((N,N),Image.Resampling.BICUBIC))
        # Unregelmäßige schmale Bankette entlang der wirklichen Fahrbahnkanten.
        noise1=noise(320)
        shoulder=np.clip((1.26+.26*noise1+.17*noise(88)-dist)/.85,0,1)
        soft=np.clip((dist-1.0)/2.75,0,1)
        natural=(forest|meadow)&~water
        grass=np.where(natural,np.maximum(.62,green),green).astype('f4')
        grass[field]=0
        grass[water]=0
        grass*=np.clip((dist-.75)/.8,0,1)
        grass*=1-shoulder
        woody=np.where(forest,soft*.94,.0).astype('f4')
        # R = Gras, G = Waldboden, B = Erde, A = Gestein oder befestigte Fläche.
        mineral=np.where(city,1-green,.18*(1-green))
        mineral=np.maximum(mineral,shoulder)
        if wald:
            mineral=np.maximum(np.clip((slope-.47+.045*noise1)/.42,0,1)*(~city),.2*shoulder)
        mineral=np.where(field|water,0,mineral).astype('f4')
        # Ackerboden und befestigte Flächen bleiben pflanzenfrei. Natürliche
        # Säume außerhalb der Orte auch auf verschatteten Luftbildstellen.
        strip=(dist>1.)&(dist<3.6)&~(field|water|city)
        grass[strip]=np.maximum(grass[strip],.79*(1-shoulder[strip]))
        mineral[strip]*=.4
        if wald:woody[strip]*=.6
        earth=np.maximum(.0,1-grass)
        m=np.stack([grass*(1-woody),grass*woody,earth,np.zeros_like(earth)],axis=2)
        m*=1-mineral[:,:,None]
        m[:,:,3]=mineral
        # Kein Luftbildanteil im Waldkern, auch nicht zur Auswahl der
        # Detailmaterialien. Kleine Lichtungen und Säume aus zusammenhängenden
        # Bodentypen statt Kronentextur. Felsschwellen folgen dem DGM.
        blend=timber(cover,e,n,water,field,city)
        core=forest&~(water|field)
        assert np.all(blend[core]==1)
        if blend.any():
            coarse=ground_noise(e,n,30)
            patch=ground_noise(e,n,126)
            speck=ground_noise(e,n,508)
            moss=np.clip(.14+.24*coarse+.16*patch+.085*speck,0,.58)
            stone=np.clip((slope-.41+.09*patch+.04*speck)/.4,0,.8) if wald else np.zeros_like(slope)
            bare=np.clip(.12+.14*patch+.09*speck+.5*shoulder,.03,.77)
            margin=np.clip((3.45-dist+.35*patch)/1.8,0,1)*np.clip((dist-.36)/1.1,0,1)
            moss=np.maximum(moss,.58*margin)
            stone=np.maximum(stone,shoulder*(.64 if wald else .28))
            woodland=np.stack([(1-bare)*moss,(1-bare)*(1-moss),bare,np.zeros_like(bare)],axis=2)
            woodland*=1-stone[:,:,None]
            woodland[:,:,3]=stone
            m=m*(1-blend[:,:,None])+woodland*blend[:,:,None]
            # Helligkeit bewusst ohne simulierte Baumkronenschatten. Die
            # Beleuchtung stammt im Spiel von Wetter, Sonne und Umgebung.
            palette=np.array([[87,101,63],[97,81,58],[112,96,75],[132,128,119]],dtype='f4')
            floor=woodland@palette
            floor*=1+(.135*coarse+.12*patch+.105*speck)[:,:,None]
            assert sum(a['tex'].get('txDiffuse')==tx for a in mats)==1
            changed[tx]=forest_color(dict(tex)[tx],blend,floor)
        for j in range(4):m[:,:,j]=ndi.gaussian_filter(m[:,:,j],.68)
        assert np.isfinite(m).all() and np.max(np.abs(m.sum(axis=2)-1))<.0001
        mask='hd12_'+tile+'_mask.dds'
        names=['grass','forest','dirt','rock' if wald else 'concrete' if stadt else 'gravel']
        added[mask]=dds(m*255,True)
        for t in names:
            for suf in ['.dds','_nm.dds']:
                f='hd12_'+t+suf
                if f not in added:added[f]=(OUT/f).read_bytes()
        table[key]=encode_mat(key,tx,names,mask)
        report.append(dict(tile=tile,res=N,biome=biome,materials=names,weights=m.mean((0,1),dtype=float).round(4).tolist(),
                           forest_m2=round(core.mean()*1e6),meadow_m2=round(meadow.mean()*1e6),verge_m2=round(((shoulder>.3)&~road&~field&~water).mean()*1e6)))
    assert len(report)==4
    extra=b''.join(ui(1)+string(s)+ui(len(b))+b for s,b in added.items())
    embedded=b''.join(ui(1)+string(s)+ui(len(b))+changed.get(s,b) for s,b in tex)
    assert len(embedded)==offset-14
    result=raw[:10]+ui(cnt+len(added))+embedded+extra+ui(len(table))+b''.join(table.values())+raw[tail:]
    out=OUT/file
    out.write_bytes(result)
    assert tables(result)[3]+len(raw)-tail==len(result)
    assert result[tables(result)[3]:]==raw[tail:]
    return dict(name=file,old=digest(raw),new=digest(result),added=len(result)-len(raw),tiles=report)


def one(f):
    import traceback
    meta=OUT/(f+'.json')
    try:
        if meta.exists():
            row=json.loads(meta.read_text())
            if row['old']==json.loads(Path('basis.json').read_text())[f] and digest((OUT/f).read_bytes())==row['new']:return row
        row=build(f)
        assert row['old']==json.loads(Path('basis.json').read_text())[f]
        meta.write_text(json.dumps(row))
        return row
    except Exception:
        print(f,traceback.format_exc(),flush=True)
        return None

if __name__=='__main__':
    import time
    start=time.monotonic()
    files=json.loads(Path('basis.json').read_text())
    OUT.mkdir(exist_ok=True)
    layers()
    print('Start',len(files),time.strftime('%H:%M:%S'),flush=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        result=[]
        for i,row in enumerate(pool.map(one,files)):
            result.append(row)
            if not i%5 or i+1==len(files):print(i+1,len(files),round(time.monotonic()-start,1),'s',result.count(None),'Fehler',flush=True)
    assert all(result)
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2))

