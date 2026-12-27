"""Baumlose Waldflächen grün: Odenwald bekommt das Luftbild mit Kronen zurück, die Nordschleife eine Kronentextur.
Aufruf aus dem Projektordner: python -B pipeline/hd_waldhaenge.py <Quellordner> <Zielordner> <Prozesse> [nord | block_E_N ...]   (Quelle wird nie geändert)
Läuft im Kartenbau automatisch (hd_abschluss.py). Einzeln: nach jedem Neubau von block_*, trees*, nordschleife_gelaende und nach Paket 12 und hd_neckarbaeume.py erneut
auf den fertigen Export anwenden. Ohne Auswahl alle Blöcke und die Nordschleife.
Odenwald: Paket 12 malt allen Wald als Waldboden, Bäume stehen aber nur bis 180 m neben Straßen. Nur dop_*.dds, gleiche Dateilänge,
Originalbilder aus build/kn5 (Stand vor Paket 12). Unter und nahe Bäumen sowie an Waldwegen bleibt der Waldboden.
Nordschleife: Dreiecke von ns_wald abseits von Bäumen und Strecke erhalten das Material ns_kronen (ns_kronen.png, 400 m Kachel,
aus DOP20 LGL Kachel 479_5471, retuschiert). Lage, Normalen und Umlauf bleiben gleich. ns_kronen steht in SOAKING_MATERIALS."""
import sys,io,json,struct,time,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent));import kn5_read as k
NAH,WEIT=9.,24.      # m zum naechsten Baum: bis NAH Waldboden, ab WEIT Kronenluftbild
WEG=(2.5,6.)         # m zum Rand eines Waldwegs
def stufen(raw):
    h=struct.unpack_from("<I",raw,12)[0];n=max(1,struct.unpack_from("<I",raw,28)[0]);o=128;L={}
    for _ in range(n):
        if h<4:break
        L[h]=o;o+=h*h//2;h//=2
    return L
def bild(raw,o,s):
    import copy
    kopf=bytearray(raw[:128]);struct.pack_into("<II",kopf,12,s,s);struct.pack_into("<I",kopf,20,s*s//2);struct.pack_into("<I",kopf,28,1)
    return np.asarray(Image.open(io.BytesIO(bytes(kopf)+raw[o:o+s*s//2])).convert("RGB")).astype("f4")
def enc(a):
    b=io.BytesIO();Image.fromarray(np.uint8(np.clip(a+.5,0,255))).save(b,format="DDS",pixel_format="DXT1");return np.frombuffer(b.getvalue()[128:],"<u8")
def gewicht(e,n,r,B):
    """1 m Raster je Kachel, 1 = Luftbild"""
    x0=e*1000-476000-40;z0=5469000-(n+1)*1000-40;q=B[(B[:,0]>=x0)&(B[:,0]<x0+1080)&(B[:,1]>=z0)&(B[:,1]<z0+1080)]
    f=np.ones((1080,1080),bool);f[(q[:,1]-z0).astype(int),(q[:,0]-x0).astype(int)]=0
    d=ndi.distance_transform_edt(f) if len(q) else np.full(f.shape,1e3)
    w=np.clip((d-NAH)/(WEIT-NAH),0,1);w=w*w*(3-2*w)
    im=Image.new("L",(1080,1080));dr=ImageDraw.Draw(im)
    for m in r[2]:
        if m["name"].startswith(("1DIRT","1ROAD")):
            t=m["v"][:,[0,2]][m["i"]]-[x0,z0];t=t[(t.max(1)>0).all(1)&(t.min(1)<1080).all(1)]
            for p in t:dr.polygon([tuple(a) for a in p.tolist()],fill=1,outline=1)
    g=np.asarray(im)==0
    if not g.all():w=w*np.clip((ndi.distance_transform_edt(g)-WEG[0])/(WEG[1]-WEG[0]),0,1)
    return w[40:1040,40:1040].astype("f4")
def textur(neu,alt,w):
    A,O=stufen(neu),stufen(alt);out=bytearray(neu);s=max(A);assert neu[84:88]==alt[84:88]==b"DXT1" and set(A)<=set(O)
    ww=np.asarray(Image.fromarray(w).resize((s,s),Image.Resampling.BILINEAR));cur=None;z=[0,0]
    while s>=4:
        o=np.frombuffer(alt,"<u8",s*s//16,O[s]);a=np.frombuffer(neu,"<u8",s*s//16,A[s])
        b=ww.reshape(s//4,4,s//4,4);mx=b.max((1,3)).ravel();mn=b.min((1,3)).ravel();an=mx>.004
        if s==max(A):an&=a!=o
        voll=an&(mn>.996);teil=an&~voll;t=np.frombuffer(out,"<u8",s*s//16,A[s]);t[voll]=o[voll]
        if teil.any():
            v=bild(neu,A[s],s)*(1-ww[:,:,None])+bild(alt,O[s],s)*ww[:,:,None];t[teil]=enc(v)[teil]
        if s==max(A):z=[int(voll.sum()),int(teil.sum())];ges=len(a)
        ww=np.asarray(Image.fromarray(ww).resize((s//2,s//2),Image.Resampling.BOX));s//=2
    return bytes(out),z[0]/ges,z[1]/ges
def block(a):
    q,z,b,o,c=a;t0=time.time();f=Path(q)/f"{b}.kn5";o=Path(o)
    if not o.exists():return dict(block=b,grund="kein Original")
    r=k.read(f);T=dict(r[0]);O=dict(k.read(o)[0]);raw=bytearray(f.read_bytes());B=np.load(Path(c)/"baeume.npy",mmap_mode="r");K={}
    x0=int(b.split("_")[1])*1000-476000;z0=5469000-(int(b.split("_")[2])+2)*1000;B=np.array(B[(B[:,0]>x0-50)&(B[:,0]<x0+2050)&(B[:,1]>z0-50)&(B[:,1]<z0+2050)])
    for n,d in T.items():
        if not n.startswith("dop_") or n not in O or d[:4]!=b"DDS " or len(d)<1000:continue
        if d==O[n]:continue
        if struct.unpack_from('<I',d,12)[0]>struct.unpack_from('<I',O[n],12)[0]:continue      # nur dop_473_5470/71 (Kirchheim, eben, Original gröber)
        e,m=map(int,n[4:-4].split("_"));neu,v,t=textur(d,O[n],gewicht(e,m,r,B))
        if neu==d:continue
        i=raw.find(d);assert i>0 and raw.find(d,i+1)<0 and len(neu)==len(d);raw[i:i+len(d)]=neu;K[n]=[round(v,4),round(t,4)]
    if K:(Path(z)/f"{b}.kn5").write_bytes(raw)
    return dict(block=b,kacheln=K,s=round(time.time()-t0,1))
KACHEL=400.;BAUM=14.;STRECKE=60.
ZIEL=(31.,41.,21.);INSEL=3000.;ZELLE=1000.
def farbe(im):
    a=np.asarray(im.convert('RGB')).astype('f4');return Image.fromarray(np.uint8(np.clip(a*(np.array(ZIEL,'f4')/a.mean((0,1))),0,255)))
def dds(im):
    b=io.BytesIO();im.save(b,format="DDS",pixel_format="DXT1");kopf=bytearray(b.getvalue()[:128]);aus=[];s=im.width;n=0
    while s>=4:
        t=io.BytesIO();im.save(t,format="DDS",pixel_format="DXT1");aus.append(t.getvalue()[128:]);n+=1;s//=2;im=im.resize((max(s,1),)*2,Image.Resampling.BOX)
    struct.pack_into("<I",kopf,8,struct.unpack_from("<I",kopf,8)[0]|0x20000);struct.pack_into("<I",kopf,28,n);struct.pack_into("<I",kopf,108,0x401008);return bytes(kopf)+b"".join(aus)
def nord(q,z,CACHE):
    r=k.read(q);b=q.read_bytes();M=[m["name"] for m in r[1]];assert "ns_kronen" not in M,"schon angewendet";wald=M.index("ns_wald");neu=len(M)
    C=np.concatenate([np.load(CACHE/"ns_baeume.npy"),np.load(CACHE/"baeume.npy")]);baum=cKDTree(C)
    st=np.concatenate([m["v"][:,[0,2]] for m in k.read(q.with_name("nordschleife_strecke.kn5"))[2]]);bahn=cKDTree(np.unique((st/4).round()*4,axis=0))
    sel={};fl={};roh=[]
    for m in r[2]:
        if m["mat"]!=wald:continue
        p=m["v"][:,[0,2]].astype(float)[m["i"]];c=p.mean(1);w=(baum.query(c)[0]>BAUM)&(bahn.query(c)[0]>STRECKE);a=p[:,1]-p[:,0];d=p[:,2]-p[:,0];ar=np.abs(a[:,0]*d[:,1]-a[:,1]*d[:,0])/2
        t=m["name"][:4];f=fl.setdefault(t,[0,0]);f[0]+=ar.sum();f[1]+=ar[w].sum()
        roh.append((m,w,ar))
    import scipy.sparse as sp;from scipy.sparse.csgraph import connected_components
    P=np.concatenate([m["v"][:,:3][m["i"][w]].reshape(-1,3) for m,w,_ in roh]);_,ix=np.unique((P*20).round().astype(np.int64),axis=0,return_inverse=True);ix=ix.reshape(-1,3);n=ix.max()+1
    g=sp.coo_matrix((np.ones(2*len(ix)),(np.r_[ix[:,0],ix[:,1]],np.r_[ix[:,1],ix[:,2]])),(n,n));_,lab=connected_components(g,directed=False);A=np.concatenate([ar[w] for _,w,ar in roh]);T_=lab[ix[:,0]];gross=np.bincount(T_,A)[T_]>=INSEL;o=0
    for m,w,ar in roh:
        c=int(w.sum());w=w.copy();w[w]=gross[o:o+c];o+=c
        if w.any():sel[m["name"]]=w
    print("Inseln entfernt",int((~gross).sum()),"Dreiecke",round(float(A[~gross].sum()/1e4),1),"ha")
    print("ha Waldboden, davon Kronen",{t:[round(v/1e4) for v in f] for t,f in fl.items()},"Netze",len(sel))
    # Kopf: eine Textur und ein Material anhaengen
    assert b[:6]==b"sc6969";v=struct.unpack_from("<I",b,6)[0];o=10+(4 if v>5 else 0);oc=o;nt=struct.unpack_from("<I",b,o)[0];o+=4
    for _ in range(nt):
        ln=struct.unpack_from("<I",b,o+4)[0];o+=8+ln;o+=4+struct.unpack_from("<I",b,o)[0]
    ot=o;nm=struct.unpack_from("<I",b,o)[0];o+=4;assert nm==neu;mb=None
    s8=lambda o:(b[o+4:o+4+struct.unpack_from("<I",b,o)[0]],o+4+struct.unpack_from("<I",b,o)[0])
    for i in range(nm):
        a=o;name,o=s8(o);n1=o;_,o=s8(o);o+=2+(4 if v>4 else 0);np_=struct.unpack_from("<I",b,o)[0];o+=4
        for _ in range(np_):_,o=s8(o);o+=4+36
        ns=struct.unpack_from("<I",b,o)[0];o+=4
        for _ in range(ns):_,o=s8(o);o+=4;_,o=s8(o)
        if i==wald:mb=b[n1:o]
    om=o;S=lambda x:struct.pack("<I",len(x))+x;assert mb.count(S(b"ns_wald.dds"))==1
    D=dds(farbe(Image.open(Path(__file__).with_name("ns_kronen.png"))));kopf=b[:oc]+struct.pack("<I",nt+1)+b[oc+4:ot]+struct.pack("<I",1)+S(b"ns_kronen.dds")+S(D)+struct.pack("<I",nm+1)+b[ot+4:om]+S(b"ns_kronen")+mb.replace(S(b"ns_wald.dds"),S(b"ns_kronen.dds"))
    byn={m["name"]:m for m in r[2]};assert len(byn)==len(r[2]);zz=[0,0];gr={}
    def lies(o):
        s=o;cls,ln=struct.unpack_from("<II",b,o);name=b[o+8:o+8+ln].decode();o+=8+ln;pc=o;nc=struct.unpack_from("<I",b,o)[0];o+=5
        if cls==1:
            assert np.allclose(np.frombuffer(b,'<f4',16,o).reshape(4,4),np.eye(4))
            hd=o+64;o=hd;out=[]
            for _ in range(nc):o,x=lies(o);out+=x
            return o,[b[s:pc]+struct.pack("<I",len(out))+b[pc+4:hd]+b"".join(out)]
        assert cls==2 and nc==0;nv=struct.unpack_from("<I",b,o+3)[0];o+=7+44*nv;ni=struct.unpack_from("<I",b,o)[0];o+=4+2*ni+33;m=byn[name]
        if name not in sel:return o,[b[s:o]]
        w=sel[name];aus=[]
        def netz(nn,ix,mat):
            us,iv=np.unique(ix,return_inverse=True);vb=m["v"][us].copy()
            if mat==neu:uv=vb[:,[0,2]].astype(float)/KACHEL;vb[:,6:8]=uv-np.floor(uv.min(0))
            p=vb[:,:3];c=(p.min(0)+p.max(0))/2;rad=float(np.linalg.norm(p-c,axis=1).max());e=nn.encode();zz[0]+=1
            return struct.pack("<II",2,len(e))+e+b[s+8+ln:s+16+ln]+struct.pack("<I",len(us))+vb.tobytes()+struct.pack("<I",ix.size)+iv.reshape(-1).astype("<u2").tobytes()+struct.pack("<I",mat)+b[o-29:o-17]+struct.pack("<4f",*c,rad)+b[o-1:o]
        if (~w).any():aus.append(netz(name,m["i"][~w],m["mat"]))
        t=m["i"][w];c=m["v"][:,[0,2]][t].mean(1)//ZELLE;zz[1]+=len(t)
        for z_ in np.unique(c,axis=0):gr.setdefault((name[:4]=="1GRA",b[s+8+ln:s+16+ln],b[o-29:o-17],b[o-1:o],*map(int,z_)),[]).append(m["v"][t[(c==z_).all(1)]].reshape(-1,m["v"].shape[1]))
        return o,aus
    e,x=lies(om);assert e==len(b) and len(x)==1;R=x[0];zus=[]
    for j,((gras,kopf8,tail,rend,_,_),V) in enumerate(sorted(gr.items(),key=lambda q:repr(q[0]))):
        V=np.concatenate(V);u,iv=np.unique(np.ascontiguousarray(V).view(f"V{V.strides[1]*V.shape[1]}").ravel(),return_inverse=True);u=u.view(V.dtype).reshape(-1,V.shape[1]).copy();assert len(u)<65536
        uv=u[:,[0,2]].astype(float)/KACHEL;u[:,6:8]=uv-np.floor(uv.min(0));p=u[:,:3];c=(p.min(0)+p.max(0))/2;e_=(("1GRASS_nskr_" if gras else "ns17_nskr_")+f"{j:03d}").encode();assert e_.decode() not in byn
        zus.append(struct.pack("<II",2,len(e_))+e_+kopf8+struct.pack("<I",len(u))+u.astype("<f4").tobytes()+struct.pack("<I",iv.size)+iv.reshape(-1).astype("<u2").tobytes()+struct.pack("<I",neu)+tail+struct.pack("<4f",*c,float(np.linalg.norm(p-c,axis=1).max()))+rend)
    ln=struct.unpack_from("<I",R,4)[0];pc=8+ln;R=R[:pc]+struct.pack("<I",struct.unpack_from("<I",R,pc)[0]+len(zus))+R[pc+4:]+b"".join(zus);print("Kronennetze",len(zus));z.write_bytes(kopf+R);print("Netze neu",zz[0],"Dreiecke Kronen",zz[1],"Netze",len(r[2]),"->",len(k.read(z)[2]),"Bytes",len(b),z.stat().st_size)
def baeume(T,CACHE):
    CACHE.mkdir(parents=True,exist_ok=True);C=[]
    for f in("trees","trees_ext"):
        for m in k.read(T/f"{f}.kn5")[2]:
            i=m["i"];i=i[~(i==i[:,:1]).all(1)]
            if not len(i):continue
            p=m["v"][:,:3].astype(float)[i[::8]] if len(i)%8==0 else m["v"][:,:3].astype(float)[i]
            C.append(((p.min(1)+p.max(1))/2)[:,[0,2]])
    C=np.unique(np.concatenate(C).round(1),axis=0);np.save(CACHE/"baeume.npy",C);D=[]
    for f in sorted(T.glob("nordschleife_*.kn5")):
        r=k.read(f)
        for m in r[2]:
            if "tree" in r[1][m["mat"]]["shader"].lower():p=m["v"][:,:3].astype(float)[m["i"]];D.append(((p.min(1)+p.max(1))/2)[:,[0,2]])
    D=np.unique(np.concatenate(D).round(1),axis=0);np.save(CACHE/"ns_baeume.npy",D);print("Bäume",len(C),"Nordschleife",len(D))
if __name__=="__main__":
    q,z,p=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]);L=sys.argv[4:] or ["nord"]+sorted(f.stem for f in q.glob("block_*.kn5"));z.mkdir(exist_ok=True,parents=True);assert q.resolve()!=z.resolve()
    CACHE=Path("build/hd_waldhaenge");baeume(q,CACHE)
    if "nord" in L:L.remove("nord");nord(q/"nordschleife_gelaende.kn5",z/"nordschleife_gelaende.kn5",CACHE)
    with ProcessPoolExecutor(p) as ex:
        for i,x in enumerate(ex.map(block,[(q,z,b,Path("build/kn5")/f"{b}.kn5",CACHE) for b in L])):print(i+1,len(L),json.dumps(x),flush=True)
