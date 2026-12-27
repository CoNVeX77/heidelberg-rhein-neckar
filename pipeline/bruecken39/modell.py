"""ausbau.pkl -> track/bruecken.kn5 mit eigenen Texturen"""
import sys,pickle;sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
import numpy as np;from PIL import Image
import textures;from kn5 import KN5
H=Path(__file__).resolve().parent
import re;build_uv=float(re.search(r"(?m)^ROAD_UV *= *([\d.]+)",(H.parent/"build.py").read_text(encoding="utf8"))[1])
def rausch(h,w,sk,seed):
    r=np.random.default_rng(seed);o=np.zeros((h,w))
    for amp,z in sk:
        g=r.normal(size=(z,z));f=np.zeros((h,w));y=np.arange(h)*z/h;x=np.arange(w)*z/w;a=y.astype(int);b=x.astype(int);u=(y-a)[:,None];v=(x-b)[None];u=u*u*(3-2*u);v=v*v*(3-2*v);A=lambda i,j:g[(a+i)%z][:,(b+j)%z]
        o+=amp*((A(0,0)*(1-v)+A(0,1)*v)*(1-u)+(A(1,0)*(1-v)+A(1,1)*v)*u)
    return o
def rgb(v,ton):return textures.dds_bc1(Image.fromarray(np.clip(v[...,None]*np.array(ton),0,255).astype(np.uint8)))
def beton():
    h,w=512,1024;v=146+rausch(h,w,[(5,4),(4,16),(3,64),(3,256)],1);x=np.arange(w);y=np.arange(h)
    for a in range(4):v[:,a*256:(a+1)*256]+=(-4,3,-1,4)[a]
    for a in range(0,w,256):v[:,a:a+3]-=26;v[:,a+3:a+5]+=9          # Tafelfugen alle 1 m
    v[0:3]-=26;v[3:5]+=9
    r=np.random.default_rng(5)
    for _ in range(46):
        a=int(r.integers(0,w));b=int(r.integers(3,16));l=int(r.integers(90,430));k=np.exp(-((np.arange(-b*2,b*2)/b)**2));z=np.linspace(1,0,l)[:,None]*k*r.uniform(5,17);v[:l,(a+np.arange(-b*2,b*2))%w]-=z     # Laufspuren
    for cx in range(64,w,128):
        for cy in(128,384):yy,xx=np.ogrid[-5:6,-5:6];v[cy-5:cy+6,cx-5:cx+6]-=34*((xx**2+yy**2)<=17)
    return rgb(v,(1,.985,.945))
def gesims():
    v=161+rausch(256,512,[(4,4),(4,32),(4,128)],2);v[:,0:2]-=34;v[:,256:258]-=20;v[-26:]-=np.linspace(0,18,26)[:,None];return rgb(v,(1,.99,.96))
def unten():
    v=112+rausch(512,512,[(6,4),(4,32),(4,128)],3)
    for a in range(0,512,32):v[a:a+2]-=9
    v[:,0:2]-=12;return rgb(v,(1,.985,.95))
def stahl():return rgb(128+rausch(64,64,[(5,8),(4,32)],4),(.97,1,1.02))
def fuge():
    v=62+rausch(64,256,[(5,16),(5,64)],6);v[4:14]=138;v[-14:-4]=138;v[28:36]=30;return rgb(v,(1,.99,.97))
MAT=dict(bk_beton=(beton,.03,10.,1400.),bk_gesims=(gesims,.04,12.,1400.),bk_unten=(unten,.0,1.,900.),bk_stahl=(stahl,.35,40.,320.),bk_fuge=(fuge,.15,20.,220.))
def materialien(k):
    for n,(f,sp,ex,_) in MAT.items():
        k.add_texture(n+".dds",f());a=.36 if n=="bk_unten" else .43
        k.add_material(n,"ksPerPixel",{"ksAmbient":a,"ksDiffuse":a,"ksSpecular":sp,"ksSpecularEXP":ex,"ksEmissive":(0.,0.,0.),"ksAlphaRef":0.},{"txDiffuse":n+".dds"})
def anheben(V,_c={}):
    """Hub der Asphaltkeile an den Punkten V"""
    import messen as m
    if "T" not in _c:
        K=pickle.load(open(H/"keile.pkl","rb"));_c["T"]=np.concatenate([np.c_[x["V"][:,0],x["li"],x["V"][:,2]][x["T"]] for x in K])
    T=_c["T"];lo,hi=V.min(0),V.max(0);k=(T[:,:,0].max(1)>=lo[0])&(T[:,:,0].min(1)<=hi[0])&(T[:,:,2].max(1)>=lo[2])&(T[:,:,2].min(1)<=hi[2]);o=np.zeros(len(V))
    if k.any():pi,y,_=m.strahl(T[k],V[:,[0,2]].astype(float));np.maximum.at(o,pi,y)
    # Uebergangsflaechen der Regel gegen Kuppen: Dehnfugen fahren mit, wenn sie auf dem Belag darunter lagen
    if "S" not in _c:
        S=[r for r in (pickle.load(open(H/"glatt.pkl","rb")) if (H/"glatt.pkl").exists() else []) if r.get("st")=="weiter5"];_c["S"]=np.concatenate([np.c_[r["V"],r["li"]][r["T"]] for r in S]+[np.zeros((0,3,4))]).astype(float)
    S=_c["S"];k=(S[:,:,0].max(1)>=lo[0])&(S[:,:,0].min(1)<=hi[0])&(S[:,:,2].max(1)>=lo[2])&(S[:,:,2].min(1)<=hi[2])
    if k.any():
        q=V[:,[0,2]].astype(float);pi,yh,_=m.strahl(S[k][:,:,:3],q);L=S[k].copy();L[:,:,1]=S[k][:,:,3];_,li,_=m.strahl(L[:,:,:3],q);g=abs(V[pi,1]-(yh-li))<.35;np.maximum.at(o,pi[g],li[g])
    return o
def bauen(R,K,ziel):
    ig=H.parents[1]/"data/import_assets";import hd_asphalt
    k=KN5("bruecken");materialien(k);n=0
    for x in R:
        for mat,(V,N,UV,T) in x["teile"].items():
            if mat=="WAND":k.add_mesh("1WALL_bk",V,T,"bk_beton",normals=N,uv=UV,cast_shadows=False,renderable=False,group="1WALL_bk")
            else:k.add_mesh(mat,V,T,mat,normals=N,uv=UV,cast_shadows=mat not in("bk_fuge","bk_unten"),lod_out=MAT[mat][3],group=mat)
            n+=len(V)
    if K:
        k.add_texture("asphalt.dds",(ig/"asphalt.dds").read_bytes());tmp=H/"asphalt_nm.dds"
        if not tmp.exists():hd_asphalt.anwenden(ig/"asphalt_nm.dds",tmp)
        k.add_texture("asphalt_nm.dds",tmp.read_bytes())
        k.add_material("road","ksPerPixelNM",{"ksAmbient":.42,"ksDiffuse":.42,"ksSpecular":.10,"ksSpecularEXP":25.,"ksEmissive":(0.,0.,0.),"ksAlphaRef":0.},{"txDiffuse":"asphalt.dds","txNormal":"asphalt_nm.dds"})
        for x in K:
            # Texturkoordinaten mit float64: float32 wuerde bei 5469000 auf 0,5 m runden
            V=x["V"];c=V.mean(0);e,nn=block(c);D=V.astype(np.float64);UV=np.c_[D[:,0]+(476000-e*1000),(5469000-nn*1000)-D[:,2]]/build_uv;f=x["T"];cr=np.cross(V[f[:,1]]-V[f[:,0]],V[f[:,2]]-V[f[:,0]]);f=f if x.get("roh") else np.where((cr[:,1]<0)[:,None],f[:,::-1],f)
            nm="bk_schuerze" if x.get("roh") else "1ROAD_bk_keil";k.add_mesh(nm,V,f,"road",uv=UV,cast_shadows=False,lod_out=1400.,group=nm)
    k.write(ziel);import kn5_read;M=kn5_read.read(ziel)[2];assert not any(np.isnan(x["v"]).any() for x in M);print(ziel.name,len(R),"Bruecken",len(K),"Keile",round(ziel.stat().st_size/1e6,1),"MB",n,"Ecken",len(M),"Netze",flush=True)
def block(c):
    e=int((c[0]+476000)//1000);n=int((5469000-c[2])//1000);return e-(e%2==0),n-n%2
LISTE=dict(bruecken=["komplett"],bruecken_heidelberg=["heidelberg"],bruecken_autobahn=["autobahn"],bruecken_hockenheim=["hockenheim_alt","hockenheim_alt_schik","hockenheim_gp"])
if __name__=="__main__":
    import shutil;from concurrent.futures import ProcessPoolExecutor
    R=pickle.load(open(H/"ausbau.pkl","rb"));K=pickle.load(open(H/"keile.pkl","rb"));Z=H/"track";Z.mkdir(exist_ok=True);[p.unlink() for p in Z.glob("*") if p.is_file()];hd=H/"asphalt_nm.dds"
    for x in R:
        if any(mat=="bk_fuge" for mat in x["teile"]):V,N,UV,T=x["teile"]["bk_fuge"];x["teile"]["bk_fuge"]=(V+np.c_[np.zeros(len(V)),anheben(V),np.zeros(len(V))].astype(np.float32),N,UV,T)
        x["c"]=np.mean([v[0].mean(0) for v in x["teile"].values()],0) if x["teile"] else np.zeros(3)
    if not hd.exists():import hd_asphalt;hd_asphalt.anwenden(H.parents[1]/"data/import_assets/asphalt_nm.dds",hd)
    if (H/"unterwand.pkl").exists():      # Asphalt unter den aus der Fahrspur genommenen Stuetzwaenden
        K+=[dict(V=t.astype(np.float32),T=np.array([[0,1,2]]),li=np.zeros(3)) for t in pickle.load(open(H/"unterwand.pkl","rb"))["flaechen"]]
    if (H/"glatt.pkl").exists():      # Ausgleichsflaechen mit Schuerzen
        for r in pickle.load(open(H/"glatt.pkl","rb")):
            v,t=r["schuerze"];K+=[dict(V=r["V"].astype(np.float32),T=r["T"],li=r["li"])]+([dict(V=np.r_[r["V"],v].astype(np.float32),T=t,li=np.zeros(len(r["V"])+len(v)),roh=True)] if len(t) else [])
    J=[]
    for n,L in LISTE.items():
        for l in L:
            p=H/"basis"/f"models_{l}.ini";t=p.read_bytes().decode("utf8");nl="\r\n" if "\r\n" in t else "\n";B={tuple(map(int,a)) for a in re.findall(r"FILE=block_(\d+)_(\d+)\.kn5",t)};i=max(map(int,re.findall(r"\[MODEL_(\d+)\]",t)))+1
            (Z/p.name).write_bytes((t.rstrip()+nl*2+nl.join([f"[MODEL_{i}]",f"FILE={n}.kn5","POSITION=0,0,0","ROTATION=0,0,0",""])).encode("utf8"))
        J.append(([x for x in R if block(x["c"]) in B],[x for x in K if block(x["V"].mean(0)) in B],Z/f"{n}.kn5"))
    with ProcessPoolExecutor(4) as p:list(p.map(bauen,*zip(*J)))
    for p in (H/"rep").glob("*.kn5"):shutil.copyfile(p,Z/p.name)
    print("Paket",len(list(Z.iterdir())),"Dateien",round(sum(p.stat().st_size for p in Z.iterdir())/1e6),"MB")
