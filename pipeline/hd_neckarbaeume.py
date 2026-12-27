"""Bäume im Neckar entfernen, Wasser bei Hirschhorn anheben, Kronen-Luftbild im Nordschleifenwald durch Waldboden ersetzen.
Aufruf aus dem Projektordner: python -B <diese Datei> <Quellordner> <Zielordner> [wasser|baeume|nord ...]   (Quelle wird nie geändert)
Läuft im Kartenbau automatisch (hd_abschluss.py). Einzeln: nach jedem Neubau von trees/trees_ext/neckar_water/nordschleife_gelaende erneut
auf den fertigen Export anwenden, build_trees.py und bau_ns.py kennen die Korrektur nicht.
neckarbaeume_nachtrag.csv: Bäume auf Gelände in Höhe des Stauspiegels, auf Wehren und Brücken (nach Luftbild eingeordnet).
Bäume: Dreiecke werden an Ort und Stelle entartet (Dateigröße gleich, alles andere bytegleich)."""
import sys,struct,io,json,hashlib
import numpy as np,shapely as S
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import kn5_read as k
NACHTRAG=np.loadtxt(Path(__file__).with_name("neckarbaeume_nachtrag.csv"),delimiter=",").round(2)
HIRSCH=dict(x=(16400,17300),ymax=18.,hub=.25,voll=-8000.,null=-7850.)   # DGM-Stufe an N 5477000: Flussbett dort 0,3 m höher
RAND=2.

def hoehe(tri,q):
    pol=S.polygons(tri[:,:,[0,2]]);ok=S.area(pol)>1e-6;tri=tri[ok];a,b=S.STRtree(pol[ok]).query(S.points(q),predicate="intersects")
    A,B,C=(tri[b][:,i] for i in range(3));p=q[a];d=(B[:,2]-C[:,2])*(A[:,0]-C[:,0])+(C[:,0]-B[:,0])*(A[:,2]-C[:,2])
    u=((B[:,2]-C[:,2])*(p[:,0]-C[:,0])+(C[:,0]-B[:,0])*(p[:,1]-C[:,2]))/d;v=((C[:,2]-A[:,2])*(p[:,0]-C[:,0])+(A[:,0]-C[:,0])*(p[:,1]-C[:,2]))/d
    o=np.full(len(q),-1e9);np.maximum.at(o,a,u*A[:,1]+v*B[:,1]+(1-u-v)*C[:,1]);return o

def wasser(q,z):
    raw=bytearray(q.read_bytes());n=0
    for m in k.read(q)[2]:
        v=m["v"].copy();w=(v[:,0]>HIRSCH["x"][0])&(v[:,0]<HIRSCH["x"][1])&(v[:,2]<HIRSCH["null"])&(v[:,1]<HIRSCH["ymax"])&(v[:,2]>-8700)
        if not w.any():continue
        t=np.clip((HIRSCH["null"]-v[w,2])/(HIRSCH["null"]-HIRSCH["voll"]),0,1);v[w,1]+=HIRSCH["hub"]*t*t*(3-2*t);n+=int(w.sum())
        raw[m["vertex_offset"]:m["vertex_offset"]+v.nbytes]=v.tobytes()
    z.write_bytes(raw);print("Wasserpunkte angehoben",n)

def wasserflaeche(f):
    t=np.concatenate([m["v"][:,:3].astype(float)[m["i"]] for m in k.read(f)[2]]);p=S.polygons(t[:,:,[0,2]])
    U=S.union_all(p[S.is_valid(p)&(S.area(p)>1e-10)]);S.prepare(U);return t,U

def auswahl(m,W,U,rand=RAND):
    p=m["v"][:,:3].astype(float)[m["i"]];lo=p.min(1);hi=p.max(1);c=((lo+hi)/2)[:,[0,2]];e=(hi-lo).max(1)>.25
    i=np.flatnonzero(e&S.contains_xy(U,c[:,0],c[:,1]))
    if rand and len(i):i=i[S.distance(U.boundary,S.points(c[i]))>rand]
    if len(i):i=i[lo[i,1]<hoehe(W,c[i])]          # Fuß unter dem Wasserspiegel, Bäume auf Inseln und Dämmen bleiben
    f=np.c_[c,lo[:,1]].round(2);j=np.flatnonzero(np.isin(f[:,0],NACHTRAG[:,0]));L=set(map(tuple,NACHTRAG.tolist()))
    i=np.union1d(i,[a for a in j if tuple(f[a].tolist()) in L]).astype(int)
    return i,f[i]

def baeume(q,z,W,U):
    raw=bytearray(q.read_bytes());C=[]
    for m in k.read(q)[2]:
        i,c=auswahl(m,W,U)
        if not len(i):continue
        C.append(c);ib=m["i"].copy();ib[i]=ib[i][:,:1];o=m["vertex_offset"]+m["v"].nbytes+4;assert bytes(raw[o:o+ib.nbytes])==m["i"].tobytes();raw[o:o+ib.nbytes]=ib.tobytes()
    C=np.concatenate(C);u,n=np.unique(C,axis=0,return_counts=True);assert (n==8).all(),np.unique(n,return_counts=True)
    z.write_bytes(raw);print(q.name,"Baeume entfernt",len(u));return u

# ---- Nordschleife
def flecken(q):
    """Dreiecke (Netzname -> Maske) der Luftbildflächen, die rundum im Wald liegen und Kronen oder nur Krümel zeigen."""
    from PIL import Image;from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
    r=k.read(q);M=[m["name"] for m in r[1]];tx=dict(r[0]);aus={}
    for pre in("1GRASS_ns_","ns17_far"):
        N=[m for m in r[2] if m["name"].startswith(pre)];tr=np.concatenate([m["v"][m["i"]] for m in N]).astype(float)
        art=np.concatenate([np.full(len(m["i"]),0 if M[m["mat"]]=="ns_wald" else 2 if M[m["mat"]].startswith("ns_luft_3") else 1) for m in N]);nr=np.concatenate([np.full(len(m["i"]),m["mat"]) for m in N])
        u,iv=np.unique(tr[:,:,:3].reshape(-1,3).round(2),axis=0,return_inverse=True);iv=iv.reshape(-1,3);a=tr[:,1]-tr[:,0];b=tr[:,2]-tr[:,0];ar=np.abs(a[:,0]*b[:,2]-a[:,2]*b[:,0])/2
        L=np.flatnonzero(art==2);I=iv[L];n=len(u);c=connected_components(coo_matrix((np.ones(3*len(I)),(I[:,[0,1,2]].T.ravel(),I[:,[1,2,0]].T.ravel())),shape=(n,n)),False)[1][I[:,0]]
        rand=np.zeros(n,bool);rand[iv[art==1]]=1;ids,g=np.unique(c,return_inverse=True);A=np.bincount(g,ar[L]);G=np.bincount(g,rand[I].any(1))>0
        aus[pre]=(N,L,g,A,G,tr,ar,nr)
    N,L,g,A,G,tr,ar,nr=aus["1GRASS_ns_"];rng=np.random.default_rng(1);dk=np.zeros(len(A));ge=np.zeros(len(A))
    for x in np.unique(nr[L]):
        w=nr[L]==x;im=np.asarray(Image.open(io.BytesIO(tx[r[1][x]["tex"]["txDiffuse"]])).convert("RGB"));h=im.shape[0]
        for _ in range(16):
            b=rng.dirichlet([1,1,1],w.sum());p=(tr[L[w]][:,:,6:8]*b[:,:,None]).sum(1);f=im[(p[:,1]*h).astype(int).clip(0,h-1),(p[:,0]*h).astype(int).clip(0,h-1)].mean(1)
            np.add.at(dk,g[w],ar[L[w]]*(f<45));np.add.at(ge,g[w],ar[L[w]])
    dk/=np.maximum(ge,1e-9);ja=~G&((dk>.18)|(A<500));print("Flecken nah",ja.sum(),"ha",round(A[ja].sum()/1e4,1),"| bleiben Wiesen im Wald",(~G&~ja).sum(),"ha",round(A[~G&~ja].sum()/1e4,1))
    nah=ja[g];P=S.union_all(S.polygons(tr[L[nah]][:,:,[0,2]]).tolist());S.prepare(P)
    res={}
    def ein(N,L,w):
        o=0;s=np.zeros(sum(len(m["i"]) for m in N),bool);s[L[w]]=1
        for m in N:
            if s[o:o+len(m["i"])].any():res[m["name"]]=s[o:o+len(m["i"])]
            o+=len(m["i"])
    ein(N,L,nah);N,L,g,A,G,tr,ar,nr=aus["ns17_far"];c=tr[L][:,:,[0,2]].mean(1);w=S.contains_xy(P,c[:,0],c[:,1]);ein(N,L,w);print("Fernnetz ha",round(ar[L[w]].sum()/1e4,1));return r,res

def nord(q,z):
    import kn5_merge as km
    r,sel=flecken(q);b=q.read_bytes();M=[m["name"] for m in r[1]];wald=M.index("ns_wald")
    # Waldboden-UV wie bau_ns.py: (Ortskoordinate - Vielfaches von 300 m)/6, Ortskoordinate aus der Luftbild-UV zurückgerechnet
    # (die Nordschleife liegt in der Karte gedreht). Probe an gemeinsamen Punkten von Luftbild- und Waldnetz.
    def wuv(vb,mat):
        e,n=map(int,M[mat].split("_")[-2:]);u=vb[:,6:8].astype(float);return np.c_[1000*(u[:,0]+e-355)/6,1000*(n-5580+1-u[:,1])/6]
    D={tuple(x):y for m in r[2] if m["mat"]==wald and m["name"].startswith("1") for x,y in zip(m["v"][:,:3].round(3).tolist(),m["v"][:,6:8].tolist())};ab=[]
    for m in r[2]:
        if m["name"] in sel and m["name"].startswith("1"):
            for x,y in zip(m["v"][:,:3].round(3).tolist(),wuv(m["v"],m["mat"])):
                if tuple(x) in D:d=y-np.array(D[tuple(x)]);ab.append(np.abs(d-d.round()).max())
    ab=np.array(ab);print("UV-Probe: gemeinsame Punkte",len(ab),"Abweichung 50/99/100 %",np.percentile(ab,[50,99,100]).round(4));assert len(ab)>500 and np.percentile(ab,99)<.02
    byn={m["name"]:m for m in r[2]};o0=b.index(struct.pack("<I",1)+struct.pack("<I",len(r[3][0][0].encode()))+r[3][0][0].encode())
    neu=[0,0,0]
    def lies(o):
        s=o;cls,ln=struct.unpack_from("<II",b,o);nm=b[o+8:o+8+ln].decode();o+=8+ln;pc=o;nc=struct.unpack_from("<I",b,o)[0];o+=5
        if cls==1:
            o+=64;out=[]
            hd=o
            for _ in range(nc):
                o,x=lies(o);out+=x
            return o,[b[s:pc]+struct.pack("<I",len(out))+b[pc+4:hd]+b"".join(out)]
        assert cls==2 and nc==0;nv=struct.unpack_from("<I",b,o+3)[0];o+=7+44*nv;ni=struct.unpack_from("<I",b,o)[0];o+=4+2*ni+16+16+1;assert nm in byn
        if nm not in sel:return o,[b[s:o]]
        m=byn[nm];w=sel[nm];aus=[]
        def netz(name,ix,mat):
            us,iv=np.unique(ix,return_inverse=True);vb=m["v"][us].copy()
            if mat==wald:
                uv=wuv(vb,m["mat"]);vb[:,6:8]=uv-np.floor(uv.min(0))
            p=vb[:,:3];c=(p.min(0)+p.max(0))/2;rad=float(np.linalg.norm(p-c,axis=1).max());e=name.encode()
            if len(us)==len(m["v"]) and mat==m["mat"]:c=m["center"];rad=m["radius"]
            f=b[s+8+ln:s+8+ln+5+3];neu[0]+=1
            return struct.pack("<II",2,len(e))+e+f+struct.pack("<I",len(us))+vb.tobytes()+struct.pack("<I",ix.size)+iv.reshape(-1).astype("<u2").tobytes()+struct.pack("<I",mat)+b[o-29:o-17]+struct.pack("<4f",*c,rad)+b[o-1:o]
        if (~w).any():aus.append(netz(nm,m["i"][~w],m["mat"]))
        aus.append(netz(nm.replace("ns_luft","ns_wald_l") if nm.startswith("1") else nm+"_w",m["i"][w],wald));neu[1]+=int(w.sum());return o,aus
    e,x=lies(o0);assert e==len(b),(e,len(b));z.write_bytes(b[:o0]+x[0]);print("Dreiecke umgestellt",neu[1],"Netze neu geschrieben",neu[0],"Bytes",len(b),z.stat().st_size)

def anwenden(Q,Z,was=("wasser","baeume","nord")):
    if "wasser" in was:wasser(Q/"neckar_water.kn5",Z/"neckar_water.kn5")
    if "baeume" in was:
        W,U=wasserflaeche(Z/"neckar_water.kn5");[baeume(Q/f"{n}.kn5",Z/f"{n}.kn5",W,U) for n in("trees","trees_ext")]
    if "nord" in was:nord(Q/"nordschleife_gelaende.kn5",Z/"nordschleife_gelaende.kn5")

if __name__=="__main__":
    Q,Z=Path(sys.argv[1]),Path(sys.argv[2]);was=sys.argv[3:] or["wasser","baeume","nord"];Z.mkdir(exist_ok=True)
    anwenden(Q,Z,was)
