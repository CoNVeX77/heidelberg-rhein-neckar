"""Vermisst jede Brücke und Unterführung am fertigen Modell. Nur lesend. Aufruf: messen.py <tri> <ergebnis.json>
Brücke: stufe (Höhensprung in der Spur, m), knick (Gefälleänderung), loch (m ohne Belag), wand (m Mauer in der Spur), offen (m Rand ohne Brüstung über Abgrund),
        widerlager (Durchblick unter dem Deckende). Unterführung: licht (kleinste Höhe über der unteren Spur) und was sie begrenzt."""
import sys,os,json,pickle,collections,time;os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,shapely;from shapely.strtree import STRtree;from pathlib import Path;from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;TRI=H/next((a for a in sys.argv[1:] if a.startswith("tri")),"tri")
AC=lambda xy:np.column_stack([xy[:,0]-476000,5469000-xy[:,1]])
_C=collections.OrderedDict()
def block(b):
    if b not in _C:
        L=[np.load(f) for f in sorted(TRI.glob(f"{b[0]}_{b[1]}__*.npz"))]
        if L:
            N=[];T=[];A=[];M=[]
            for z in L:T.append(z["t"]);A.append(z["a"]);M.append(z["m"].astype(np.int32)+len(N));N+=z["n"].tolist()
            t=np.concatenate(T);_C[b]=(t,np.concatenate(A),np.concatenate(M),N,t[:,:,0].min(1),t[:,:,0].max(1),t[:,:,2].min(1),t[:,:,2].max(1))
        else:_C[b]=None
        while len(_C)>5:_C.popitem(False)
    else:_C.move_to_end(b)
    return _C[b]
def hol(x0,z0,x1,z1):
    e0,e1,n0,n1=x0+476000-40,x1+476000+40,5469000-z1-40,5469000-z0+40;f=lambda v:(lambda q:q-(q%2==0))(int(v//1000));g=lambda v:(lambda q:q-q%2)(int(v//1000))
    T=[];A=[];N=[]
    for e in range(f(e0),f(e1)+1,2):
        for n in range(g(n0),g(n1)+1,2):
            B=block((e,n))
            if B is None:continue
            t,a,m,nm,ax,bx,az,bz=B;s=np.flatnonzero((bx>=x0)&(ax<=x1)&(bz>=z0)&(az<=z1));T.append(t[s]);A.append(a[s]);N+=[nm[i] for i in m[s]]
    return (np.concatenate(T).astype(float),np.concatenate(A),np.array(N,object)) if T else (np.zeros((0,3,3)),np.zeros(0,np.uint8),np.array([],object))
def strahl(T,P,Z=2.0):
    """senkrechte Treffer: (Punktindex, Höhe, Dreieck)"""
    if not len(T) or not len(P):return np.zeros(0,int),np.zeros(0),np.zeros(0,int)
    o=P.min(0)-1;g=lambda q:np.floor((q-o)/Z).astype(int);X=T[:,:,[0,2]];lo=np.maximum(g(X.min(1)),0);hi=np.minimum(g(X.max(1)),g(P.max(0)));s=np.flatnonzero((hi>=lo).all(1))
    c=collections.defaultdict(list);pc=g(P)
    for i,q in enumerate(map(tuple,pc)):c[q].append(i)
    K=np.array(list(c));pi=[];ti=[]
    for q in range(0,len(K),64):
        kk=K[q:q+64];h=((lo[s][:,None]<=kk)&(hi[s][:,None]>=kk)).all(2);a,b=np.nonzero(h)
        for j in range(len(kk)):
            tt=s[a[b==j]];pp=c[tuple(kk[j])]
            if len(tt):pi.append(np.repeat(pp,len(tt)));ti.append(np.tile(tt,len(pp)))
    if not pi:return np.zeros(0,int),np.zeros(0),np.zeros(0,int)
    pi=np.concatenate(pi);ti=np.concatenate(ti);A,B,C=X[ti,0],X[ti,1],X[ti,2];p=P[pi];d=(B[:,1]-C[:,1])*(A[:,0]-C[:,0])+(C[:,0]-B[:,0])*(A[:,1]-C[:,1]);ok=abs(d)>1e-9;d=np.where(ok,d,1)
    u=((B[:,1]-C[:,1])*(p[:,0]-C[:,0])+(C[:,0]-B[:,0])*(p[:,1]-C[:,1]))/d;v=((C[:,1]-A[:,1])*(p[:,0]-C[:,0])+(A[:,0]-C[:,0])*(p[:,1]-C[:,1]))/d;e=1e-6;k=ok&(u>=-e)&(v>=-e)&(u+v<=1+e)
    return pi[k],(u*T[ti,0,1]+v*T[ti,1,1]+(1-u-v)*T[ti,2,1])[k],ti[k]
def dicht(xy,st):
    L=np.r_[0,np.cumsum(np.hypot(*np.diff(xy,axis=0).T))];s=np.arange(0,L[-1]+st/2,st);return s,np.column_stack([np.interp(s,L,xy[:,i]) for i in(0,1)])
def quer(q):t=np.gradient(q,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];return np.column_stack([-t[:,1],t[:,0]]),t
def lauf(P,w,N,ENDE,weit=40):
    """Achse der Brücke, an beiden Enden geradeaus verlängert -> xy, s0, s1"""
    def weiter(nid,xy,ri,art):
        o=[];L=0;akt=w["id"];pt=xy
        while L<weit:
            best=None
            for i in ENDE.get((art,nid),()):
                q=P[i]
                if q["id"]==akt or q["id"]==w["id"]:continue
                for x,n2 in((q["xy"],q["nodes"][-1]),(q["xy"][::-1],q["nodes"][0])):
                    if np.hypot(*(x[0]-pt))>.5:continue
                    d=x[1]-x[0];l=np.hypot(*d)
                    if l<1e-6:continue
                    c=d@ri/l
                    if c>.8 and(best is None or c>best[0]):best=(c,x,n2,q["id"])
            if best is None:break
            _,x,nid,akt=best;o.append(x[1:]);L+=np.hypot(*np.diff(x,axis=0).T).sum();pt=x[-1];d=x[-1]-x[-2];ri=d/np.hypot(*d)
        if not o:return np.zeros((0,2))
        o=np.vstack([xy[None]]+o);s,q=dicht(o,.5);return q[1:][s[1:]<=weit]
    x=w["prof"][1];a=weiter(w["nodes"][0],x[0],(x[0]-x[1])/np.hypot(*(x[0]-x[1])),w["art"]);b=weiter(w["nodes"][-1],x[-1],(x[-1]-x[-2])/np.hypot(*(x[-1]-x[-2])),w["art"])
    s,q=dicht(x,.5);return np.vstack([a[::-1],q,b]),len(a),len(a)+len(q)-1
def spur(pi,y,n,start,soll,i0,i1,tol=.45):
    H=[[] for _ in range(n)]
    for a,b in zip(pi,y):H[a].append(b)
    o=np.full(n,np.nan)
    for i in range(i0,i1+1):
        c=[h for h in H[i] if abs(h-soll[i-i0])<1.0]
        if c:o[i]=max(c)
    for R in(range(i1+1,n),range(i0-1,-1,-1)):
        last=o[i1] if R.step>0 else o[i0]
        if np.isnan(last):last=soll[-1] if R.step>0 else soll[0]
        g=0
        for i in R:
            c=[h for h in H[i] if abs(h-last)<tol+.05*g]
            if c:o[i]=last=max(c);g=0
            else:g+=1
            if g>12:break
    return o
def bewerte(o):
    k=np.isfinite(o);r=dict(stufe=0.,stufe_i=None,knick=0.,knick_i=None)
    d=np.diff(o);
    for i in range(3,len(d)-3):
        u=np.r_[d[i-3:i],d[i+1:i+4]]
        if np.isfinite(d[i]) and np.isfinite(u).sum()>=3:
            v=abs(d[i]-np.nanmedian(u))
            if v>r["stufe"]:r["stufe"],r["stufe_i"]=float(v),i
    for i in range(10,len(o)-10):
        if k[i-10] and k[i] and k[i+10]:
            v=abs((o[i+10]-o[i])/5-(o[i]-o[i-10])/5)
            if v>r["knick"]:r["knick"],r["knick_i"]=float(v),i
    return r
def in_spur(T,poly,yf,lo,hi):
    """Laenge (m) der Wandspuren im Korridor in lo..hi ueber der Fahrbahn"""
    L=[];ids=[]
    m=T.mean(1);yb=yf(m[:,[0,2]]);c=np.flatnonzero((T[:,:,1].max(1)>yb+lo)&(T[:,:,1].min(1)<yb+hi))
    for i in c:
        S=[];y=yb[i]+(lo+hi)/2;t=T[i]
        for a in range(3):
            p,q=t[a],t[(a+1)%3]
            if (p[1]-y)*(q[1]-y)<0:f=(y-p[1])/(q[1]-p[1]);S.append(p[[0,2]]+(q-p)[[0,2]]*f)
        if len(S)==2:L.append(shapely.LineString(S));ids.append(i)
    if not L:return 0.,[]
    g=shapely.intersection(np.array(L),poly);l=shapely.length(g);j=np.flatnonzero(l>.02)
    return float(shapely.length(shapely.union_all(g[j]))) if len(j) else 0.,[ids[i] for i in j]
def breiten(q,w,i0,i1):
    """oertliche Fahrbahnbreite je Station: hinter dem Deckende kann der naechste Weg schmaler sein"""
    b=np.full(len(q),float(w["w"]));k=np.r_[np.arange(i0),np.arange(i1+1,len(q))]
    if not len(k):return b
    if "baum" not in G:G["bl"]=[i for i,u in enumerate(G["wege"]) if u["art"]=="strasse" and len(u["xy"])>1];G["baum"]=STRtree([shapely.LineString(G["wege"][i]["xy"]) for i in G["bl"]])
    p=shapely.points(q[k]);a,j=G["baum"].query(p,"dwithin",.35)
    for x,y in zip(a,j):
        u=G["wege"][G["bl"][y]]
        if u["id"]!=w["id"]:b[k[x]]=min(b[k[x]],float(u["w"]))
    o=b.copy()
    for d in range(1,7):o[d:]=np.minimum(o[d:],b[:-d]);o[:-d]=np.minimum(o[:-d],b[d:])
    return o
def bruecke(w):
    N=G["wege"];q,i0,i1=lauf(N,w,None,G["ende"]);P=AC(q);nr,ta=quer(P);P=P+ta*.17;b=w["w"];bl=breiten(q,w,i0,i1)   # nie genau auf einer Fuge messen
    s,_,z,zg=w["prof"];soll=np.interp(np.arange(i1-i0+1)*.5,s,z)-100
    T,A,NM=hol(*(P.min(0)-b/2-6),*(P.max(0)+b/2+6));r=dict(id=w["id"],art=w["art"],hw=w["hw"] or w["kind"],name=w["name"] or w["ref"] or "",w=round(float(b),1),l=round(float(s[-1]),1),e=round(float(q[(i0+i1)//2][0])),n=round(float(q[(i0+i1)//2][1])),hoch=round(float((z-zg).max()),1),deck=bool(w.get("deck")),flush=bool(G["flush"].get(w["id"])))
    stra=w["art"]=="strasse";bel=(A==1)|((A==11));bel=bel if stra else bel|(A==6)|(A==4)|(A==3)
    OF=(-.3,0.,.3) if stra else (0.,);R=[];O=[]
    for of in OF:
        pi,y,_=strahl(T[bel],P+nr*(of*bl)[:,None]);o=spur(pi,y,len(P),None,soll,i0,i1);O.append(o);x=bewerte(o);x["loch"]=float(np.isnan(o[max(0,i0-20):i1+21]).sum()*.5);R.append(x)
    j=max(range(len(R)),key=lambda i:R[i]["stufe"]);k=max(range(len(R)),key=lambda i:R[i]["knick"])
    def ort(i):return None if i is None else [round(float(q[i][0]),1),round(float(q[i][1]),1),round((i-i0)*.5,1)]
    r.update(stufe=round(R[j]["stufe"],3),stufe_o=ort(R[j]["stufe_i"]),knick=round(R[k]["knick"],3),knick_o=ort(R[k]["knick_i"]),loch=max(x["loch"] for x in R))
    m=O[len(O)//2];yy=np.where(np.isfinite(m),m,np.interp(np.arange(len(m)),np.arange(i0,i1+1),soll))
    from scipy.spatial import cKDTree
    kd=cKDTree(P);yf=lambda p:yy[kd.query(p)[1]]
    W=np.isin(A,(2,12))
    if stra:
        ka=max(0,i0-30);ko=shapely.union_all([shapely.LineString(P[a:a+3]).buffer(.36*bl[a:a+3].min(),cap_style="flat") for a in range(ka,min(i1+31,len(P))-2,2)]);l,ids=in_spur(T[W],ko,yf,.3,1.1);r["wand"]=round(l,2)
        if l>.3:
            c=T[W][ids].mean(1);ii=kd.query(c[:,[0,2]])[1];r["wand_o"]=ort(int(np.median(ii)));r["wand_was"]=collections.Counter(NM[W][ids]).most_common(2)
    if not r["deck"]:
        off=[];st=np.arange(i0,i1+1,4);S=np.isin(A%10,(1,3,4,5))
        for sg in(-1,1):
            ed=P[st]+nr[st]*sg*(b/2+.3);au=P[st]+nr[st]*sg*(b/2+2.2);pi,y,_=strahl(T[S],au);yo=yy[st];t=np.full(len(st),-99.);np.maximum.at(t,pi,np.where(y<yo[pi]+.6,y,-99))
            for a in np.flatnonzero(t<yo-1.5):
                seg=shapely.LineString([P[st[a]]+nr[st[a]]*sg*b*.3,P[st[a]]+nr[st[a]]*sg*(b/2+2.4)]).buffer(.15);V=T[W|np.isin(A,(4,))];mm=(V[:,:,0].min(1)<seg.bounds[2])&(V[:,:,0].max(1)>seg.bounds[0])&(V[:,:,2].min(1)<seg.bounds[3])&(V[:,:,2].max(1)>seg.bounds[1])
                if in_spur(V[mm],seg,lambda p,y=yo[a]:np.full(len(p),y),.3,.7)[0]<.05:off.append(int(st[a]))
        r["offen"]=round(len(off)*2.0,1)
        if off:r["offen_o"]=ort(off[len(off)//2])
        wl=[]
        for ie,d in((i0,1),(i1,-1)):
            c=P[ie];tt=ta[ie]*d;V=T[A<10];Nn=NM[A<10];rel=V[:,:,[0,2]]-c;sx=rel@tt;qx=rel@np.array([-tt[1],tt[0]]);mm=(qx.min(1)<=0)&(qx.max(1)>0)&(sx.max(1)>-8)&(sx.min(1)<6);D=soll[0] if d>0 else soll[-1];SE=[]
            for a in np.flatnonzero(mm):
                h=[]
                for u in range(3):
                    v=(u+1)%3;qa,qb=qx[a,u],qx[a,v]
                    if (qa<=0)!=(qb<=0):f=qa/(qa-qb);h.append((sx[a,u]+f*(sx[a,v]-sx[a,u]),V[a,u,1]+f*(V[a,v,1]-V[a,u,1])))
                if len(h)==2:n=np.cross(V[a,1]-V[a,0],V[a,2]-V[a,0]);SE.append((*h[0],*h[1],(n[[0,2]]@tt)>0))
            if not SE:continue
            SE=np.array(SE,float)
            def tief(x):
                k=(np.minimum(SE[:,0],SE[:,2])<=x)&(np.maximum(SE[:,0],SE[:,2])>x);f=(x-SE[k,0])/np.where(abs(SE[k,2]-SE[k,0])<1e-9,1,SE[k,2]-SE[k,0]);y=SE[k,1]+f*(SE[k,3]-SE[k,1]);y=y[y<D-1.2];return y.max() if len(y) else None
            bo=tief(4.)
            if bo is None or D-bo<2.2:continue
            leer=0
            for y in np.arange(bo+.3,D-1.3,.25):
                k=(np.minimum(SE[:,1],SE[:,3])<=y)&(np.maximum(SE[:,1],SE[:,3])>y);f=(y-SE[k,1])/np.where(abs(SE[k,3]-SE[k,1])<1e-9,1,SE[k,3]-SE[k,1]);x=SE[k,0]+f*(SE[k,2]-SE[k,0]);g=(x<4)&(x>-8)&(SE[k,4]>0)
                leer+=not g.any()
            if leer:wl.append([round(leer*.25,2),*ort(ie)])
        r["widerlager"]=wl
    return r
def unten(a):
    """Spur unter Bruecke/Tunnel: a=(Weg, Abschnitt xy, Name oben)"""
    w,q,ob=a;s,q=dicht(q,.5)
    if len(q)<3:return None
    P=AC(q);nr,ta=quer(P);P=P+ta*.17;b=w["w"];x,z=w["rprof"] if w.get("rprof") is not None else (None,None)
    if x is None:return None
    from scipy.spatial import cKDTree
    x,z=np.asarray(x),np.asarray(z);L=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];ls=shapely.LineString(x);sp=shapely.line_locate_point(ls,shapely.points(q));soll=np.interp(sp,L,z)-100
    T,A,NM=hol(*(P.min(0)-b),*(P.max(0)+b));o=dict(id=w["id"],hw=w["hw"],name=w["name"] or w["ref"] or "",oben=ob,tunnel=bool(w["tunnel"]),l=round(float(s[-1]),1),w=round(float(b),1),e=round(float(q[len(q)//2][0])),n=round(float(q[len(q)//2][1])));mi=99;was="";wo=None;lo=0;ter=0;St=[]
    for of in(-.36*b,0.,.36*b):
        PP=P+nr*of;pi,y,ti=strahl(T,PP);bel=A[ti]%10==1;yr=np.full(len(P),np.nan)
        for i in range(len(P)):
            c=y[(pi==i)&bel];c=c[abs(c-soll[i])<.9]
            if len(c):yr[i]=c[np.argmin(abs(c-soll[i]))]
        lo=max(lo,float(np.isnan(yr).sum()*.5));yb=np.where(np.isfinite(yr),yr,soll);d=y-yb[pi];g=(A[ti]%10==3)&(d>.03)&(d<3.5);ter=max(ter,len(set(pi[g]))*.5);St.append(bewerte(yr)["stufe"])
        g=(d>.4)&(d<30)
        if g.any():
            k=np.flatnonzero(g)[np.argmin(d[g])]
            if d[k]<mi:mi=float(d[k]);was=str(NM[ti[k]]);wo=[round(float(v),1) for v in(PP[pi[k]][0]+476000,5469000-PP[pi[k]][1])]
    yy=soll;kd=cKDTree(P);l,ids=in_spur(T[np.isin(A,(2,12))],shapely.LineString(P).buffer(.4*b,cap_style="flat"),lambda p:yy[kd.query(p)[1]],.3,1.1)
    o.update(licht=round(mi,2),was=was,wo=wo,loch=lo,gelaende=ter,stufe=round(max(St),3),wand=round(l,2));
    if l>.3:o["wand_was"]=collections.Counter(NM[np.isin(A,(2,12))][ids]).most_common(2)
    return o
G=None
def lad(roh=False):  # roh: Bestand ohne Senken und neue Profile
    global G
    d=pickle.load(open(H/"netz.pkl","rb"));W=d["wege"];E=collections.defaultdict(list)
    for i,w in enumerate(W):
        for n in{w["nodes"][0],w["nodes"][-1]}:E[w["art"],n].append(i)
    G=dict(wege=W,ende=E,flush=d["flush"])
    alt=TRI.name in("tri_live","tri_alt")      # Bestand vor diesem Paket vermessen
    if TRI.name=="tri_alt":return
    from scipy.spatial import cKDTree
    if not roh and not alt and (H/"profil.pkl").exists():
        for f in pickle.load(open(H/"profil.pkl","rb")):
            t=cKDTree(f["X"]);lo=f["X"].min(0)-2;hi=f["X"].max(0)+2
            for w in W:
                if w["art"]!="strasse":continue
                for k,(a,b) in(("prof",(1,2)),("rprof",(0,1))):
                    r=w.get(k)
                    if r is None:continue
                    x=AC(np.asarray(r[a],float))
                    if (x.max(0)<lo).any() or (x.min(0)>hi).any():continue
                    dd,j=t.query(x);z=np.asarray(r[b],float).copy();g=(dd<.45)&(abs(z-100-f["z"][j])<.35)
                    if g.any():z+=np.where(g,(f["t"]-f["z"])[j],0);r=list(r);r[b]=z;w[k]=tuple(r)
    sf=H/"senke_alt.pkl" if alt else H/"senke.pkl"
    if not roh and sf.exists():      # abgesenkte Unterfuehrungen: Strassenprofile auf die neue Hoehe
        for f in pickle.load(open(sf,"rb")):
            t=cKDTree(f["X"])
            for w in W:
                if w["art"]=="strasse" and w["id"] in f["ids"] and w.get("rprof") is not None:
                    r=w["rprof"];dd,j=t.query(AC(np.asarray(r[0],float)));z=np.asarray(r[1],float).copy();z-=np.where(dd<.8,(f["z"]-f["t"])[j],0);w["rprof"]=(r[0],z)+tuple(r[2:])
def job(a):
    o=[]
    for k,x in a:
        try:y=bruecke(G["wege"][x]) if k=="b" else unten((G["wege"][x[0]],x[1],x[2]))
        except Exception as ex:
            import traceback;y=dict(fehler=repr(ex)[:160],tb=traceback.format_exc()[-300:],id=str(x)[:40])
        if y:o.append((k,y))
    return o
if __name__=="__main__":
    t0=time.time();lad();W=G["wege"];B=[i for i,w in enumerate(W) if w["bridge"] and len(w["prof"][0])>=2];J=[("b",i) for i in B]
    S=[i for i,w in enumerate(W) if w["art"]=="strasse" and not w["bridge"] and len(w["xy"])>1];t=STRtree([shapely.LineString(W[i]["xy"]) for i in S])
    unt=collections.defaultdict(list)
    for i in B:
        w=W[i];p=shapely.LineString(w["prof"][1]).buffer(w["w"]/2+1,cap_style="flat");en={w["nodes"][0],w["nodes"][-1]}
        for j in t.query(p,"intersects"):
            u=W[S[j]]
            if en&{*u["nodes"]}:continue
            g=t.geometries[j].intersection(p);z=np.interp(shapely.line_locate_point(shapely.LineString(w["prof"][1]),g.centroid),w["prof"][0],w["prof"][2]);rp=u.get("rprof")
            if rp is None:continue
            zr=rp[1][np.argmin(np.hypot(*(np.asarray(rp[0])-[g.centroid.x,g.centroid.y]).T))]
            if z-zr<1.2:continue
            unt[S[j]].append((g,w["name"] or w["ref"] or w["kind"] or w["hw"]))
    for i,L in unt.items():
        for g,n in L:
            for h in getattr(g,"geoms",[g]):
                if h.geom_type=="LineString" and h.length>1:J.append(("u",(i,np.asarray(h.coords),n)))
    for i in S:
        if W[i]["tunnel"]:J.append(("u",(i,np.asarray(W[i]["xy"]),"Tunnel")))
    VOR=next((a[4:] for a in sys.argv if a.startswith("vor=")),None)      # Zwischenmessung: nur Bruecken nahe den neuen Ausgleichsflaechen, Rest aus VOR
    if VOR:
        import pickle;from scipy.spatial import cKDTree
        ST=next(a[3:] for a in sys.argv if a.startswith("st="));c=np.vstack([r["V"][:,[0,2]] for r in pickle.load(open(H/"glatt.pkl","rb")) if r["st"]==ST]);t=cKDTree(c);J=[a for a in J if a[0]=="b" and W[a[1]]["art"]=="strasse" and t.query(AC(np.asarray(W[a[1]]["prof"][1])))[0].min()<45]
    wo=lambda a:(lambda p:(int(p[0]//2000),int(p[1]//2000)))((W[a[1]]["xy"] if a[0]=="b" else a[1][1]).mean(0));C=collections.defaultdict(list)
    for a in J:C[wo(a)].append(a)
    L=[c[i:i+12] for c in C.values() for i in range(0,len(c),12)];print("Brücken",len(B),"Unterführungen",len(J)-len(B),"Pakete",len(L),round(time.time()-t0),"s",flush=True)
    with ProcessPoolExecutor(12) as p:R=[x for r in p.map(job,L) for x in r]
    if VOR:
        al=json.load(open(H/VOR));ne={(x["art"],x["id"]):x for k,x in R};R=[("b",ne.get((x["art"],x["id"]),x)) for x in al["b"]]+[("u",x) for x in al["u"]]
    json.dump(dict(b=[x for k,x in R if k=="b"],u=[x for k,x in R if k=="u"]),open(H/sys.argv[2],"w"),ensure_ascii=False)
    F=[x for _,x in R if "fehler" in x];print("fertig",len(R),"Fehler",len(F),F[:2],round(time.time()-t0),"s")
