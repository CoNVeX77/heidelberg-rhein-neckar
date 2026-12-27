"""Zusatzbauteile dieses Pakets, an ausbau.pkl angehaengt:
A Leitwand, wo ein breites Deck in ein schmaleres uebergeht (sonst steht dessen Bruestung stumpf in der Spur und die breite Deckkante ist offen)
B Stuetzmauer mit Bruestung neben angehobenen Zufahrten (Profile mit mauer=True)"""
import messen as m,numpy as np,pickle,collections,shapely,json
from ausbau import Teile,O0
from scipy.spatial import cKDTree
import hoehen
TRENN=(("F1",24389115,360016065,((460707.64,5482099.45,-3.52),(460708.40,5482097.67,-3.65),(460710.33,5482094.64,-3.87),(460713.05,5482091.97,-4.20),(460715.91,5482089.41,-4.49),(460718.90,5482087.04,-4.65),(460722.06,5482084.85,-4.90),(460726.97,5482081.63,-4.90),(460730.30,5482079.44,-4.93),(460733.67,5482077.21,-4.98))),
("F2",24377457,359948072,((460571.66,5482249.20,4.22),(460574.56,5482248.52,4.20),(460578.42,5482247.64,4.17),(460586.11,5482245.76,4.13),(460593.78,5482243.71,4.10),(460601.43,5482241.54,4.07),(460609.02,5482239.27,4.06),(460611.86,5482238.38,4.05))))
def spuren():
    import zipfile;z=zipfile.ZipFile(m.H/"ki/leit_ref.aip");o=[]
    for i in z.namelist():
        if i.endswith(".ai"):
            a=np.frombuffer(z.read(i),"<f4",offset=8).reshape(-1,5)[:,:3].astype(float)
            for p,q in zip(a[:-1],a[1:]):n=max(int(np.hypot(*(q-p)[[0,2]])/.5),1);o.append(p+(q-p)*np.linspace(0,1,n,endpoint=False)[:,None])
    return cKDTree(np.vstack(o)*[1,.5,1])
def rahmen(E):g=np.gradient(E,axis=0);g/=np.maximum(np.hypot(*g.T),1e-9)[:,None];return g
def bruestung(X,E,y,ou,u,unten=None):
    """Kante E (Fahrbahnseite), nach aussen ou, Hoehe y; unten: Wandfuss (sonst nur Bruestung)"""
    X.zug("bk_gesims",E,y,ou,[(-.05,.97),(-.05,1.07),(O0+.05,1.07),(O0+.05,.95)],u);X.zug("bk_beton",E,y,ou,[(0,-.05),(0,.97)],u);X.zug("bk_beton",E,y,ou,[(O0,.97),(O0,-.05 if unten is None else unten-y)],u)
    g=rahmen(E)
    for a,v in((0,-1),(-1,1)):X.stirn("bk_gesims",E[a],ou[a],g[a]*v,-.05,O0+.05,y[a]-.05 if unten is None else unten[a],y[a]+1.07)
    for a in range(len(E)-1):
        V=np.array([[E[a][0],y[a]-.3,E[a][1]],[E[a+1][0],y[a+1]-.3,E[a+1][1]],[E[a+1][0],y[a+1]+1.,E[a+1][1]],[E[a][0],y[a]+1.,E[a][1]]])
        for v in(1,-1):X.add("WAND",V,np.tile([ou[a][0]*v,0,ou[a][1]*v],(4,1)),np.zeros((4,2)),[[0,1,2],[0,2,3]])
def tiefwand(X,E,y,ou,unten):
    """Kollision einer Trennwand: beide Seiten vom Wandfuss bis 1 m ueber die obere Fahrbahn, Enden geschlossen"""
    def w(a,b,ya,yb,ua,ub,n):
        V=np.array([[a[0],ua,a[1]],[b[0],ub,b[1]],[b[0],yb+1.,b[1]],[a[0],ya+1.,a[1]]])
        for v in(1,-1):X.add("WAND",V,np.tile([n[0]*v,0,n[1]*v],(4,1)),np.zeros((4,2)),[[0,1,2],[0,2,3]])
    A=E+ou*O0
    for k in range(len(E)-1):w(E[k],E[k+1],y[k],y[k+1],unten[k],unten[k+1],ou[k]);w(A[k],A[k+1],y[k],y[k+1],unten[k],unten[k+1],ou[k])
    for k in(0,-1):t=np.array([-ou[k][1],ou[k][0]]);w(E[k],A[k],y[k],y[k],unten[k],unten[k],t)
def trennwaende():
    """C Trennwand zwischen zwei Rampen verschiedener Hoehe: Linie E/N, obere Seite innen, haengt am genannten Brueckenweg"""
    aus=json.loads((m.H/"hand.json").read_text()).get("kanten_aus",[]);o=[];KI=spuren()
    for n,i,gegen,L in TRENN:
        if n in aus:continue
        w=next(k for k,x in enumerate(m.G["wege"]) if x["id"]==i);E=m.AC(np.array([l[:2] for l in L]));y0=np.array([l[2] for l in L]);g=rahmen(E);u=next(x for x in m.G["wege"] if x["id"]==gegen);G2=m.AC(np.asarray((u["prof"][1] if u.get("prof") is not None else u["rprof"][0]),float));ou=np.c_[-g[:,1],g[:,0]];mi=len(E)//2;ou*=np.sign((G2[int(np.argmin(np.hypot(*(G2-E[mi]).T)))]-E[mi])@ou[mi]);T,A,N=m.hol(*(E.min(0)-6),*(E.max(0)+6));S=T[(A==1)|(A==11)];H=T[np.isin(A,(1,11,3))]
        y=strassenhoehe(S,E-ou*.35,y0,.45);y=np.where(np.isfinite(y),y,y0);innen=np.minimum(y,np.nan_to_num(strassenhoehe(S,E-ou*.03,y0,.9),nan=9.));mi_=strassenhoehe(S,E-ou*1.4,y0,.45);y=np.fmax(y,mi_);fu=np.minimum(y-.6,innen-.3)
        for ds in(.3,.8,1.3,1.8,2.4):
            pi,h,_=m.strahl(H,E+ou*ds);hoch=np.full(len(E),-99.)
            for a,b in zip(pi,h):
                if y[a]-2.6<b<y[a]+.4:hoch[a]=max(hoch[a],b)
            fu=np.where(hoch>-90,np.minimum(fu,hoch-.5),fu)
        u_=np.r_[0,np.cumsum(np.hypot(*np.diff(E,axis=0).T))];X=Teile();bruestung(X,E,y,ou,u_,fu)
        # Innenseite bis unter den Belag, der schon vor der Wand nach unten auslaeuft
        X.zug("bk_beton",E,y,ou,[(0,innen-y-.2),(0,-.04)],u_);X.d.pop("WAND",None);tiefwand(X,E,y,ou,fu);print("Trennwand",n,"oben",y.round(2).tolist(),"Fuss",fu.round(2).tolist(),"Spurabstand",round(float(KI.query(np.c_[E[:,0],y*.5,E[:,1]])[0].min()),2));o.append(fertig(X,i,w,len(m.G["wege"][w]["prof"][1])))
    return o
def fertig(X,i,j,n):
    o={k:(np.concatenate(d[0]).astype(np.float32),np.concatenate(d[1]).astype(np.float32),np.concatenate(d[2]).astype(np.float32),np.concatenate(d[3])) for k,d in X.d.items() if d[0]};return dict(id=i,i=j,leit=True,innen=np.zeros((2,n),bool),strasse=np.zeros((2,n),bool),spitz=np.zeros((0,4)),hebe=np.zeros((0,4)),st=collections.Counter(),teile=o) if o else None
def strassenhoehe(T,P,y,tol):
    pi,h,_=m.strahl(T,P);o=np.full(len(P),np.nan)
    for a,b in zip(pi,h):
        if abs(b-y[a])<tol and not o[a]>b:o[a]=b
    return o
def uebergaenge():
    KI=spuren();eng=[];W=m.G["wege"];TE={r["i"]:r for r in pickle.load(open(m.H/"teile.pkl","rb"))};o=[];ber=[]
    for i,w in enumerate(W):
        r=TE.get(i)
        if not(w["bridge"] and w["art"]=="strasse" and r and r["dw"]) or w["deck"]:continue
        P=m.AC(w["prof"][1]);y=w["prof"][2]-100;L=w["prof"][0][-1];X=Teile();n=0
        if L<14:continue
        for e,k in enumerate((0,-1)):
            nx=[j for j in m.G["ende"]["strasse",w["nodes"][k]] if j!=i and W[j]["bridge"] and not W[j]["deck"] and TE.get(j,{}).get("dw")]
            alle=[j for j in m.G["ende"]["strasse",w["nodes"][k]] if j!=i]
            if not nx or len(nx)!=len(alle) or len(nx)>2:continue
            a=min(14.,L*.45);s=np.linspace(-a,0,9);d=w["prof"][0]+0;st=(-s) if k==0 else L+s;C=np.column_stack([np.interp(st,d,P[:,z]) for z in(0,1)]);yy=np.interp(st,d,y);g=rahmen(C);q=np.c_[-g[:,1],g[:,0]];c=C[-1]
            # Kantenlage der Nachfolger 0..4 m hinter dem Ende, im Rahmen des Deckendes
            K=[]
            for j in nx:
                u=W[j];Q=m.AC(u["prof"][1]);dd=u["prof"][0];an=np.hypot(*(Q[0]-c))<np.hypot(*(Q[-1]-c));t=np.linspace(0,min(4.,dd[-1]),5);t=t if an else dd[-1]-t;B=np.column_stack([np.interp(t,dd,Q[:,z]) for z in(0,1)]);h=np.interp(t,dd,u["prof"][2])-100;K.append((B,h,TE[j]["dw"]/2))
            for sg in(1,-1):
                best=max(K,key=lambda z:float((z[0][-1]-c)@q[-1])*sg+z[2]);B,h,hw=best;gb=rahmen(B);qb=np.c_[-gb[:,1],gb[:,0]]*sg;R=B+qb*(hw-.07);aus=float((R[0]-c)@q[-1])*sg;br=r["dw"]/2-.07
                if br-aus<.4 or abs(h[0]-yy[-1])>.3 or gb[1]@g[-1]<.8:continue
                f=np.linspace(0,1,9);f=f*f*(3-2*f);E=np.r_[C+q*sg*(br+(aus-br)*f)[:,None],R[2:]];ye=np.r_[yy,h[2:]];d_=KI.query(np.c_[E[:,0],ye*.5,E[:,1]])[0].min()
                if d_<1.3:eng.append((w["id"],"AE"[e],round(float(d_),2)));continue
                ge=rahmen(E);ou=np.c_[-ge[:,1],ge[:,0]]*sg;bruestung(X,E,ye,ou,np.r_[0,np.cumsum(np.hypot(*np.diff(E,axis=0).T))]);n+=1;ber.append((w["id"],"AE"[e],round(br-aus,2)))
        if n:o.append(fertig(X,w["id"],i,len(P)))
    print("Leitwaende",len(ber),"entfallen wegen Verkehrsspur",eng);return o
def mauern():
    o=[]
    for f in pickle.load(open(m.H/"profil.pkl","rb")):
        if not f.get("mauer"):continue
        X=f["X"];y=f["t"];dl=f["t"]-f["z"];T,A,N=m.hol(*(X.min(0)-14),*(X.max(0)+14));S=T[(A==1)|(A==11)];G=T[np.isin(A,(3,))];g=rahmen(X);TE=Teile();n=0
        for sg in(1,-1):
            ou=np.c_[-g[:,1],g[:,0]]*sg;E=X+ou*(f["b"]/2+.12)[:,None];ja=~f["deck"]&(dl>.35)
            for ds in(.55,1.3):ja&=~np.isfinite(strassenhoehe(S,E+ou*ds,y,.9))      # daneben Fahrbahn gleicher Hoehe: keine Mauer
            k=0
            while k<len(X):
                if not ja[k]:k+=1;continue
                j=k
                while j+1<len(X) and ja[j+1]:j+=1
                if j-k>=6:
                    I=np.r_[np.arange(k,j,3),j];pi,h,_=m.strahl(G,E[I]+ou[I]*.9);u=y[I]-2.
                    for a,b in zip(pi,h):
                        if b<y[I[a]]+.3:u[a]=min(u[a],b)
                    bruestung(TE,E[I],y[I],ou[I],f["s"][I],u-.5);n+=1
                k=j+1
        print("Stuetzmauern",f["id"],f["name"],n,"Abschnitte")
        j=next(i for i,w in enumerate(m.G["wege"]) if w["id"]==f["id"]);z=fertig(TE,f["id"],j,len(m.G["wege"][j]["prof"][1]))
        if z:o.append(z)
    return o
if __name__=="__main__":
    m.lad();R=[x for x in pickle.load(open(m.H/"ausbau.pkl","rb")) if not x.get("leit")];Z=[z for z in uebergaenge()+mauern()+trennwaende() if z];pickle.dump(R+Z,open(m.H/"ausbau.pkl","wb"),protocol=4);print("angehaengt",len(Z))
