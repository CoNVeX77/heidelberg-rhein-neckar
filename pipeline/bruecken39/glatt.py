"""Ausgleichsflaechen: restliche Hoehenstufen im Fahrbahnbelag ueberziehen. Je Stellengruppe ein 0,25-m-Raster; Ueberhoehung u>=0 = gespannte Haut ueber dem Belag
(kleinste Energie |grad u + Sprunganteil|^2, u=0 ausserhalb des Auslaufradius), dadurch laeuft sie ueberall stufenlos aus.
glatt.py <tri> <messung.json> -> glatt.pkl und je Block <tri>/E_N__glatt.npz"""
import messen as m,numpy as np,json,pickle,sys,collections,warnings,shutil
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as nd
from scipy.spatial import cKDTree
DS=.25
BILD=None
BREIT=np.array(json.loads((m.H/"hand.json").read_text()).get("breit",[]),float).reshape(-1,4)
DURCH=json.loads((m.H/"hand.json").read_text()).get("glatt_durch",[])
def zuschlag(P):
    """Breite neben dem nominellen Fahrbahnrand; an den Orten in hand.json "breit" [x,z,Radius,Zuschlag] mehr (Zwickel zwischen Wegen)"""
    o=np.full(len(P),.15)
    for x,z,r,b in BREIT:o[np.hypot(P[:,0]-x,P[:,1]-z)<r]=b
    return o
def netz(CS,ok,akt,C,li,gx,gz):
    """Raster -> Dreiecksnetz mit Schuerzen"""
    sh=ok.shape
    ke=nd.binary_dilation(akt,np.ones((3,3)))&ok;Q=ke[:-1,:-1]&ke[1:,:-1]&ke[:-1,1:]&ke[1:,1:]&(akt[:-1,:-1]|akt[1:,:-1]|akt[:-1,1:]|akt[1:,1:])
    z=np.stack([C[:-1,:-1],C[1:,:-1],C[:-1,1:],C[1:,1:]]);Q&=(z.max(0)-z.min(0))<.3
    ix=np.full(sh,-1);i,j=np.nonzero(Q);u_=np.zeros(sh,bool)
    for di,dj in((0,0),(1,0),(0,1),(1,1)):u_[i+di,j+dj]=True
    ix[u_]=np.arange(u_.sum());V=np.c_[gx[u_],C[u_]+np.where(li[u_]>.003,.003,-.004),gz[u_]];Fz=np.r_[np.c_[ix[i,j],ix[i,j+1],ix[i+1,j+1]],np.c_[ix[i,j],ix[i+1,j+1],ix[i+1,j]]];l=li[u_]
    # freie Raender ueber 4 cm bekommen eine Schuerze nach unten
    ed=collections.Counter();ri={}
    for t in Fz:
        for a_,b_ in((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):ed[min(a_,b_),max(a_,b_)]+=1
    ne=[];S2=[];n0=len(V)
    for (a_,b_),k in ed.items():
        if k==1 and max(l[a_],l[b_])>.04:
            o=n0+len(ne);ne+=[[V[a_][0],V[a_][1]-l[a_]-.05,V[a_][2]],[V[b_][0],V[b_][1]-l[b_]-.05,V[b_][2]]];S2+=[[a_,b_,o+1],[a_,o+1,o],[b_,a_,o],[b_,o,o+1]]
    return dict(c=CS[0],V=V,T=Fz,li=l,schuerze=(np.array(ne).reshape(-1,3),np.array(S2,int).reshape(-1,3)),max=float(l.max()),m2=float(len(Fz)*DS*DS/2))
def eins(a):
    CS,Y0,RL,WX,WY,WB=a;warnings.simplefilter("ignore");lo=(CS-RL[:,None]-2).min(0);hi=(CS+RL[:,None]+2).max(0);nx,nz=(np.ceil((hi-lo)/DS).astype(int)+1);gx,gz=np.meshgrid(lo[0]+np.arange(nx)*DS,lo[1]+np.arange(nz)*DS,indexing="ij");P=np.c_[gx.ravel(),gz.ravel()];sh=gx.shape;T,A,N=m.hol(*(lo-2),*(hi+2));S=((A==1)|(A==11))&np.array(["bahnsteig" not in x for x in N],bool);SW=np.array(["1ROAD_sw" in x for x in N],bool)[S]
    dc=np.stack([np.hypot(*(P-c).T)-r for c,r in zip(CS,RL)]).min(0).reshape(sh)
    dw,jw=cKDTree(WX).query(P);weg=(dw<=WB[jw]/2+zuschlag(P))
    mitte_=dw<=WB[jw]*.36;pi,h,ti=m.strahl(T[S],P+[.0031,.0047]);L=[[] for _ in range(len(P))]
    for k,v,t_ in zip(pi,h,ti):
        if SW[t_] and not mitte_[k]:continue      # Gehwege nur, wo sie quer auf der Fahrbahn liegen
        if weg[k] and abs(v-WY[jw[k]])<1.6:L[k].append(v)
    H=np.full(sh,np.nan);f=H.ravel();q=collections.deque()
    for c,y in zip(CS,Y0):
        d=np.hypot(*(P-c).T)
        for k in np.argsort(d)[:60]:
            v=[v for v in L[k] if abs(v-y)<.8]
            if v and np.isnan(f[k]):f[k]=max(v);q.append(k);break
    while q:
        k=q.popleft();i,j=divmod(k,nz)
        for di,dj in((1,0),(-1,0),(0,1),(0,-1)):
            a_,b_=i+di,j+dj
            if 0<=a_<nx and 0<=b_<nz:
                z=a_*nz+b_
                if np.isnan(f[z]):
                    v=[v for v in L[z] if abs(v-f[k])<.42]
                    if v:f[z]=max(v);q.append(z)
    # Waende trennen
    sperr=np.zeros(sh,bool);W=T[np.isin(A,(2,12))];ym=np.nanmean(H)
    if not np.isfinite(ym):return None
    Ho=nd.grey_dilation(np.where(np.isfinite(H),H,-99.),footprint=np.ones((7,7)))      # hoechster Belag im Umkreis von 0,75 m: was kaum darueber ragt, ist ein Wandrest an der Stufe und trennt nichts
    for t in W[(W[:,:,1].max(1)>np.nanmin(H))&(W[:,:,1].min(1)<np.nanmax(H)+1)]:
        for a_ in range(3):
            p,q_=t[a_],t[(a_+1)%3];l=np.hypot(*(p-q_)[[0,2]])
            if l<.05:continue
            x=p+(q_-p)*np.linspace(0,1,int(l/.1)+2)[:,None];i=np.round((x[:,0]-lo[0])/DS).astype(int);j=np.round((x[:,2]-lo[1])/DS).astype(int);g=(i>=0)&(i<nx)&(j>=0)&(j<nz);i,j=i[g],j[g];g=(t[:,1].max()>H[i,j]+.3)&(t[:,1].max()>Ho[i,j]+.2)&(t[:,1].min()<H[i,j]+.6);sperr[i[g],j[g]]=True
    # hand.json "glatt_durch" [x,z,Radius]: dort trennt die neue Bruestung nicht, die Flaeche laeuft wie bisher bis unter die Wand
    for x_,z_,r_ in DURCH:sperr[np.hypot(gx-x_,gz-z_)<r_]=False
    lb,nn=nd.label(nd.binary_dilation(sperr));kl=np.flatnonzero(np.bincount(lb.ravel())*DS*DS<2.6);sperr&=~np.isin(lb,kl[kl>0])      # einzelne Pfosten nicht als Trennung
    D=np.isfinite(H);F=np.where(D,H,-99.);yy,xx=np.ogrid[-3:4,-3:4];fu=xx*xx+yy*yy<=9;G=nd.grey_erosion(nd.grey_dilation(F,footprint=fu),footprint=fu);loch=~D&(G>-50)&~sperr&weg.reshape(sh);H2=np.where(D,H,np.where(loch,G,np.nan));ok=np.isfinite(H2)&~sperr;Hh=np.where(ok,H2,np.nan)
    def sch(A_,di,dj,leer):
        V=np.full_like(A_,leer);V[max(di,0):nx+min(di,0),max(dj,0):nz+min(dj,0)]=A_[max(-di,0):nx+min(-di,0),max(-dj,0):nz+min(-dj,0)];return V
    X=[];tief=nd.binary_erosion(ok|sperr,np.ones((5,5)))
    for di,dj in((1,0),(0,1)):      # Nachbar minus Zelle; Sprunganteil = Differenz minus oertliches Gefaelle
        d=sch(Hh,di,dj,np.nan)-Hh;med=np.nanmedian(np.stack([sch(d,a_,b_,np.nan) for a_ in range(-14,15,4) for b_ in range(-14,15,4)]),0);kn=np.isfinite(d)&(abs(d)<.42);s_=np.where(kn,d-np.nan_to_num(med),0);s_[(abs(s_)<.006)|~tief]=0;X.append((di,dj,kn,s_))
    frei=ok&(dc<0);u=np.zeros(sh);NN=sum(k_.astype(float)+sch(k_.astype(float),-a_,-b_,0.) for a_,b_,k_,_ in X);NN=np.maximum(NN,1);RHS=sum(np.where(k_,s_,0)-sch(np.where(k_,s_,0),-a_,-b_,0.) for a_,b_,k_,s_ in X);kk=[(a_,b_,k_.astype(float),sch(k_.astype(float),-a_,-b_,0.)) for a_,b_,k_,_ in X];sb=(np.add.outer(np.arange(nx),np.arange(nz))%2).astype(bool);om=1.9
    for it in range(900):
        alt=u.copy()
        for rot in(sb,~sb):
            z=RHS.copy()
            for a_,b_,k1,k2 in kk:z+=k1*sch(u,a_,b_,0.)+k2*sch(u,-a_,-b_,0.)
            u=np.where(frei&rot,np.maximum(u+om*(z/NN-u),0),u)
        if it%20==19 and abs(u-alt).max()<1e-5:break
    li=np.where(ok,np.where(D,u,u+.03),0);C=np.where(ok,H2+u,-99.);akt=ok&((u>.004)|(loch&(dc<-1)))
    lb,nn=nd.label(nd.binary_dilation(akt,iterations=2));nah=np.zeros(sh,bool)
    for c in CS:nah|=(gx-c[0])**2+(gz-c[1])**2<9
    akt&=np.isin(lb,np.setdiff1d(np.unique(lb[nah]),[0]))
    if BILD is not None:BILD.append((lo,H,sperr,u,loch,akt,CS))
    if akt.sum()<4:return None
    return netz(CS,ok,akt,C,li,gx,gz)
# ---- Regel gegen Kuppen: Keile und Ausgleichsflaechen duerfen Taeler fuellen und Stufen anrampen, aber nicht ueber die glatte Verbindung der Fahrbahn davor und dahinter hinausragen
REGEL_AB=.055;REGEL_MEHR=.025
def biegehaut(o,fest,wert,dom,lam,nmax=60,schnitt=None,feder=None,ob=None):
    """Duenne biegesteife Platte mit Eigengewicht lam ueber dem Belag: kleinste Kruemmung unter h>=o, ausserhalb (fest) h=wert mit stetiger Neigung.
    Sie ueberspannt schmale Gruben eben, rampt Stufen flach an und liegt sonst auf dem Belag auf. dom: Zellen mit Fahrbahn; o=-inf: Loch; ob: Obergrenze (freier Rand, Bord), inf = keine"""
    from scipy import sparse as sp;from scipy.sparse.linalg import spsolve
    nx,nz=dom.shape;nr=np.full(dom.shape,-1);nr[dom]=np.arange(dom.sum());w=np.where(dom,wert,0.)[dom];o_=o[dom];fe=fest[dom];Z=[]
    for (a,b),g in(((1,0),1.),((0,1),1.)):
        n0,n1,n2=nr[:nx-2*a,:nz-2*b],nr[a:nx-a,b:nz-b],nr[2*a:,2*b:];k=(n0>=0)&(n1>=0)&(n2>=0)
        if schnitt is not None:s_=schnitt[0 if a else 1];k&=~(s_[:-1] | s_[1:]) if a else ~(s_[:,:-1]|s_[:,1:])
        Z.append((np.c_[n0[k],n1[k],n2[k]],np.array([1.,-2.,1.])*g))
    q=[nr[:-1,:-1],nr[1:,:-1],nr[:-1,1:],nr[1:,1:]];k=np.all([x>=0 for x in q],0)
    if schnitt is not None:s0,s1=schnitt;k&=~(s0[:,:-1]|s0[:,1:]|s1[:-1]|s1[1:])
    Z.append((np.c_[tuple(x[k] for x in q)],np.array([1.,-1.,-1.,1.])*2**.5));R=[];n=len(w)
    for I,g in Z:
        # Schablonen nur aus festen Zellen tragen nichts bei
        I=I[~fe[I].all(1)];e=np.abs((np.where(fe[I],w[I],0)*g).sum(1))*fe[I].all(1);R.append(sp.csr_matrix((np.tile(g,len(I)),(np.repeat(np.arange(len(I)),len(g)),I.ravel())),(len(I),n)))
    S=sp.vstack(R).tocsr();fr=np.flatnonzero(~fe);Sf=S[:,fr];y0=float(np.median(w[fe])) if fe.any() else 0.;rhs=-(S[:,np.flatnonzero(fe)]@(w[fe]-y0));A=(Sf.T@Sf+1e-11*sp.eye(len(fr))).tocsr();b=Sf.T@rhs-lam;of=o_[fr]-y0
    if feder is not None:fk=feder[dom][fr];A=(A+sp.diags(fk)).tocsr();b=b+fk*(w[fr]-y0)
    hat=np.isfinite(of);akt=hat.copy();best=None;gesehen=set();ot=np.full(len(fr),np.inf) if ob is None else np.maximum(ob[dom][fr]-y0,np.where(hat,of,-np.inf));zu=np.zeros(len(fr),bool)
    for it in range(nmax):
        h=np.where(zu,ot,np.where(akt,of,0.));fx=akt|zu;i=np.flatnonzero(~fx);j=np.flatnonzero(fx)
        if len(i):h[i]=spsolve(A[i][:,i].tocsc(),b[i]-A[i][:,j]@h[j])
        mu=np.where(fx,A@h-b,0.);v=hat&~fx&(h<of-3e-4);l=akt&(mu<-lam);vo=~fx&(h>ot+3e-4);lo_=zu&(mu>lam);res=float((of-h)[v].max()) if v.any() else 0.
        fz=int(l.sum()+v.sum()+vo.sum()+lo_.sum())
        if best is None or fz<best[0]:best=(fz,h.copy())
        if not fz:break
        if it>25 and l.any():l&=mu<=np.quantile(mu[l],.5)
        neu=(akt|v)&~l;zn=(zu|vo)&~lo_&~neu;key=hash(neu.tobytes()+zn.tobytes())
        if key in gesehen and it>8:l&=np.random.default_rng(it).random(len(l))<.5;neu=(akt|v)&~l
        gesehen.add(key);akt=neu;zu=zn
    r=np.where(dom,wert,np.nan);h=np.minimum(np.maximum(best[1],np.where(hat,of,-1e9)),ot)+y0;t=r[dom];t[fr]=h;r[dom]=t;return r,it,best[0]
def raster(T,N,CS,Y0,WX,WY,WB,rand):
    """Fahrbahnraster wie eins(), ohne Ausgleich: oberster zusammenhaengender Belag H, Hindernis O (an Stufen das Maximum in der Zelle), Fahrbahn ohne Belag"""
    lo,hi=rand;nx,nz=(np.ceil((hi-lo)/DS).astype(int)+1);gx,gz=np.meshgrid(lo[0]+np.arange(nx)*DS,lo[1]+np.arange(nz)*DS,indexing="ij");P=np.c_[gx.ravel(),gz.ravel()];sh=gx.shape;TT,A=T;S=((A==1)|(A==11))&np.array(["bahnsteig" not in x for x in N],bool);SW=np.array(["1ROAD_sw" in x for x in N],bool)[S];TS=TT[S]
    dw,jw=cKDTree(WX).query(P);weg=dw<=WB[jw]/2+zuschlag(P);mi=dw<=WB[jw]*.36;ii=np.flatnonzero(dw<=WB[jw]/2+4.);SW|=np.array(["1ROAD_isl" in x for x in N],bool)[S];
    # eigene Gehwege, Radwege und Borde der Brueckenmodelle (ernst_walz.kn5 und aehnliche) sind nie Fahrbahn, auch nicht in der Fahrbahnmitte
    GW=np.array(["gehweg" in x or "bahnsteig" in x for x in N],bool)[S];SW|=GW;pi,h,ti=m.strahl(TS,P[ii]+[.0031,.0047]);pi=ii[pi];L=[[] for _ in range(len(P))];geh=[[] for _ in range(len(P))]
    for k,v,t_ in zip(pi,h,ti):
        if abs(v-WY[jw[k]])<1.6:
            if not SW[t_] or (mi[k] and not GW[t_]):L[k].append(v)
            else:geh[k].append(v if GW[t_] else v-.05)
    f=np.full(len(P),np.nan);q=collections.deque()
    for c,y in zip(CS,Y0):
        d=np.hypot(*(P-c).T)
        for k in np.argsort(d)[:30]:
            v=[v for v in L[k] if abs(v-y)<.8]
            if v and np.isnan(f[k]):f[k]=max(v);q.append(k);break
    while q:
        k=q.popleft();i,j=divmod(k,nz)
        for di,dj in((1,0),(-1,0),(0,1),(0,-1)):
            a_,b_=i+di,j+dj
            if 0<=a_<nx and 0<=b_<nz:
                z=a_*nz+b_
                if np.isnan(f[z]):
                    v=[v for v in L[z] if abs(v-f[k])<.42]
                    if v:f[z]=max(v);q.append(z)
    # Zellen, auf denen ein Gehweg oder Bord ueber der Fahrbahn liegt, bekommen keine Haut (Inseln und Seitenstreifen der Bloecke erst, wenn sie mehr als 3 cm herausstehen)
    gz_=np.zeros(len(P),bool)
    for k in np.flatnonzero(np.isfinite(f)):gz_[k]=any(-.02<v-f[k]<.42 for v in geh[k])
    f[gz_]=np.nan;gz_=gz_.reshape(sh);H=f.reshape(sh);sperr=np.zeros(sh,bool);W=TT[np.isin(A,(2,12))]
    if not np.isfinite(H).any():return None
    Ho=nd.grey_dilation(np.where(np.isfinite(H),H,-99.),footprint=np.ones((7,7)))
    for t in W[(W[:,:,1].max(1)>np.nanmin(H))&(W[:,:,1].min(1)<np.nanmax(H)+1)&(W[:,:,0].max(1)>lo[0])&(W[:,:,0].min(1)<hi[0])&(W[:,:,2].max(1)>lo[1])&(W[:,:,2].min(1)<hi[1])]:
        for a_ in range(3):
            p,q_=t[a_],t[(a_+1)%3];l=np.hypot(*(p-q_)[[0,2]])
            if l<.05:continue
            x=p+(q_-p)*np.linspace(0,1,int(l/.1)+2)[:,None];i=np.round((x[:,0]-lo[0])/DS).astype(int);j=np.round((x[:,2]-lo[1])/DS).astype(int);g=(i>=0)&(i<nx)&(j>=0)&(j<nz);i,j=i[g],j[g];g=(t[:,1].max()>H[i,j]+.3)&(t[:,1].max()>Ho[i,j]+.2)&(t[:,1].min()<H[i,j]+.6);sperr[i[g],j[g]]=True
    for x_,z_,r_ in DURCH:sperr[np.hypot(gx-x_,gz-z_)<r_]=False
    lb,nn=nd.label(nd.binary_dilation(sperr));kl=np.flatnonzero(np.bincount(lb.ravel())*DS*DS<2.6);sperr&=~np.isin(lb,kl[kl>0])
    D=np.isfinite(H);F=np.where(D,H,-99.);yy,xx=np.ogrid[-3:4,-3:4];fu=xx*xx+yy*yy<=9;G=nd.grey_erosion(nd.grey_dilation(F,footprint=fu),footprint=fu);loch=~D&~gz_&(G>-50)&~sperr&weg.reshape(sh);ok=(D|loch)&~sperr;H2=np.where(D,H,np.where(loch,G,np.nan))
    # Kanten zwischen den Rasterpunkten nicht unterschreiten
    O=np.where(D,H,-np.inf);mx=H.copy().ravel();mn=mx.copy();ii=np.flatnonzero(D.ravel())
    for a_ in(-.08,0,.08):
        for b_ in(-.08,0,.08):
            pi,h,ti=m.strahl(TS[~SW],P[ii]+[a_+.0031,b_+.0047]);k=ii[pi];g=abs(h-f[k])<.42;b1=np.full(len(P),-np.inf);np.maximum.at(b1,k[g],h[g]);b1=np.where(np.isfinite(b1),b1,mx);mx=np.maximum(mx,b1);mn=np.minimum(mn,b1)
    mx=mx.reshape(sh);mn=mn.reshape(sh);O=np.where(D&(mx-mn>.018),mx,O);
    # Belag unmittelbar ausserhalb des Rasters (Gehweg, breitere Fahrbahn): oberste Flaeche nahe der Hoehe der naechsten Rasterzelle
    aus=np.full(sh,np.nan);k=np.flatnonzero((nd.binary_dilation(ok,iterations=3)&~ok).ravel());_,(e0,e1)=nd.distance_transform_edt(~D,return_indices=True);re=H[e0,e1].ravel();pi,h,_=m.strahl(TS,P[k]+[.0031,.0047]);c=k[pi];q_=abs(h-re[c])<.42;a_=np.full(len(P),-np.inf);np.maximum.at(a_,c[q_],h[q_]);aus=np.where(np.isfinite(a_),a_,np.nan).reshape(sh)
    # Gelaende bis 2 m neben dem Belag, hoechstens 70 cm unter und 10 cm ueber dem Rand
    gel=np.full(sh,np.nan);k=np.flatnonzero((nd.binary_dilation(ok,iterations=9)&~ok&~sperr&~gz_&~np.isfinite(aus)).ravel())
    if len(k) and (A==3).any():pi,h,_=m.strahl(TT[A==3],P[k]+[.0031,.0047]);c=k[pi];q_=(h-re[c]<.1)&(h-re[c]>-.7);a_=np.full(len(P),-np.inf);np.maximum.at(a_,c[q_],h[q_]);gel=np.where(np.isfinite(a_),a_,np.nan).reshape(sh)
    # Oberseite der Bruestung ueber oder dicht neben dem Deckrand: bis dorthin (und unter sie) darf die Haut reichen, sonst bleibt ein Spalt vor der Wand
    kap=np.zeros(sh,bool);TK=TT[np.array(["bk_gesims" in x or "bk_beton" in x for x in N],bool)|np.isin(A,(2,12))];k=np.flatnonzero((nd.binary_dilation(ok,iterations=3)&~ok).ravel())
    if len(k) and len(TK):pi,h,_=m.strahl(TK,P[k]+[.0031,.0047]);c=k[pi];q_=(h-re[c]>.2)&(h-re[c]<1.7);kap.ravel()[c[q_]]=True
    return lo,gx,gz,H2,O,ok,loch,dw.reshape(sh),jw.reshape(sh),sperr,aus,gel,kap
def laengskanten(Ha,ok,tx,tz,neben):
    """Nachbarzellen, zwischen denen im bisher sichtbaren Belag eine Kante laengs zur Fahrt steht (Bordkante, versetzte Fahrbahnen): sie bleibt, die Haut darf nicht daran hochgezogen werden. neben: ausserhalb der Fahrspuren zaehlen auch Stirnkanten ueber 6 cm (Ende des Bordsteins)"""
    o=[]
    for ax,q in((0,tx),(1,tz)):
        d=np.diff(np.nan_to_num(Ha),axis=ax);me=nd.median_filter(d,9);z=(abs(d-me)>.02);z&=(ok[1:]&ok[:-1]) if ax==0 else (ok[:,1:]&ok[:,:-1]);z&=(abs(q[1:] if ax==0 else q[:,1:])<.6)|((abs(d-me)>.06)&(neben[1:] if ax==0 else neben[:,1:]));o.append(z)
    return o
def absatz(F):
    """Hoehensprung zur Nachbarzelle gegen das oertliche Gefaelle, je Zelle, quer und laengs"""
    z=np.zeros(F.shape)
    for ax in(0,1):
        d=np.diff(F,axis=ax);e=np.nan_to_num(abs(d-nd.median_filter(np.nan_to_num(d),9)));e[~np.isfinite(d)|(e>1.)]=0
        if ax==0:z[:-1]=np.maximum(z[:-1],e)
        else:z[:,:-1]=np.maximum(z[:,:-1],e)
    return z
def woelbung(h,lo,gx,gz,tx,tz,b=4.):
    """h(p-b)-2h(p)+h(p+b) in Fahrtrichtung auf dem Raster"""
    f=lambda s:nd.map_coordinates(h,[(gx+tx*s-lo[0])/DS,(gz+tz*s-lo[1])/DS],order=1,mode="constant",cval=np.nan);return f(b)-2*h+f(-b)
def spurlagen(w):
    """Messpunkte wie buckel.py, zwei Spuren mehr"""
    q,i0,i1=m.lauf(m.G["wege"],w,None,m.G["ende"],weit=60);X=m.AC(q);z=np.interp(np.clip((np.arange(len(q))-i0)*.5,0,w["prof"][0][-1]),w["prof"][0],w["prof"][2])-100;t=np.gradient(X,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];return X,z,np.c_[-t[:,1],t[:,0]],float(w["w"])
OHNE=lambda N:np.array([not x.split("/")[-1].startswith("1ROAD_bk") for x in N],bool)
_P=None
def flaechen():
    """alle Keile, Ausgleichsflaechen und festen Asphaltflaechen dieses Stands"""
    global _P
    if _P is None:
        K=pickle.load(open(m.H/"keile.pkl","rb"));Gl=pickle.load(open(m.H/"glatt.pkl","rb"));U=pickle.load(open(m.H/"unterwand.pkl","rb"))["flaechen"] if (m.H/"unterwand.pkl").exists() else []
        T=[r["V"][r["T"]] for r in K+Gl];_P=dict(n=(len(K),len(Gl)),fort=set(),obj=K+Gl,T=T,b=np.array([[t[:,:,0].min(),t[:,:,2].min(),t[:,:,0].max(),t[:,:,2].max(),t[:,:,1].mean()] for t in T]),U=np.array(U,float).reshape(-1,3,3))
    return _P
def belag(lo,hi,ohne=()):
    """Dreiecke im Ausschnitt: Bestand ohne Keile, dazu die Flaechen ausser "ohne" (None: gar keine)"""
    p=flaechen();T,A,N=m.hol(*lo,*hi);k=OHNE(N);T,A,N=T[k],A[k],N[k];E=[p["U"][(p["U"][:,:,0].max(1)>lo[0])&(p["U"][:,:,0].min(1)<hi[0])&(p["U"][:,:,2].max(1)>lo[1])&(p["U"][:,:,2].min(1)<hi[1])]]
    if ohne is not None:
        b=p["b"]
        for i in np.flatnonzero((b[:,2]>lo[0])&(b[:,0]<hi[0])&(b[:,3]>lo[1])&(b[:,1]<hi[1])):
            if i not in ohne and i not in p["fort"]:t=p["T"][i];E.append(t[(t[:,:,0].max(1)>lo[0])&(t[:,:,0].min(1)<hi[0])&(t[:,:,2].max(1)>lo[1])&(t[:,:,2].min(1)<hi[1])])
    E=np.concatenate(E);return np.concatenate([T,E]),np.r_[A,np.ones(len(E),A.dtype)],np.r_[N,np.array(["bruecken/1ROAD_bk"]*len(E),object)]
def oben(T,P,z,g=1.6):
    pi,h,_=m.strahl(T,P+[.0031,.0047]);y=np.full(len(P),np.nan);k=abs(h-z[pi])<g;np.fmax.at(y,pi[k],h[k]);return y
def c4(y):
    c=np.zeros(len(y));c[8:-8]=y[:-16]-2*y[8:-8]+y[16:];c[~np.isfinite(c)]=0;return c
def kuppen_suchen(i):
    """Stellen einer Bruecke, an denen eine Flaeche die Spur buckliger macht als der Urzustand -> (x,z,y,Woelbung,Weg)"""
    w=m.G["wege"][i];o=[]
    try:X,z,n,b=spurlagen(w)
    except Exception:return o
    lo=X.min(0)-b;hi=X.max(0)+b;p=flaechen()["b"]
    T,A,N=belag(lo,hi);S=(A==1)|(A==11);T=T[S];B_=bezug(lo,hi)
    for of in(-.42,-.3,-.15,0,.15,.3,.42):
        P=X+n*of*b;y=oben(T,P,z);c=c4(y);ca=woelb_bezug(B_,P,z);
        s=stufe5(y);sa=stufe_bezug(B_,P,z)
        for k in np.flatnonzero((s>.022)&(s>sa+.008)):o.append((P[k,0],P[k,1],y[k],3+s[k],w["id"]))
        for k in np.flatnonzero((abs(c)>REGEL_AB)&(abs(c)>ca+REGEL_MEHR)):o.append((P[k,0],P[k,1],y[k] if np.isfinite(y[k]) else z[k],c[k],w["id"]))
    return o
STUFEN=((8.,2e-4),(12.,6e-5),(18.,2e-5),(26.,7e-6))
def stufe5(y):
    """Sprung auf 0,5 m gegen das oertliche Gefaelle"""
    d=np.diff(y,append=np.nan);d=abs(d-nd.median_filter(np.nan_to_num(d),7));d[~np.isfinite(d)|(d>1.)]=0;return d
def stufe_bezug(B,P,z):return np.minimum(*[nd.maximum_filter1d(stufe5(oben(T,P,z)),17) for T in B])
def bezug(lo,hi):
    """Belag im Urzustand und im ausgelieferten Stand"""
    o=[];tri=m.TRI
    for st in("tri_alt","tri_live"):m.TRI=m.H/st;m._C.clear();T,A,_=m.hol(*lo,*hi);o.append(T[(A==1)|(A==11)])
    m.TRI=tri;m._C.clear();return o
def woelb_bezug(B,P,z):
    """groesste Woelbung auf 4 m Umkreis, kleinerer Wert der beiden Staende"""
    return np.minimum(*[nd.maximum_filter1d(abs(c4(oben(T,P,z))),17) for T in B])
def spuren_ref(W_,lo,hi,V):
    """Messpunkte aller Brueckenspuren an der Stelle samt Woelbung im Urzustand (groesster Wert auf 4 m)"""
    o=[];B_=bezug(lo,hi);t=cKDTree(V)
    for i in W_:
        X,z,n,b=spurlagen(m.G["wege"][i]);k=np.flatnonzero(((X>lo+1)&(X<hi-1)).all(1))
        if len(k)<20:continue
        k=np.arange(k[0],k[-1]+1)
        for of in(-.42,-.3,-.15,0,.15,.3,.42):P=X[k]+n[k]*of*b;ca=woelb_bezug(B_,P,z[k]);na=(t.query(P)[0]<5)&(abs(of)<.4);o.append((P,z[k],ca,na,stufe_bezug(B_,P,z[k]),abs(of)>.4))
    return o
def spurwerte(h,lo,SR):
    """-> (groesster Ueberschuss der Woelbung ueber max(4,5 cm, Urzustand), groesste Woelbung, Ueberschuss der Stufe auf 0,5 m ueber max(1,4 cm, Bestand))"""
    e=0.;w=0.;s=0.
    for P,z,ca,na,sa,aussen in SR:
        y=nd.map_coordinates(h,[(P[:,0]-lo[0])/DS,(P[:,1]-lo[1])/DS],order=1,mode="constant",cval=np.nan);y[abs(y-z)>1.6]=np.nan;c=abs(c4(y));f=na&(c>0)
        if f.any():e=max(e,float((c-np.maximum(.045,ca))[f].max()));w=max(w,float(c[f].max()))
        s=max(s,float(np.where(na,stufe5(y)-np.maximum(.014,sa),0).max()))
    return e,w,s
def schaden(h,h0,lo,SR):
    """neue Woelbung und Stufe gegen die bisherige Oberflaeche h0 an JEDEM Spurpunkt der Umgebung (nicht nur an der Stelle selbst) -> (Woelbung, Stufe, Spurpunkte ohne Belag)"""
    w=s=0.;l=0
    for P,z,ca,na,sa,aussen in SR:
        q=[(P[:,0]-lo[0])/DS,(P[:,1]-lo[1])/DS];y,y0=[nd.map_coordinates(x,q,order=1,mode="constant",cval=np.nan) for x in(h,h0)];y[abs(y-z)>1.6]=np.nan;y0[abs(y0-z)>1.6]=np.nan
        c,c0=[np.nan_to_num(abs(c4(x))) for x in(y,y0)];w=max(w,float((c-np.maximum(.038,nd.maximum_filter1d(c0,17))).max())-(.03 if aussen else 0));s=max(s,float((stufe5(y)-np.maximum(.016,nd.maximum_filter1d(stufe5(y0),9))).max()));l+=int((np.isnan(y)&np.isfinite(y0)).sum())
    return w,s,l
RAND_MEHR=.008;BANK=.17;FAM=(0,1,2,3);BREIT_MAX=.30;D_=np.logical_not
def saum(ok,akt,C,L,Ha,ra,sperr,gel,H,aus,kap):
    """Aussenrand der Haut: an Waenden eine Zelle in die Wand hinein, neben dem Belag ein Bankett, das vom gehobenen Rand mit 1:9 (hoechstens 2 m breit) auf das Gelaende auslaeuft"""
    C=C.copy();L=L.copy();ok=ok.copy();akt=akt.copy();n0=akt.copy();K=np.ones((3,3));z=sperr&~ok&nd.binary_dilation(n0,K);w=nd.convolve(n0.astype(float),K);
    for F in(C,L):F[z]=(nd.convolve(np.where(n0,F,0.),K)/np.maximum(w,1))[z]
    # zweite Zelle nur dort, wo das Deck unter der Bruestung noch weitergeht und danach endet: sonst bleibt vor der Wand ein 10 bis 20 cm breiter Spalt
    fr_=nd.binary_dilation(~np.isfinite(H),K,iterations=3)
    for _ in range(2):
        z1=z.copy();y2=sperr&~ok&~z1&nd.binary_dilation(z1,K)&np.isfinite(H)&fr_;w=nd.convolve(z1.astype(float),K)
        for F in(C,L):F[y2]=(nd.convolve(np.where(z1,F,0.),K)/np.maximum(w,1))[y2]
        y2&=abs(C-np.nan_to_num(H))<.6;z|=y2
    # neben dem Deckrand bis unter die Oberseite der Bruestung
    kd=nd.binary_dilation(kap,K);q=n0|z
    for wo in(kd,kap):
        z1=q.copy();y2=wo&~ok&~z1&~np.isfinite(H)&~np.isfinite(aus)&nd.binary_dilation(z1,K);w=nd.convolve(z1.astype(float),K)
        for F in(C,L):F[y2]=(nd.convolve(np.where(z1,F,0.),K)/np.maximum(w,1))[y2]
        z|=y2;q|=y2
    # Spalt am Fuss von Gehweg und Bord schliessen: leere Zellen davor und eine Zelle unter den hoeheren Belag
    hoch=np.isfinite(aus)&~ok
    for _ in range(2):
        z1=q.copy();y2=~ok&~z1&nd.binary_dilation(z1,K);w=nd.convolve(z1.astype(float),K);h1={}
        for n_,F in(("C",C),("L",L)):h1[n_]=nd.convolve(np.where(z1,F,0.),K)/np.maximum(w,1)
        ho=np.where(hoch,aus,-99.);y2&=(hoch&(ho>h1["C"]+.03))|(~hoch&~np.isfinite(H)&~np.isfinite(gel)&(nd.grey_dilation(ho,footprint=K)>h1["C"]+.03))
        C[y2]=h1["C"][y2];L[y2]=h1["L"][y2];z|=y2;q|=y2
    rd=ra&n0
    if rd.any():
        d,(i,j)=nd.distance_transform_edt(~ra,return_indices=True);d=d*DS;e=np.where(n0,C-np.nan_to_num(Ha),0.)[i,j];s=np.clip((e-.004)/.022,0,1);gn=nd.grey_dilation(np.where(np.isfinite(gel),gel,-99.),footprint=np.ones((5,5)));s=s*np.clip((.34-(np.nan_to_num(Ha)-gn))/.16,0,1)[i,j];h=np.where(np.isfinite(gel),np.where(n0,C,0.)[i,j]-np.nan_to_num(gel),0.);h=np.clip(h,0,2.);s=s*np.clip((.42-h)/.08,0,1);y=np.where(np.isfinite(gel),h*s*np.clip(1-(d-.05)/np.clip(9*h,.4,2.),0,1),0.);g_=np.nan_to_num(gel,nan=-99.);st=np.maximum(abs(nd.sobel(g_,0)),abs(nd.sobel(g_,1)))/8/DS;un=~ok&~sperr&(~np.isfinite(gel)|((st>.6)&(st<20)));y=y*np.clip((nd.distance_transform_edt(~un)*DS-.25)/.75,0,1)*np.clip((2.1-d)/.4,0,1)
        # quer zum Rand geglaettet, damit Spruenge zwischen benachbarten Randzellen nicht auf das Bankett durchschlagen
        z_=np.isfinite(gel)&~ok&~z;y=np.where(z_,nd.gaussian_filter(np.where(z_,y,0.),1.)/np.maximum(nd.gaussian_filter(z_.astype(float),1.),1e-6),0.);b=z_&(d<2.1);q=b&(y>.006);C[b]=(np.nan_to_num(gel)+y)[b];L[b]=y[b];ok|=b;akt|=q
    ok|=z;akt|=z;return ok,akt,C,L
def kuppe_weg(a):
    """Eine Stelle: die Flaechen "weg" streichen und durch die biegesteife Haut ersetzen; bleibt, wenn sie die Woelbung senkt und keine Stufe frei wird"""
    weg,PT,WP,WY,WB,WT,IW=a;warnings.simplefilter("ignore");p=flaechen();V=np.concatenate([p["T"][i].reshape(-1,3) for i in weg])
    # hand.json "kuppen_ziel" [E,N,Umkreis,Woelbung]: an diesen Orten gilt ein engeres Ziel und die Haut darf laenger auslaufen
    zi=next((z for x,y,u_,z in json.loads((m.H/"hand.json").read_text()).get("kuppen_ziel",[]) if np.hypot(PT[:,0]+476000-x,5469000-PT[:,1]-y).min()<u_),0);rn=45 if zi else 33;lo=V[:,[0,2]].min(0)-rn;hi=V[:,[0,2]].max(0)+rn;T,A,N=belag(lo-2,hi+2,set(weg));f=raster((T,A),N,PT[:,:2],PT[:,2],WP,WY,WB,(lo,hi))
    # hand.json "kuppen_schmal" [E,N]: dort schliesst die Haut keine Luecken neben der Fahrbahn (offener Mittelstreifen mit Gleis)
    sm=any(np.hypot(PT[:,0]+476000-x,5469000-PT[:,1]-y).min()<8 for x,y in json.loads((m.H/"hand.json").read_text()).get("kuppen_schmal",[]))
    if f is None:return None
    lo,gx,gz,H,O,ok,loch,dw,jw,sperr,aus,gel,kap=f;T1=np.concatenate([p["T"][i] for i in weg]);q=np.c_[gx.ravel(),gz.ravel()];pi,h,_=m.strahl(T1,q+[.0031,.0047]);alt=np.full(len(q),-np.inf);np.maximum.at(alt,pi,h);alt=alt.reshape(gx.shape);alt[abs(alt-np.where(ok,H,0))>.9]=-np.inf;Ha=np.where(ok,np.fmax(H,alt),np.nan);fu=np.isfinite(alt)&ok
    if not fu.any():return None
    e=nd.distance_transform_edt(~fu)*DS;SR=spuren_ref(IW,lo,hi,V[::5][:,[0,2]]);W=lambda h:spurwerte(h,lo,SR);w0=W(Ha);best=None;lg=[]
    # Schnitt nur an Laengskanten, die der Belag selbst hat UND die sichtbar waren; Raender der alten Keile zaehlen nicht
    ne_=dw.reshape(ok.shape)>.44*WB[jw.reshape(ok.shape)]
    sn=[a&nd.binary_dilation(b,iterations=2) for a,b in zip(laengskanten(np.where(ok,H,np.nan),ok,WT[jw,0],WT[jw,1],ne_),laengskanten(Ha,ok,WT[jw,0],WT[jw,1],ne_))];nk=np.zeros(ok.shape,bool);nk[1:]|=sn[0];nk[:-1]|=sn[0];nk[:,1:]|=sn[1];nk[:,:-1]|=sn[1];O1=np.where(nk&np.isfinite(O),H,O)
    ka=np.maximum(.02,nd.maximum_filter(absatz(np.where(ok,Ha,aus)),7))+.02
    # wo der Belag ausserhalb des Rasters buendig weitergeht, bleibt die Haut am Rand auf dem Belag (ausser ueber Gruben und unter den alten Flaechen)
    an=np.zeros(ok.shape,bool);Hu=np.where(ok&~loch,H,aus);nu=~ok&np.isfinite(aus);b_=abs(np.diff(Hu,axis=0))<.04;an[:-1]|=b_&nu[1:];an[1:]|=b_&nu[:-1];b_=abs(np.diff(Hu,axis=1))<.04;an[:,:-1]|=b_&nu[:,1:];an[:,1:]|=b_&nu[:,:-1];an&=ok&~loch&~nd.binary_dilation(fu,iterations=2)
    # Aussenrand der Haut (Gelaende, Bruestung, Bord, breiterer Belag): dort endet sie hoechstens RAND_MEHR ueber der bisher sichtbaren Oberflaeche, damit keine neue Kante entsteht
    ra=ok&~nd.binary_erosion(ok,iterations=1,structure=np.ones((3,3)));an|=ra&~loch&~nd.binary_dilation(fu,iterations=2);nz_=np.ones((3,3));leer=~ok&~sperr;fest_=nd.binary_dilation(leer&np.isfinite(aus),nz_,iterations=2)
    # an der Wand darf sie frei stehen (sie reicht bis in die Wand), am Gelaende bis BANK, dort laeuft ein Bankett auf das Gelaende aus (an einem Absturz ohnehin); neben Belag, Gehweg und Bord hoechstens bis zu dessen Hoehe
    na_=nd.grey_erosion(np.where(leer&np.isfinite(aus),aus,99.),footprint=np.ones((5,5)));na_=np.where(na_>90,-99.,na_)
    mehr=np.where(nd.binary_dilation(leer,nz_),np.where(fest_,RAND_MEHR,BANK),np.inf);OB=np.where(ra&np.isfinite(Ha),np.maximum(np.maximum(Ha+mehr,np.where(fest_,np.minimum(na_,Ha+BANK),-99.)),np.where(np.isfinite(O),O,-99.)),np.inf)
    rund=np.hypot(*np.ogrid[-4:5,-4:5])<=4.3;fb=dw.reshape(ok.shape)<=WB[jw.reshape(ok.shape)]/2+.2
    # hand.json "kuppen_schaden" [E,N,Grenze]: dort darf an anderer Stelle etwas mehr als 6 cm Woelbung entstehen, weil der Live-Stand ein Vielfaches davon hat
    sg_=next((z for x,y,z in json.loads((m.H/"hand.json").read_text()).get("kuppen_schaden",[]) if np.hypot(PT[:,0]+476000-x,5469000-PT[:,1]-y).min()<6),.022)
    # Guete: Ueberschuss ueber den Bestand, dazu halb, was die Woelbung ueber 4 cm bzw. ueber dem bisherigen Wert liegt
    gu=lambda c:c[0]+.5*max(0,c[1]-(zi or max(.04,min(w0[1],.06))))
    nah=nd.binary_dilation(fu,iterations=2)
    # Rand zum buendig weiterlaufenden Belag: erst frei, dann gefedert, dann fest, zuletzt frei und ohne Schnitt an den Laengskanten; der erste Durchgang mit einem annehmbaren Ergebnis gilt
    gut=lambda c:c[1]<=max(w0[1]+.01,.05) and (c[0]<=w0[0]-.01 or(zi and c[0]<=w0[0]+.003 and c[1]<=w0[1]-.002) or(c[0]<=w0[0]+.003 and c[1]<=w0[1]-.015) or(c[0]<=w0[0]+.001 and c[2]<w0[2]-.008)) and c[2]<=max(w0[2]+.002,.008)
    sn_=sn if nk.any() else None
    for (R,l),rd in [(x,y) for y in[f for f in FAM if (f in(1,2) and an.any()) or f==0 or (f==3 and nk.any())] for x in STUFEN+(((40,1.5e-6),) if zi else ())]:
        if R==STUFEN[0][0] and best is not None and not zi:
            if gut(best[0]):break
            best=None
        fest=ok&((e>=R)|(an&(rd==2)));r,it,offen=biegehaut(O if sn_ is None or rd==3 else O1,fest|~ok,np.where(ok,H,0.),ok,l*DS**4,schnitt=None if rd==3 else sn_,feder=an*2e-4 if rd==1 else None,ob=OB);u=np.where(ok,r-H,0);akt=ok&((u>.004)|(loch&(e<1)))&(fb|~(np.nan_to_num(r-Ha)>BREIT_MAX))&(fb|~loch|(not sm));lb,nn=nd.label(nd.binary_dilation(akt,iterations=2));akt&=np.isin(lb,np.setdiff1d(np.unique(lb[nah]),[0]))
        # bewertet wird die Oberflaeche, wie sie wirklich entsteht: Haut nur in den Zellen, die sie bekommt, sonst der Belag darunter
        F=np.where(akt,np.maximum(r,np.where(loch,-np.inf,H)),np.where(ok&~loch,H,np.nan));c=W(F);sc=schaden(F,Ha,lo,SR);kz_=(absatz(np.where(ok,F,aus))>ka)&nd.binary_dilation(akt,iterations=2)&~nd.binary_dilation(ok&~fb&(np.nan_to_num(r-Ha)>BREIT_MAX),iterations=4);kn=int(kz_.sum());br=np.where(ok&fb&D_(loch),r-Ha,0.);br=float(nd.grey_opening(np.nan_to_num(br),footprint=rund).max());lg.append((R,rd,*[round(x,3) for x in c],round(br,2),it,offen,round(sc[0],3),round(sc[1],3),sc[2],kn))
        # .038 + .022: nirgends entstehen mehr als 6 cm neue Woelbung; Kantenzellen zaehlen am groben Raster, das Bankett kommt erst danach, deshalb bei sehr schlechtem Bestand etwas mehr Spielraum (Endmass: rand_tor.py)
        if sc[0]>sg_ or sc[1]>.006 or sc[2]>2 or kn>(16 if w0[1]>.2 else 4):continue
        if br<BREIT_MAX and (best is None or gu(c)<gu(best[0])-(.001 if zi else .004)):best=(c,r,R,br,akt)
        if gu(c)<=(0 if zi else .003):
            break
    if best is None and BILD is not None:BILD.append((lo,H,O,ok,loch,Ha,r,fu,kz_,nk,aus,O1,an))
    if best is None:return dict(info=dict(ort=[round(float(PT[0,0]+476000),1),round(float(5469000-PT[0,1]),1)],wege=sorted({int(x) for x in PT[:,4]}),vorher=round(w0[1],3),laeufe=lg,stand="behalten"),weg=weg,g=None)
    c,r,R,br,akt=best;u=np.where(ok,r-H,0);CS=PT[:,:2];wo=W(np.where(ok,H,np.nan));info=dict(ort=[round(float(PT[0,0]+476000),1),round(float(5469000-PT[0,1]),1)],wege=sorted({int(x) for x in PT[:,4]}),ueber=(round(w0[0],3),round(c[0],3)),woelbung=(round(w0[1],3),round(c[1],3)),ohne=[round(x,3) for x in wo],stufe=(round(w0[2],3),round(c[2],3)),hub=(round(float(np.nanmax(np.where(fu,Ha-H,0))),2),round(float(np.where(ok&D_(loch),u,0).max()),2)),breit=round(br,2),R=R,flaechen=len(weg),laeufe=lg)
    if BILD is not None:BILD.append((lo,H,O,ok,loch,Ha,r,akt,kz_,nk,aus,O1,an))
    if not gut(c):return dict(info=dict(info,stand="behalten"),weg=weg,g=None)
    if akt.sum()<4:return dict(info=dict(info,stand="gestrichen"),weg=weg,g=None)
    ok_,akt,C_,L_=saum(ok,akt,np.where(ok,r,-99.),np.where(ok,np.where(loch,np.maximum(u,.03),u),0),Ha,ra,sperr,gel,H,aus,kap);g=netz(CS,ok_,akt,C_,L_,gx,gz);g["st"]="weiter5";return dict(info=dict(info,stand="ersetzt"),weg=weg,g=g)
def nahe_bei(V,w):
    """liegt die Bruecke w samt 25 m Vorlauf auf gleicher Hoehe in der Umgebung der Stelle V?"""
    X=m.AC(np.asarray(w["prof"][1],float));lo=V.min(0);hi=V.max(0)
    if (X.max(0)<lo[[0,2]]-30).any() or (X.min(0)>hi[[0,2]]+30).any():return False
    s=np.linspace(0,1,max(int(w["prof"][0][-1]/3),2))*w["prof"][0][-1];P=np.column_stack([np.interp(s,w["prof"][0],X[:,k]) for k in(0,1)]);y=np.interp(s,w["prof"][0],w["prof"][2])-100;d,j=cKDTree(V[:,[0,2]]).query(P);return bool(((d<30)&(abs(V[j,1]-y)<2.5)).any())
def stellen(I,W,hj,nachfass):
    """Messpunkte suchen und mit den beteiligten Flaechen zu Stellen zusammenfassen"""
    p=flaechen()
    with ProcessPoolExecutor(12) as ex:PT=np.array([x for r in ex.map(kuppen_suchen,I,chunksize=8) for x in r]).reshape(-1,5)
    HO=np.array(hj.get("kuppen_orte",[]),float).reshape(-1,3)
    # von Hand genannte Orte [x,y,z] (Reststufen), Wegnummer 0
    if len(HO) and not nachfass:PT=np.vstack([PT,np.c_[HO[:,0],HO[:,2],HO[:,1],np.full(len(HO),9.),np.zeros(len(HO))]])
    al=[i for i in range(len(p["T"])) if i not in p["fort"] and p["obj"][i] is not None];p["fort"]|={i for i in range(len(p["T"])) if p["obj"][i] is None};kf=cKDTree(np.concatenate([p["T"][i].mean(1) for i in al])[:,[0,2]]);PT=PT[(kf.query(PT[:,:2])[0]<5)|(abs(PT[:,3])>REGEL_AB+.005)]
    b=p["b"];kd={};tr=set();zu=[];GR=[]
    def tief(i):
        if i not in kd:kd[i]=cKDTree(p["T"][i].mean(1)[:,[0,2]])
        return kd[i]
    for x,z,y,c,_ in PT:
        n=[int(i) for i in np.flatnonzero((b[:,0]<x+4.6)&(b[:,2]>x-4.6)&(b[:,1]<z+4.6)&(b[:,3]>z-4.6)&(abs(b[:,4]-y)<1.5)) if i not in p["fort"] and tief(i).query([x,z])[0]<4.6];zu.append(n[0] if n else -1);tr|=set(n);GR.append(n) if len(n)>1 else None
    # Buckel ohne Flaeche (Deckprofil, Feld): kleine Hilfsflaeche am Messpunkt, damit die Haut dort ansetzt
    zz=np.array(zu,int).reshape(-1);ohne=np.flatnonzero(zz<0);nf=len(b)
    for j in ohne:x,z,y=PT[j,:3];q=np.array([[x-.6,y-.02,z-.6],[x+.6,y-.02,z-.6],[x+.6,y-.02,z+.6],[x-.6,y-.02,z+.6]]);zz[j]=len(p["T"]);p["T"].append(np.array([q[[0,1,2]],q[[0,2,3]]]));p["obj"].append(None);tr.add(int(zz[j]))
    p["b"]=b=kaesten(p["T"]);gr=np.arange(len(b))
    for n in GR:
        for i in n[1:]:gr[gr==gr[i]]=gr[n[0]]
    # dicht beieinander liegende Messpunkte sind eine Stelle
    for i,j in cKDTree(PT[:,:2]).query_pairs(7):
        if abs(PT[i,2]-PT[j,2])<1.2 and gr[zz[i]]!=gr[zz[j]]:gr[gr==gr[zz[j]]]=gr[zz[i]]
    # Flaechen, die auf einer gestrichenen liegen, gehen mit
    while True:
        neu=set()
        for i in tr:
            for j in np.flatnonzero((b[:,0]<b[i,2])&(b[:,2]>b[i,0])&(b[:,1]<b[i,3])&(b[:,3]>b[i,1])&(abs(b[:,4]-b[i,4])<1.5)):
                if j not in p["fort"] and (gr[j]!=gr[i] or j not in tr):
                    if tief(i).query(p["T"][j].mean(1)[:,[0,2]])[0].min()<.3:
                        if j not in tr:neu.add(int(j))
                        gr[gr==gr[j]]=gr[i]
        if not neu:break
        tr|=neu
    o=[]
    for g in sorted({int(gr[i]) for i in tr}):
        q=[i for i in sorted(tr) if gr[i]==g];pt=PT[gr[zz]==g]
        if len(pt):o.append((q,pt[np.argsort(-abs(pt[:,3]))]))
    print("Messpunkte",len(PT),"Stellen",len(o),"ohne Flaeche",len(ohne),"Flaechen",sum(len(a) for a,_ in o),"von",nf,flush=True);return o
def kaesten(T):return np.array([[t[:,:,0].min(),t[:,:,2].min(),t[:,:,0].max(),t[:,:,2].max(),t[:,:,1].mean()] for t in T])
def vergroebern(g,tol=.0015):
    """Haut auf dem 0,25-m-Raster in Quadrate bis 2 m zusammenfassen, wo Hoehe und Hub auf 1,5 bzw. 4 mm eben sind; Schuerzen und Rand bleiben fein"""
    V=g["V"];o=V[:,[0,2]].min(0);k=np.rint((V[:,[0,2]]-o)/DS).astype(int);n=k.max(0)+9;ix=np.full(n,-1);ix[k[:,0],k[:,1]]=np.arange(len(V));C=np.full(n,np.nan);C[k[:,0],k[:,1]]=V[:,1];L=np.full(n,np.nan);L[k[:,0],k[:,1]]=g["li"];Q=np.zeros(n,bool);c=k[g["T"]].min(1);Q[c[:,0],c[:,1]]=True;T=[]
    for s in(8,4,2):
        for i in range(0,n[0]-s,s):
            for j in range(0,n[1]-s,s):
                if not Q[i:i+s,j:j+s].all():continue
                a,b=np.mgrid[0:s+1,0:s+1]/s;gut=True
                for X,t in((C,tol),(L,.004)):
                    p,q,r,w=X[i,j],X[i+s,j],X[i,j+s],X[i+s,j+s];e=np.where(b>=a,p+(r-p)*b+(w-r)*a,p+(q-p)*a+(w-q)*b);gut&=bool(np.nanmax(abs(e-X[i:i+s+1,j:j+s+1]))<=t)
                if gut:Q[i:i+s,j:j+s]=False;A,B,D,E=ix[i,j],ix[i,j+s],ix[i+s,j+s],ix[i+s,j];T+=[[A,B,D],[A,D,E]]
    i,j=np.nonzero(Q);T=np.vstack([np.array(T,int).reshape(-1,3),np.c_[ix[i,j],ix[i,j+1],ix[i+1,j+1]],np.c_[ix[i,j],ix[i+1,j+1],ix[i+1,j]]]);ne,S=g["schuerze"];nv=len(V);u=np.unique(np.r_[T.ravel(),S[S<nv].ravel()].astype(int));m_=np.full(nv+len(ne),-1);m_[u]=np.arange(len(u));m_[nv:]=len(u)+np.arange(len(ne));return dict(g,V=V[u],li=g["li"][u],T=m_[T],schuerze=(ne,m_[S.astype(int)] if len(S) else S))
def kuppen(paesse=3):
    """glatt.py tri3 kuppen [probe] [E,N ...]: nach den vier Durchgaengen; schreibt keile.pkl und glatt.pkl neu (vorher nach *_vor.pkl) und kuppen.json.
    Nahe Stellen nacheinander (jede sieht das Ergebnis der vorigen), danach wird mit dem neuen Belag noch einmal gesucht"""
    probe="probe" in sys.argv;m.lad();W=m.G["wege"];hj=json.loads((m.H/"hand.json").read_text());p=flaechen();I=[i for i,w in enumerate(W) if w["art"]=="strasse" and w.get("prof") is not None];I.sort(key=lambda i:tuple((W[i]["xy"].mean(0)//2000).tolist()));gesperrt={tuple(x) for x in hj.get("kuppen_nicht",[])};WP=[];WY=[];WB=[];WT=[];nur=[tuple(map(float,a.split(","))) for a in sys.argv if "," in a]
    for w in W:
        if w["art"]!="strasse":continue
        r=(w["prof"][1],w["prof"][2]) if w["bridge"] and w.get("prof") is not None else (w.get("rprof") or (None,None))[:2]
        if r[0] is None or len(r[0])<2:continue
        x=np.asarray(r[0],float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))]
        if d[-1]<.6:continue
        s,xx=m.dicht(x,.5);X=m.AC(xx);t=np.gradient(X,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];WP.append(X);WT.append(t);WY.append(np.interp(s,d,np.asarray(r[1],float))-100);WB.append(np.full(len(s),float(w["w"])))
    WP=np.vstack(WP);WT=np.vstack(WT);WY=np.concatenate(WY);WB=np.concatenate(WB);kw=cKDTree(WP);ber=[];lass=[]
    if nur:I=[i for i in I if any(np.hypot(*(np.asarray(W[i]["prof"][1])-np.array(e)).T).min()<70 for e in nur)]
    for pa in range(paesse):
        J=[]
        for q,pt in stellen(I,W,hj,pa):
            V=np.concatenate([p["T"][i].reshape(-1,3) for i in q]);ort=[round(float(pt[0,0]+476000),1),round(float(5469000-pt[0,1]),1)];bl={(e-(e%2==0),n-n%2) for e,n in {(int((x+476000)//1000),int((5469000-z)//1000)) for x,_,z in V}}
            if nur and not any(np.hypot(*(pt[:,:2]-[e-476000,5469000-n]).T).min()<20 for e,n in nur):continue
            if any(np.hypot(ort[0]-a,ort[1]-b)<12 for a,b in lass):continue
            # hand.json "kuppen_aus" [E,N]: Regel dort nachgemessen und zurueckgenommen, bisherige Flaechen bleiben
            if any(np.hypot(pt[:,0]+476000-a,5469000-pt[:,1]-b_).min()<6 for a,b_ in hj.get("kuppen_aus",[])):ber.append(dict(ort=ort,wege=sorted({int(x) for x in pt[:,4]}),vorher=round(float(abs(pt[0,3])),3),stand="zurueckgenommen"));lass.append(ort);continue
            if bl&gesperrt:ber.append(dict(ort=ort,wege=sorted({int(x) for x in pt[:,4]}),vorher=round(float(abs(pt[0,3])),3),stand="gesperrter Block"));lass.append(ort);continue
            k=np.unique(np.concatenate(kw.query_ball_point(V[::7][:,[0,2]],40)).astype(int));k=k[(WY[k]>V[:,1].min()-1.8)&(WY[k]<V[:,1].max()+1.8)];iw=[i for i in I if W[i]["id"] in set(pt[:,4].astype(int)) or nahe_bei(V,W[i])];J.append((q,pt,WP[k],WY[k],WB[k],WT[k],iw,np.r_[V.min(0),V.max(0)]))
        J.sort(key=lambda a:-abs(a[1][0,3]));rest=J;ru=0
        while rest:
            # eine Runde: Stellen, die weit genug auseinander liegen
            jetzt=[];sp=[]
            for a in rest:
                k=a[7]
                if any((k[0]<c[3]+30)&(k[3]>c[0]-30)&(k[2]<c[5]+30)&(k[5]>c[2]-30)&(k[1]<c[4]+3)&(k[4]>c[1]-3) for c in (x[7] for x in jetzt)):sp.append(a)
                else:jetzt.append(a)
            with ProcessPoolExecutor(12) as ex:R=list(ex.map(kuppe_weg,[a[:7] for a in jetzt]))
            for a,r in zip(jetzt,R):
                if r is None:continue
                r["info"].update(pass_=pa+1,runde=ru,kasten=[round(float(v),1) for v in(np.r_[np.minimum(a[7][:3],r["g"]["V"].min(0)),np.maximum(a[7][3:],r["g"]["V"].max(0))] if r["g"] else a[7])]);ber.append(r["info"]);print("  ",*[f"{k}={v}" for k,v in r["info"].items()],flush=True)
                if r["info"]["stand"]=="behalten":lass.append(r["info"]["ort"]);p["fort"]-={i for i in r["weg"] if p["obj"][i] is not None};continue
                p["fort"]|=set(r["weg"])
                if r["g"]:p["T"].append(r["g"]["V"][r["g"]["T"]]);p["obj"].append(r["g"])
            p["b"]=kaesten(p["T"]);rest=sp;ru+=1
        if not J:break
    json.dump(ber,open(m.H/("kuppen_probe.json" if probe else "kuppen.json"),"w"),indent=0);le=[(i,x) for i,x in enumerate(p["obj"]) if x is not None and i not in p["fort"]];nk=p["n"][0];K=[x for i,x in le if i<nk];Gl=[vergroebern(x) if x.get("st")=="weiter5" else x for i,x in le if i>=nk];print("ersetzt",sum(r["stand"]=="ersetzt" for r in ber),"gestrichen",sum(r["stand"]=="gestrichen" for r in ber),"behalten",sum(r["stand"]=="behalten" for r in ber),"Keile",nk,"->",len(K),"Ausgleich",p["n"][1],"->",len(Gl))
    if probe:pickle.dump((K,Gl),open(m.H/"kuppen_probe.pkl","wb"));return
    shutil.copyfile(m.H/"keile.pkl",m.H/"keile_vor.pkl");shutil.copyfile(m.H/"glatt.pkl",m.H/"glatt_vor.pkl");pickle.dump(K,open(m.H/"keile.pkl","wb"));pickle.dump(Gl,open(m.H/"glatt.pkl","wb"))
if __name__=="__main__":
    ST=next((a for a in sys.argv if a.startswith("weiter")),"");[p.unlink() for p in m.TRI.glob("*__glatt*.npz") if not ST or p.stem.endswith(ST)]      # nie auf eigene Flaechen des vorigen Laufs aufbauen
    if "kuppen" in sys.argv:kuppen();sys.exit()
    m.lad();AL=[a for a in sys.argv if a.endswith(".json")];D=json.load(open(m.H/AL[0]))["b"];hj=json.loads((m.H/"hand.json").read_text());aus=np.array(hj.get("glatt_aus",[]),float).reshape(-1,2);O=[]
    W=[w for w in m.G["wege"] if w["art"]=="strasse"];WI={w["id"]:w for w in W}
    for x in D:
        if x["art"]!="strasse" or x["stufe"]<=.018 or not x["stufe_o"]:continue
        c=np.array([x["stufe_o"][0]-476000,5469000-x["stufe_o"][1]])
        if len(aus) and np.hypot(*(aus-c).T).min()<2.5:continue
        w=WI[x["id"]];X,z=w["prof"][1:3];k=int(np.argmin(np.hypot(*(m.AC(X)-c).T)));schnell=x["hw"].startswith(("motorway","trunk","primary"));O.append((c,float(z[k]-100),float(np.clip(x["stufe"]/(.022 if schnell else .035),2.5,14 if schnell else 10))))
    P=np.array([o[0] for o in O]);gr=np.arange(len(O))
    for i,j in cKDTree(P).query_pairs(26):
        if np.hypot(*(P[i]-P[j]))<O[i][2]+O[j][2]+2 and abs(O[i][1]-O[j][1])<2:gr[gr==gr[j]]=gr[i]
    WP=[];WY=[];WB=[]
    for w in W:
        r=(w["prof"][1],w["prof"][2]) if w["bridge"] and w.get("prof") is not None else (w.get("rprof") or (None,None))[:2]
        if r[0] is None or len(r[0])<2:continue
        x=np.asarray(r[0],float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))]
        if d[-1]<.1:continue
        s,xx=m.dicht(x,.5);WP.append(m.AC(xx));WY.append(np.interp(s,d,np.asarray(r[1],float))-100);WB.append(np.full(len(s),float(w["w"])))
    WP=np.vstack(WP);WY=np.concatenate(WY);WB=np.concatenate(WB);kd=cKDTree(WP);J=[]
    for g in np.unique(gr):
        I=np.flatnonzero(gr==g);k=np.unique(np.concatenate(kd.query_ball_point(P[I],24)).astype(int));y=np.array([O[i][1] for i in I]);k=k[(WY[k]>y.min()-1.8)&(WY[k]<y.max()+1.8)];J.append((P[I],y,np.array([O[i][2] for i in I]),WP[k],WY[k],WB[k]))
    J.sort(key=lambda a:-len(a[0]))
    if "bild" in sys.argv:
        from PIL import Image
        for a in sys.argv:
            if "," not in a:continue
            c=np.array(eval(a))*[1,-1]+[-476000,5469000];g=min(J,key=lambda g:np.hypot(*(g[0]-c).T).min());BILD=[];r=eins(g);lo,H,sp,u,lo_,akt,CS=BILD[0];o=[]
            for A_,vm in((H-np.nanmedian(H),None),(u,.4)):
                z=A_ if vm is None else A_/vm;b=np.zeros(H.shape+(3,),np.uint8);D=np.isfinite(H)
                if vm is None:v=np.nan_to_num(H);hh=(v*10)%1;b[...,0]=np.where(D,60+hh*190,0);b[...,1]=np.where(D,np.clip((v-np.nanmin(H))/(np.nanmax(H)-np.nanmin(H)+.01),0,1)*255,0);b[...,2]=np.where(D,120,0)
                else:b[...,:]=np.where(D[...,None],70,0);b[...,1]=np.maximum(b[...,1],np.clip(z,0,1)*255);b[...,2]=np.where(lo_,255,b[...,2])
                b[sp]=[255,0,0]
                for q in CS:i,j=np.round((q-lo)/DS).astype(int);b[max(i-1,0):i+2,max(j-1,0):j+2]=[255,255,255]
                o.append(np.repeat(np.repeat(b.transpose(1,0,2),5,0),5,1))
            Image.fromarray(np.concatenate([o[0],np.full((o[0].shape[0],10,3),255,np.uint8),o[1]],1)).save(m.H/f"gl_{int(c[0])}.png");print(a,H.shape,"u",u.max())
        sys.exit()
    with ProcessPoolExecutor(12) as p:R=[r for r in p.map(eins,J) if r]
    vor=[r for r in pickle.load(open(m.H/"glatt.pkl","rb")) if r.get("st","")<ST] if ST else []
    for r in R:r["st"]=ST
    pickle.dump(vor+R,open(m.H/"glatt.pkl","wb"));B=collections.defaultdict(list)
    for r in R:e=int((r["c"][0]+476000)//1000);nn=int((5469000-r["c"][1])//1000);B[e-(e%2==0),nn-nn%2].append(r["V"][r["T"]])
    for (e,nn),L in B.items():t=np.concatenate(L).astype(np.float32);np.savez(m.TRI/f"{e}_{nn}__glatt{ST}.npz",t=t,a=np.ones(len(t),np.uint8),m=np.zeros(len(t),np.uint16),n=np.array(["bruecken/1ROAD_bk_glatt"]))
    for r in sorted(R,key=lambda r:-r["max"])[:12]:print("  ",(r["c"]*[1,-1]+[476000,5469000]).round(),"Hub",round(r["max"]*100),"cm",round(r["m2"]),"m2")
    print("Stellen",len(O),"Gruppen",len(J),"Flaechen",len(R),"Hub cm",np.percentile([r["max"]*100 for r in R],[10,50,90,100]).round(1),"m2",round(sum(r["m2"] for r in R)),"Dreiecke",sum(len(r["T"]) for r in R))
