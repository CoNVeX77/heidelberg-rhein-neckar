"""Bausatz fuer alle Standardbruecken -> bruecken.kn5 (nur zusaetzliche Bauteile, bestehende Modelle bleiben).
Gesims + Abdeckung + Verkleidung + Gelaender, Unterseite mit Traegern, Pfeilerkoepfe, Widerlager mit Fluegelmauern, geschlossene Raender, Fahrbahnuebergaenge."""
import messen as m,numpy as np,pickle,time,sys,collections,shapely
from shapely.strtree import STRtree
from concurrent.futures import ProcessPoolExecutor
import json
HA=json.loads((m.H/"hand.json").read_text()) if (m.H/"hand.json").exists() else {}
AUS={5209247,39035878,534193127,79509567,522802487,254010816,24271761,24808949,39035880,188890285,24808950,188863363}   # Alte, Theodor-Heuss-, Ernst-Walz-Bruecke
O0=.22
class Teile:
    def __init__(s):s.d=collections.defaultdict(lambda:[[],[],[],[],0])
    def add(s,mat,V,N,UV,T):
        if not len(T):return
        d=s.d[mat];V=np.asarray(V,float);T=np.asarray(T,int);N=np.asarray(N,float);c=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);f=(c*N[T].sum(1)).sum(1)<0;T=T.copy();T[f]=T[f][:,::-1];g=np.linalg.norm(c,axis=1)>1e-7
        d[0].append(V);d[1].append(N/np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]);d[2].append(np.asarray(UV,float));d[3].append(T[g]+d[4]);d[4]+=len(V)
    def band(s,mat,A,B,N,u,va,vb):
        n=len(A)
        if n<2:return
        i=np.arange(n-1);T=np.r_[np.c_[i,i+1,n+i+1],np.c_[i,n+i+1,n+i]];N=np.broadcast_to(N,A.shape);s.add(mat,np.r_[A,B],np.r_[N,N],np.r_[np.c_[u,np.broadcast_to(va,n)],np.c_[u,np.broadcast_to(vb,n)]],T)
    def zug(s,mat,E,y,out,prof,u,teil=4.,h=2.):
        """Profil (Folge von (q,dy), q auch je Punkt) entlang der Kante E (n,2 Grundriss), out = Auswaertsnormale; Aussenseite links in Laufrichtung (q,y)"""
        L=0
        for (q0,d0),(q1,d1) in zip(prof[:-1],prof[1:]):
            q0,q1=np.broadcast_to(q0,len(E)),np.broadcast_to(q1,len(E));A=np.c_[E[:,0]+out[:,0]*q0,y+d0,E[:,1]+out[:,1]*q0];B=np.c_[E[:,0]+out[:,0]*q1,y+d1,E[:,1]+out[:,1]*q1];l=float(np.median(np.hypot(q1-q0,np.asarray(d1)-np.asarray(d0))));nq=-(np.asarray(d1)-np.asarray(d0))*np.ones(len(E));ny=(q1-q0)*np.ones(len(E))
            s.band(mat,A,B,np.c_[out[:,0]*nq,ny,out[:,1]*nq],u/teil,L/h,(L+l)/h);L+=l
    def holm(s,mat,E,y,out,o):
        """dreikantiger Holm mit geteilten Ecken"""
        n=len(E);P=[(-.035,1.32,-1,-.4),(.035,1.32,1,-.4),(0,1.375,0,1)];V=[];N=[]
        for a,h,nx,ny in P:q=np.broadcast_to(o/2+a,n);V.append(np.c_[E[:,0]+out[:,0]*q,y+h,E[:,1]+out[:,1]*q]);N.append(np.c_[out[:,0]*nx,np.full(n,ny),out[:,1]*nx])
        i=np.arange(n-1);T=[]
        for a,b in((0,1),(1,2),(2,0)):T+=[np.c_[a*n+i,b*n+i,b*n+i+1],np.c_[a*n+i,b*n+i+1,a*n+i+1]]
        V=np.vstack(V);s.add(mat,V,np.vstack(N),np.c_[V[:,0]+V[:,2],V[:,1]],np.vstack(T))
    def stirn(s,mat,c,ou,tt,q0,q1,y0,y1):
        """eine Stirnflaeche, Normale tt"""
        a,b=c+ou*q0+tt*.031,c+ou*q1+tt*.031;s.band(mat,np.array([[a[0],y0,a[1]],[b[0],y0,b[1]]]),np.array([[a[0],y1,a[1]],[b[0],y1,b[1]]]),np.array([tt[0],0,tt[1]]),np.array([0,(q1-q0)/4]),y0/2,y1/2)
    def stab(s,mat,c,a,b,h,y0,y1):
        """dreiseitiger Pfosten"""
        p=[c+a*h,c-a*h*.5+b*h*.87,c-a*h*.5-b*h*.87];N=[[*(x-c)] for x in p];N=np.array([[x,0,y] for x,y in N]);V=np.array([[x[0],y,x[1]] for y in(y0,y1) for x in p]);T=[];[T.extend([[i,(i+1)%3,3+(i+1)%3],[i,3+(i+1)%3,3+i]]) for i in range(3)]
        s.add(mat,V,np.r_[N,N],np.c_[[0,.1,.2]*2,V[:,1]],T);return
        for i in range(3):
            u,v=p[i],p[(i+1)%3];n=(u+v)/2-c;s.band(mat,np.array([[u[0],y0,u[1]],[v[0],y0,v[1]]]),np.array([[u[0],y1,u[1]],[v[0],y1,v[1]]]),np.array([n[0],0,n[1]]),np.array([0,.1]),y0,y1)
    def kasten(s,mat,c,a,b,ha,hb,y0,y1,oben=True,unten=False,kegel=0.,uv=(4.,2.)):
        """Quader: Mitte c (2), Achsen a,b (2), Halbmasse, Hoehen; kegel = Zuschlag oben"""
        for ax,h1,bx,h2 in((a,ha,b,hb),(-a,ha,b,hb),(b,hb,a,ha),(-b,hb,a,ha)):
            p=[c+ax*h1-bx*h2,c+ax*h1+bx*h2];q=[c+ax*(h1+kegel)-bx*(h2+kegel),c+ax*(h1+kegel)+bx*(h2+kegel)];A=np.array([[p[0][0],y0,p[0][1]],[p[1][0],y0,p[1][1]]]);B=np.array([[q[0][0],y1,q[0][1]],[q[1][0],y1,q[1][1]]]);w=2*h2;o=float(c@bx)
            s.band(mat,A,B,np.array([ax[0],-.0001-kegel/max(y1-y0,.1),ax[1]]),np.array([o-h2,o+h2])/uv[0],y0/uv[1],y1/uv[1])
        for ja,y,n,k in((oben,y1,1,kegel),(unten,y0,-1,0)):
            if ja:V=np.array([[*(c+a*x*(ha+k)+b*z*(hb+k)),0] for x,z in((-1,-1),(1,-1),(1,1),(-1,1))]);V=np.c_[V[:,0],np.full(4,y),V[:,1]];s.add(mat,V,np.tile([0,n,0],(4,1)),V[:,[0,2]]/uv[0],[[0,1,2],[0,2,3]])
def ausduennen(P,y,tol=.012,weit=30.):
    X=np.c_[P,y];keep={0,len(X)-1}
    def r(a,b):
        if b-a<2:return
        d=X[b]-X[a];L=np.linalg.norm(d);t=np.clip((X[a+1:b]-X[a])@d/max(L*L,1e-9),0,1);e=np.linalg.norm(X[a+1:b]-X[a]-t[:,None]*d,axis=1);i=int(e.argmax())
        if e[i]>tol or L>weit:i=i if e[i]>tol else (b-a)//2-1;keep.add(a+1+i);r(a,a+1+i);r(a+1+i,b)
    r(0,len(X)-1);return np.array(sorted(keep))
G=None;TE=None;ST=None
def lad():
    global G,TE,ST
    m.lad();G=m.G;TE=pickle.load(open(m.H/"teile.pkl","rb"));W=G["wege"];B=[r for r in TE if r["dw"]]
    D=[shapely.LineString(m.AC(W[r["i"]]["prof"][1])).buffer(r["dw"]/2,cap_style="flat") for r in B];S=[i for i,w in enumerate(W) if not w["bridge"] and len(w["xy"])>1]
    U=[shapely.LineString(m.AC(W[i]["xy"])) for i in S];kn=collections.defaultdict(lambda:[0,0])
    for w in W:
        for n in{w["nodes"][0],w["nodes"][-1]}:kn[w["art"],n][bool(w["bridge"])]+=1
        if not w["bridge"]:
            for n in w["nodes"][1:-1]:kn[w["art"],n][0]+=1
    rs=[i for i,w in enumerate(W) if w["art"]=="strasse" and not w["tunnel"] and len(w["xy"])>1];ra=STRtree([shapely.LineString(m.AC(W[i]["xy"])) for i in rs])
    ST=dict(rs=rs,ra=ra,b=B,d=STRtree(D),s=S,u=STRtree(U),kn=dict(kn))
def treffer(T,P,sel):
    pi,y,ti=m.strahl(T[sel],P);H=[[] for _ in P]
    for a,b in zip(pi,y):H[a].append(b)
    return [np.array(h) for h in H]
GEL=("1GRASS","1DIRT","1SAND","1WALL_level","1WALL_kante","1ROAD_block","1ROAD_trk")
def spitzen(T,N,P,y,L,s,dw,s0e,q,ta):
    """einzelne Gelaende-/Stuetzwandpunkte, die unter oder neben dem Deck in die Hoehe stehen -> (x,y,z,y_neu)"""
    k=np.array([x.split("/")[1].startswith(GEL) and x.startswith("block_") for x in N],bool)
    if not k.any():return np.zeros((0,4))
    T=T[k].astype(float);u,i=np.unique(np.round(T.reshape(-1,3)*200).astype(np.int64),axis=0,return_inverse=True);i=i.reshape(-1,3);V=np.zeros((len(u),3));V[i.ravel()]=T.reshape(-1,3);n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);st=abs(n[:,1])<.42*np.linalg.norm(n,axis=1)
    from scipy.spatial import cKDTree
    d,j=cKDTree(P).query(V[:,[0,2]]);r=V[:,[0,2]]-P[j];sp=s[j]+(r*ta[j]).sum(1);qp=abs((r*q[j]).sum(1));h=V[:,1].copy();fest=np.ones(len(V),bool)
    unter=(sp>max(s0e[0],0)+.35)&(sp<L-max(s0e[1],0)-.35)&(qp<dw/2+.6);nah=(qp<dw/2+12)&(sp>-10)&(sp<L+10);E=np.unique(np.sort(np.r_[i[:,[0,1]],i[:,[1,2]],i[:,[2,0]]],1),axis=0);E=np.r_[E,E[:,::-1]]
    steil=np.zeros(len(V),bool);np.logical_or.at(steil,i[st].ravel(),True)
    for _ in range(4):
        mx=np.full(len(V),-1e9);np.maximum.at(mx,E[:,0],h[E[:,1]]);mn=np.full(len(V),1e9);np.minimum.at(mn,E[:,0],h[E[:,1]])
        f=(nah&(h-mx>.8))|(unter&steil&(h-mn>1.2)&(h<y[j]+.3)&(h>y[j]-3.2))
        if not f.any():break
        lo=h[E[:,1]]<h[E[:,0]]-.5;c=np.zeros(len(V));w=np.zeros(len(V));e=E[lo];g=1/np.maximum(np.linalg.norm(V[e[:,0]][:,[0,2]]-V[e[:,1]][:,[0,2]],axis=1),.2);np.add.at(c,e[:,0],g*h[e[:,1]]);np.add.at(w,e[:,0],g);f&=w>0;h[f]=c[f]/w[f]
    f=h<V[:,1]-.3;return np.c_[V[f],h[f]]
def eins(r):
    W=G["wege"];w=W[r["i"]];st=collections.Counter()
    if w["id"] in AUS or w["deck"] or not r["dw"] or r["kante"]<.4 or(w["id"]==230769447):return None
    X=Teile();s,xy,z,zg=w["prof"];n=len(s);dw=r["dw"];L=float(s[-1]);t=np.gradient(xy,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];nr=np.c_[-t[:,1],t[:,0]]
    P=m.AC(xy);y=z-100;ta=t*[1,-1];q=nr*[1,-1];dick=float(np.clip(.9+.012*min(L,150),.9,2.5));T,A,N_=m.hol(*(P.min(0)-dw/2-13),*(P.max(0)+dw/2+13));hoch=float((z-zg).max())
    dick0=dick
    if L>4:
        c=99.;voll=quer=False;D0=shapely.LineString(P).buffer(dw/2,cap_style="flat")
        for j in ST["ra"].query(D0,"intersects"):
            u=W[ST["rs"][j]];x,h=(u["prof"][1],u["prof"][2]) if u["bridge"] else (u["rprof"] or (None,None))
            if u["id"]==w["id"] or x is None:continue
            x=m.AC(np.asarray(x));g=shapely.intersection(ST["ra"].geometries[j].buffer(u["w"]/2-.3,cap_style="flat"),D0);k=shapely.distance(g,shapely.points(x))<u["w"]/2+.5
            for v,hh in zip(x[k],np.asarray(h)[k]-100):
                lu=y[int(np.argmin(np.hypot(*(P-v).T)))]-hh
                if lu>2.6:c=min(c,lu-dick0-4.6)
                elif lu>dick0+.15:quer=True         # niedrige Unterfuehrung: schlank bleibt schlank
                elif lu>.55:voll=True      # Fahrbahn liegt innerhalb des Ueberbaus: Unterseite bleibt darunter
        if len(T) and (A==6).any():
            ii=np.flatnonzero((s>.9)&(s<L-.9));pi,h,_=m.strahl(T[A==6],P[ii]);lu=y[ii][pi]-h;k=lu>3.4
            if k.any():c=min(c,float(lu[k].min())-dick0-5.2)
        if w["id"] in HA.get("schlank",[]):dick=.5
        elif c<-.03 and (quer or not voll):dick=float(max(min(.5,dick0),dick0+c))
    hebe=np.vstack([np.c_[(P+q*sg*dw/2)[:,0],y-dick0,(P+q*sg*dw/2)[:,1],np.full(n,dick0-dick)] for sg in(1,-1)]) if dick0-dick>.02 else np.zeros((0,4));st["schlanker"]+=int(len(hebe)>0)
    strasse=T[A%10==1] if len(T) else T;gel=np.isin(A,(1,3));fest=np.isin(A,(1,6))
    # Nachbardecks
    poly=shapely.LineString(P).buffer(dw/2+1.2,cap_style="flat");NB=[ST["b"][j] for j in ST["d"].query(poly,"intersects") if ST["b"][j]["i"]!=r["i"]]
    def nachbar(E,out):
        """je Punkt: Abstand nach aussen zum Nachbardeck gleicher Hoehe, und ob der Punkt darauf liegt"""
        g=np.full(len(E),9.);inn=np.zeros(len(E),bool)
        for b in NB:
            v=W[b["i"]];VP=m.AC(v["prof"][1]);l=shapely.LineString(VP);pp=shapely.points(E);sp=shapely.line_locate_point(l,pp);LL=np.r_[0,np.cumsum(np.hypot(*np.diff(VP,axis=0).T))];yy=np.interp(sp,LL,v["prof"][2])-100;ok=abs(yy-y_)<1.6
            d=shapely.distance(l,pp)-b["dw"]/2;am=(sp>.05)&(sp<LL[-1]-.05);fu=VP[np.clip(np.searchsorted(LL,sp),0,len(LL)-1)];auss=((fu-E)*out).sum(1)>0;k=ok&am&auss&(d<g);g[k]=d[k];inn|=(abs(yy-y_)<.5)&am&(d<-.12)
        return g,inn
    BA=[]
    for j in ST["ra"].query(poly.buffer(9),"intersects"):
        u=W[ST["rs"][j]]
        if u["id"]==w["id"]:continue
        BA.append((ST["ra"].geometries[j],u))
    def bahn(c,yy):
        """liegt der Punkt in einer fremden Fahrbahn auf gleicher Hoehe?"""
        pt=shapely.Point(c)
        for ul,u in BA:
            if ul.distance(pt)>u["w"]/2-.15:continue
            x,h=(u["prof"][1],u["prof"][2]) if u["bridge"] else (u["rprof"] or (None,None))
            if x is None:continue
            if abs(np.asarray(h)[int(np.argmin(np.hypot(*(m.AC(np.asarray(x))-c).T)))]-100-yy)<1.7:return True
        return False
    def darunter(c,yy):
        pt=shapely.Point(c)
        for ul,u in BA:
            if ul.distance(pt)>u["w"]/2+.5:continue
            x,h=(u["prof"][1],u["prof"][2]) if u["bridge"] else (u["rprof"] or (None,None))
            if x is not None and 1.2<yy-(np.asarray(h)[int(np.argmin(np.hypot(*(m.AC(np.asarray(x))-c).T)))]-100)<5.3:return True
        return False
    land=[(lambda c:c[0]>0 or c[1]<2)(ST["kn"][w["art"],w["nodes"][e]]) for e in(0,-1)]
    def drin(c,yy):
        pt=shapely.Point(c)
        for ul,u in BA:
            if ul.distance(pt)>u["w"]/2-.45:continue
            x,h=(u["prof"][1],u["prof"][2]) if u["bridge"] else (u["rprof"] or (None,None))
            if x is not None and abs(np.asarray(h)[int(np.argmin(np.hypot(*(m.AC(np.asarray(x))-c).T)))]-100-yy)<.6:return True
        return False
    # Seiten
    stra=np.zeros((2,n),bool);s0e=[0.,0.]
    inn_=np.zeros((2,n),bool)
    for k,sg in enumerate((1,-1)):
        E=P+q*sg*dw/2;out=q*sg;y_=y;g,inn=nachbar(E,out);inn_[k]=inn;rb=np.array([len(BA)>0 and drin(E[a],y[a]) for a in range(n)]);
        if rb.any() and len(strasse):
            ja=np.ones(n,bool)
            for ds in(.8,2.3):ja&=np.array([len(h)>0 and bool((abs(h-v)<.9).any()) for h,v in zip(treffer(strasse,E+out*ds,slice(None)),y)])
            rb&=ja
        stra[k]=rb;seg=r["par"][k].copy()&~(inn[:-1]&inn[1:])&~(rb[:-1]|rb[1:]);neu=np.zeros(n-1,bool)
        # offene Raender an Landenden: Bruestung ergaenzen, wenn aussen keine befahrbare Flaeche anschliesst
        for e,rng in((0,range(0,min(5,n-1))),(1,range(n-2,max(n-7,-1),-1))):
            for i in rng:
                if seg[i]:break
                c=(E[i]+E[i+1])/2;h=treffer(strasse,np.array([c+out[i]*.45,c+out[i]*1.2]),slice(None)) if len(strasse) else [[],[]];yy=(y[i]+y[i+1])/2
                if any(len(x) and (abs(np.asarray(x)-yy)<.9).any() for x in h) or inn[i] or inn[i+1] or bahn(E[i],y[i]) or bahn(E[i+1],y[i+1]):break
                hg=treffer(T,(c+out[i]*1.6)[None],gel)[0];hg=hg[hg<yy+.5]
                if len(hg) and yy-hg.max()<.8:break
                neu[i]=True
        tief=np.array([len(BA)>0 and darunter(E[a]+out[a]*.3,y[a]) for a in range(n)]);neu&=~(tief[:-1]|tief[1:]);tief|=np.r_[tief[1:],False]|np.r_[False,tief[:-1]]
        if w["id"] in HA.get("wand_aus",[]):neu[:]=False
        ges=seg|neu;f=np.clip((g/2-.03)/O0,0,1);f[tief]=0;st["ohne_ueberstand"]+=int(tief.any());i=0;st["neu_m"]+=int(neu.sum()*2)
        while i<n-1:
            if not ges[i]:i+=1;continue
            j=i
            while j<n-1 and ges[j]:j+=1
            I=np.arange(i,j+1);kk=ausduennen(E[I],y[I]);I=I[kk];Ei,yi,ou,u=E[I],y[I],out[I],s[I];fi=f[I];o=O0*fi;g1=o+.12*fi
            X.zug("bk_gesims",Ei,yi,ou,[(-.05,.97),(-.05,1.07),(o+.05*np.maximum(fi,.3),1.07),(o+.05*np.maximum(fi,.3),.95)],u)
            X.zug("bk_beton",Ei,yi,ou,[(-.012,.0),(-.012,.97)],u)
            X.zug("bk_beton",Ei,yi,ou,[(o+.012,.97),(o+.012,.02)],u)
            X.zug("bk_gesims",Ei,yi,ou,[(o+.012,.02),(g1+.012,-.03),(g1+.012,-.42),(.012,-.46)],u)
            for a,sg2 in((0,-1),(-1,1)):       # Stirnseiten
                e,yy,tt=Ei[a],yi[a],ta[I[a]]*sg2;oo=float(o[a])
                X.stirn("bk_gesims",e,ou[a],tt,-.05,oo+.05,yy,yy+1.07)
            if neu[i:j].any():
                for x in range(i,j):
                    if neu[x]:
                        a,b=E[x],E[x+1];V=np.array([[a[0],y[x]-.3,a[1]],[b[0],y[x+1]-.3,b[1]],[b[0],y[x+1]+1.0,b[1]],[a[0],y[x]+1.0,a[1]]]);X.add("WAND",V,np.tile([*(-out[x][:1]),0,-out[x][1]],(4,1)),np.zeros((4,2)),[[0,1,2],[0,2,3]]);X.add("WAND",V,np.tile([out[x][0],0,out[x][1]],(4,1)),np.zeros((4,2)),[[0,1,2],[0,2,3]])
            if hoch>2 and s[j]-s[i]>3:         # Holm und Pfosten
                X.holm("bk_stahl",Ei,yi,ou,o)
                sp=np.arange(s[i]+.4,s[j]-.2,4.)
                for x in sp:
                    a=min(int(np.searchsorted(s,x)),n-1);b=max(a-1,0);ff=(x-s[b])/max(s[a]-s[b],1e-6);c=E[b]+(E[a]-E[b])*ff+out[b]*O0*f[b]/2;yy=y[b]+(y[a]-y[b])*ff;X.stab("bk_stahl",c,ta[b],out[b],.036,yy+1.06,yy+1.32)
            i=j
        # Aussenflaeche des Ueberbaus unter dem Gesims
        kk=ausduennen(E,y);ok=~inn
        if dick>.5 and ok.mean()>.3:X.zug("bk_beton",E[kk],y[kk],out[kk],[(.012,-.44),(.012,-dick-.02)],s[kk])
    # Unterseite und Traeger
    kk=ausduennen(P,y);A0=P[kk]+q[kk]*(dw/2-.0);B0=P[kk]-q[kk]*(dw/2-.0);yu=y[kk]-dick-.02
    X.band("bk_unten",np.c_[A0[:,0],yu,A0[:,1]],np.c_[B0[:,0],yu,B0[:,1]],[0,-1,0],s[kk]/4,0,dw/4)
    if L>12:
        ii=np.arange(1,n-1,2);Q=np.vstack([P[ii]+q[ii]*dw*a for a in(-.4,0,.4)]);yy=np.tile(y[ii]-dick,3);c=99.
        for sel,mi in((A==1,4.6),(A==6,5.7)):
            for h,v in zip(treffer(T,Q,sel),yy):
                h=h[h<v-1.5]
                if len(h):c=min(c,v-h.max()-mi)
        d=min(.5,c)
        if d>=.2:
            nb=max(2,int(round(dw/2.7)));I=kk[(s[kk]>.0)]
            sel=(s>=.9)&(s<=L-.9);J=np.flatnonzero(sel);J=J[ausduennen(P[J],y[J])] if len(J)>1 else J
            if len(J)>1:
                for a in np.linspace(-dw/2+.55,dw/2-.55,nb):X.zug("bk_unten",P[J]+q[J]*a,y[J]-dick-.02,q[J],[(.24,.0),(.24,-d),(-.24,-d),(-.24,.0)],s[J])
                st["traeger"]+=1
    # Pfeiler wiederfinden und verkleiden
    if L>24:
        V=T[A==4].reshape(-1,3)
        if len(V):
            from scipy.spatial import cKDTree
            kd=cKDTree(V)
            for ps in np.linspace(0,L,int(L//32)+2)[1:-1]:
                j=int(np.argmin(abs(s-ps)));top=y[j]-dick;bot=zg[j]-101.;hw=max(1.2,dw*.3)
                if z[j]-dick0-zg[j]<2.5:continue
                C=np.array([P[j]+q[j]*a*hw+ta[j]*b*.8 for a,b in((-1,-1),(1,-1),(1,1),(-1,1))])
                if kd.query(np.c_[C[:,0],np.full(4,y[j]-dick0),C[:,1]])[0].max()>.04:continue
                if any(np.hypot(*(P[j]-c0))<3 for c0 in HA.get("pfeiler_aus",[])):continue
                X.kasten("bk_beton",P[j],q[j],ta[j],hw+.015,.815,bot,top-.7,oben=False);kb=min(.55,dw/2-hw-.05)
                if kb>.1:X.kasten("bk_gesims",P[j],q[j],ta[j],hw+.03,.83,top-.95,top-.02,oben=False,kegel=kb*.7)
                X.kasten("bk_gesims",P[j],q[j],ta[j],hw+.22,1.02,bot,zg[j]-100+.3);st["pfeiler"]+=1
    # Landenden
    ho=[ST["s"][j] for j in ST["u"].query(shapely.LineString(P).buffer(dw/2+9),"intersects")];anl={w["nodes"][0],w["nodes"][-1]}
    unten=[]
    for j in ho:
        u=W[j]
        if u["tunnel"] and u["art"]=="gleis":continue
        ul=shapely.LineString(m.AC(u["xy"]));unten.append((ul,u["w"]/2 if u["art"]=="strasse" else 1.9,u,set(u["nodes"])&anl))
    def tiefer(c,y0,R):
        """nur Wege, die an dieser Stelle deutlich unter dem Deck liegen, sind Hindernisse"""
        o=[]
        for ul,hw,u,an in unten:
            if an or ul.distance(R)>hw+.6:continue
            pt=ul.interpolate(ul.project(shapely.Point(c)));pt=np.array([pt.x,pt.y])
            if u.get("rprof") is not None:
                x=m.AC(np.asarray(u["rprof"][0]));h=np.asarray(u["rprof"][1])[int(np.argmin(np.hypot(*(x-pt).T)))]-100
            else:
                h=treffer(T,pt[None],np.isin(A,(3,6)))[0];h=h[h<y0+1.5];h=h.max() if len(h) else y0-9
            if h<y0-1.5:o.append((ul,hw))
        return o
    for e,(i0,d) in enumerate(((0,1),(n-1,-1))):
        if not land[e]:continue
        tt=ta[i0]*d;c=P[i0];y0=y[i0];qq=q[i0]
        # Fahrbahnuebergang
        if w["art"]=="strasse" and w["w"]>4 and L>8:
            Q=np.linspace(-w["w"]/2+.05,w["w"]/2-.05,max(5,int(w["w"]/1.2)));o=[]
            for ds in(-.16,.16):
                h=treffer(strasse,c+tt*ds+qq*Q[:,None],slice(None));o.append([max([v for v in x if abs(v-y0)<.6],default=np.nan) for x in h])
            o=np.array(o)
            if np.isfinite(o).all() and abs(o[0]-o[1]).max()<.05:
                AA=c-tt*.16+qq*Q[:,None];BB=c+tt*.16+qq*Q[:,None];X.band("bk_fuge",np.c_[AA[:,0],o[0]+.014,AA[:,1]],np.c_[BB[:,0],o[1]+.014,BB[:,1]],[0,1,0],Q/1.,0,1);st["fuge"]+=1
        # Widerlager
        qs=np.linspace(-dw/2,dw/2,5);yb=y0-dick-.02;ok=None
        for s0 in(2.4,1.6,.9,.4,.0,-.5):
            if s0>.22*L:continue
            re=shapely.Polygon([c+tt*a+qq*b for a,b in((s0+.05,-dw/2-.4),(s0+.05,dw/2+.4),(-1.2,dw/2+.4),(-1.2,-dw/2-.4))])
            if not tiefer(c,y0,re):ok=s0;break
        if ok is None:st["wl_kein_platz"]+=1;continue
        s0=ok;s0e[e]=s0;Fp=c+tt*(s0+.3)+qq*qs[:,None];hg=[x[x<yb+.3] for x in treffer(T,Fp,gel)];hg=[x.max() if len(x) else np.nan for x in hg]
        if not np.isfinite(hg).any():continue
        bo=float(np.nanmin(hg))-.6
        if yb-np.nanmin(hg)>.35:
            X.kasten("bk_beton",c+tt*((s0-1.2)/2),tt,qq,(s0+1.2)/2,dw/2+.03,bo,yb,oben=False);st["widerlager"]+=1
            X.kasten("bk_gesims",c+tt*((s0-1.2)/2),tt,qq,(s0+1.2)/2+.12,dw/2+.1,yb-.45,yb+.01,oben=False,unten=True)
        # Fluegelmauern: Verlaengerung der Kante nach aussen, solange das Gelaende neben der Zufahrt tiefer liegt
        for k,sg in enumerate((1,-1)):
            if inn_[k][i0] or w["id"] in HA.get("wand_aus",[]):continue
            ou=qq*sg;E0=c+ou*dw/2;S=np.arange(0,8.1,1.);R=E0-tt*S[:,None]
            hr=treffer(strasse,R-ou*.9,slice(None));yr=[];lz=y0
            for x in hr:
                x=[v for v in x if abs(v-lz)<.35];lz=max(x) if x else np.nan;yr.append(lz)
                if not x:break
            hg=treffer(T,R+ou*1.7,gel);be=treffer(strasse,R+ou*.45,slice(None));be2=treffer(strasse,R+ou*1.1,slice(None));l=0
            for a in range(len(yr)):
                if not np.isfinite(yr[a]):break
                if any(len(x) and (abs(x-yr[a])<.9).any() for x in(be[a],be2[a])):break
                x=hg[a][hg[a]<yr[a]+.6]
                if (a and len(x) and yr[a]-x.max()<.75) or bahn(R[a]+ou*.1,yr[a]):break
                l=a+1
            if l<3:continue
            ln=shapely.LineString([R[0],R[l-1]]).buffer(.45)
            if tiefer(R[0],y0,ln):st["fluegel_blockiert"]+=1;continue
            I=np.arange(l);yy=np.array(yr[:l]);yy=np.convolve(np.r_[yy[0],yy,yy[-1]],[.25,.5,.25],"valid");Ei=R[I];om=np.tile(ou,(l,1));u=S[I];lo=np.array([min([v for v in hg[a] if v<yy[a]+.6],default=yy[a]-3) for a in I])-.5;lo=np.minimum(lo,yy-.6)
            # Kopf 1,07 m hoch, Mauer bis unter das Gelaende
            X.zug("bk_gesims",Ei,yy,om,[(-.05,.97),(-.05,1.07),(O0+.05,1.07),(O0+.05,.95)],u);X.zug("bk_beton",Ei,yy,om,[(0,-.3),(0,.97)],u);X.zug("bk_beton",Ei,yy,om,[(O0,.97),(O0,lo-yy)],u)
            X.stirn("bk_gesims",Ei[-1],ou,-tt,-.05,O0+.05,lo[-1],yy[-1]+1.07)
            if hoch>2:X.holm("bk_stahl",Ei,yy,om,O0);[X.stab("bk_stahl",Ei[a]+ou*O0/2,tt,ou,.036,yy[a]+1.06,yy[a]+1.32) for a in range(0,l,2)]
            for a in range(l-1):
                V=np.array([[Ei[a][0],yy[a]-.3,Ei[a][1]],[Ei[a+1][0],yy[a+1]-.3,Ei[a+1][1]],[Ei[a+1][0],yy[a+1]+1.,Ei[a+1][1]],[Ei[a][0],yy[a]+1.,Ei[a][1]]])
                for v in(1,-1):X.add("WAND",V,np.tile([ou[0]*v,0,ou[1]*v],(4,1)),np.zeros((4,2)),[[0,1,2],[0,2,3]])
            st["fluegel"]+=1
    o={k:(np.concatenate(d[0]).astype(np.float32),np.concatenate(d[1]).astype(np.float32),np.concatenate(d[2]).astype(np.float32),np.concatenate(d[3])) for k,d in X.d.items() if d[0]}
    sz=spitzen(T,N_,P,y,L,s,dw,s0e,q,ta) if hoch>2 else np.zeros((0,4));st["spitzen"]+=len(sz);st["strasse_m"]+=int(stra.sum()*2)
    return dict(id=w["id"],i=r["i"],innen=inn_,strasse=stra,spitz=sz,hebe=hebe,st=st,teile=o)
def viele(a):
    o=[]
    for r in a:
        try:
            x=eins(r)
            if x:o.append(x)
        except Exception as ex:
            import traceback;o.append(dict(id=r["id"],fehler=traceback.format_exc()[-500:]))
    return o
if __name__=="__main__":
    t0=time.time();lad();W=G["wege"];B=sorted(TE,key=lambda r:tuple((W[r["i"]]["xy"].mean(0)//2000).tolist()))
    with ProcessPoolExecutor(12) as p:R=[x for y in p.map(viele,[B[i:i+10] for i in range(0,len(B),10)]) for x in y]
    F=[x for x in R if "fehler" in x];R=[x for x in R if "fehler" not in x];pickle.dump(R,open(m.H/"ausbau.pkl","wb"),protocol=4)
    c=collections.Counter()
    for x in R:c.update(x["st"])
    print("Bruecken",len(R),"Fehler",len(F),*[f["fehler"] for f in F[:2]]);print(dict(c));z=collections.Counter()
    for x in R:
        for k,v in x["teile"].items():z[k+" Ecken"]+=len(v[0]);z[k+" Dreiecke"]+=len(v[3])
    print(dict(z));print("innen",sum(x["innen"].sum() for x in R)*2,"m",round(time.time()-t0),"s")
