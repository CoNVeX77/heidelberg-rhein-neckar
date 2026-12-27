"""Asphaltkeile an Hoehenstufen in der Fahrspur (Deck auf Deck, Deck auf Zufahrt). Liest tri2, schreibt keile.pkl"""
import messen as m,numpy as np,pickle,sys,time,collections
from concurrent.futures import ProcessPoolExecutor
DS=.25;MIN=.02
def eins(i):
    w=m.G["wege"][i];b=w["w"];q,i0,i1=m.lauf(m.G["wege"],w,None,m.G["ende"]);P=m.AC(q);d=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];s=np.arange(max(d[i0]-32,0),min(d[i1]+32,d[-1]),DS)
    if len(s)<20:return []
    X=np.column_stack([np.interp(s,d,P[:,k]) for k in(0,1)]);g=np.gradient(X,axis=0);k=np.ones(9)/9;g=np.column_stack([np.convolve(np.pad(g[:,a],4,mode="edge"),k,"valid") for a in(0,1)]);g/=np.maximum(np.hypot(*g.T),1e-9)[:,None];n=np.column_stack([-g[:,1],g[:,0]])
    T,A,N=m.hol(*(X.min(0)-b/2-2),*(X.max(0)+b/2+2));R=A==1;T=T[R];sw=np.array(["/1ROAD_sw" in x or "bahnsteig" in x or "isl" in x for x in N[R]],bool)
    Z=w["prof"];a0,a1=np.searchsorted(s,[d[i0],d[i1]]);a1=min(a1,len(s)-1);soll=np.interp(s[a0:a1+1]-d[i0],Z[0],Z[2])-100;Q=np.arange(-.46*b,.461*b,.92*b/max(4,round(.92*b/.5)));Y=np.full((len(Q),len(s)),np.nan);SW=np.zeros(Y.shape,bool)
    for j,qq in enumerate(Q):
        pi,y,ti=m.strahl(T,X+n*qq+g*.013);o=m.spur(pi,y,len(s),None,soll,a0,a1);Y[j]=o;e=np.flatnonzero(sw[ti]&(abs(y-o[pi])<1e-6));SW[j,pi[e]]=True
    # Einzelluecken schliessen, Stufe = Sprung gegen das Gefaelle der Umgebung
    D=np.diff(Y,axis=1);O=[]
    for j in range(len(Q)):
        for a in range(4,len(s)-5):
            u=np.r_[D[j,a-4:a-1],D[j,a+2:a+5]];
            if not np.isfinite(D[j,a]) or np.isfinite(u).sum()<4:continue
            h=D[j,a]-np.nanmedian(u)
            if abs(h)>MIN and abs(h)<.55 and abs(h)>=np.nanmax(abs(D[j,a-1:a+2]))*.8 and not(SW[j,a-1:a+3].any()):O.append((j,a,h))
    # Gruppen benachbarter Bahnen gleicher Richtung
    fr=sorted(O,key=lambda o:-abs(o[2]));K=[]
    while fr:
        st=fr.pop(0);c=[st]
        for d in(-1,1):
            j,a,h=st;v=0.
            while True:
                k=[o for o in fr if o[0]==j+d and o[2]*h>0 and abs(o[1]-a-v)<=(44 if v==0 else 8+.7*abs(v))]
                if not k:break
                o=min(k,key=lambda o:abs(o[1]-a-v)+20*abs(abs(o[2])-abs(h)));fr.remove(o);c.append(o);v=float(o[1]-a);j,a,h=o
        if len(c)>=2:K.append(c)
    out=[]
    for c in K:
        ri=-np.sign(c[0][2]);J=collections.defaultdict(list);[J[j].append((a,h)) for j,a,h in c]   # ri: Richtung der tieferen Seite
        js=np.arange(max(min(J)-1,0),min(max(J)+1,len(Q)-1)+1);M=max(abs(h) for _,_,h in c);L=min(max(2.5,110*M),14.);nc=9;V=np.zeros((len(js),nc,3));Li=np.zeros((len(js),nc));ok=np.ones((len(js),nc),bool)
        kn=sorted(J);sa=np.interp(js,kn,[np.mean([a for a,_ in J[j]]) for j in kn]);hh=np.array([max(abs(h) for _,h in J[j]) if j in J else 0. for j in js]);t=np.linspace(0,1,nc)**1.3
        for u,j in enumerate(js):
            st0=s[int(round(sa[u]))]+(DS if ri>0 else 0)
            # Kante auf 2 cm genau
            if hh[u]>0:
                f=np.arange(-DS*1.1,DS*1.1,.02)+s[int(round(sa[u]))]+DS/2;XX=np.column_stack([np.interp(f,s,X[:,k]) for k in(0,1)]);z=int(round(sa[u]));pi,y,_=m.strahl(T,XX+n[z]*Q[j]);yy=np.array([max([v for v in y[pi==k] if abs(v-np.nanmean(Y[j,z:z+2]))<hh[u]+.05],default=np.nan) for k in range(len(f))]);dd=abs(np.diff(yy))
                if np.isfinite(dd).any():e=int(np.nanargmax(dd));st0=f[e+1] if ri>0 else f[e]
            ss=st0+ri*(t*L);ss[0]-=ri*.04 if hh[u]>0 else 0;XX=np.column_stack([np.interp(ss,s,X[:,k]) for k in(0,1)]);nn=np.column_stack([np.interp(ss,s,n[:,k]) for k in(0,1)]);z0=int(round(sa[u]));un=np.isfinite(Y[j])&((np.arange(len(s))>=z0+1) if ri>0 else (np.arange(len(s))<=z0));un=un if un.sum()>1 else np.isfinite(Y[j]);yl=np.interp(ss,s[un],Y[j][un]);pi,y,_=m.strahl(T,XX+nn*Q[j])
            for k in range(nc):
                h=[v for v in y[pi==k] if abs(v-yl[k])<(.06 if hh[u]>0 and k==0 else .12)]
                if not h or ss[k]<s[0] or ss[k]>s[-1]:ok[u,k]=k==0 and len(y[pi==k])>0;yy=yl[k]
                else:yy=min(h,key=lambda v:abs(v-yl[k]))
                li=hh[u]*(1-t[k]*t[k]*(3-2*t[k]));Li[u,k]=li;V[u,k]=[XX[k,0]+nn[k,0]*Q[j],yy+li+(.003 if 0<k<nc-1 else -.004),XX[k,1]+nn[k,1]*Q[j]]
        F=[];I=np.arange(len(js)*nc).reshape(len(js),nc)
        for u in range(len(js)-1):
            for k in range(nc-1):
                if ok[u:u+2,k:k+2].all():F+=[[I[u,k],I[u,k+1],I[u+1,k+1]],[I[u,k],I[u+1,k+1],I[u+1,k]]]
        if F:out.append(dict(id=w["id"],M=float(M),V=V.reshape(-1,3),li=Li.ravel(),T=np.array(F)))
    return out
def viele(a):
    o=[]
    for i in a:
        try:o+=eins(i)
        except Exception as ex:
            import traceback;o.append(dict(fehler=traceback.format_exc()[-400:]))
    return o
if __name__=="__main__":
    t0=time.time();m.lad();W=m.G["wege"];HAND={39035878,534193127,79509567,522802487,254010816,24271761,24808949}
    B=[i for i,w in enumerate(W) if w["bridge"] and w["art"]=="strasse" and not w["deck"] and w["prof"][0][-1]>1 and w["id"] not in {172268784}];B.sort(key=lambda i:tuple((W[i]["xy"].mean(0)//2000).tolist()))
    with ProcessPoolExecutor(12) as p:R=[x for y in p.map(viele,[B[i:i+6] for i in range(0,len(B),6)]) for x in y]
    import json;hj=json.loads((m.H/"hand.json").read_text()) if (m.H/"hand.json").exists() else {};aus=set(hj.get("keil_aus",[]));R=[x for x in R if "fehler" in x or(x["id"] not in aus and x["M"]<=hj.get("keil_max",{}).get(str(x["id"]),hj.get("max",.16)))];R=[x for x in R if "fehler" in x or x["M"]<=.25 or x["id"] not in(146717235,270465949,30920804)];ST=np.array(hj.get("stellen",[]),float).reshape(-1,2);R=[x for x in R if "fehler" in x or not len(ST) or np.hypot(x["V"][:,None,0]-ST[None,:,0],x["V"][:,None,2]-ST[None,:,1]).min()>1.2];F=[x for x in R if "fehler" in x];R=[x for x in R if "fehler" not in x];zw="zwei" in sys.argv;R=(pickle.load(open(m.H/"keile.pkl","rb"))+R) if zw else R;pickle.dump(R,open(m.H/"keile.pkl","wb"));M=np.array([x["M"] for x in R])*100
    print("Keile",len(R),"an Bruecken",len({x["id"] for x in R}),"Hoehe cm",np.percentile(M,[10,50,90,100]).round(1),"Dreiecke",sum(len(x["T"]) for x in R),"Fehler",len(F),*[f["fehler"] for f in F[:2]],round(time.time()-t0),"s")
