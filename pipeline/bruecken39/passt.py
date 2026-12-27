"""Findet je Bruecke Bruestungen und Pfeiler im fertigen Netz wieder -> teile.pkl"""
import messen as m,numpy as np,pickle,json,collections,time
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
m.lad();G=m.G
def eins(i):
    w=G["wege"][i];s,xy,z,zg=w["prof"];n=len(xy)
    if n<2:return None
    nr=np.zeros((n,2));t=np.gradient(xy,axis=0);t/=np.maximum(np.hypot(*t.T),1e-9)[:,None];nr=np.column_stack([-t[:,1],t[:,0]])
    P=m.AC(xy);T,A,N=m.hol(*(P.min(0)-12),*(P.max(0)+12));k=(A==4)&np.array([("/bridge_" in x) for x in N],bool) if len(N) else np.zeros(0,bool);V=T[k]
    o=dict(i=i,id=w["id"],art=w["art"],par=None,dw=None)
    if not len(V):return o
    kd=cKDTree(V.reshape(-1,3));best=(0,None)
    for dw in(w["w"]+1,w["w"]+.6,w["w"],4.6,5.0,4.5,w["w"]+.1):
        L=[np.column_stack([m.AC(xy+sg*nr*dw/2),z-100+1])[:,[0,2,1]] for sg in(1,-1)];h=np.stack([kd.query(x,distance_upper_bound=.03)[0]<.03 for x in L]);U=np.column_stack([m.AC(xy+nr*dw/2),z-100])[:,[0,2,1]];q=(kd.query(U,distance_upper_bound=.03)[0]<.03).mean()
        v=q*10+h.mean()
        if v>best[0]:best=(v,dw,h,q)
    if best[1]:
        o.update(dw=float(best[1]),kante=float(best[3]));C=V.mean(1);kc=cKDTree(C);h=[]
        for sg in(1,-1):
            e=xy+sg*nr*best[1]/2;a=np.column_stack([m.AC(e),z-100])[:,[0,2,1]];b=a+[0,1,0];c1=(a[:-1]+a[1:]+b[1:])/3;c2=(a[:-1]+b[1:]+b[:-1])/3;h.append(((kc.query(c1)[0]<.03)|(kc.query(c2)[0]<.03)))
        o["par"]=np.stack(h)
    return o
if __name__=="__main__":
    t0=time.time();B=[i for i,w in enumerate(G["wege"]) if w["bridge"]];B.sort(key=lambda i:tuple((G["wege"][i]["xy"].mean(0)//2000).tolist()))
    with ProcessPoolExecutor(12) as p:R=[r for r in p.map(eins,B,chunksize=10) if r]
    pickle.dump(R,open("teile.pkl","wb"));g=lambda r:G["wege"][r["i"]]
    for a in("strasse","gleis"):
        Q=[r for r in R if r["art"]==a];print(a,len(Q),"Kante gefunden",sum((r.get("kante") or 0)>.9 for r in Q),"ohne",sum(not r.get("kante") for r in Q),collections.Counter(round(r["dw"]-g(r)["w"],2) for r in Q if r["dw"]).most_common(6),"Bruestung Anteil",np.mean(np.concatenate([r["par"].ravel() for r in Q if r["par"] is not None])))
        print([(r["id"],g(r)["name"],bool(g(r)["deck"]),round(r.get("kante") or 0,2)) for r in Q if (r.get("kante") or 0)<=.9][:25])
    print(round(time.time()-t0),"s")
