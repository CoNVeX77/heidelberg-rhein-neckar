"""Verkehrsspuren auf die geaenderten Fahrbahnhoehen legen: ki.py tri3 -> ki/fast_lane.aip"""
import messen as m,numpy as np,zipfile,re,sys,collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=m.H
def eins(a):
    e,n,P=a;o=[]
    for tri in("tri_alt",sys.argv[1]):
        m.TRI=H/tri
        m._C.clear()
        T,A,N=m.hol(P[:,0].min()-2,P[:,2].min()-2,P[:,0].max()+2,P[:,2].max()+2);T=T[A==1];b=np.full(len(P),np.nan);d=np.full(len(P),1.2);top=np.full(len(P),np.nan);pi,y,_=m.strahl(T,P[:,[0,2]])
        Y=P[:,1]-(P[:,3] if tri!="tri_alt" else 0)      # erwartete Hoehe, in den Senken tiefer
        for i,v in zip(pi,y):
            if abs(v-Y[i])<d[i]:d[i]=abs(v-Y[i]);b[i]=v
            if -.4<v-Y[i]<.6 and not top[i]>v:top[i]=v
        o.append(b)
    o.append(top)
    return o
if __name__=="__main__":
    m.lad();q=H/"ki/alt.aip";z=zipfile.ZipFile(q);D={i.filename:z.read(i) for i in z.infolist()};R={n:np.frombuffer(b,"<f4",offset=8).reshape(-1,5).copy() for n,b in D.items() if n.endswith(".ai")};K=list(R);A=np.vstack([R[n][:,:3] for n in K]);print("Spuren",len(K),"Punkte",len(A))
    import pickle;from scipy.spatial import cKDTree
    k=pickle.load(open(H/"korr.pkl","rb"));S=np.vstack([k["keil"][:,:,[0,2]].reshape(-1,2)]+[f["X"] for f in k["felder"]]+[f["X"] for f in k["senke"]]+[f["X"] for f in k["profil"]]+([k["ecken"]["alle"][:,[0,2]]] if "ecken" in k and len(k["ecken"]["alle"]) else []));ab=np.zeros(len(A))
    for f in k["senke"]:
        dd,j=cKDTree(f["X"]).query(A[:,[0,2]]);g=(dd<f["w"]/2+.5)&(abs(A[:,1]-f["z"][j])<.9);ab[g]=(f["z"]-f["t"])[j][g]
    for f in k["profil"]:
        dd,j=cKDTree(f["X"]).query(A[:,[0,2]]);g=(dd<f["b"][j]/2+.5)&(abs(A[:,1]-f["z"][j])<.9);ab[g]=(f["z"]-f["t"])[j][g];print("Profil",f["id"],"Spurpunkte",int(g.sum()))
    print("Punkte in Senken",int((ab>.02).sum()),"max",ab.max().round(2));A4=np.c_[A,ab];nahe=cKDTree(S).query(A[:,[0,2]])[0]<4
    import json
    # Umkreise aus "ki_oben" ganz mitnehmen, sonst entsteht am Rand der geaenderten Flaechen ein Knick in der Spur
    for x,y_,z_,r,*_g in json.loads((H/"hand.json").read_text()).get("ki_oben",[]):nahe|=(np.hypot(A[:,0]-x,A[:,2]-z_)<r)&(abs(A[:,1]-y_)<1.6)
    # Stellen der Regel gegen Kuppen (kuppen.json): Gewicht 1 im Kasten der Haut, auf 9 m auslaufend
    kg=np.zeros(len(A))
    for a0,b0,c0,a1,b1,c1 in [x["kasten"] for x in json.loads((H/"kuppen.json").read_text()) if x["stand"]=="ersetzt"]:
        d=np.hypot(np.maximum(np.maximum(a0-A[:,0],A[:,0]-a1),0),np.maximum(np.maximum(c0-A[:,2],A[:,2]-c1),0));kg=np.maximum(kg,np.where((A[:,1]-ab>b0-1.2)&(A[:,1]-ab<b1+1.2),np.clip((9-d)/5,0,1),0))
    nahe|=kg>0
    nah=np.flatnonzero(nahe);print("nahe Punkte",len(nah));c=np.floor(A[nah][:,[0,2]]/250);u,inv=np.unique(c,axis=0,return_inverse=True);inv=inv.ravel();J=[(0,0,A4[nah[inv==i]].astype(float)) for i in range(len(u))]
    with ProcessPoolExecutor(10) as p:E=list(p.map(eins,J,chunksize=4))
    dy=np.zeros(len(A));al=np.full(len(A),np.nan);ne=al.copy();to=al.copy()
    for i,(a,b,c_) in enumerate(E):al[nah[inv==i]]=a;ne[nah[inv==i]]=b;to[nah[inv==i]]=c_
    g=np.isfinite(al)&np.isfinite(ne)&(abs(ne-al)>.015)&(abs(ne-al)<5);dy[g]=(ne-al)[g]
    # Orte aus hand.json "ki_oben" [x,y,z,Radius]: Spur absolut auf die oberste Flaeche, am Rand des Umkreises auslaufend (die Bestandsspur lag dort schon neben dem Belag)
    import json
    for x,y_,z_,r,*_g in json.loads((H/"hand.json").read_text()).get("ki_oben",[]):
        q=np.hypot(A[:,0]-x,A[:,2]-z_);j=np.flatnonzero((q<r)&(abs(A[:,1]-y_)<1.6)&np.isfinite(to));w=np.clip((r-q[j])/4,0,1);dy[j]=w*(to[j]-A[j,1])+(1-w)*dy[j];ne[j]=np.where(w>=1,to[j],ne[j]);print("oberste Flaeche",x,z_,"Punkte",len(j),"Rest cm im Kern",(abs(A[j,1]+dy[j]-to[j])[w>=1].max()*100).round(2) if (w>=1).any() else "")
    # an den Regelstellen liegt die Haut ueber dem alten Belag und die Bestandsspur war oft schon daneben: absolut auf die oberste Flaeche
    j=np.flatnonzero((kg>0)&np.isfinite(to));dy[j]=kg[j]*(to[j]-A[j,1])+(1-kg[j])*dy[j];ne[j]=np.where(kg[j]>=1,to[j],ne[j]);print("Spurpunkte an Regelstellen",len(j),"ohne oberste Flaeche",int(((kg>0)&~np.isfinite(to)).sum()))
    # ki_oben mit fuenftem Wert: Spur in den Umkreisen glaetten, hoechstens 2,8 cm neben der obersten Flaeche (Kanten im Belag geben sonst einen Knick)
    sp=np.concatenate([np.full(len(R[n]),i) for i,n in enumerate(K)]);q=np.zeros(len(A),bool)
    for x,y_,z_,r,*g_ in json.loads((H/"hand.json").read_text()).get("ki_oben",[]):
        if g_:q|=(np.hypot(A[:,0]-x,A[:,2]-z_)<r-4)&(abs(A[:,1]-y_)<1.6)&np.isfinite(to)
    we=np.zeros(len(K));np.maximum.at(we,sp[q],abs(to-A[:,1])[q]);q&=we[sp]>.05;q&=np.convolve(q&(abs(to-A[:,1])>.05),np.ones(9),'same')>0;j=np.flatnonzero(q);j=j[(j>0)&(j<len(A)-1)];j=j[(sp[j-1]==sp[j])&(sp[j+1]==sp[j])];y=(A[:,1]+dy).astype(float);l=np.r_[np.hypot(np.diff(A[:,0]),np.diff(A[:,2])),1.];l=np.maximum(l,.05)
    for _ in range(400):
        for a in j:y[a]=np.clip((y[a-1]*l[a]+y[a+1]*l[a-1])/(l[a]+l[a-1]),to[a]-.028,to[a]+.028)
    dy[j]=(y-A[:,1])[j];print("geglaettete Spurpunkte",len(j))
    f=np.isfinite(al)&np.isfinite(ne);print("Abstand Spur-Fahrbahn vorher cm",np.percentile(abs(A[f,1]-al[f])*100,[50,90,99]).round(1),"nachher",np.percentile(abs(A[f,1]-ne[f])*100,[50,90,99]).round(1),"mit Anpassung",np.percentile(abs(A[f,1]+dy[f]-ne[f])*100,[50,90,99]).round(1));print("geaendert",int(g.sum()),"max",round(float(abs(dy).max()),2));i=0
    for n in K:
        l=len(R[n]);d=dy[i:i+l];i+=l
        if (d!=0).any():R[n][:,1]+=d;D[n]=D[n][:8]+R[n].tobytes()
    D["config.yml"]=re.sub(r"(?m)^Version: (\d+)",lambda x:"Version: 36",D["config.yml"].decode("utf8"),count=1).encode("utf8")
    with zipfile.ZipFile(H/"ki/fast_lane.aip","w",zipfile.ZIP_DEFLATED) as o:
        for i in z.infolist():o.writestr(i,D[i.filename],zipfile.ZIP_DEFLATED)
