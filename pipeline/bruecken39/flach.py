"""Ebene 1WALL_level/1WALL_kante-Dreiecke auf Spurhoehe naeher als 6 m an einer Verkehrsspur: flach.py <tri> [aus.json]"""
import sys,json,glob,numpy as np,messen as m,spuren
from scipy.spatial import cKDTree
tri=sys.argv[1];m.TRI=m.H/tri
P=[]
for n,A in spuren.alle().items():
    s=np.r_[0,np.cumsum(np.hypot(np.diff(A[:,0]),np.diff(A[:,2])))]
    if s[-1]<1:continue
    q=np.arange(0,s[-1],1.);P.append(np.column_stack([np.interp(q,s,A[:,i]) for i in range(3)]))
P=np.concatenate(P);KD=cKDTree(P[:,[0,2]]);R=[]
for f in sorted(glob.glob(str(m.TRI/"*.npz"))):
    z=np.load(f);nm=z["n"];w=np.array([str(x).split("/")[-1].startswith("1WALL") for x in nm]) if len(nm) else np.zeros(0,bool)
    if not w.any():continue
    mm=z["m"];k=w[mm]
    if not k.any():continue
    t=z["t"][k].astype(float);na=nm[mm[k]];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);L=np.linalg.norm(n,axis=1);g=(L>.02)&(abs(n[:,1])>.9*np.maximum(L,1e-9))
    if not g.any():continue
    t,na,L=t[g],na[g],L[g];c=t.mean(1);d,j=KD.query(c[:,[0,2]],k=12)
    ok=((d<6)&(abs(P[j][:,:,1]-c[:,1:2])<.4))
    # auch Ecken und Kantenmitten pruefen, grosse Dreiecke haben ihren Schwerpunkt weit weg
    for q in[t[:,i] for i in range(3)]+[(t[:,i]+t[:,(i+1)%3])/2 for i in range(3)]:d2,j2=KD.query(q[:,[0,2]],k=12);ok2=(d2<6)&(abs(P[j2][:,:,1]-q[:,1:2])<.4);d=np.minimum(np.where(ok,d,99),np.where(ok2,d2,99));ok=d<99
    e=d.min(1)
    for a in np.flatnonzero(ok.any(1)):R.append((str(na[a]),t[a].tolist(),float(L[a]/2),float(e[a])))
print(tri,"ebene Wanddreiecke auf Spurhoehe",len(R),"m2",round(sum(r[2] for r in R),1))
from collections import defaultdict
C=np.array([np.mean(r[1],0) for r in R]).reshape(-1,3);T=cKDTree(C[:,[0,2]]);l=np.full(len(R),-1);g=0
for i in range(len(R)):
    if l[i]>=0:continue
    st=[i];l[i]=g
    while st:
        for a in T.query_ball_point(C[st.pop()][[0,2]],5):
            if l[a]<0:l[a]=g;st.append(a)
    g+=1
O=[]
for i in range(g):
    k=np.flatnonzero(l==i);c=C[k].mean(0);nam=sorted({R[a][0] for a in k});F,AA,N=m.hol(c[0]-9,c[2]-9,c[0]+9,c[2]+9)
    # was liegt an den Schwerpunkten sonst
    o=AA%10;s=(o==1)|(o==3);pi,y,ti=m.strahl(F[s],C[k][:,[0,2]]+.0013);u=[sorted({(str(N[s][t]).split("/")[-1][:26],round((h-C[k[a],1])*100)) for b,h,t in zip(pi,y,ti) if b==a and abs(h-C[k[a],1])<3},key=lambda x:-x[1]) for a in range(len(k))]
    leer=sum(not any(abs(h)<30 for _,h in x) for x in u);O.append((round(c[0]+476000,1),round(5469000-c[2],1),nam,len(k),round(sum(R[a][2] for a in k),2),round(min(R[a][3] for a in k),2),leer,u[:3]))
for o in sorted(O,key=lambda o:(o[2][0].split("_")[1],o[0])):print(o[0],o[1],"Dreiecke",o[3],"m2",o[4],"Abstand",o[5],"ohne Belag/Boden",o[6],o[2],o[7])
if len(sys.argv)>2:json.dump([dict(n=r[0],t=r[1],a=r[2],d=r[3],o=int(x)) for r,x in zip(R,l)],open(sys.argv[2],"w"))
