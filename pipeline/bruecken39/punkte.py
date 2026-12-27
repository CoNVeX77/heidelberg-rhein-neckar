"""Einzelne Eckpunkte: vergessene Waende versenken, Pfeiler aus der Fahrspur, Gleis am Portal, Bahnsteig in der Unterfuehrung -> punkte.pkl (x,y,z,y neu)"""
import messen as m,numpy as np,pickle,collections,shapely,sys
from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components;from scipy.spatial import cKDTree
import hoehen
m.lad(roh=True);O=[]
def teile(T):
    u,ix=np.unique(np.round(T.reshape(-1,3)*50).astype(int),axis=0,return_inverse=True);ix=ix.reshape(-1,3);g=coo_matrix((np.ones(len(ix)*2),(np.r_[ix[:,0],ix[:,1]],np.r_[ix[:,1],ix[:,2]])),(len(u),)*2);return connected_components(g,False)[1][ix[:,0]]
for i,weit,qmax in((149877981,160,9.),(25007833,40,9.)):
    s,X,z,de,b,w=hoehen.kette(i,weit);L=w["prof"][0][-1];g=np.gradient(X,axis=0);g/=np.hypot(*g.T)[:,None];T,A,N=m.hol(*(X.min(0)-12),*(X.max(0)+12));kd=cKDTree(X)
    wa=np.array([x.split("/")[1].startswith("1WALL_block") for x in N]);C=teile(T[wa]);TW=T[wa];ko=shapely.LineString(X[(s>-15)&(s<L+15)]).buffer(.36*w["w"],cap_style="flat");hit=set()
    for j,t in enumerate(TW):
        k=kd.query(t[:,[0,2]].mean(0))[1]
        if t[:,1].max()>z[k]+.4 and t[:,1].min()<z[k]+1. and shapely.LineString(np.r_[t[:,[0,2]],t[:1,[0,2]]]).intersects(ko):hit.add(C[j])
    V=np.unique(np.round(TW[np.isin(C,list(hit))].reshape(-1,3),4),axis=0);d,k=kd.query(V[:,[0,2]]);r=V[:,[0,2]]-X[k];q=abs(r[:,0]*-g[k,1]+r[:,1]*g[k,0]);h=V[:,1]-z[k];f=(q<qmax)&(h>-2.2)&(h<4.6);hr=h[f];V=V[f]
    # sichtbare Zwillinge haben dieselben Punkte; Ziel im Deck (Unterseite B 36 bei -1,5, A 656 bei -1,04), sonst haengt der Rest sichtbar unter der Bruecke
    O.append(np.c_[V,V[:,1]-hr-(1. if i==149877981 else .9)]);print(i,"versenkt",len(V),"laengs",s[k[f]].min(),s[k[f]].max(),"quer",q[f].min().round(1),q[f].max().round(1),"Hoehe",h[f].min().round(2),h[f].max().round(2),"rest",len(f)-f.sum(),"rest quer",np.round(np.percentile(q[~f],[0,50,100]),1) if (~f).any() else "",collections.Counter(np.round(hr,0).tolist()))
# A 6: die ganze Wand aus alten Gebaeudedaten (Kollision, Sichtwand, Mauerkrone) unter den Belag. Quelle sind die Sichtnetze aus basis, damit die Brueckenbruestung im selben Kollisionsnetz stehen bleibt
sys.path.insert(0,str(m.H.parent));import kn5_read
s,X,z,de,b,w=hoehen.kette(32671914,900);g=np.gradient(X,axis=0);g/=np.hypot(*g.T)[:,None];kd=cKDTree(X);V=np.vstack([x["v"][:,:3].astype(float) for x in kn5_read.read(m.H/"basis/block_479_5458.kn5")[2] if x["name"].startswith(("walls_","roof_"))]);d,j=kd.query(V[:,[0,2]]);r=V[:,[0,2]]-X[j];a=s[j]+(r*g[j]).sum(1);q=r[:,0]*-g[j,1]+r[:,1]*g[j,0];zz=np.interp(a,s,z);f=(d<12)&(a>-71)&(a<224)&(q>3.8)&(q<8.8)&(V[:,1]-zz>-2.5)&(V[:,1]-zz<4.6);U=np.unique(np.round(np.c_[V[f],zz[f]-.9],4),axis=0);print("Wand A 6",len(U),"Punkte");O.append(U)
# Pfeiler der oberen Rampe mitten in 24377458
T,A,N=m.hol(-15246,-13196,-15232,-13184);V=np.unique(np.round(T.reshape(-1,3),4),axis=0);P=np.array([[-15241.89,-13190.61],[-15241.04,-13191.96],[-15237.76,-13188.04],[-15236.92,-13189.4]]);d=cKDTree(P).query(V[:,[0,2]])[0];f=(d<.03)&(V[:,1]<-9);print("Pfeilerfuesse",f.sum());O.append(np.c_[V[f],np.full(f.sum(),1.16)])
# Gleis kippt am Portal der Westtangente in den Tunnel
T,A,N=m.hol(-1130,-19470,-1030,-19380);k=A==6;V=np.unique(np.round(T[k].reshape(-1,3),4),axis=0);t=V[:,1]<2.25;d,j=cKDTree(V[~t][:,[0,2]]).query(V[t][:,[0,2]],4);y=np.median(V[~t][:,1][j],1);print("Gleispunkte",t.sum(),"neu",y.min().round(2),y.max().round(2));O.append(np.c_[V[t],y])
# Bahnsteig Eberbach: Punkte in der Unterfuehrung zurueck auf Bahnsteighoehe
T,A,N=m.hol(27060,-4790,27135,-4700);k=np.array(["bahnsteig" in x for x in N]);R=np.unique(np.round(T[k&(A==1)].reshape(-1,3),4),axis=0);V=np.unique(np.round(T[k].reshape(-1,3),4),axis=0);top=float(np.percentile(R[:,1],75));kd=cKDTree(R[:,[0,2]]);d,j=kd.query(V[:,[0,2]]);ab=top-R[j,1];f=(d<.05)&(ab>.35);print("Bahnsteig Hoehe",top,"Punkte",f.sum(),"Hub bis",ab[f].max().round(2));O.append(np.c_[V[f],V[f][:,1]+ab[f]])
# Ecke einer Boeschungswand ragt in die Rampe bei Sinsheim
T,A,N=m.hol(30974,3759,30980,3767);k=np.array(["1WALL_level" in x for x in N]);V=np.unique(np.round(T[k].reshape(-1,3),4),axis=0);V=V[(V[:,1]>48)&(abs(V[:,0]-30976.8)<.6)];print("Boeschungswand",len(V));O.append(np.c_[V,V[:,1]-1.2])
U=np.vstack(O);pickle.dump(U,open(m.H/"punkte.pkl","wb"));print("Punkte",len(U))
