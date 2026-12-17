"""Fahrraum: schneidet ein Netz (alle außer Schatten/Bodenbelag) den Raum 0,4-3,5 m über der Fahrbahn? python frei.py eigen|karte"""
import sys,numpy as np,shapely,pathlib;sys.path.insert(0,'../../pipeline')
from kn5_read import read
M=sys.argv[1];D=pathlib.Path('karte' if M=='karte' else 'out/ns_nordschleife');T=[];nm=[]
for f in sorted(D.glob('*.kn5')):
    for m in read(f)[2]:
        v=np.asarray(m['v'])[:,:3];i=np.asarray(m['i']).reshape(-1,3);T.append(v[i]);nm+=[m['name']]*len(i)
T=np.concatenate(T).astype(float);nm=np.array(nm);lo,hi=T.min(1),T.max(1);tr=shapely.STRtree(shapely.box(lo[:,0],lo[:,2],hi[:,0],hi[:,2]))
def pruef(A,N,name,s):
    n=0;hit={}
    for q in(-3.,-1.5,0,1.5,3.):
        for h in(.4,1.2,2.2,3.5):
            p=A+q*N;p=p.copy();p[:,1]+=h;a,b=p[:-1],p[1:];k,j=tr.query(shapely.linestrings(np.stack([a[:,[0,2]],b[:,[0,2]]],1)));w=(hi[j,1]>np.minimum(a[k,1],b[k,1])-.01)&(lo[j,1]<np.maximum(a[k,1],b[k,1])+.01);k,j=k[w],j[w]
            d=b[k]-a[k];t=T[j];e1,e2=t[:,1]-t[:,0],t[:,2]-t[:,0];P=np.cross(d,e2);de=(e1*P).sum(1);ok=np.abs(de)>1e-10;de=np.where(ok,de,1);s_=a[k]-t[:,0];u=(s_*P).sum(1)/de;Q=np.cross(s_,e1);v=(d*Q).sum(1)/de;r=(e2*Q).sum(1)/de;x=ok&(u>=0)&(v>=0)&(u+v<=1)&(r>=0)&(r<=1)
            for kk,jj in zip(k[x],j[x]):hit.setdefault(nm[jj],[]).append((round(float(s[kk])),q,h))
    print(name,'Treffer im Fahrraum:',sum(map(len,hit.values())),{k:v[:4] for k,v in list(hit.items())[:15]})
b=np.load(f'bau_{M}.npz');V=b['V'].reshape(len(b['s']),-1,3);C=np.r_[V,V[:1]][::2];A=C.mean(1);N=C[:,-1]-C[:,0];N[:,1]=0;N/=np.linalg.norm(N,axis=1)[:,None];pruef(A,N,'Runde',np.r_[b['s'],0][::2])
if M=='karte':
    import verbindung as VB
    e=len(VB.P)-12;A=np.c_[VB.P[:e,0]-476000,VB.Z[:e]-100,5469000-VB.P[:e,1]];N=np.c_[VB.nv[:e,0],np.zeros(e),-VB.nv[:e,1]];pruef(A,N,'Verbindung',np.arange(e))
