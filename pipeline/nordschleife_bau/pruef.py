"""Löcher, Stufen, Normalen der physischen Netze. python pruef.py eigen|karte"""
import sys,numpy as np,shapely,pathlib;sys.path.insert(0,'../../pipeline')
from kn5_read import read
M=sys.argv[1];D=pathlib.Path('karte' if M=='karte' else 'out/ns_nordschleife');T=[];nm=[];cnt={}
for f in sorted(D.glob('*.kn5')):
    for m in read(f)[2]:
        v=np.asarray(m['v'])[:,:8];i=np.asarray(m['i']).reshape(-1,3);assert np.isfinite(v).all() and i.max()<len(v) and len(v)<65536,(m['name'])
        k=m['name'].split('_')[0];c=cnt.setdefault(k,[0,0]);c[0]+=1;c[1]+=len(i)
        if m['name'][0]=='1' and 'WALL' not in m['name']:
            t=v[i][:,:,:3];ny=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,1]
            if (ny<=0).mean()>.01:print('Normalen unten',m['name'],(ny<=0).mean())
            T.append(t);nm+=[m['name']]*len(t)
print(cnt);T=np.concatenate(T).astype(float);nm=np.array(nm);tr=shapely.STRtree(shapely.polygons(T[:,:,[0,2]]))
def hoehen(q,ymax=None):
    a,b=tr.query(shapely.points(q),predicate='intersects');t=T[b];v0=t[:,1]-t[:,0];v1=t[:,2]-t[:,0];p=q[a]-t[:,0][:,[0,2]];de=v0[:,0]*v1[:,2]-v0[:,2]*v1[:,0];de=np.where(np.abs(de)<1e-9,np.nan,de);u=(p[:,0]*v1[:,2]-p[:,1]*v1[:,0])/de;w=(v0[:,0]*p[:,1]-v0[:,2]*p[:,0])/de;h=t[:,0,1]+u*v0[:,1]+w*v1[:,1]
    if ymax is not None:h=np.where(h>ymax[a],np.nan,h)
    o=np.full(len(q),-1e9);k=np.isfinite(h);np.maximum.at(o,a[k],h[k]);return np.where(o<-1e8,np.nan,o)
def linie(A,N_,Y,off,name,s):
    q=(A[:,None]+off[None,:,None]*N_[:,None]).reshape(-1,2);h=hoehen(q,np.repeat(Y+4,len(off)) if name!='Runde' else None).reshape(len(A),-1);l=np.isnan(h);print(name,'Proben',h.size,'Löcher',l.sum());a,b=np.nonzero(l)
    for x in list(zip(a,b))[:12]:print('   Loch Station %.0f Versatz %.2f'%(s[x[0]],off[x[1]]))
    return h
b=np.load(f'bau_{M}.npz');V=b['V'].reshape(len(b['s']),-1,3);s=b['s'];L_,R_=V[:,-1][:,[0,2]],V[:,0][:,[0,2]];C=(L_+R_)/2;N_=L_-R_;W=np.hypot(*N_.T);N_=N_/W[:,None];k=np.arange(0,len(s),5);off=np.arange(-18,18.01,.31);vs=float(sys.argv[2]) if len(sys.argv)>2 else 0.
h=linie(C[k]+vs*np.c_[-N_[k][:,1],N_[k][:,0]],N_[k],V[k].mean(1)[:,1],off,'Runde',s[k])
d=np.abs(np.diff(h,axis=1));na=(np.abs(off[None,:-1])<W[k][:,None]/2+1.6);st=np.argwhere((d>.22)&na);print('Stufen >22 cm auf 31 cm nahe Fahrbahn:',len(st),[(round(float(s[k[x]])),round(float(off[y]),1),round(float(d[x,y]),2)) for x,y in st[::max(1,len(st)//25)]])
for c0 in(0,):
    cc=np.arange(0,len(s));H=hoehen(C[cc],V[cc].mean(1)[:,1]+4);dd=np.abs(np.diff(H,2));print('Achse: größte Höhenänderung zweiter Ordnung %.3f bei %.0f'%(np.nanmax(dd),s[np.nanargmax(dd)]),'NaN',np.isnan(H).sum())
if M=='karte':
    import verbindung as VB
    P=np.c_[VB.P[:,0]-476000,5469000-VB.P[:,1]];t=np.gradient(P,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];off=np.arange(-4,4.01,.23);q=np.arange(1,len(P));h=linie(P[q],n[q],VB.Z[q]-100,off,'Verbindung',q);d2=np.abs(np.diff(h,2,axis=0));x=np.unravel_index(np.nanargmax(d2),d2.shape);print('Verbindung: größter Knick %.3f m bei %d / %.1f'%(d2[x],q[x[0]],off[x[1]]),'Knicke>4cm',sorted(set((q[np.nonzero((d2>.04).any(1))[0]]//5*5).tolist())))
