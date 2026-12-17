"""Verbindung L 535 Siedelsbrunn -> Tunnel -> T13 in Kartenkoordinaten (Höhe = NHN Odenwald; Runde liegt 100 m tiefer als echt). """
import numpy as np,math,glob,shapely,rasterio
from scipy import ndimage
_l=np.load('lage.npz');M,c,c2,POS=[_l[k] for k in('M','c','c2','POS')]
w=lambda p:(np.atleast_2d(p)-c)@M-c2+POS
inv=lambda q:(np.atleast_2d(q)-POS+c2)@M.T+c
X0,Y0=351000,5576000
def dgm_laden():
    D=np.full((9000,9000),np.nan,'f4')
    for f in glob.glob('dgm/*.tif'):
        a,b=map(int,f.replace('\\','/').split('/')[-1].split('_')[2:4])
        with rasterio.open(f) as r:A=r.read(1);nd=r.nodata
        A=np.where((A==nd)|(A<0),np.nan,A);D[(b*1000-Y0):(b*1000-Y0)+1000,(a*1000-X0):(a*1000-X0)+1000]=A[::-1]
    l=np.isnan(D);print('DGM Lücken %.2f%%'%(l.mean()*100))
    if l.any():D=D[tuple(ndimage.distance_transform_edt(l,return_distances=False,return_indices=True))]
    return D
D=dgm_laden()
dgm=lambda x,y:ndimage.map_coordinates(D,[np.asarray(y)-Y0-.5,np.asarray(x)-X0-.5],order=1,mode='nearest')
G=np.load('geo.npz');RP=G['P']+[355000.,5580000.];RW=w(RP);ring=shapely.LinearRing(RW[::4]);ringfl=shapely.Polygon(ring);shapely.prepare(ringfl)
from scipy.spatial import cKDTree
RT=cKDTree(RW[::4])
_t=np.load('../nordschleife_plan/t.npz');T,e,n=_t['T'],_t['e'],_t['n'];KA=np.load('kante.npy');KA=KA[np.argsort(KA[:,0])]
odw0=lambda x,y:ndimage.map_coordinates(T,[(np.asarray(y)-n[0])/100,(np.asarray(x)-e[0])/100],order=1)
def odw(x,y):
    r=np.interp(x,KA[:,0],KA[:,1]+100)-odw0(x,np.full_like(np.asarray(x,float),5486000.));k=np.exp(-np.clip(np.asarray(y)-5486000,0,None)/500);return odw0(x,y)+r*k
def gel(Q):
    Q=np.atleast_2d(Q);d=RT.query(Q)[0];d=np.where(shapely.contains_xy(ringfl,*Q.T),0,d);k=np.clip((d-500)/900,0,1);k=k*k*(3-2*k);r=inv(Q);return (dgm(*r.T)-100)*(1-k)+odw(*Q.T)*k
# Achse
S=np.array([484553.4,5486000.]);dS=np.array([.4235,.9059]);dS/=np.hypot(*dS)
A=np.array([486122.,5488758.]);dA=np.array([0.,1.])
L=np.hypot(*(A-S));t=np.linspace(0,1,4000)[:,None];f=.36;B=(1-t)**3*S+3*(1-t)**2*t*(S+dS*L*f)+3*(1-t)*t*t*(A-dA*L*f)+t**3*A
R_=48.;ph=np.linspace(0,math.radians(72),200)[1:,None];bog=A+np.c_[-R_*(1-np.cos(ph)),R_*np.sin(ph)]
dE=np.array([-math.sin(math.radians(72)),math.cos(math.radians(72))]);ger=bog[-1]+np.arange(.5,45,.5)[:,None]*dE
X=np.r_[B,bog,ger];s=np.r_[0,np.cumsum(np.hypot(*np.diff(X,axis=0).T))];sv=np.arange(0,s[-1],1.);P=np.c_[np.interp(sv,s,X[:,0]),np.interp(sv,s,X[:,1])]
k=ndimage.gaussian_filter1d(P,6,axis=0,mode='nearest');r=np.clip(np.minimum(sv,sv[-1]-sv)/30,0,1)[:,None];P=P*(1-r)+k*r
sv=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]
# Ende: wo die Mitte die Ringachse trifft
d,i=RT.query(P);ende=int(np.argmin(d));P,sv=P[:ende+1],sv[:ende+1];N_=len(P);stE=G['s'][i[ende]*4];zE=G['z'][i[ende]*4].mean()-100
tt=np.gradient(P,axis=0);tt/=np.hypot(*tt.T)[:,None];nv=np.c_[-tt[:,1],tt[:,0]]
le=sv[-1];z0=400.84;g0,g1=.0125,.02
def prof(g):
    gr=np.interp(sv,[0,80,le-90,le-20,le],[g0,g,g,g1,g1]);return z0+np.r_[0,np.cumsum((gr[1:]+gr[:-1])/2*np.diff(sv))]
a,b=0,.12
for _ in range(60):
    m=(a+b)/2
    if prof(m)[-1]>zE:b=m
    else:a=m
Z=prof(a);GE=gel(P);cov=GE-Z;HB=4.1
if __name__=='__main__' or True:
    kr=np.gradient(np.unwrap(np.arctan2(tt[:,1],tt[:,0])),sv);print('Verbindung %.0f m, Steigung %.2f%%, Radius min %.0f m (Tunnelteil %.0f m), trifft Runde bei %.0f m, Höhe %.2f'%(le,a*100,1/np.abs(kr[5:-5]).max(),1/np.abs(kr[5:int(A_i) if (A_i:=np.argmin(np.hypot(*(P-A).T))) else 5]).max(),stE,zE))
    print('Überdeckung alle 100 m',[(int(q),round(float(cov[min(q,N_-1)]),1)) for q in range(0,N_,100)]);print('Ende',[(N_-1-q,round(float(cov[N_-1-q]),1)) for q in range(0,320,20)])
ok=np.nonzero(cov>7.0)[0];PS,PN=int(ok[0])+4,int(ok[-1])-4
print('Portale bei',PS,PN,'Röhre',PN-PS,'m, zu dünn:',int((cov[PS:PN]<7).sum()),'m, max Überdeckung %.0f'%cov[PS:PN].max())
