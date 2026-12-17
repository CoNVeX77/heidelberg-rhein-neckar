"""Fahrbahnkanten, Flugstreifen-Angleich, Randsteine, Beton, Brücken der ganzen Runde -> analyse.npz"""
from ring import *
from scipy.spatial import cKDTree
import glob,pickle
X,s,ss,w=achse();n=len(X);O=np.array([355000.,5580000.]);Pl=X-O
t=np.roll(Pl,-1,0)-np.roll(Pl,1,0);t/=np.hypot(*t.T)[:,None];nn=np.c_[-t[:,1],t[:,0]]
iw=np.searchsorted(ss,s,side='right')-1;iw=iw.clip(0,len(w)-1);tagw=np.array([float(w[i]['tags'].get('width',8)) for i in iw]);br=np.array([bool(w[i]['tags'].get('bridge')) for i in iw])
B=np.concatenate([np.load(f)['boden'] for f in sorted(glob.glob('punkte/*.npz'))]);ob=np.concatenate([np.load(f)['ob'] for f in sorted(glob.glob('punkte/*.npz'))]);print('Boden',len(B),'übrige',len(ob),flush=True)
# Brücken: übrige Punkte nahe der zwischen den Rampen interpolierten Höhe dazunehmen
T=cKDTree(B[:,:2]);d,i=T.query(Pl,k=12);zc=np.median(B[i,2],1);zc[d[:,-1]>1.0]=np.nan
bz=ndimage.binary_dilation(br,iterations=30);zz=zc.copy();zz[bz]=np.nan;f=np.isfinite(zz);zi=np.interp(s,s[f],zz[f])
d,j=cKDTree(Pl).query(ob[:,:2]);off=((ob[:,:2]-Pl[j])*nn[j]).sum(1);m=bz[j]&(np.abs(off)<tagw[j]/2+2)&(np.abs(ob[:,2]-zi[j])<.6)
print('Brückenpunkte',m.sum(),'Lücken in Achse ohne Boden außerhalb Brücken',(~np.isfinite(zc)&~bz).sum(), 'Stationen',sorted(set((s[~np.isfinite(zc)]//20*20).astype(int).tolist()))[:60],flush=True)
d,jb=cKDTree(Pl).query(B[:,:2]);offb=((B[:,:2]-Pl[jb])*nn[jb]).sum(1)
weg=bz[jb]&(np.abs(offb)<tagw[jb]/2+1)&(np.abs(B[:,2]-zi[jb])>.6);B=np.concatenate([B[~weg],ob[m]]);print('unter Brücken entfernt',weg.sum())
# Flugstreifen angleichen: Graph über paarweise Versätze je Station
ids=np.unique(B[:,4]);H=np.full((len(ids),n),np.nan)
for a,q in enumerate(ids):
    g=B[B[:,4]==q]
    if len(g)<500:continue
    d,i=cKDTree(g[:,:2]).query(Pl,k=12);z=g[i,2].mean(1);z[d[:,-1]>.8]=np.nan;H[a]=z
print('Streifen',ids)
for a in range(len(ids)):
    for b in range(a+1,len(ids)):
        dd=H[a]-H[b];k=np.isfinite(dd).sum()
        if k>100:print(ids[a],ids[b],k,'Median %.3f Streu %.3f'%(np.nanmedian(dd),np.nanstd(dd)))
# Korrektur c[a,s]: glatt längs der Strecke, kleinste Quadrate sum (H_a+c_a - Mittel)^2 + Glattheit (Jacobi iterativ)
C=np.zeros_like(H);fin=np.isfinite(H)
G=lambda v:ndimage.gaussian_filter1d(v,60,mode='wrap')
for it in range(300):
    M=np.where(fin,H+C,0).sum(0)/np.maximum(fin.sum(0),1);mehr=fin.sum(0)>1
    for a in range(len(ids)):
        wgt=(fin[a]&mehr).astype(float)
        if wgt.sum()<50:continue
        r=np.where(wgt>0,M-(H[a]+C[a]),0);den=G(wgt);C[a]+=np.where(den>1e-4,G(r*wgt)/np.maximum(den,1e-4),0)*np.minimum(1,den*5+.0)

# außerhalb der Überlappung Korrektur halten/auslaufen
for a in range(len(ids)):
    k=np.nonzero(fin[a]&(fin.sum(0)>1))[0]
    if len(k):C[a]=np.interp(np.arange(n),k,C[a][k],period=n)
R=H+C;sp=np.nanmax(R,0)-np.nanmin(R,0);v=fin.sum(0)>1;print('nach Angleich: Spanne Median %.3f 95%% %.3f, Korrektur max %.3f'%(np.median(sp[v]),np.percentile(sp[v],95),np.abs(C).max()),flush=True)
d,jb=cKDTree(Pl).query(B[:,:2])
for a,q in enumerate(ids):
    k=B[:,4]==q;B[k,2]+=C[a][jb[k]]
np.save('boden_angeglichen.npy',B)
# Kanten
T=cKDTree(B[:,:2]);o=np.arange(-11,11.01,.1);Q=Pl[:,None]+o[None,:,None]*nn[:,None];I=np.empty((n,len(o)),'f4')
for a in range(0,n,2000):
    q=Q[a:a+2000].reshape(-1,2);I[a:a+2000]=np.median(B[T.query(q,k=6)[1],3],1).reshape(-1,len(o))
I=ndimage.median_filter(I,(5,1),mode='wrap');m0=len(o)//2
fahr=ndimage.median_filter(np.median(I[:,m0-15:m0+16],1),21,mode='wrap');gras=np.percentile(I[:,np.abs(o)>6.5],75,axis=1);gras=ndimage.median_filter(gras,81,mode='wrap');thr=(fahr+gras)/2
print('Reflexion Fahrbahn',np.percentile(fahr,[1,50,99]),'Gras',np.percentile(gras,[1,50,99]))
Le=np.full(n,np.nan);Re=Le.copy()
for i in range(n):
    r=ndimage.minimum_filter1d((I[i]>thr[i]).astype(np.int8),3)>0;a=np.nonzero(r[m0+15:])[0];c=np.nonzero(r[:m0-14])[0]
    if len(a):Le[i]=o[m0+15+a[0]]-.1
    if len(c):Re[i]=o[c[-1]]+.1
def fein(e,sg):
    a=e*sg;hi=tagw/2+3.2;a=np.where((a<2.2)|(a>hi),np.nan,a);md=ndimage.generic_filter(a[::4],np.nanmedian,size=41,mode='wrap') ;md=np.interp(np.arange(n),np.arange(0,n,4),md,period=n);md=np.where(np.isfinite(md),md,tagw/2)
    a=np.where(np.abs(a-md)>1.6,np.nan,a);k=np.isfinite(a);print('Kante erkannt %.1f%%'%(k.mean()*100));a=np.interp(np.arange(n),np.nonzero(k)[0],a[k],period=n);return sg*ndimage.gaussian_filter1d(ndimage.median_filter(a,31,mode='wrap'),6,mode='wrap')
Le,Re=fein(Le,1),fein(Re,-1);W_=Le-Re;print('Breite min %.1f Median %.1f max %.1f'%(W_.min(),np.median(W_),W_.max()),'Stationen >14:',sorted(set((s[W_>14]//50*50).astype(int).tolist())),'<6.3',sorted(set((s[W_<6.3]//50*50).astype(int).tolist())))
# Luftbild-Streifen
D={};
def dop(Q):
    q=Q+O;out=np.zeros(q.shape[:-1]+(3,),'f4');ke,kn=(q[...,0]//1000).astype(int),(q[...,1]//1000).astype(int)
    for e,nn_ in set(zip(ke.ravel().tolist(),kn.ravel().tolist())):
        A=D.setdefault((e,nn_),np.load(f'dop/{e}_{nn_}.npy',mmap_mode='r'));k=(ke==e)&(kn==nn_);r=A.shape[1]/1000;x=((q[...,0][k]-e*1000)*r).astype(int).clip(0,A.shape[2]-1);y=((nn_*1000+1000-q[...,1][k])*r).astype(int).clip(0,A.shape[1]-1);out[k]=np.asarray(A[:,y,x]).T
    return out
KB={}
for nm,E_,sg in(('L',Le,1),('R',Re,-1)):
    c=dop(Pl[:,None]+(E_[:,None]+sg*np.arange(-.3,1.3,.2)[None])[...,None]*nn[:,None]);R_,G_,B_=c[...,0],c[...,1],c[...,2]
    rot=((R_-(G_+B_)/2)/(R_+G_+B_+1)*3);q=rot.max(1);per=ndimage.maximum_filter1d(q,11,mode='wrap')-ndimage.minimum_filter1d(q,11,mode='wrap')
    KB[nm]=dict(q=q,per=per)
L=dop(Q[:,::2])
np.savez_compressed('analyse.npz',Pl=Pl,s=s,nn=nn,t=t,Le=Le,Re=Re,tagw=tagw,br=br,bz=bz,I=I,o=o,L=L.astype('u1'),thr=thr,rotL=KB['L']['q'],rotR=KB['R']['q'],zi=zi)
# Vergleich mit Handliste am Teststück
v0=12053-869
for nm,K in(('L',[(364,455),(523,855)]),('R',[(136,201),(443,603),(751,851),(1030,1170)])):
    q=KB[nm]['per'];st=s-v0;ja=np.zeros(n,bool)
    for a,b in K:ja|=(st>a+5)&(st<b-5)
    nein=(st>0)&(st<1229)&~ja;print(nm,'per ja',np.percentile(q[ja],[5,25,50]).round(3),'nein',np.percentile(q[nein],[50,75,95]).round(3))
