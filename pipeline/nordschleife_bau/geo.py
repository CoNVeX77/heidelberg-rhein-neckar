"""Nordschleife, Stufe Geometrie: Kanten in Betonzonen, Quergitter mit Betongrenzen, Höhen -> geo.npz (echte Koordinaten)"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
a=np.load('analyse.npz');P=a['Pl'].copy();s,nn,t,Le,Re,o,I,br=[a[k] for k in('s','nn','t','Le','Re','o','I','br')];Le=Le.copy();Re=Re.copy();n=len(s);NQ=21
ZON=[(12054.,12206.),(17019.,17082.)]
# Kanten in Betonzonen: Beton reflektiert hell -> Schwelle 1780 statt Mitte
for A,B in ZON:
    q=np.nonzero((s>A-12)&(s<B+12))[0]
    for E_,sg in((Le,1),(Re,-1)):
        x=[]
        for i in q:
            w=ndimage.minimum_filter1d((I[i][::sg]>1780).astype('i1'),3)>0;oo=(o*sg)[::sg] if sg>0 else o  # nach außen wachsend
            k=np.nonzero(w&(oo>2.2))[0];x.append(oo[k[0]]-.1 if len(k) else np.nan)
        x=np.array(x);x[(x>11)]=np.nan;f=np.isfinite(x);x=np.interp(np.arange(len(x)),np.nonzero(f)[0],x[f]);x=ndimage.gaussian_filter1d(ndimage.median_filter(x,21,mode='nearest'),6,mode='nearest')
        r=np.clip(np.minimum(s[q]-s[q[0]],s[q[-1]]-s[q])/8,0,1);E_[q]=sg*x*r+E_[q]*(1-r)
Br=Le-Re
# Betongrenzen (Versatz zur Achse)
U=np.tile(np.linspace(0,1,NQ),(n,1));BET=np.zeros((n,NQ-1),bool)
for A,B in ZON:
    q=np.nonzero((s>=A)&(s<=B))[0];lo,hi=[],[]
    for i in q:
        w=(I[i]>1500)&(I[i]<1775)&(o<Le[i]-.1)&(o>Re[i]+1.5);w=ndimage.binary_closing(w,iterations=4);l,m=ndimage.label(w)
        if m:
            g=np.bincount(l.ravel())[1:].argmax()+1;k=np.nonzero(l==g)[0]
            if len(k)>=15:lo.append((i,o[k[0]]));hi.append((i,o[k[-1]]))
    lo,hi=np.array(lo),np.array(hi);gl=lambda v:ndimage.gaussian_filter1d(ndimage.median_filter(np.interp(q,v[:,0],v[:,1]),41,mode='nearest'),8,mode='nearest')
    l,h=gl(lo),gl(hi);print('Beton %.0f-%.0f'%(A,B),'erkannt',len(lo),'/',len(q),'Breite Median %.1f'%np.median(h-l),'Abstand innen Median %.2f'%np.median(Le[q]-h),'lo',l[::20].round(1),'hi',h[::20].round(1),'Le',Le[q][::20].round(1),'Re',Re[q][::20].round(1))
    ul,uh=(l-Re[q])/Br[q],(h-Re[q])/Br[q]
    innen=np.median(Le[q]-h)>.5
    k1=int(round(np.median(ul)*(NQ-1)));k2=int(round(np.median(uh)*(NQ-1))) if innen else NQ-1;k2=max(k2,k1+3)
    if not innen:uh=np.ones(len(q))
    for d in range(-40,len(q)+40):
        i=(q[0]+d)%n;j=min(max(d,0),len(q)-1);r=1-max(0,-d,d-len(q)+1)/40
        a1=ul[j]*r+k1/(NQ-1)*(1-r);a2=uh[j]*r+k2/(NQ-1)*(1-r);U[i]=np.interp(np.arange(NQ),[0,k1,k2,NQ-1] if innen else [0,k1,NQ-1],[0,a1,a2,1] if innen else [0,a1,1])
    BET[q[:-1],k1:k2]=True
assert (np.diff(U,axis=1)>.005).all()
B=np.load('boden_angeglichen.npy');BA=np.load('bruecken.npy')
_T=cKDTree(P);_d,_i=_T.query(BA[:,:2],workers=8);_off=((BA[:,:2]-P[_i])*nn[_i]).sum(1);DECK=np.full(n,np.nan)
for _q in np.unique(_i):
    _m=(np.abs(_i-_q)<=2)&(np.abs(_off)<3)
    if _m.sum()>30:
        _h,_e=np.histogram(BA[_m,2],bins=np.arange(BA[_m,2].min()-.1,BA[_m,2].max()+.4,.15));DECK[_q]=_e[_h.argmax()]+.075
def _am(i,off,z,r):return np.isfinite(DECK[i])&(off<Le[i]+1.3)&(off>Re[i]-1.3)&(np.abs(z-DECK[i])<r)
_k=_am(_i,_off,BA[:,2],.75);_d2,_i2=_T.query(B[:,:2],workers=8);_o2=((B[:,:2]-P[_i2])*nn[_i2]).sum(1)
_weg=np.isfinite(DECK[_i2])&(_o2<Le[_i2]+1.3)&(_o2>Re[_i2]-1.3);print('Brücken: Deckpunkte',_k.sum(),'ersetzt',_weg.sum());B=np.concatenate([B[~_weg],BA[_k][:,:5]]);GT=cKDTree(B[:,:2])
def hoehe(Q,k=40,h=.45,block=40000):
    Q=np.asarray(Q).reshape(-1,2);out=np.empty(len(Q))
    for a in range(0,len(Q),block):
        q=Q[a:a+block];d,i=GT.query(q,k=k,workers=8);hh=np.maximum(h,d[:,min(11,k-1)])[:,None];w=np.exp(-.5*(d/hh)**2);X=B[i,0]-q[:,:1];Y=B[i,1]-q[:,1:2];Z=B[i,2];z0=np.median(Z,1)[:,None];Z=Z-z0
        for _ in range(2):
            M=np.stack([np.ones_like(X),X,Y],-1);WM=M*w[...,None];N=np.einsum('nki,nkj->nij',WM,M)+np.eye(3)*1e-6*w.sum(1)[:,None,None];c=np.linalg.solve(N,np.einsum('nki,nk->ni',WM,Z)[...,None])[...,0]
            if _==0:
                w2=w*(np.abs(Z-np.einsum('nki,ni->nk',M,c))<.08);w=np.where(w2.sum(1,keepdims=True)<1e-3,w,w2)
        out[a:a+block]=c[:,0]+z0[:,0]
    return out
if __name__=='__main__':
    pL,pR=P+Le[:,None]*nn,P+Re[:,None]*nn;G=pR[:,None]*(1-U[...,None])+pL[:,None]*U[...,None]
    z=hoehe(G).reshape(n,NQ);d=GT.query(G.reshape(-1,2),k=8,workers=8)[0][:,-1].reshape(n,NQ);schl=(d>.7);sb=schl.mean(1)>.15;print('Stationen ohne Boden',sb.sum(),sorted(set((s[sb]//10*10).astype(int).tolist())))
    # Brücken: Randspalten (Kappe/Plankenfuß) aus den inneren Spalten fortsetzen
    bw=np.clip(ndimage.gaussian_filter1d(ndimage.binary_dilation(np.isfinite(DECK),iterations=24).astype(float),8,mode='wrap')*1.0,0,1)[:,None]
    ua=(U-.5)*Br[:,None];zi=z[:,3:-3];ui=ua[:,3:-3];mu,mz=ui.mean(1)[:,None],zi.mean(1)[:,None];sl=((ui-mu)*(zi-mz)).sum(1,keepdims=True)/((ui-mu)**2).sum(1,keepdims=True);ebene=mz+sl*(ua-mu)
    rand=np.ones(NQ);rand[3:-3]=0;rand[[3,-4]]=.3;z=z*(1-bw*rand)+ebene*bw*rand
    # Lücken und Ausreißer längs überbrücken (Überführungen, Brückenenden)
    roh=z.copy()
    gl=ndimage.median_filter(z,(41,1),mode='wrap');spr=(np.abs(z-gl)>.35).mean(1)>.2;print('Ausreißer-Stationen',spr.sum(),sorted(set((s[spr]//10*10).astype(int).tolist())))
    bad=ndimage.binary_dilation(sb|spr,iterations=4);f=np.nonzero(~bad)[0]
    from scipy.interpolate import PchipInterpolator
    lab,m=ndimage.label(bad)
    for g in ndimage.find_objects(lab):
        i0,i1=g[0].start,g[0].stop;v=np.r_[i0-40:i0,i1:i1+40];v=v[~np.take(bad,v,mode='wrap')]
        if len(v)>10:
            xx=(v-(i0+i1)/2)/50;zz=np.take(z,v,axis=0,mode='wrap')
            c=np.polyfit(xx,zz,3 if i1-i0>6 else 2);qi=(np.arange(i0,i1)-(i0+i1)/2)/50;fit=sum(c[k][None]*qi[:,None]**(len(c)-1-k) for k in range(len(c)))
            e0=np.take(z,i0-1,0,mode='wrap')-sum(c[k]*((i0-1-(i0+i1)/2)/50)**(len(c)-1-k) for k in range(len(c)));e1=np.take(z,i1%n,0)-sum(c[k]*((i1-(i0+i1)/2)/50)**(len(c)-1-k) for k in range(len(c)));w=np.linspace(0,1,i1-i0+2)[1:-1,None];z[i0:i1]=fit+e0*(1-w)+e1*w
            print('  überbrückt %.0f-%.0f m, Randfehler %.3f/%.3f'%(s[i0],s[i1-1],np.abs(e0).max(),np.abs(e1).max()))
    z=ndimage.gaussian_filter1d(z,1.,axis=0,mode='wrap');hp=z-ndimage.gaussian_filter1d(z,6,axis=0,mode='wrap');dz=np.abs(np.diff(z-ndimage.gaussian_filter1d(z,20,axis=0,mode='wrap'),axis=0)).max(1)
    print('Rauheit 3-m-Band std %.4f'%hp.std(),'Sprünge>2cm/0,5m:',sorted(set((s[1:][dz>.02]//5*5).astype(int).tolist())),'max %.3f'%dz.max());st=np.diff(z[:,NQ//2],append=z[0,NQ//2])/.5;print('Steigung max %.1f%% min %.1f%%'%(ndimage.uniform_filter1d(st,40).max()*100,ndimage.uniform_filter1d(st,40).min()*100),'Höhe',z.min(),z.max());print('Nahtstelle',np.abs(z[0]-z[-1]).max())
    np.savez('geo.npz',P=P,s=s,nn=nn,t=t,Le=Le,Re=Re,U=U,BET=BET,G=G,z=z,br=br,DECK=DECK)
