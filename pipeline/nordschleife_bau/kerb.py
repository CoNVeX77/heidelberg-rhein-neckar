import numpy as np
from scipy import ndimage
from PIL import Image
z=np.load('analyse.npz');s,Le,Re,L,o,I=z['s'],z['Le'],z['Re'],z['L'].astype(float),z['o'],z['I'];oo=o[::2];n=len(s)
r=(L[...,0]-L[...,1])/(L.sum(-1)+30)
f=np.fft.rfftfreq(n,.5)
def band(x,p0,p1):
    F=np.fft.rfft(x,axis=0);F[(f<1/p1)|(f>1/p0)]=0;return np.fft.irfft(F,n,axis=0)
P=band(r,3.5,7);ges=r-ndimage.gaussian_filter1d(r,40,axis=0,mode='wrap')
st=s-(12053-869);out={}
for nm,E_,K in(('L',Le,[(364,455),(523,855)]),('R',Re,[(136,201),(443,603),(751,851),(1030,1170)])):
    sg=1 if nm=='L' else -1;e=np.full(n,0.)
    for d in np.arange(-.2,1.2,.2):
        k=np.round((E_+sg*d+11)/.2).astype(int).clip(0,len(oo)-1);a=np.arange(n);x=P[a,k]
        p=np.sqrt(ndimage.uniform_filter1d(x**2,50,mode='wrap'));e=np.maximum(e,p)
    out[nm]=e;ja=np.zeros(n,bool)
    for a,b in K:ja|=(st>a+8)&(st<b-8)
    nein=(st>0)&(st<1229)
    for a,b in K:nein&=~((st>a-15)&(st<b+15))
    print(nm,'ja',np.percentile(e[ja],[2,10,25,50]).round(4),'nein',np.percentile(e[nein],[50,90,98]).round(4))
np.savez('kerbmass.npz',**out)
def bild(a,b,name):
    rows=[]
    for q in range(int(a*2),int(b*2),800):
        x=L[q:q+800].transpose(1,0,2)[::-1].astype('u1');x=np.repeat(x,3,0)
        for nm,y0 in(('L',0),('R',-9)):
            e=out[nm][q:q+800];x[y0:(y0+9) or None,:len(e)]=np.where((e>.02)[None,:,None],(255,0,255),(0,0,0))
        x=np.pad(x,((0,8),(0,800-x.shape[1]),(0,0)));rows.append(x)
    im=Image.fromarray(np.vstack(rows));im.resize((1600,im.height)).save(name)
bild(11184,12400,'k1.png');bild(0,2000,'k2.png')
