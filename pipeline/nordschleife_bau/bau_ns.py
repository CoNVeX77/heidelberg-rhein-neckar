"""Ganze Nordschleife als KN5. python -X utf8 bau_ns.py eigen|karte
eigen = eigene Strecke out/ns_nordschleife; karte = gedreht/versetzt mit Tunnel ab L 535 -> karte/nordschleife_*.kn5
Daten: GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0; Verlauf, Gebäudeumrisse (c) OpenStreetMap-Mitwirkende."""
import sys,json,math,shutil,pathlib,glob
import numpy as np,shapely
from scipy import ndimage
from scipy.spatial import cKDTree,Delaunay
from PIL import Image,ImageDraw
import verbindung as VB
from geo import hoehe
MODE=sys.argv[1];KARTE=MODE=='karte';H=pathlib.Path(__file__).resolve().parent;PIPE=H.parents[1]/'pipeline';sys.path.insert(0,str(PIPE))
from dds import dds_bc1
from kn5 import KN5,translation,vertex_normals
import trees as TR,runde_style
g=np.load('geo.npz');P,s,nn,t,Le,Re,U,BET,G,z,DECK=[g[k] for k in('P','s','nn','t','Le','Re','U','BET','G','z','DECK')];n,NQ=z.shape;Br=Le-Re;LEN=s[-1]+.5
O=np.array([355000.,5580000.]);rng=np.random.default_rng(7);EO=np.array([355250.,5580500.])
# Alle Lagen in lokalen Laserkoordinaten (echt - O); ac() dreht erst beim Schreiben in die Karte
def ac(x,y,h):
    Q=np.column_stack([x,y]).astype(float)+O
    if KARTE:Q=VB.w(Q);return np.column_stack([Q[:,0]-476000.,np.asarray(h)-200.,-(Q[:,1]-5469000.)])
    return np.column_stack([Q[:,0]-EO[0],np.asarray(h)-500.,-(Q[:,1]-EO[1])])
def kurs(i):
    v=t[i]@VB.M if KARTE else t[i];return math.degrees(math.atan2(v[0],v[1]))
# ---- Verbindungsstraße (lokal zurückgerechnet)
if KARTE:
    vP=VB.inv(VB.P)-O;vt=np.gradient(vP,axis=0);vt/=np.hypot(*vt.T)[:,None];vn=np.c_[-vt[:,1],vt[:,0]];vZ=VB.Z+100;HB=VB.HB;PN,PS=VB.PN,VB.PS;VT=cKDTree(vP)
    rampN=shapely.Polygon(np.r_[vP[PN:]+HB*vn[PN:],(vP[PN:]-HB*vn[PN:])[::-1]])
# ---- Randsteine aus dem Streifenmuster
km=np.load('kerbmass.npz');KB=.9
zone=lambda a,b:(s>=a)&(s<=b)
def kerbs(nm,E_,sg):
    m=km[nm]>.013;m=ndimage.binary_closing(np.r_[m[-200:],m,m[:200]],iterations=10)[200:-200];l,k=ndimage.label(m);out=np.zeros(n,bool)
    for q in ndimage.find_objects(l):
        if q[0].stop-q[0].start>=40:out[q]=True
    if nm=='L':out&=~zone(12040,12212)
    if KARTE:
        x=P+(E_+sg*.6)[:,None]*nn;out&=~ndimage.binary_dilation(shapely.contains_xy(rampN.buffer(1.5),*x.T),iterations=6)
    out[:12]=False;out[-12:]=False
    l,k=ndimage.label(out)
    for q in ndimage.find_objects(l):
        if q[0].stop-q[0].start<30:out[q]=False
    return out
kL,kR=kerbs('L',Le,1),kerbs('R',Re,-1);print('Randsteine: links %.0f m in %d Stücken, rechts %.0f m in %d'%(kL.sum()/2,ndimage.label(kL)[1],kR.sum()/2,ndimage.label(kR)[1]),flush=True)
# ---- KN5-Dateien
imp=H.parents[1]/'data/import_assets'
pr=dict(ksAmbient=.42,ksDiffuse=.42,ksSpecular=.06,ksSpecularEXP=20.,ksEmissive=(0.,0.,0.),ksAlphaRef=0.);gp={**pr,'ksSpecular':0.,'ksAmbient':.4,'ksDiffuse':.35}
ein=lambda r:dds_bc1(Image.new('RGB',(16,16),r))
NM={'ns_road':('ns_asphalt','asphalt','asphalt_nm',pr),'ns_beton':('ns_beton','de2/concrete','de2/concrete_nm',{**pr,'ksAmbient':.5,'ksDiffuse':.5}),'ns_tunnelwand':('ns_tw','de2/tunnel_tile','de2/tunnel_tile_nm',{**pr,'ksAmbient':.2,'ksDiffuse':.45,'ksSpecular':.4})}
EF={'ns_grass':('grass',gp),'ns_wald':('forest',gp),'ns_rail':('de2/guardrail_w',{**pr,'ksSpecular':.25})}
FARB={'ns_weiss':(215,215,210),'ns_stahl':(150,155,158),'ns_putz0':(214,208,196),'ns_putz1':(196,186,170),'ns_putz2':(225,224,220),'ns_dach0':(92,56,46),'ns_dach1':(66,66,70),'ns_decke':(80,80,80)}
class Datei:
    def __init__(s_,name):s_.k=KN5(name);s_.m=set();s_.name=name;s_.box=[1e9,-1e9,1e9,-1e9]
    def mat(s_,m):
        if m in s_.m:return
        s_.m.add(m);k=s_.k
        if m in NM:
            a,b,c_,p=NM[m];k.add_texture(a+'.dds',(imp/(b+'.dds')).read_bytes());k.add_texture(a+'_nm.dds',(imp/(c_+'.dds')).read_bytes());k.add_material(m,'ksPerPixelNM',p,dict(txDiffuse=a+'.dds',txNormal=a+'_nm.dds'))
        elif m in EF:k.add_texture(m+'.dds',(imp/(EF[m][0]+'.dds')).read_bytes());k.add_material(m,'ksPerPixel',EF[m][1],dict(txDiffuse=m+'.dds'))
        elif m=='ns_kerb':k.add_texture('ns_kerb.dds',runde_style.kerb_dds());k.add_material(m,'ksPerPixel',pr,dict(txDiffuse='ns_kerb.dds'))
        elif m=='tunnel_light':k.add_texture('tunnel_light.dds',ein((255,246,225)));k.add_material(m,'ksPerPixel',{**pr,'ksAmbient':.3,'ksDiffuse':.3,'ksSpecular':0.},dict(txDiffuse='tunnel_light.dds'))
        elif m.startswith('ns_luft_'):k.add_texture(m+'.dds',LUFT[m]());k.add_material(m,'ksPerPixel',{**gp,'ksAmbient':.5,'ksDiffuse':.45},dict(txDiffuse=m+'.dds'))
        elif m=='trees':TR.material(k);s_.m|={TR.mat_name(a,b) for a in range(4) for b in(0,1)}
        else:k.add_texture(m+'.dds',ein(FARB[m]));k.add_material(m,'ksPerPixel',{**pr,'ksSpecular':.25 if m=='ns_stahl' else .04},dict(txDiffuse=m+'.dds'))
    def add(s_,name,V,I,m,**kw):
        s_.mat(m);V=np.asarray(V,float);I=np.asarray(I).reshape(-1,3);b=s_.box;s_.box=[min(b[0],float(V[:,0].min())),max(b[1],float(V[:,0].max())),min(b[2],float(V[:,2].min())),max(b[3],float(V[:,2].max()))]
        if len(V)>60000:
            for a in range(0,len(I),18000):
                us,iv=np.unique(I[a:a+18000],return_inverse=True);kk={q:(v[us] if q in('normals','uv') and v is not None else v) for q,v in kw.items()};s_.k.add_mesh(f'{name}_t{a//18000}',V[us],iv.reshape(-1,3),m,**kk)
        else:s_.k.add_mesh(name,V,I,m,**kw)
FS,FG,FO=Datei('nordschleife_strecke'),Datei('nordschleife_gelaende'),Datei('nordschleife_objekte')
def gitter(a,b):
    i=np.arange(a*b).reshape(a,b);p,q,r,v=i[:-1,:-1],i[:-1,1:],i[1:,:-1],i[1:,1:];return np.stack([np.stack([p,r,q],-1),np.stack([q,r,v],-1)],2).reshape(-1,3)
def hoch(V,T):
    ny=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]])[:,1];T=T.copy();T[ny<0]=T[ny<0][:,::-1];return T
# ---- Fahrbahn (geschlossen: letzte Reihe -> erste)
SB=300;V=ac(G[...,0].ravel(),G[...,1].ravel(),z.ravel());S=np.repeat(s[:,None],NQ,1);qo=U*Br[:,None]
idx=np.arange(n*NQ).reshape(n,NQ);nx=np.roll(idx,-1,0);p_,q_,r_,v_=idx[:,:-1],idx[:,1:],nx[:,:-1],nx[:,1:];TA=hoch(V,np.stack([np.stack([p_,r_,q_],-1),np.stack([q_,r_,v_],-1)],2).reshape(-1,3));VN=vertex_normals(V,TA);print('Fahrbahn Normalen min %.2f'%VN[:,1].min());assert VN[:,1].min()>.5
beton=np.repeat(BET.ravel(),2);R2=(NQ-1)*2
for q in range(0,n,SB):
    for nm,m,sel in(('1ROAD_ns_asphalt','ns_road',~beton),('1ROAD_ns_beton','ns_beton',beton)):
        w=np.nonzero(sel[q*R2:(q+SB)*R2])[0]+q*R2
        if not len(w):continue
        us,iv=np.unique(TA[w],return_inverse=True);sv=S.ravel()[us].copy()
        if q+SB>=n:sv[us<NQ]+=LEN
        FS.add(f'{nm}_{q}',V[us],iv,m,normals=VN[us],uv=np.c_[qo.ravel()[us]/4,(sv-s[q])/4].astype('f4'),lod_out=2200.)
def zquer(i,off):
    f=(off-Re[i][:,None])/Br[i][:,None];u_=U[i];j=((u_[:,:,None]<=f[:,None,:]).sum(1)-1).clip(0,NQ-2);r=np.arange(len(i))[:,None];w=(f-u_[r,j])/(u_[r,j+1]-u_[r,j]);return z[i][r,j]*(1-w)+z[i][r,j+1]*w
zL,zR=z[:,-1].copy(),z[:,0].copy()
for nm,E_,sg,kk,zo in(('L',Le,1,kL,zL),('R',Re,-1,kR,zR)):
    off=E_[:,None]+sg*np.linspace(0,KB,4)[None];w=np.nonzero(kk)[0];XX=P[:,None]+off[...,None]*nn[:,None];zz=np.zeros((n,4));zz[w]=hoehe(XX[w],k=25,h=.2).reshape(-1,4);zz[:,0]=zo
    for a in(1,2,3):zz[w,a]=np.clip(zz[w,a],zo[w]-.08,zo[w]+.12)
    l,c=ndimage.label(kk)
    for q in ndimage.find_objects(l):
        a0,b0=q[0].start,q[0].stop-1;zz[a0:b0+1]=ndimage.gaussian_filter1d(zz[a0:b0+1],2,axis=0,mode='nearest');zz[a0:b0+1,0]=zo[a0:b0+1]
        for a in range(a0,b0,SB):
            b=min(b0,a+SB);r=np.arange(a,b+1);VV=ac(XX[r,:,0].ravel(),XX[r,:,1].ravel(),zz[r].ravel());FS.add(f'1ROAD_ns_kerb_{nm}_{a}',VV,hoch(VV,gitter(len(r),4)),'ns_kerb',uv=np.c_[np.repeat(s[r]-s[a0],4)/5,np.tile(np.linspace(0,1,4),len(r))].astype('f4'),lod_out=900.)
        for e0,e1 in((a0,a0-1),(b0,b0+1)):
            pe=P[e1]+E_[e1]*nn[e1];kv=ac([pe[0],XX[e0,0,0],XX[e0,-1,0]],[pe[1],XX[e0,0,1],XX[e0,-1,1]],[zo[e1],zz[e0,0],zz[e0,-1]]);FS.add(f'1ROAD_ns_kerbkeil_{nm}_{e0}',kv,hoch(kv,np.array([[0,1,2]])),'ns_kerb')
        zo[a0:b0+1]=zz[a0:b0+1,-1]
    frei=~kk
    if KARTE:frei&=~ndimage.binary_dilation(shapely.contains_xy(rampN,*(P+(E_+sg*.5)[:,None]*nn).T),iterations=2)
    l,c=ndimage.label(frei)
    for q in ndimage.find_objects(l):
        a0,b0=q[0].start,q[0].stop-1
        for a in range(a0,b0,SB):
            b=min(b0,a+SB);r=np.arange(a,b+1)
            if len(r)<4:continue
            of=E_[r][:,None]-sg*np.array([.05,.2])[None];X=P[r][:,None]+of[...,None]*nn[r][:,None];VV=ac(X[...,0].ravel(),X[...,1].ravel(),(zquer(r,of)+.012).ravel());FS.add(f'ns_linie_{nm}_{a}',VV,hoch(VV,gitter(len(r),2)),'ns_weiss',cast_shadows=False,lod_out=300.)
eL,eR=Le+np.where(kL,KB,0),Re-np.where(kR,KB,0);qL,qR=P+eL[:,None]*nn,P+eR[:,None]*nn
stk=[]
for a in range(0,n,100):
    r=np.r_[np.arange(a,n),0] if a+100>=n else np.arange(a,a+101)
    stk.append(shapely.make_valid(shapely.Polygon(np.r_[qR[r],qL[r][::-1]])))
poly=shapely.union_all(stk);poly=max(getattr(poly,'geoms',[poly]),key=lambda q:q.area);ringpoly=poly;print('Fahrbahnfläche %.0f m², Innenringe %d'%(poly.area,len(poly.interiors)),flush=True)
AXT=cKDTree(P);dgm=lambda x,y:VB.dgm(np.asarray(x)+O[0],np.asarray(y)+O[1])
rand=[np.c_[qL,zL],np.c_[qR,zR]]
# ---- Verbindungsstraße: Höhe an die Runde angeschmiegt
if KARTE:
    ERT=cKDTree(qL);dvZ=np.gradient(vZ)
    def vhoehe(Q):
        d,i=VT.query(Q);i=i.clip(1,len(vP)-2);la=((Q-vP[i])*vt[i]).sum(1);zz=vZ[i]+la*dvZ[i];dr,j=ERT.query(Q);k=np.clip(dr/22,0,1);k=k*k*(3-2*k)
        q=(z[j,-1]-z[j,-6])/((U[j,-1]-U[j,-6])*Br[j]);return zz*k+(zL[j]+np.clip(q,-.08,.08)*dr)*(1-k)      # Querneigung der Runde nach außen fortgesetzt
    ramp=shapely.make_valid(rampN.difference(ringpoly));ramp=max(getattr(ramp,'geoms',[ramp]),key=lambda q:q.area)
    u_=np.linspace(-HB,HB,15);r=np.arange(PN,len(vP));fr=(vP[r][:,None]+u_[None,:,None]*vn[r][:,None]).reshape(-1,2)
    dr=ERT.query(fr)[0];inn=shapely.contains_xy(ramp.buffer(.001),*fr.T)&((dr>.45)|(np.arange(len(fr))//15<40));fr=fr[inn];vh=vhoehe(fr);vh[:15]=vZ[PN]
    ek=shapely.contains_xy(rampN.buffer(.6),*qL.T);VX=np.r_[fr,qL[ek]];Vz=np.r_[vh,zL[ek]]
    Tt=Delaunay(VX-VX[0]).simplices;ce=VX[Tt].mean(1);Tt=Tt[shapely.contains_xy(ramp.buffer(.02),*ce.T)&(np.linalg.norm(VX[Tt]-VX[np.roll(Tt,1,1)],axis=2).max(1)<3)]
    VV=ac(*VX.T,Vz);Tt=hoch(VV,Tt);FS.add('1ROAD_ns_einfaedeln',VV,Tt,'ns_road',uv=(VX/4-np.floor(VX[0]/4)).astype('f4'))
    rampf=shapely.union_all(shapely.polygons(VX[Tt]));rampf=max(getattr(rampf,'geoms',[rampf]),key=lambda q:q.area)
    kn=np.array(rampf.exterior.coords)[:-1];jj=cKDTree(VX).query(kn)[1];rand.append(np.c_[VX[jj],Vz[jj]]);print('Einfädelung %.0f m², Höhe Anfang %.2f Ende %.2f'%(rampf.area,vZ[PN],vZ[-1]))
    # Südrampe: Anschluss an die L 535 (Randhöhen aus der Karte), Breite 6,5 -> 8,2 m
    r=np.arange(0,PS+1);hb=np.interp(r,[0,40],[3.27,HB]);off=np.linspace(-1,1,9);X=vP[r][:,None]+(hb[:,None]*off[None])[...,None]*vn[r][:,None];zz=np.repeat(vZ[r][:,None],9,1)
    e0=np.linspace(484557.0,484549.8,9)
    if VB.w(X[0,0]+O)[0,0]<VB.w(X[0,-1]+O)[0,0]:e0=e0[::-1]
    X[0]=VB.inv(np.c_[e0,np.full(9,5486000.)])-O;z0_=np.interp(e0,VB.KA[:,0],VB.KA[:,1])+200;zz=zz+(z0_-zz[0])[None]*np.clip(1-r/25,0,1)[:,None]
    for a in range(1,6):X[a]=X[0]*(1-a/6)+X[6]*a/6
    VV=ac(X[...,0].ravel(),X[...,1].ravel(),zz.ravel());FS.add('1ROAD_ns_rampe_sued',VV,hoch(VV,gitter(len(r),9)),'ns_road',uv=np.c_[np.tile(off*HB/4,len(r)),np.repeat(r/4,9)].astype('f4'))
    print('Naht L 535: Kartenkante',np.round(z0_-200,3)[[0,4,8]],'Rampe',VV[[0,4,8],1].round(3),'E',(VV[[0,8],0]+476000).round(2))
    suedf=shapely.make_valid(shapely.Polygon(np.r_[X[:,0],X[::-1,-1]]));rand+=[np.c_[X[:,0],zz[:,0]],np.c_[X[:,-1],zz[:,-1]]]
    # Tunnelröhre
    r=np.arange(PS,PN+1,3);r=np.r_[r[r<PN],PN];HW,HA=4.6,1.3
    def rohr(off,h,r=r):
        X=vP[r][:,None]+np.asarray(off,float)[None,:,None]*vn[r][:,None];return ac(X[...,0].ravel(),X[...,1].ravel(),(vZ[r][:,None]+np.asarray(h,float)[None]).ravel())
    def ls(nm,off,h,m,ori,uvq,fs=40,**kw):
        for a in range(0,len(r)-1,fs):
            rr=r[a:a+fs+1];no=len(off);VV=rohr(off,h,rr);T_=gitter(len(rr),no);mi=rohr([0],[2.5],rr);c_=VV[T_].mean(1);fn=np.cross(VV[T_[:,1]]-VV[T_[:,0]],VV[T_[:,2]]-VV[T_[:,0]]);zu=mi[T_[:,0]//no]-c_
            f=(fn[:,1]<0) if ori=='oben' else ((fn*zu).sum(1)<0);T_[f]=T_[f][:,::-1];lu=np.repeat((rr-rr[0])/(2. if m=='ns_tunnelwand' else 4.),no);qu=np.tile(uvq,len(rr));FS.add(f'{nm}_{a}',VV,T_,m,uv=(np.c_[lu,qu] if m=='ns_tunnelwand' else np.c_[qu,lu]).astype('f4'),**kw)
    o9=np.linspace(-HB,HB,9);ls('1ROAD_ns_tunnel',o9,np.zeros(9),'ns_road','oben',o9/4,lod_out=900.,cast_shadows=False)
    for sg in(1,-1):
        ls(f'1ROAD_ns_steg{sg}',[sg*HB,sg*(HB+.02),sg*(HB+.9)],[0,.12,.14],'ns_beton','oben',[0,.05,.3],lod_out=900.,cast_shadows=False)
        ls(f'1WALL_ns_tunnel{sg}',[sg*(HB+.9)]*2,[-.2,HW],'ns_tunnelwand','mitte',[0,2.4],lod_out=900.)
    bo=np.linspace(-1,1,9);ls('ns_tunneldecke',bo*(HB+.9),HW+HA*np.sqrt(1-bo**2),'ns_decke','mitte',bo,lod_out=900.)
    for x_ in(PS,PN):      # Stoß Röhre/Rampe unterfüttern (3 mm tiefer, 0,6 m lang)
        X=np.array([vP[x_]+q*vt[x_]+l_*(HB-.02)*vn[x_] for q in(-.3,.3) for l_ in(-1,1)]);y_=vZ[x_]-.003+np.array([-.3,-.3,.3,.3])*dvZ[x_];VV=ac(*X.T,y_);FS.add(f'1ROAD_ns_stoss_{x_}',VV,hoch(VV,gitter(2,2)),'ns_road',uv=(X/4-np.floor(X[0]/4)).astype('f4'))
    lv,li=[],[]
    for q in range(PS+4,PN-3,10):
        for sg in(1,-1):
            X=np.array([vP[q]+a*vt[q]+(sg*1.9+b)*vn[q] for a,b in((-.8,-.12),(.8,-.12),(.8,.12),(-.8,.12))]);b=len(lv);lv+=ac(*X.T,np.full(4,vZ[q]+5.35)).tolist();li+=[(b,b+1,b+2),(b,b+2,b+3),(b,b+2,b+1),(b,b+3,b+2)]
    lv,li=np.array(lv),np.array(li)
    for a in range(0,len(li),160):
        us,iv=np.unique(li[a:a+160],return_inverse=True);FS.add(f'tunnel_light_ns_{a}',lv[us],iv,'tunnel_light',cast_shadows=False,lod_out=900.)
    for x_,sg,nm in((PS,-1,'s'),(PN,1,'n')):      # Portalwände
        a_=HB+.9;bo=np.linspace(-1,1,17);loch=[(-a_,-2.)]+[(q*a_,HW+HA*math.sqrt(max(0,1-q*q))) for q in bo]+[(a_,-2.)];wand=shapely.Polygon([(-16,-1.5),(16,-1.5),(16,8.2),(-16,8.2)]).difference(shapely.Polygon(loch))
        c_=np.array([np.array(q.exterior.coords)[:3] for q in shapely.constrained_delaunay_triangles(wand).geoms])[...,:2].reshape(-1,2);X=vP[x_]+c_[:,:1]*vn[x_]+sg*.02*vt[x_];VV=ac(*X.T,vZ[x_]+c_[:,1]);I=np.arange(len(VV)).reshape(-1,3);FS.add(f'1WALL_ns_portal_{nm}',np.r_[VV,VV],np.r_[I,I[:,::-1]+len(VV)],'ns_beton',uv=np.r_[c_,c_].astype('f4')/4)
    poly=shapely.union_all([ringpoly,rampf,suedf]);voll=shapely.union_all([ringpoly.buffer(.005),rampf.buffer(.005),suedf])
else:voll=poly
shapely.prepare(voll)
# ---- Gelände
RAT=cKDTree(np.concatenate([q[:,:2] for q in rand]));pts=list(rand)
def vgel(Q,h):      # Gelände an den Rampen (Böschung) und über der Röhre anpassen
    if not KARTE:return h
    h=np.array(h,float);d,i=VT.query(Q);a=(Q-vP[i]);lat=np.abs((a*vn[i]).sum(1));nahR=np.clip((AXT.query(Q)[0]-9)/14,0,1)
    of=((i<PS)|(i>PN))&(d<60);e=np.clip(d-HB-1.3,0,None);zi=vZ[i]
    if of.any():c_=np.clip(h[of],zi[of]-.08-e[of]*.55,zi[of]-.08+e[of]*.85);h[of]=h[of]*(1-nahR[of])+c_*nahR[of]
    ro=(i>=PS)&(i<=PN)&(lat<16);h[ro]=np.maximum(h[ro],zi[ro]+7.6);return h
def echt(Q):return dgm(*Q.T) if not KARTE else VB.gel(VB.w(Q+O))+100
for d in(.4,.9,1.6,2.5,3.5,5,7,9.5,12.5):
    st=2 if d<3 else 4
    for E_,sg in((eL,1),(eR,-1)):
        X=P[::st]+(E_[::st]+sg*d)[:,None]*nn[::st];m=(RAT.query(X)[0]>d*.8)&~shapely.contains_xy(voll,*X.T);X=X[m];h=hoehe(X,k=20,h=.3)
        if d>2:h=np.where(np.abs(h-dgm(*X.T))>3,dgm(*X.T),h)
        if d<1:
            j=np.arange(0,n,st)[m];bd=ndimage.binary_dilation(np.isfinite(DECK),iterations=4)[j];h=np.where(bd,(zL if sg>0 else zR)[j],h)      # Brückenkappe
        pts.append(np.c_[X,vgel(X,h)])
if KARTE:
    for r in(np.arange(2,PS),np.arange(PN+1,len(vP))):
        for d in(.5,1.2,2.2,3.5,5,7,9,12,16):
            for sg in(1,-1):
                rs=r[::1 if d<3 else 2];X=vP[rs]+sg*(HB+d)*vn[rs];dr=AXT.query(X)[0];m=(RAT.query(X)[0]>d*.7)&~shapely.contains_xy(voll,*X.T)&(VB.w(X+O)[:,1]>5486000.3)&(dr>18);X=X[m];pts.append(np.c_[X,vgel(X,echt(X))])
    for x_,sg in((PS,-1),(PN,1)):            # Geländestufe hinter der Portalwand
        of=np.linspace(-20,20,41);X=vP[x_]+of[:,None]*vn[x_]-sg*.4*vt[x_];pts.append(np.c_[X,np.maximum(echt(X),np.where(np.abs(of)<15.5,vZ[x_]+7.6,0))])
        of=of[np.abs(of)>HB+.6];X=vP[x_]+of[:,None]*vn[x_]+sg*.25*vt[x_];pts.append(np.c_[X,vgel(X+sg*.8*vt[x_],echt(X))])
lo,hi=P.min(0)-1500,P.max(0)+1500
for st,a,b in((3,14,45),(9,45,170),(45,170,900)):
    xx,yy=np.meshgrid(np.arange(lo[0],hi[0],st),np.arange(lo[1],hi[1],st));X=np.c_[xx.ravel(),yy.ravel()];d=AXT.query(X,distance_upper_bound=b+1)[0];X=X[(d>a)&(d<=b)]
    if KARTE:
        d,i=VT.query(X);of=(i<PS)|(i>PN);X=X[~(of&(d<HB+(18 if st<40 else 70)))];X=X[VB.w(X+O)[:,1]>5486020]
    pts.append(np.c_[X,vgel(X,echt(X))])
RF=shapely.Polygon(P[::4]);shapely.prepare(RF);xx,yy=np.meshgrid(np.arange(lo[0],hi[0],60.),np.arange(lo[1],hi[1],60.));X=np.c_[xx.ravel(),yy.ravel()];X=X[(AXT.query(X)[0]>900)&shapely.contains_xy(RF,*X.T)];pts.append(np.c_[X,vgel(X,echt(X))])      # Mitte der Runde
if KARTE:      # Verbindungsgebiet bis zur alten Kartenkante
    xx,yy=np.meshgrid(np.arange(480000,490001,50.),np.arange(5486050,5489500,50.));X=VB.inv(np.c_[xx.ravel(),yy.ravel()])-O;d=AXT.query(X)[0];dv,i=VT.query(X);X=X[(d>900)&~shapely.contains_xy(RF,*X.T)&~(((i<PS)|(i>PN))&(dv<75))];pts.append(np.c_[X,vgel(X,echt(X))])
    for rr in(np.arange(0,PS+30),np.arange(PN-30,len(vP))):
        Q=vP[rr];xx,yy=np.meshgrid(np.arange(Q[:,0].min()-80,Q[:,0].max()+80,5.),np.arange(Q[:,1].min()-80,Q[:,1].max()+80,5.));X=np.c_[xx.ravel(),yy.ravel()];dv,i=VT.query(X);X=X[(dv>HB+18)&(dv<78)&(AXT.query(X)[0]>45)&(VB.w(X+O)[:,1]>5486004)&((i<PS+30)|(i>PN-30))];pts.append(np.c_[X,vgel(X,echt(X))])
    k=(VB.KA[:,0]>=480000)&(VB.KA[:,0]<=490000);ka=VB.KA[k];X=VB.inv(np.c_[ka[:,0],np.full(len(ka),5486000.)])-O;pts.append(np.c_[X,ka[:,1]+200])
GP=np.concatenate(pts);GP=GP[np.sort(np.unique(np.round(GP[:,:2],2),axis=0,return_index=True)[1])];print('Geländepunkte',len(GP),flush=True)
Ti=Delaunay(GP[:,:2]).simplices;ce=GP[Ti,:2].mean(1);kl=np.linalg.norm(GP[Ti,:2]-GP[np.roll(Ti,1,1),:2],axis=2).max(1);m=~shapely.contains_xy(voll,*ce.T)&(kl<140)
if KARTE:m&=VB.w(ce+O)[:,1]>5486000.001
if KARTE:      # Tunnelöffnungen frei halten
    for x_,sg in((PS,-1),(PN,1)):
        a=ce-vP[x_];m&=~((np.abs(a@vn[x_])<HB+1.)&(a@vt[x_]*sg>-.45)&(a@vt[x_]*sg<.6))
m&=np.abs(np.cross(GP[Ti[:,1],:2]-GP[Ti[:,0],:2],GP[Ti[:,2],:2]-GP[Ti[:,0],:2]))>.001
Ti=Ti[m]
# Oberfläche: höchste Punkte je Meter -> Wald und Bäume
KK=[tuple(map(int,l.split('_'))) for l in open('kacheln.txt').read().split()];top=np.full((9000,9000),-1e9,'f4')
for e,nn_ in KK:top[(nn_-5576)*1000:(nn_-5575)*1000,(e-351)*1000:(e-350)*1000]=np.load(f'punkte/{e}_{nn_}.npz')['top']
nd=np.clip(top-VB.D,0,45);nd[top<-1e8]=0;del top
ii=lambda q:((np.asarray(q)[:,1]+4000).astype(int).clip(0,8999),(np.asarray(q)[:,0]+4000).astype(int).clip(0,8999))
hm=ndimage.uniform_filter(nd,7);inK=np.zeros((9,9),bool)
for e,nn_ in KK:inK[nn_-5576,e-351]=True
kx=lambda q:(np.floor(q[:,0]/1000).astype(int)+4,np.floor(q[:,1]/1000).astype(int)+4)
# Dreiecke an den Materialgrenzen durchschneiden (gerade Kanten statt Zacken); Höhen bleiben, gemeinsame Kanten bekommen denselben Punkt
GRAS=7.5
def hmv(q):return ndimage.map_coordinates(hm,[q[:,1]+3999.5,q[:,0]+3999.5],order=1,mode='nearest')
Fd=np.c_[cKDTree(np.r_[qL,qR]).query(GP[:,:2])[0]-GRAS,hmv(GP)-3,VT.query(GP[:,:2])[0]-14 if KARTE else np.full(len(GP),99.)]
def schneiden(GP,Fd,Ti,c,snap):
    f=Fd[:,c];f[np.abs(f)<snap]=0;sg=np.sign(f);t=sg[Ti];w=(t.min(1)<0)&(t.max(1)>0);T=Ti[w];t=t[w]
    E=np.sort(T[:,[[0,1],[1,2],[2,0]]],axis=2);cr=(sg[E[...,0]]*sg[E[...,1]])<0;eu,iv=np.unique(E[cr],axis=0,return_inverse=True);iv=iv.ravel()
    a,b=eu.T;k=(f[a]/(f[a]-f[b]))[:,None];GN=GP[a]*(1-k)+GP[b]*k;FN=Fd[a]*(1-k)+Fd[b]*k;FN[:,c]=0;mid=np.full(cr.shape,-1);mid[cr]=len(GP)+iv;o=[]
    for d in range(3):
        a_,b_,c_=d,(d+1)%3,(d+2)%3
        z2=cr[:,a_]&cr[:,c_];q=T[z2];p1,p2=mid[z2,a_],mid[z2,c_];o+=[np.c_[q[:,a_],p1,p2],np.c_[p1,q[:,b_],q[:,c_]],np.c_[p1,q[:,c_],p2]]   # Ecke a_ allein
        z1=cr[:,a_]&~cr[:,b_]&~cr[:,c_];q=T[z1];p1=mid[z1,a_];o+=[np.c_[q[:,a_],p1,q[:,c_]],np.c_[p1,q[:,b_],q[:,c_]]]                          # Grenze läuft durch Ecke c_
    return np.r_[GP,GN],np.r_[Fd,FN],np.concatenate([Ti[~w]]+o)
n0=len(Ti);fl=lambda:np.abs(np.cross(GP[Ti[:,1],:2]-GP[Ti[:,0],:2],GP[Ti[:,2],:2]-GP[Ti[:,0],:2])).sum()/2
f0=fl()
for c_,sn in((0,.25),(2,.25),(1,.15)):GP,Fd,Ti=schneiden(GP,Fd,Ti,c_,sn)
print('Schnitt an Materialgrenzen: %d -> %d Dreiecke, Fläche %.2f -> %.2f m²'%(n0,len(Ti),f0,fl()))
ce=GP[Ti,:2].mean(1);Fm=Fd[Ti].mean(1);VG=ac(*GP.T);Ti=hoch(VG,Ti);NG=vertex_normals(VG,Ti);print('Gelände Dreiecke',len(Ti),flush=True)
a,b=kx(ce);drin=(a>=0)&(a<9)&(b>=0)&(b<9);inT=np.zeros(len(ce),bool);inT[drin]=inK[b[drin],a[drin]]
fern=np.zeros(len(ce),bool);dp=AXT.query(ce)[0]-4.5
if KARTE:fern=(VB.w(ce+O)[:,1]<5488000)&(dp>900)
def uebersicht():
    A=np.zeros((4500,4500,3),'u1')
    for e in range(351,360):
        for q in range(5576,5585):
            try:B=np.load(f'dop/{e}_{q}.npy',mmap_mode='r')
            except FileNotFoundError:continue
            A[(5584-q)*500:(5585-q)*500,(e-351)*500:(e-350)*500]=np.asarray(Image.fromarray(np.ascontiguousarray(np.asarray(B).transpose(1,2,0))).resize((500,500),Image.BOX))
    return A
UEB=uebersicht();LUFT={'ns_luft_ueb':lambda:dds_bc1(Image.fromarray(UEB).resize((4096,4096),Image.LANCZOS))}
def lt(e,q):return lambda:dds_bc1(Image.fromarray(np.ascontiguousarray(np.load(f'dop/{e}_{q}.npy').transpose(1,2,0))).resize((2048,2048),Image.LANCZOS))
for e,q in KK:LUFT[f'ns_luft_{e}_{q}']=lt(e,q)
leer=UEB[((5000-ce[:,1])/2).astype(int).clip(0,4499),((ce[:,0]+4000)/2).astype(int).clip(0,4499)].astype(int).sum(1)==0;leer|=~drin
kat=np.where(Fm[:,0]<0,0,np.where(inT&(Fm[:,1]>0),1,np.where(inT,2,np.where(leer|fern,1,3))))
if KARTE:kat=np.where((Fm[:,2]<0)|fern,0,kat)
teil=np.where(kat==2,1000,0);zelle=np.floor(ce[:,0]/500)*1000+np.floor(ce[:,1]/500)
for c_ in range(4):
    w=np.nonzero(kat==c_)[0]
    for q in np.unique(zelle[w]):
        f=w[zelle[w]==q];us,iv=np.unique(Ti[f],return_inverse=True);x=GP[us][:,:2];cx=ce[f[0]];e,nn_=int(np.floor(cx[0]/1000))+355,int(np.floor(cx[1]/1000))+5580;o0=np.floor(x[0]/300)*300
        if c_==0:m_,uv='ns_grass',(x-o0)/3
        elif c_==1:m_,uv='ns_wald',(x-o0)/6
        elif c_==2:m_,uv=f'ns_luft_{e}_{nn_}',np.c_[x[:,0]/1000-(e-355),1-(x[:,1]/1000-(nn_-5580))]
        else:m_,uv='ns_luft_ueb',np.c_[(x[:,0]+4000)/9000,(5000-x[:,1])/9000]
        FG.add(f'1GRASS_{m_}_{int(q)}',VG[us],iv,m_,normals=NG[us],uv=uv.astype('f4'),cast_shadows=c_<2,lod_out=9000. if KARTE else 0.)
# ---- Leitplanken
ob=np.concatenate([np.load(f)['ob'] for f in sorted(glob.glob('punkte/*.npz'))]);hg=ob[:,2]-dgm(ob[:,0],ob[:,1]);vq=ob[(hg>.45)&(hg<1.05)][:,:2];d,i=AXT.query(vq);off=((vq-P[i])*nn[i]).sum(1);e=d<15;i,off=i[e],off[e]
for nm,E_,sg in(('L',eL,1),('R',eR,-1)):
    r=(off-E_[i])*sg;m=(r>.5)&(r<8);Hh=np.zeros((n,38));np.add.at(Hh,(i[m],((r[m]-.5)/.2).astype(int).clip(0,37)),1);Hh=ndimage.gaussian_filter(Hh,(8,.8),mode=('wrap','constant'));b=Hh.argmax(1);st=Hh.max(1);x=np.where(st>np.median(st)*.3,.5+.2*(b+.5),np.nan);br=ndimage.binary_dilation(np.isfinite(DECK),iterations=6);x[br]=np.minimum(x[br],.8)
    f=np.isfinite(x);x=np.interp(np.arange(n),np.nonzero(f)[0],x[f],period=n);x=ndimage.gaussian_filter1d(ndimage.median_filter(x,61,mode='wrap'),10,mode='wrap');x=np.clip(x,.8,7.5);X=P+(E_+sg*x)[:,None]*nn;gut=(RAT.query(X)[0]>.6)&~shapely.contains_xy(voll,*X.T)
    if KARTE:gut&=~shapely.contains_xy(rampN.buffer(2.5),*X.T)
    print('Planke',nm,'Abstand Median %.1f m, erkannt %.0f%%, gültig %.1f%%'%(np.median(x),f.mean()*100,gut.mean()*100),flush=True)
    zb=hoehe(X,k=20,h=.35);zf=zL if nm=='L' else zR;zb=np.where(br,zf,np.clip(zb,zf-2.5,zf+2.5));zb=ndimage.gaussian_filter1d(zb,3,mode='wrap')
    for c0 in range(0,n,SB):
        Vv,Uu,Tq,Vw,Tw,Vp,Tp=[],[],[],[],[],[],[]
        for a in range(c0,min(c0+SB,n-1),4):
            b=(a+4) if a+4<n else 0
            if not(gut[a] and gut[b]) or np.hypot(*(X[a]-X[b]))>6:continue
            for l_,h_ in((.30,.61),(.66,.97)):
                o_=len(Vv);Vv+=[(*X[a],zb[a]+l_),(*X[b],zb[b]+l_),(*X[b],zb[b]+h_),(*X[a],zb[a]+h_)];u0=(a-c0)/8;Uu+=[(u0,1),(u0+.5,1),(u0+.5,0),(u0,0)];Tq+=[(o_,o_+1,o_+2),(o_,o_+2,o_+3),(o_,o_+2,o_+1),(o_,o_+3,o_+2)]
            o_=len(Vw);Vw+=[(*X[a],zb[a]-.3),(*X[b],zb[b]-.3),(*X[b],zb[b]+1.3),(*X[a],zb[a]+1.3)];Tw+=[(o_,o_+1,o_+2),(o_,o_+2,o_+3),(o_,o_+2,o_+1),(o_,o_+3,o_+2)]
            c1=X[a]+sg*nn[a]*.12;o_=len(Vp)
            for y_ in(-.4,1.0):
                for q,w_ in((-.06,-.06),(.06,-.06),(.06,.06),(-.06,.06)):Vp.append((*(c1+q*t[a]+w_*nn[a]),zb[a]+y_))
            for p,q in((0,1),(1,2),(2,3),(3,0)):Tp+=[(o_+p,o_+q,o_+q+4),(o_+p,o_+q+4,o_+p+4),(o_+p,o_+q+4,o_+q),(o_+p,o_+p+4,o_+q+4)]
        if not Vv:continue
        FO.add(f'ns_planke_{nm}_{c0}',ac(*np.array(Vv).T),Tq,'ns_rail',uv=np.float32(Uu),lod_out=1000.);FO.add(f'1WALL_ns_planke_{nm}_{c0}',ac(*np.array(Vw).T),Tw,'ns_stahl',renderable=False,cast_shadows=False);FO.add(f'ns_pfosten_{nm}_{c0}',ac(*np.array(Vp).T),Tp,'ns_stahl',lod_out=300.)
# ---- Überführungen und Schilderbrücken (Lage und Höhe aus den Laserpunkten)
def quader(nm,i,la0,la1,q0,q1,h0,h1,m):
    c_=np.array([P[i]+a*t[i]+b*nn[i] for a,b in((la0,q0),(la1,q0),(la1,q1),(la0,q1))]);B_=np.r_[c_,c_];VV=ac(*B_.T,np.r_[np.full(4,h0),np.full(4,h1)]);I=[]
    for p,q in((0,1),(1,2),(2,3),(3,0)):I+=[(p,q,q+4),(p,q+4,p+4)]
    I=np.array(I+[(0,1,2),(0,2,3),(4,5,6),(4,6,7)]);E_=VV[I].reshape(-1,3);J=np.arange(len(E_)).reshape(-1,3);fn=np.cross(E_[J[:,1]]-E_[J[:,0]],E_[J[:,2]]-E_[J[:,0]]);f=((E_[J].mean(1)-VV.mean(0))*fn).sum(1)<0;J[f]=J[f][:,::-1];FO.add(nm,E_,J,m,uv=((E_-E_[0])[:,[0,1]]/4).astype('f4'))
for nm,sm_,lg,h0,h1,m in(('steg_t13',5.5,2.2,5.2,6.4,'ns_stahl'),('bruecke_aremberg',4093.5,7.,5.7,6.9,'ns_beton'),('schild_doettinger',18115.5,.8,5.3,7.0,'ns_stahl'),('bruecke_antonius',19845.3,6.,6.2,7.4,'ns_beton')):
    i=int(sm_*2);a,b=eR[i]-4.5,eL[i]+4.5;zm=z[i].mean();x_=12 if 'bruecke' in nm else 0;dick=lg if x_ else .5
    quader(f'ns_{nm}',i,-lg/2,lg/2,a-x_,b+x_,zm+h0,zm+h1,m)
    for q in(a,b):quader(f'ns_{nm}_stuetze{int(q)}',i,-dick/2,dick/2,q-.4,q+.4,zm-4,zm+h0+.02,m)
# ---- Gebäude aus OSM-Umrissen, Höhe aus Laserpunkten
gb=json.load(open('geb.json',encoding='utf-8'))['elements'];from achse import W as UT
maske=[];nh=0;sammel={}
def flaeche(m,Vs,I,q):
    S_=sammel.setdefault((m,int(q[0,0]//600),int(q[0,1]//600)),[[],[]]);b0=len(S_[0]);S_[0].extend(Vs);S_[1].extend([(x+b0,y+b0,w+b0) for x,y,w in I])
for el in gb:
    q=np.array([UT.transform(p['lon'],p['lat']) for p in el.get('geometry',[])])
    if len(q)<4:continue
    q=q-O
    if AXT.query(q.mean(0))[0]>600:continue
    po=shapely.make_valid(shapely.Polygon(q))
    if po.geom_type!='Polygon' or po.area<12 or voll.distance(po)<1.0:continue
    if KARTE and shapely.LineString(vP[PN-2:]).distance(po)<HB+2:continue
    maske.append(po.buffer(2));mr=np.array(po.minimum_rotated_rectangle.exterior.coords)[:4];a,b,c_,d_=po.bounds;gy,gx=np.mgrid[b:d_:1.,a:c_:1.];Q=np.c_[gx.ravel(),gy.ravel()];Q=Q[shapely.contains_xy(po,*Q.T)]
    if len(Q)<4:continue
    hh=nd[ii(Q)];hh=hh[hh>2]
    if len(hh)<4 or len(hh)<len(Q)*.3:continue
    hx=min(float(np.percentile(hh,90)),30.);tr_=float(np.percentile(hh,25));bz=dgm(*q.T).min()-.3;bm=dgm(*q.T).mean();sattel=po.area/po.minimum_rotated_rectangle.area>.8 and ((po.area<420 and hx-tr_>1.2) or (po.area<250 and hx>5));pm=f'ns_putz{int(el["id"])%3}';dm=f'ns_dach{int(el["id"])%2}'
    if sattel:
        l1,l2=np.hypot(*(mr[1]-mr[0])),np.hypot(*(mr[2]-mr[1]));R4=mr if l1>=l2 else np.roll(mr,-1,0);tz=bm+max(2.4,hx*.62);fz=bm+hx;f1,f2=(R4[0]+R4[3])/2,(R4[1]+R4[2])/2;ring=R4
        flaeche(dm,[(*R4[0],tz),(*R4[1],tz),(*f2,fz),(*f1,fz),(*R4[3],tz),(*R4[2],tz),(*f2,fz),(*f1,fz)],[(0,1,2),(0,2,3),(4,5,6),(4,6,7),(0,2,1),(0,3,2),(4,6,5),(4,7,6)],q);flaeche(pm,[(*R4[0],tz),(*R4[3],tz),(*f1,fz),(*R4[1],tz),(*R4[2],tz),(*f2,fz)],[(0,1,2),(0,2,1),(3,4,5),(3,5,4)],q)
    else:
        tz=bm+max(2.5,hx);ring=np.array(po.exterior.coords)[:-1];Vs=[(x,y,tz) for q_ in shapely.constrained_delaunay_triangles(shapely.Polygon(ring)).geoms for x,y in np.array(q_.exterior.coords)[:3,:2]];I=np.arange(len(Vs)).reshape(-1,3);flaeche('ns_dach1',Vs,[tuple(x) for x in np.r_[I,I[:,::-1]]],q)
    for a,b in zip(ring,np.roll(ring,-1,0)):flaeche(pm,[(*a,bz),(*b,bz),(*b,tz),(*a,tz)],[(0,1,2),(0,2,3),(0,2,1),(0,3,2)],q)
    nh+=1
for (m,a,b),(Vs,I) in sammel.items():FO.add(f'ns_haus_{m}_{a}_{b}',ac(*np.array(Vs).T),I,m,lod_out=2500.)
print('Gebäude',nh,flush=True);HM=shapely.union_all(maske) if maske else shapely.Point(1e9,0);shapely.prepare(HM)
# ---- Bäume
sm=ndimage.gaussian_filter(nd,1.0);pk=(sm==ndimage.maximum_filter(sm,size=7))&(sm>3.5);r,c_=np.nonzero(pk);hh=nd[r,c_];tx,ty=c_-4000+.5,r-4000+.5;m=AXT.query(np.c_[tx,ty],distance_upper_bound=150)[0]<150;tx,ty,hh=tx[m],ty[m],hh[m]
dk=RAT.query(np.c_[tx,ty])[0];m=(dk>3.5)&~shapely.contains_xy(voll,tx,ty)&~shapely.contains_xy(HM,tx,ty)
if KARTE:dv,iv=VT.query(np.c_[tx,ty]);m&=~((dv<9)&((iv<PS)|(iv>PN)))
m&=(dk<60)|(rng.random(len(tx))<.6);tx,ty,hh,dk=tx[m],ty[m],hh[m],dk[m]
farbe=np.zeros(len(tx));a,b=kx(np.c_[tx,ty])
for e,q in KK:
    w=(a==e-351)&(b==q-5576)
    if w.any():
        B=np.load(f'dop/{e}_{q}.npy',mmap_mode='r').astype('f4').mean(0);B=ndimage.uniform_filter(B,9);farbe[w]=B[((1-(ty[w]/1000-(q-5580)))*5000).astype(int).clip(0,4999),((tx[w]/1000-(e-355))*5000).astype(int).clip(0,4999)]
nad=farbe<np.percentile(farbe,40);z0=vgel(np.c_[tx,ty],echt(np.c_[tx,ty]))-.3;bl={}
for x,y,h,dd,na,y_ in zip(tx,ty,hh,dk,nad,z0):
    cell=TR.CONIFER[rng.integers(8)] if na else TR.DECID_TALL[rng.integers(4)];wd=min(h*(.5 if na else .8),max(2.,2*(dd-.5)));an0=rng.random()*3.14;u0,v0,cw,ch=[q/TR.S for q in cell];m_=TR.mat_name(int(np.searchsorted(TR.STUFEN_M,y_-(100 if KARTE else 0))),bool(na));L_=bl.setdefault((m_,int(x//250),int(y//250)),[[],[],[]])
    for an in(an0,an0+math.pi/2):
        dx,dy=math.cos(an)*wd/2,math.sin(an)*wd/2;b=len(L_[0]);L_[0]+=[(x-dx,y-dy,y_),(x+dx,y+dy,y_),(x+dx,y+dy,y_+h+.3),(x-dx,y-dy,y_+h+.3)];L_[1]+=[(u0,v0+ch),(u0+cw,v0+ch),(u0+cw,v0),(u0,v0)];L_[2]+=[(b,b+1,b+2),(b,b+2,b+3),(b,b+2,b+1),(b,b+3,b+2)]
if KARTE:      # Wald um die Südrampe (dort keine Laserpunkte): frei verteilt, kein Abbild der Wirklichkeit
    Q=np.c_[rng.uniform(483000,487500,60000),rng.uniform(5486040,5489000,60000)];ns_=ndimage.gaussian_filter(rng.random((120,180)),4);ns_=(ns_-ns_.mean())/ns_.std();w=ns_[((Q[:,1]-5486000)/25).astype(int).clip(0,119),((Q[:,0]-483000)/25).astype(int).clip(0,179)]>.1;Q=VB.inv(Q[w])-O;d,i=VT.query(Q);w=(AXT.query(Q)[0]>900)&~(((i<PS+3)|(i>PN-3))&(d<24));Q=Q[w];Q=Q[:9000];from scipy.interpolate import LinearNDInterpolator
    w=(VB.w(GP[:,:2]+O)[:,1]<5489300)&(VB.w(GP[:,:2]+O)[:,1]>5485999);zf=LinearNDInterpolator(GP[w,:2],GP[w,2])(Q);k=np.isfinite(zf);print('Waldbäume Süd',k.sum())
    for (x,y),y_ in zip(Q[k],zf[k]-.3):
        na=rng.random()<.45;h=rng.uniform(14,27);cell=TR.CONIFER[rng.integers(8)] if na else TR.DECID_TALL[rng.integers(4)];wd=h*(.5 if na else .8);u0,v0,cw,ch=[q/TR.S for q in cell];an0=rng.random()*3.14;L_=bl.setdefault((TR.mat_name(int(np.searchsorted(TR.STUFEN_M,y_-100)),bool(na)),int(x//250),int(y//250)),[[],[],[]])
        for an in(an0,an0+math.pi/2):
            dx,dy=math.cos(an)*wd/2,math.sin(an)*wd/2;b=len(L_[0]);L_[0]+=[(x-dx,y-dy,y_),(x+dx,y+dy,y_),(x+dx,y+dy,y_+h),(x-dx,y-dy,y_+h)];L_[1]+=[(u0,v0+ch),(u0+cw,v0+ch),(u0+cw,v0),(u0,v0)];L_[2]+=[(b,b+1,b+2),(b,b+2,b+3),(b,b+2,b+1),(b,b+3,b+2)]
FO.mat('trees')
for (m_,a,b),(Vv,Uu,I) in bl.items():
    VV=ac(*np.array(Vv).T);N_=np.zeros_like(VV);N_[:,1]=1;FO.add(f'ns_baeume_{m_}_{a}_{b}',VV,I,m_,normals=N_.astype('f4'),uv=np.float32(Uu),lod_out=1300.)
print('Bäume',len(tx),'Nadel',int(nad.sum()),flush=True)
np.savez(f'bau_{MODE}.npz',V=V,s=s,Le=Le,Re=Re,kL=kL,kR=kR)
def pose(st,seit,h=.4):
    i=int(round((st%LEN)*2))%n;q=(Le[i]+Re[i])/2+seit;p=P[i]+q*nn[i];y_=zquer(np.array([i]),np.array([[q]]))[0,0]+h;return ac([p[0]],[p[1]],[y_])[0],kurs(i)
if KARTE:
    out=H/'karte';out.mkdir(exist_ok=True);Z_=[]
    for nm,st in(('Nordschleife T13',60),('Nordschleife Breidscheid',7950),('Nordschleife Karussell',11960),('Nordschleife Döttinger Höhe',18000)):
        a,b=pose(st,-1.5,0);Z_.append(dict(name=nm,E=float(a[0]+476000),N=float(5469000-a[2]),z=float(a[1]+100),kurs=b%360))
    i=30;a=VB.P[i]-1.7*VB.nv[i];Z_.append(dict(name='Nordschleife Tunnelzufahrt',E=float(a[0]),N=float(a[1]),z=float(VB.Z[i]),kurs=math.degrees(math.atan2(*VB.tt[i]))%360))
    json.dump(Z_,open(out/'ziele.json','w',encoding='utf-8'),ensure_ascii=False,indent=1);np.savez(out/'linie.npz',runde=VB.w(P[::10]+O),zufahrt=VB.P[::10]);R_={}
    for F in(FS,FG,FO):R_[F.name]=F.box
    json.dump(R_,open(out/'rechtecke.json','w'));print(Z_,R_)
else:
    NAME='ns_nordschleife';k=FS.k;ZIEL=44.;out=H/'out'/NAME
    for i in range(20):
        a,b=pose(ZIEL-10-i*8,1.7 if i%2 else -1.7);m=translation(*a,heading_deg=b)
        for nm in(f'AC_PIT_{i}',f'AC_START_{i}'):k.add_dummy(nm,m)
    a,b=pose(ZIEL-120,0);k.add_dummy('AC_HOTLAP_START_0',translation(*a,heading_deg=b))
    for j,st in enumerate((ZIEL,6950.,13900.)):
        i=int(st*2)
        for L_,E_ in(('L',Le[i]+1),('R',Re[i]-1)):p=P[i]+E_*nn[i];k.add_dummy(f'AC_TIME_{j}_{L_}',translation(*ac([p[0]],[p[1]],[z[i].mean()])[0],heading_deg=kurs(i)))
    shutil.rmtree(out,ignore_errors=True);(out/'ui').mkdir(parents=True);(out/'data').mkdir()
    open(out/'models.ini','w').write(''.join(f'[MODEL_{i}]\nFILE={F.name}.kn5\nPOSITION=0,0,0\nROTATION=0,0,0\n\n' for i,F in enumerate((FS,FG,FO))))
    json.dump(dict(name='HD Nordschleife (Laserdaten)',description='Nürburgring Nordschleife 1:1 aus Laserdaten. Geländedaten und Luftbild: GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0, rlp.de. Verlauf und Gebäudeumrisse: OpenStreetMap-Mitwirkende, ODbL.',tags=['test'],geotags=[],country='Germany',city='Nürburg',length=str(int(LEN)),width='8',pitboxes='20',run='clockwise'),open(out/'ui/ui_track.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
    lim=ac(P[:,0],P[:,1],z.mean(1))[:,[0,2]];mi=lim.min(0)-60;sz=lim.max(0)+60-mi;sf=max(sz)/1600;im=Image.new('RGBA',(int(sz[0]/sf),int(sz[1]/sf)));ImageDraw.Draw(im).line([tuple(q) for q in (lim-mi)/sf]+[tuple((lim[0]-mi)/sf)],fill=(255,255,255,255),width=6);im.save(out/'map.png');im.save(out/'ui/outline.png')
    open(out/'data/map.ini','w').write(f'[PARAMETERS]\nWIDTH={im.width}\nHEIGHT={im.height}\nMARGIN=20\nSCALE_FACTOR={sf:.6f}\nX_OFFSET={-mi[0]:.3f}\nZ_OFFSET={-mi[1]:.3f}\nDRAWING_SIZE=10\n')
    Image.fromarray(UEB).resize((900,900)).crop((50,200,850,650)).resize((355,200)).save(out/'ui/preview.png')
for F in(FS,FG,FO):F.k.write(out/f'{F.name}.kn5');print(F.name,round((out/f'{F.name}.kn5').stat().st_size/1e6,1),'MB')
