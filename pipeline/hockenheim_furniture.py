"""Ausstattung der Südroute, Startgeraden und Boxengasse."""
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Point
from dds import dds_bc1
from geo import sample
from hockenheim_gp import ac,ribbon


def box(k,name,center,forward,width,length,z,h,mat):
    r=forward[[1,0]]*[1,-1]
    xy=np.array([center+sw*width/2*r+sl*length/2*forward for sw,sl in [(-1,-1),(1,-1),(1,1),(-1,1)]])
    xyz=np.vstack((ac(xy,np.full(4,z)),ac(xy,np.full(4,z+h))))
    triangles=[[4,5,6],[4,6,7],[0,2,1],[0,3,2]]
    for i in range(4):
        j=(i+1)%4;triangles.extend([[i,j,j+4],[i,j+4,i+4]])
    k.add_mesh(name,xyz,triangles,mat,group=name,lod_out=2500)


def panel(k,name,label,center,forward,width,bottom,height):
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',52)
    image=Image.new('RGB',(512,128),(24,58,77))
    draw=ImageDraw.Draw(image)
    draw.rounded_rectangle((4,4,508,124),radius=9,outline='white',width=3)
    draw.text((256,62),label,anchor='mm',fill='white',font=font)
    tex=name+'.dds'
    k.add_texture(tex,dds_bc1(image))
    k.add_material(name,'ksPerPixel',{'ksAmbient':.58,'ksDiffuse':.52},{'txDiffuse':tex})
    ends=center+np.array([-.5,.5])[:,None]*width*(forward[[1,0]]*[1,-1])
    v=np.vstack([ac(ends,np.full(2,bottom)),ac(ends,np.full(2,bottom+height))])
    k.add_mesh(name,v,[[0,1,2],[2,1,3],[2,1,0],[3,1,2]],name,
               normals=np.tile([-forward[0],0,forward[1]],(4,1)),
               uv=np.array([[0,1],[1,1],[0,0],[1,0]]),lod_out=800)


def paddock(k,gp,pit,white,steel):
    for i in range(20):
        j=pit.index(265+9*i)
        for sign in (-1,1):
            c=pit.xy[j]+pit.f[j]*sign*2.8+pit.r[j]*2.25
            ends=c+np.array([-.5,.5])[:,None]*.12*pit.f[j]
            z=np.full(2,pit.z[j]+.015)
            ribbon(k,'hhr_pitbox_lines',ends-1.05*pit.r[j],ends+1.05*pit.r[j],z,z,white)
    # Startbrücke überspannt nur die GP-Fahrbahn.
    i=gp.index(6); w=2*gp.half[i]+3
    for sign in (-1,1):
        box(k,'hhr_gantry_pier',gp.xy[i]+sign*w/2*gp.r[i],gp.f[i],.42,.6,gp.z[i]-.4,6.1,steel)
    box(k,'hhr_gantry_beam',gp.xy[i],gp.f[i],w+.5,.65,gp.z[i]+5.45,.86,steel)
    panel(k,'hhr_gantry_face','HOCKENHEIMRING',gp.xy[i]-.34*gp.f[i],gp.f[i],7.1,gp.z[i]+5.47,.81)


def guide_signs(k,line,white):
    for idx,(ref,text) in enumerate([
        ((467046,5463613),'Hockenheimring'),((468066,5463495),'Ring / Fahrerlager'),
        ((468157,5463377),'Continentalbrücke'),((468820,5463705),'Fahrerlager'),
        ((468928,5463782),'Fahrerlager'),((468627,5464190),'Boxengasse'),
        ((468420,5464215),'Boxengasse')]):
        s=line.project(Point(*ref))
        s=max(2,s-10)
        c=np.array(line.interpolate(s).coords[0]); p=np.array(line.interpolate(s+1).coords[0])
        f=(p-c)/np.linalg.norm(p-c)
        ahead=np.array(line.interpolate(min(line.length,s+23)).coords[0])-c
        turn=ahead@(f[[1,0]]*[1,-1])/max(1,np.linalg.norm(ahead))
        arrow='→' if turn>.2 else '←' if turn<-.2 else '↑'
        r=f[[1,0]]*[1,-1]; c+=r*6
        z=sample(c[:1],c[1:])[0]
        box(k,'hhr_signpost',c,f,.12,.12,z-.2,2.5,white)
        panel(k,'hhr_guide_'+str(idx),arrow+' '+text,c-.08*f,f,3.2,z+1.65,.85)


def underpass(k,line,floor,concrete):
    xy=np.asarray([line.interpolate(s).coords[0] for s in np.linspace(0,line.length,28)])
    f=np.gradient(xy,axis=0); f/=np.linalg.norm(f,axis=1)[:,None]
    r=f[:,[1,0]]*[1,-1]
    sides=[xy+sign*3.45*r for sign in (-1,1)]
    for edge in sides:
        ribbon(k,'1WALL_hhr_underpass',edge,edge,floor-.15,floor+4.35,concrete)
        ribbon(k,'1WALL_hhr_underpass',edge,edge,floor+4.35,floor-.15,concrete)
    # Die Unterseite braucht abwärts gerichtete Normalen, im Gegensatz zum Asphalt darüber.
    v=np.stack([ac(edge,floor+4.2) for edge in sides],axis=1).reshape(-1,3)
    i=2*np.arange(len(xy)-1)
    tri=np.vstack((np.column_stack((i,i+1,i+2)),np.column_stack((i+1,i+3,i+2))))
    a,b,c=v[tri].transpose(1,0,2)
    flip=np.cross(b-a,c-a)[:,1]>0
    tri[flip]=tri[flip,::-1]
    k.add_mesh('1WALL_hhr_soffit',v,tri,concrete,lod_out=1800)
