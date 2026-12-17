"""Anfahrtskarte aus denselben Koordinaten wie Rennkurs und Zufahrt."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hockenheim_gp import OUT,DOP_DIR,GP

w=json.loads((OUT/'ways.json').read_text())
hin,zurueck=json.loads((OUT/'access_trace.json').read_text())
left,top,scale=466855,5464730,2.9
canvas=Image.new('RGB',(1100,665),'#193033')
for e in range(466,471):
    for n in (5462,5463,5464):
        p=DOP_DIR/f'{e}_{n}.jpg'
        if p.exists():
            x,y=round((1000*e-left)/scale),round((top-1000*(n+1))/scale)+78
            with Image.open(p) as im:
                tile=im.convert('RGB').resize((346,346))
            canvas.paste(Image.blend(tile,Image.new('RGB',tile.size,'#152626'),.56),(x,y))
def pos(p):return (round((p[0]-left)/scale),78+round((top-p[1])/scale))
draw=ImageDraw.Draw(canvas)
def path(points,color,width):
    draw.line([pos(p) for p in points],fill=color,width=width,joint='curve')
for wid in GP:path(w[str(wid)]['xy'],'#edede6',3)
path(zurueck,'#e8a448',4);path(hin,'#4de0bf',5);path(w['15446020']['xy'],'#ffda65',4)
font=lambda size:ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',size)
draw.rectangle((0,0,1100,76),fill='#122a2b')
draw.text((24,8),'Hockenheimring  /  Zufahrt Süd',font=font(29),fill='white')
draw.text((25,47),'Schwetzinger Straße → Continentalbrücke → Conti-Kreisel → Fahrerlager → Boxengasse',font=font(16),fill='#b7d9d3')
for txt,p,dx,dy in [
    ('Schwetzinger Straße',hin[0],-35,-43),('Continentalbrücke',(468489,5463522),-150,45),
    ('Conti-Kreisel',(468849,5463723),37,24),('Unterführung',(468898,5463901),65,-5),
    ('Boxengasse',hin[-1],-118,-34)]:
    x,y=pos(p); lx,ly=x+dx,y+dy
    draw.line([(x,y),(lx+7,ly+11)],fill='#d4e6e2',width=2)
    draw.ellipse((x-4,y-4,x+4,y+4),fill='white')
    box=draw.textbbox((lx,ly),txt,font=font(15))
    draw.rounded_rectangle((box[0]-5,box[1]-4,box[2]+5,box[3]+4),5,fill='#132c30')
    draw.text((lx,ly),txt,font=font(15),fill='white')
draw.rectangle((0,608,1100,665),fill='#122a2b')
for x,color,txt in [(24,'#4de0bf','Hinfahrt · 3,29 km'),(265,'#e8a448','Abweichender Rückweg'),(560,'#ffda65','Boxengasse'),(760,'#edede6','GP-Kurs')]:
    draw.line([(x,632),(x+27,632)],fill=color,width=4)
    draw.text((x+37,620),txt,font=font(16),fill='white')
draw.text((24,646),'Luftbild: LGL BW (dl-de/by-2-0)   ·   Straßen: © OpenStreetMap-Mitwirkende (ODbL)',font=font(11),fill='#b7d9d3')
canvas.save(OUT/'anfahrt_sued.png')
