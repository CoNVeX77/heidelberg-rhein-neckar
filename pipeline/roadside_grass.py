"""Grasdetail für erkannte Grünflächen entlang von Fahrbahnen.

Das Luftbild bleibt Grundlage für Farbe und Helligkeit. Die zugehörigen
LGL-Daten und der vorhandene Grasatlas dürfen im Projekt verwendet werden.
"""
from functools import lru_cache
import numpy as np
from PIL import Image
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
import shapely
from config import DATA


@lru_cache(maxsize=1)
def _detail():
    # 24 m Weltweite, wiederholbare Detailstruktur ohne neue Dateien im Track.
    img = Image.open(DATA / 'import_assets' / 'grass.dds').convert('RGB')
    gray = np.asarray(img.resize((192,192)).convert('L'), dtype=np.float32)
    gray = ndimage.gaussian_filter(gray, .7)
    gray -= gray.mean()
    return gray / max(gray.std(), 1)


def apply(image, ke, kn, candidates):
    if image is None:
        return image
    e, n = ke*1000, kn*1000
    bounds = shapely.box(e-30,n-30,e+1030,n+1030)
    roads = [r['line'].buffer(r['w']/2, cap_style='flat') for r in candidates
             if not r['bridge'] and not r['tunnel'] and r['line'].intersects(bounds)]
    if not roads:
        return image
    mask = features.rasterize(((g,1) for g in roads), out_shape=(1060,1060),
                              transform=from_origin(e-30,n+1030,1,1)).astype(bool)
    dist = ndimage.distance_transform_edt(~mask)[30:1030,30:1030]
    # Vollständiger Korridor bis 20 m, weicher Übergang bis 24 m.
    weight = np.clip((24-dist)/4,0,1)
    weight[dist<1] = 0
    rgb = np.asarray(image.convert('RGB'),dtype=np.uint8)
    h,w = rgb.shape[:2]
    # Vorzeichenlos rechnen: nur tatsächlich grüne Luftbildpixel auswählen.
    red,green,blue = (rgb[:,:,i].astype(np.int16) for i in range(3))
    vegetation = np.clip((green-np.maximum(red,blue)+2)/11,0,1)
    vegetation *= (green>35) & (green<220)
    weight = np.asarray(Image.fromarray(np.uint8(weight*255)).resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/255
    alpha = ndimage.gaussian_filter(weight*vegetation, sigma=max(1,w/1600))*0.7
    detail = _detail()
    # Koordinatengebundene Kachelung, damit 1-km-Grenzen nahtlos sind.
    px = np.floor((e+np.arange(w)*1000/w)*8).astype(np.int64)%len(detail)
    py = np.floor((n+1000-np.arange(h)*1000/h)*8).astype(np.int64)%len(detail)
    grain = detail[py[:,None],px[None,:]]
    modulation = np.clip(1 + grain*0.13, .65, 1.35)
    result = np.clip(rgb.astype(np.float32)*(1+alpha[:,:,None]*(modulation[:,:,None]-1)),0,255).astype(np.uint8)
    return Image.fromarray(result)
