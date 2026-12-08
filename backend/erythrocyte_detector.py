"""Experimental BBBC041 bounding box proposals. Not clinical segmentation."""
import base64, binascii, io, threading
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

LOCK = threading.Lock()
CONFIGS = {
    'v1_original': dict(limit=960, dp=1.2, distance=1.5, edge=100, votes=27, low=1., high=1.),
    'v2_votes20': dict(limit=960, dp=1.2, distance=1.5, edge=100, votes=20, low=1., high=1.),
}
BOUNDS = (0.0303315017762062, 0.06123234410009794)



def detect(im, radius_fraction, cfg):
    h,w=im.shape[:2]
    scale=min(1.,cfg['limit']/max(h,w))
    small=cv2.resize(im,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else im
    sh,sw=small.shape[:2]
    lo=max(3,round(radius_fraction[0]*cfg['low']*min(sh,sw)))
    hi=max(lo+2,round(radius_fraction[1]*cfg['high']*min(sh,sw)))
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    gray=cv2.GaussianBlur(gray,(5,5),1.2)
    circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,dp=cfg['dp'],minDist=max(5,cfg['distance']*lo),param1=cfg['edge'],param2=cfg['votes'],minRadius=lo,maxRadius=hi)
    pred=[]
    if circles is not None:
        for x,y,r in circles[0]:
            x,y,r=float(x)/scale,float(y)/scale,float(r)/scale
            b=(max(0,x-r),max(0,y-r),min(w,x+r),min(h,y+r))
            if b[2]>b[0] and b[3]>b[1]: pred.append(b)
    return pred


def proposals(data):
    if not isinstance(data, dict):
        raise ValueError('Solicitud invalida.')
    value = data.get('image')
    if not isinstance(value, str) or len(value) > 11_300_000:
        raise ValueError('Imagen demasiado grande o invalida.')
    prefix, sep, encoded = value.partition(',')
    if not sep or prefix not in ('data:image/png;base64','data:image/jpeg;base64'):
        raise ValueError('Se requiere PNG o JPEG.')
    try:
        raw = base64.b64decode(encoded, validate=True)
        if not 0 < len(raw) <= 8*1024*1024:
            raise ValueError('Tamano invalido.')
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ('PNG','JPEG') or img.width*img.height > 4_000_000 or min(img.size) < 32 or getattr(img,'n_frames',1)!=1:
                raise ValueError('Imagen incompatible.')
            if prefix != ('data:image/png;base64' if img.format=='PNG' else 'data:image/jpeg;base64'):
                raise ValueError('Formato incompatible.')
            img.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, binascii.Error) as exc:
        raise ValueError('Imagen invalida.') from exc
    with LOCK:
        im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError('No se pudo decodificar.')
        found = detect(im, BOUNDS, CONFIGS['v2_votes20'])
    h,w = im.shape[:2]
    if len(found)>2000:
        raise ValueError('Demasiadas propuestas; usa un campo mas pequeno.')
    return {'width':w,'height':h,'detector':'v2_votes20','opencv':cv2.__version__,
            'count':len(found),'boxes':[list(b) for b in found]}
