"""Offline replay of image tiles; not hardware control or calibrated uncertainty."""
import csv
import json
import re
from pathlib import Path
import cv2
import numpy as np
from analysis import sample, encode, analyze

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'datasets' / 'bbbc038'
GRID = 4

def catalog(data=DATA, report=BASE/'models'/'unet.metrics.json'):
    data = Path(data)
    splits = {}
    try:
        for label, ids in json.loads(Path(report).read_text(encoding='utf-8')).get('split', {}).items():
            for key in ids: splits[key] = label
    except (OSError, ValueError, TypeError, AttributeError): pass
    items = [{'id':'synthetic','split':'synthetic'}]
    if (data/'manifest.csv').is_file():
        with (data/'manifest.csv').open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                key = row.get('image_id','')
                if re.fullmatch(r'[a-f0-9]{64}',key) and (data/key/'image.png').is_file():
                    items.append({'id':key,'split':splits.get(key,'unknown')})
    return items

def load_image(key, data=DATA):
    if key == 'synthetic': return sample()[0]
    if not isinstance(key,str) or not re.fullmatch(r'[a-f0-9]{64}',key): raise ValueError('Muestra inválida.')
    path=Path(data)/key/'image.png'
    if not path.is_file(): raise ValueError('Muestra no encontrada. Importa BBBC038.')
    img=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2])<GRID: raise ValueError('Imagen inválida.')
    return img

def bounds(h,w,index):
    if type(index) is not int or not 0<=index<GRID**2: raise ValueError('Región inválida.')
    y,x=divmod(index,GRID)
    return x*w//GRID,y*h//GRID,(x+1)*w//GRID,(y+1)*h//GRID

def overview(img):
    h,w=img.shape[:2]
    ratio=min(1,64/max(h,w)); pw=max(GRID,round(w*ratio)); ph=max(GRID,round(h*ratio))
    low=cv2.resize(img,(pw,ph),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(low,cv2.COLOR_BGR2GRAY) if low.ndim==3 else low
    tiles=[]
    for i in range(GRID**2):
        x,y,x2,y2=bounds(ph,pw,i)
        score=float(gray[y:y2,x:x2].std())
        tiles.append({'index':i,'score':round(score,3)})
    return {'preview':encode(low),'width':w,'height':h,'grid':GRID,'tiles':tiles,'preview_width':pw,'preview_height':ph}

def scan(img,index,method='opencv',polarity='bright'):
    h,w=img.shape[:2]; x,y,x2,y2=bounds(h,w,index); crop=img[y:y2,x:x2]
    mask=None
    if method=='unet':
        from unet import load_model,predict
        mask=predict(crop,load_model())
    elif method!='opencv': raise ValueError('Método inválido.')
    d=analyze(crop,polarity=polarity,min_area=25,predicted_mask=mask)
    return {'index':index,'bounds':[x,y,x2,y2],'area_px':(x2-x)*(y2-y),'original':d['original'],'overlay':d['overlay'],'count':d['count'],'coverage':d['coverage'],'border_count':d['border_count'],'method':method,'polarity':polarity}
