"""Offline acquisition replay. Reference masks are used only for scoring."""
import csv
import json
import random
from pathlib import Path
import cv2
import numpy as np
from analysis import encode
from virtual_lab import BASE, DATA, GRID, bounds, load_image, overview

REPORT=BASE/'models'/'unet_advanced.metrics.json'
METHODS=('sequential','random','visual','entropy')

def validation_catalog(data=DATA, report=REPORT):
    if not Path(report).is_file(): raise ValueError('Entrena primero el modelo avanzado (v0.6).')
    split=json.loads(Path(report).read_text(encoding='utf-8'))['split']
    validation=set(split['validation'])
    if validation & (set(split['train'])|set(split['test'])): raise ValueError('Partición inválida.')
    with (Path(data)/'manifest.csv').open(encoding='utf-8',newline='') as f:
        return sorted({r['image_id'] for r in csv.DictReader(f) if r['image_id'] in validation})

def orders(preview, prob, seed=42):
    from advanced import entropy
    gray=cv2.cvtColor(preview,cv2.COLOR_BGR2GRAY) if preview.ndim==3 else preview
    if gray.shape!=prob.shape or min(gray.shape)<GRID: raise ValueError('Vista previa inválida.')
    e=entropy(prob); scores=[]
    for i in range(GRID**2):
        x,y,x2,y2=bounds(*gray.shape,i)
        scores.append({'index':i,'visual':float(gray[y:y2,x:x2].std()),'entropy':float(e[y:y2,x:x2].mean())})
    seq=list(range(GRID**2)); rnd=seq.copy(); random.Random(seed).shuffle(rnd)
    return {'sequential':seq,'random':rnd,**{k:sorted(seq,key=lambda i:(-scores[i][k],i)) for k in ('visual','entropy')}},scores,e

def evaluate_order(mask, order, budget):
    if not 1<=budget<=GRID**2 or sorted(order)!=list(range(GRID**2)): raise ValueError('Presupuesto u orden inválido.')
    h,w=mask.shape; total=int(np.count_nonzero(mask)); area=fg=0; rows=[]
    for step,i in enumerate(order[:budget],1):
        x,y,x2,y2=bounds(h,w,i);area+=(x2-x)*(y2-y);fg+=int(np.count_nonzero(mask[y:y2,x:x2]))
        rows.append({'step':step,'region':i+1,'area_fraction':area/(h*w),'foreground_fraction':fg/total if total else None})
    return rows

def experiment(img, mask, model, budget=8, seed=42, images=True):
    from advanced import probability
    if img.shape[:2]!=mask.shape: raise ValueError('Máscara incompatible.')
    if not 1<=budget<=GRID**2: raise ValueError('Presupuesto entre 1 y 16.')
    h,w=mask.shape; ratio=min(1,64/max(h,w)); preview=cv2.resize(img,(max(GRID,round(w*ratio)),max(GRID,round(h*ratio))),interpolation=cv2.INTER_AREA)
    # No original-resolution inference or ground truth influences the order.
    order,scores,e=orders(preview,probability(preview,model),seed)
    result={'budget':budget,'seed':seed,'scores':scores,'strategies':{k:evaluate_order(mask,order[k],budget) for k in METHODS},'preview_width':preview.shape[1],'preview_height':preview.shape[0]}
    if images:
        result['preview']=encode(preview);result['entropy_map']=encode(cv2.applyColorMap(np.rint(e*255).astype(np.uint8),cv2.COLORMAP_INFERNO))
        mosaic=np.zeros_like(img)
        for i in order['entropy'][:budget]:
            x,y,x2,y2=bounds(h,w,i);mosaic[y:y2,x:x2]=img[y:y2,x:x2]
        result['acquired']=encode(mosaic)
    return result

def run(key,budget=8,seed=42,model=None,images=True):
    if key not in validation_catalog(): raise ValueError('Selecciona una imagen del conjunto de validación avanzado.')
    img=load_image(key);mask=cv2.imdecode(np.fromfile(DATA/key/'mask.png',np.uint8),cv2.IMREAD_GRAYSCALE)
    if mask is None: raise ValueError('Máscara científica no encontrada.')
    if model is None:
        from advanced import load_advanced
        model=load_advanced()
    result=experiment(img,mask,model,budget,seed,images);result['image_id']=key;result['split']='validation';return result
