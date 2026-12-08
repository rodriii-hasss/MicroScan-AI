"""MicroScan-AI: frozen final comparison on BBBC041 test.json. Research only."""
import argparse
import csv
import json
import math
import hashlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TARGET = {'red blood cell', 'ring', 'trophozoite', 'schizont', 'gametocyte'}
IGNORE = {'difficult', 'leukocyte'}


def read_image(path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'No se pudo leer: {path}')
    return im


def boxes(record, width, height):
    good, ignored = [], []
    for obj in record['objects']:
        box = obj['bounding_box']
        lo, hi = box['minimum'], box['maximum']
        x1, y1 = max(0, float(lo['c'])), max(0, float(lo['r']))
        x2, y2 = min(width, float(hi['c'])), min(height, float(hi['r']))
        if not all(math.isfinite(x) for x in (x1,y1,x2,y2)) or x2 <= x1 or y2 <= y1:
            raise ValueError(f'Caja invalida: {obj}')
        label = obj['category']
        if label in TARGET:
            good.append((x1,y1,x2,y2,label))
        elif label in IGNORE:
            ignored.append((x1,y1,x2,y2,label))
        else:
            raise ValueError(f'Categoria inesperada: {label}')
    return good, ignored


def iou(a, b):
    inter = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0.0


def match(pred, gt, ignored, threshold=.5):
    pairs = sorted(((iou(p,g), i,j) for i,p in enumerate(pred) for j,g in enumerate(gt)), reverse=True)
    used_p, used_g, vals = set(), set(), []
    for v,i,j in pairs:
        if v < threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); vals.append(v)
    skip = {i for i,p in enumerate(pred) if i not in used_p and any(iou(p,g)>=threshold for g in ignored)}
    return used_p, used_g, skip, vals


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

def metrics(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.
    r=tp/(tp+fn) if tp+fn else 0.
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.}


def preview(im, gt, pred, up, ug, skip, dest):
    left,right=im.copy(),im.copy()
    for i,b in enumerate(gt):
        cv2.rectangle(left,tuple(map(round,b[:2])),tuple(map(round,b[2:4])),(0,190,0) if i in ug else (0,0,230),2)
    for i,b in enumerate(pred):
        color=(0,190,0) if i in up else ((140,140,140) if i in skip else (0,125,255))
        cv2.rectangle(right,tuple(map(round,b[:2])),tuple(map(round,b[2:4])),color,2)
    out=[]
    for panel,title in [(left,'REFERENCIA | verde: hallada, rojo: omitida'),(right,'PREDICCION | verde: acierto, naranja: FP')]:
        h,w=panel.shape[:2]; s=min(1,800/max(h,w)); panel=cv2.resize(panel,(round(w*s),round(h*s)))
        panel=cv2.copyMakeBorder(panel,30,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
        cv2.putText(panel,title,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
        out.append(panel)
    ok,encoded=cv2.imencode('.png',np.hstack(out));
    if not ok: raise RuntimeError('No se pudo generar evidencia')
    encoded.tofile(str(dest))



def name(record):
    return Path(record['image']['pathname'].replace('\\','/')).name


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def evaluate(records,index,bounds,configs,dest,phase,visual=False):
    rows={k:[] for k in configs}; overlaps={k:[] for k in configs}
    for i,r in enumerate(records,1):
        filename=name(r); im=read_image(index[filename]); h,w=im.shape[:2]
        gt,ignored=boxes(r,w,h)
        for key,cfg in configs.items():
            pred=detect(im,bounds,cfg)
            up,ug,skip,vals=match(pred,gt,ignored)
            tp=len(up); fp=len(pred)-tp-len(skip); fn=len(gt)-tp
            rows[key].append({'imagen':filename,'referencias':len(gt),'predicciones':len(pred),'tp':tp,'fp':fp,'fn':fn,'ignoradas':len(skip),'iou_medio_aciertos':float(np.mean(vals)) if vals else None,**metrics(tp,fp,fn)})
            overlaps[key].extend(vals)
            if visual and i<=3: preview(im,gt,pred,up,ug,skip,dest/f'{phase}-{key}-{i:02}.png')
        print(f'{phase}: {i}/{len(records)}',flush=True)
    result={}
    for key,rr in rows.items():
        totals={k:sum(r[k] for r in rr) for k in ('referencias','predicciones','tp','fp','fn','ignoradas')}
        result[key]={'configuracion':key,**totals,**metrics(totals['tp'],totals['fp'],totals['fn']),'iou_medio_aciertos':float(np.mean(overlaps[key])) if overlaps[key] else None}
        write_csv(dest/f'{phase}-{key}.csv',rr)
    return result


def display(title, results):
    print('\n'+title,flush=True)
    for k,m in results.items():
        print(f"{k:18} P={m['precision']*100:6.2f}% R={m['recall']*100:6.2f}% F1={m['f1']*100:6.2f}% TP={m['tp']} FP={m['fp']} FN={m['fn']}",flush=True)



def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path.home()/'Downloads/MicroScan-datasets/BBBC041/malaria')
    parser.add_argument('--output',type=Path,default=Path.home()/'Downloads/MicroScan-BBBC041-final-resultados')
    args=parser.parse_args(); cv2.setNumThreads(2)
    train=json.loads((args.dataset/'training.json').read_text(encoding='utf-8-sig'))
    test=json.loads((args.dataset/'test.json').read_text(encoding='utf-8-sig'))
    index={}
    for p in args.dataset.rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg'} and not p.name.startswith('._') and '__MACOSX' not in p.parts:
            if p.name in index: raise ValueError(f'Nombre duplicado: {p.name}')
            index[p.name]=p
    tr={name(r) for r in train}; te={name(r) for r in test}
    if len(train)!=1208 or len(test)!=120 or len(tr)!=1208 or len(te)!=120:
        raise ValueError('El dataset no coincide con la auditoria: 1208 training, 120 test unicos.')
    if tr & te: raise ValueError('Coincidencia de nombres entre training y test.')
    if (tr | te)-index.keys(): raise ValueError('Faltan imagenes anotadas.')
    print('Auditando coincidencias exactas SHA-256 entre training y test...',flush=True)
    train_hashes={sha256(index[n]) for n in sorted(tr)}
    test_hashes=[sha256(index[n]) for n in sorted(te)]
    overlap=len(train_hashes & set(test_hashes))
    if overlap: raise ValueError(f'Se detectaron {overlap} hashes comunes; detener evaluacion.')
    dest=args.output/datetime.now().strftime('%Y%m%d-%H%M%S-%f'); dest.mkdir(parents=True)
    print('Evaluacion final: 120 imagenes | Sin ajuste | IoU >= 0.5',flush=True)
    print('Rango de radio fijo:',BOUNDS,flush=True)
    print('Configuracion seleccionada previamente: v2_votes20',flush=True)
    print('Hashes comunes train/test:',overlap,flush=True)
    results=evaluate(sorted(test,key=name),index,BOUNDS,CONFIGS,dest,'test',True)
    display('===== EVALUACION FINAL BBBC041 =====',results)
    delta=results['v2_votes20']['f1']-results['v1_original']['f1']
    for k,v in results.items(): print(f"{k}: IoU medio solo aciertos = {v['iou_medio_aciertos']}",flush=True)
    print(f'Diferencia F1: {delta*100:+.2f} puntos porcentuales',flush=True)
    report={'dataset':'BBBC041 official test split','test_files':sorted(te),'training_count':len(tr),'test_count':len(te),'cross_split_exact_hash_overlap':overlap,'test_duplicate_exact_hash_count':len(test_hashes)-len(set(test_hashes)),'radius_fraction':BOUNDS,'configs':CONFIGS,'selected_before_test':'v2_votes20','results':results,'delta_f1':delta,'target_classes':sorted(TARGET),'ignore_classes':sorted(IGNORE),'matching':'greedy one-to-one descending IoU >= 0.5; ignore unmatched predictions overlapping ignored box >=0.5','opencv':cv2.__version__,'numpy':np.__version__,'limitations':['Image-level split only; patient/slide separation unverified','Hash audit detects exact byte copies only','Bounding box detection, not mask segmentation or stage classification','No clinical validation']}
    (dest/'resumen.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    write_csv(dest/'comparacion-final.csv',list(results.values()))
    print('Archivos guardados en:',dest,flush=True)

if __name__=='__main__': main()
