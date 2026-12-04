"""Convert extracted BBBC038 stage1_train into image/union-mask pairs."""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np

def read(path, flags):
    img=cv2.imdecode(np.fromfile(path,np.uint8),flags)
    if img is None: raise ValueError(f'Imagen inválida: {path}')
    return img

def save(path, img):
    ok, data=cv2.imencode('.png',img)
    if not ok: raise ValueError(f'Error de escritura: {path}')
    data.tofile(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--limit',type=int,default=20);p.add_argument('--output',type=Path,default=Path('datasets/bbbc038'));a=p.parse_args()
    if not a.source.is_dir() or a.limit<1: p.error('Indica una carpeta extraída y un límite positivo.')
    pairs=[]
    for maskdir in sorted(a.source.rglob('masks')):
        folder=maskdir.parent; imgs=list((folder/'images').glob('*.png')); masks=sorted(maskdir.glob('*.png'))
        if len(imgs)!=1 or not masks:continue
        img=read(imgs[0],cv2.IMREAD_COLOR); union=np.zeros(img.shape[:2],np.uint8)
        for m in masks:
            binary=read(m,cv2.IMREAD_GRAYSCALE)
            if binary.shape!=union.shape: raise ValueError(f'Dimensiones incompatibles: {m}')
            union[binary>0]=255
        dest=a.output/folder.name;dest.mkdir(parents=True,exist_ok=True)
        save(dest/'image.png',img);save(dest/'mask.png',union)
        pairs.append((folder.name,len(masks)))
        if len(pairs)>=a.limit:break
    if not pairs:raise SystemExit('No se encontraron pares. Extrae stage1_train.zip y revisa la ruta.')
    with (a.output/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['image_id','annotated_count']);w.writerows(pairs)
    print(f'{len(pairs)} pares listos en {a.output}')
if __name__=='__main__':main()
