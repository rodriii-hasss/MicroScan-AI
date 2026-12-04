"""Train with disjoint image-level train/validation/test splits, report held-out scores."""
import argparse, csv, json, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from unet import UNet, SIZE, prepare, predict, load_model
from analysis import analyze, decode

class Pairs(Dataset):
    def __init__(self, paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        img,mask=read_pair(self.paths[i]); y=cv2.resize(mask,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)
        return prepare(img),torch.from_numpy((y>0).astype(np.float32))[None]

def read_pair(folder):
    img=cv2.imdecode(np.fromfile(folder/'image.png',np.uint8),cv2.IMREAD_COLOR)
    mask=cv2.imdecode(np.fromfile(folder/'mask.png',np.uint8),cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None or img.shape[:2]!=mask.shape: raise ValueError(f'Par incorrecto: {folder}')
    return img,mask

def loss_fn(logits,y):
    p=logits.sigmoid(); dice=(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
    return nn.functional.binary_cross_entropy_with_logits(logits,y)+1-dice

def score(p,r):
    p=p>0;r=r>0; tp=int((p&r).sum()); fp=int((p&~r).sum()); fn=int((~p&r).sum())
    return {'iou':tp/(tp+fp+fn) if tp+fp+fn else None,'dice':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=Path('datasets/bbbc038'));parser.add_argument('--epochs',type=int,default=10);parser.add_argument('--batch',type=int,default=4);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--output',type=Path,default=Path('models/unet.pth'));parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=parser.parse_args()
    if a.epochs<1 or a.batch<1: parser.error('epochs y batch deben ser positivos')
    manifest=a.data/'manifest.csv'
    if not manifest.is_file(): parser.error('No existe manifest.csv: importa BBBC038 primero.')
    with manifest.open(encoding='utf-8',newline='') as f: ids=sorted(set(row['image_id'] for row in csv.DictReader(f)))
    if len(ids)<10: parser.error('Importa al menos 10 imágenes; se recomiendan 100 o más.')
    random.seed(a.seed);torch.manual_seed(a.seed);np.random.seed(a.seed);random.shuffle(ids)
    n=max(1,int(.15*len(ids))); split={'train':ids[2*n:],'validation':ids[n:2*n],'test':ids[:n]}
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available(): parser.error('CUDA no disponible.')
    if device=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    loaders={k:DataLoader(Pairs([a.data/i for i in v]),batch_size=a.batch,shuffle=k=='train') for k,v in split.items() if k!='test'}
    model=UNet().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001);best=float('inf');history=[];a.output.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,a.epochs+1):
        model.train(); total=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device);opt.zero_grad();loss=loss_fn(model(x),y);loss.backward();opt.step();total+=loss.item()*len(x)
        model.eval(); val=0
        with torch.no_grad():
            for x,y in loaders['validation']:
                x,y=x.to(device),y.to(device);val+=loss_fn(model(x),y).item()*len(x)
        train=total/len(split['train']);val/=len(split['validation']);history.append({'epoch':epoch,'train_loss':train,'validation_loss':val})
        if val<best: best=val;torch.save(model.state_dict(),a.output)
        print(f'Epoch {epoch}/{a.epochs} | train loss={train:.4f} | val loss={val:.4f}',flush=True)
    model=load_model(a.output,device);results=[]
    for i in split['test']:
        img,mask=read_pair(a.data/i); p=predict(img,model,device)
        # Shared postprocessing for both methods; bright Otsu is a fixed baseline.
        ai=analyze(img,min_area=25,predicted_mask=p); base=analyze(img,min_area=25)
        results.append({'image_id':i,'unet':score(cv2.cvtColor(decode(ai['mask']),cv2.COLOR_BGR2GRAY),mask),'opencv_bright_otsu':score(cv2.cvtColor(decode(base['mask']),cv2.COLOR_BGR2GRAY),mask)})
    def avg(method,key):
        v=[r[method][key] for r in results if r[method][key] is not None];return sum(v)/len(v) if v else None
    metrics={m:{k:avg(m,k) for k in ('iou','dice')} for m in ('unet','opencv_bright_otsu')}
    report={'seed':a.seed,'device':device,'input_size':SIZE,'split':split,'history':history,'test_macro_average':metrics,'test_per_image':results,'min_area':25,'probability_threshold':.5}
    report_path=a.output.with_suffix('.metrics.json');report_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(metrics,indent=2));print(f'Modelo: {a.output}\nInforme: {report_path}')
if __name__=='__main__':main()
