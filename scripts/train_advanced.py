"""Train 256px U-Net; reserve new test images, compare both networks and Otsu."""
import argparse, csv, json, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from train_unet import read_pair, loss_fn, score
from unet import UNet, load_model, predict
from advanced import SIZE, prepare_advanced, probability, load_advanced
from analysis import analyze, decode

def split_ids(ids, old, seed):
    ids=set(ids); old_sets={k:set(old['split'][k]) for k in ('train','validation','test')}
    if any(old_sets[a]&old_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')]): raise ValueError('Partición antigua inválida.')
    fresh=sorted(ids-set.union(*old_sets.values())); random.Random(seed).shuffle(fresh)
    if len(fresh)<20: raise ValueError('Importa al menos 20 imágenes nuevas además de las 100 anteriores (se recomiendan 300 en total).')
    n=max(2,int(.2*len(fresh)))
    return {'train':sorted(ids&old_sets['train'])+fresh[2*n:], 'validation':sorted(ids&old_sets['validation'])+fresh[n:2*n], 'test':fresh[:n]}

class Pairs(Dataset):
    def __init__(self, root, ids, augment=False): self.root=root;self.ids=ids;self.augment=augment
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        img,mask=read_pair(self.root/self.ids[i]);x=prepare_advanced(img);y=torch.from_numpy((cv2.resize(mask,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)>0).astype(np.float32))[None]
        if self.augment:
            k=random.randrange(4);x=torch.rot90(x,k,(-2,-1));y=torch.rot90(y,k,(-2,-1))
            if random.random()<.5:x=x.flip(-1);y=y.flip(-1)
            x=(x*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
        return x.contiguous(),y.contiguous()

def mask_of(img,p=None):
    d=analyze(img,min_area=25,predicted_mask=p)
    return cv2.cvtColor(decode(d['mask']),cv2.COLOR_BGR2GRAY)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('datasets/bbbc038'));p.add_argument('--baseline',type=Path,default=Path('models/unet.pth'));p.add_argument('--output',type=Path,default=Path('models/unet_advanced.pth'));p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    if a.epochs<1 or a.batch<1:p.error('epochs y batch deben ser positivos.')
    if a.output.resolve()==a.baseline.resolve():p.error('No sobrescribas el modelo inicial.')
    if a.output.exists() or a.output.with_suffix('.metrics.json').exists():p.error('La salida existe. Conserva el experimento; utiliza --output con otro nombre para un nuevo entrenamiento (no ajustes usando las métricas de prueba).')
    if not a.baseline.is_file() or not a.baseline.with_suffix('.metrics.json').is_file():p.error('Faltan el modelo inicial o su informe.')
    if not (a.data/'manifest.csv').is_file():p.error('Importa primero los datos.')
    with (a.data/'manifest.csv').open(encoding='utf-8',newline='') as f:ids=sorted({r['image_id'] for r in csv.DictReader(f)})
    old=json.loads(a.baseline.with_suffix('.metrics.json').read_text(encoding='utf-8'))
    try:split=split_ids(ids,old,a.seed)
    except ValueError as e:p.error(str(e))
    if not all(split.values()):p.error('Partición vacía.')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():p.error('CUDA no disponible.')
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    print('Dispositivo:',device,'| Partición:',{k:len(v) for k,v in split.items()},flush=True)
    loaders={k:DataLoader(Pairs(a.data,split[k],k=='train'),batch_size=a.batch,shuffle=k=='train') for k in ('train','validation')}
    model=UNet().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=4);best=float('inf');history=[];a.output.parent.mkdir(parents=True,exist_ok=True);temp=a.output.with_suffix('.training.tmp')
    for epoch in range(1,a.epochs+1):
        losses={}
        for k in ('train','validation'):
            training=k=='train';model.train(training);total=0
            with torch.set_grad_enabled(training):
                for x,y in loaders[k]:
                    x,y=x.to(device),y.to(device)
                    if training:optimizer.zero_grad()
                    loss=loss_fn(model(x),y)
                    if training:loss.backward();optimizer.step()
                    total+=loss.item()*len(x)
            losses[k]=total/len(split[k])
        val=losses['validation'];scheduler.step(val);history.append({'epoch':epoch,'train_loss':losses['train'],'validation_loss':val})
        if val<best:best=val;torch.save(model.state_dict(),temp)
        print(f"Epoch {epoch}/{a.epochs} | train loss={losses['train']:.4f} | val loss={val:.4f}",flush=True)
    model=load_advanced(temp,device);baseline=load_model(a.baseline,device);results=[]
    for i in split['test']:
        img,ref=read_pair(a.data/i);pred=(probability(img,model,device)>=.5).astype(np.uint8)*255
        results.append({'image_id':i,'unet_advanced':score(mask_of(img,pred),ref),'unet_original':score(mask_of(img,predict(img,baseline,device)),ref),'opencv_bright_otsu':score(mask_of(img),ref)})
    def avg(m,k):
        vals=[r[m][k] for r in results if r[m][k] is not None];return float(np.mean(vals)) if vals else None
    metrics={m:{k:avg(m,k) for k in ('iou','dice')} for m in ('unet_advanced','unet_original','opencv_bright_otsu')}
    report={'seed':a.seed,'device':device,'input_size':SIZE,'split':split,'excluded_old_test':old['split']['test'],'history':history,'test_macro_average':metrics,'test_per_image':results,'min_area':25,'probability_threshold':.5,'augmentation':'90-degree rotations, flips, brightness','note':'New image-level test split; not independently grouped by source experiment.'}
    temp.replace(a.output);a.output.with_suffix('.metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(metrics,indent=2));print('Modelo:',a.output,'\nInforme:',a.output.with_suffix('.metrics.json'))
if __name__=='__main__':main()
