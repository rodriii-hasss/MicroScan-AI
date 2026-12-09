"""Independent, research-only cell classification baseline for NIH malaria data."""
import argparse, ast, csv, hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ('Uninfected', 'Parasitized')
SIZE = 96
SEED = 42

def read_mapping(path):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for line, row in enumerate(csv.reader(f), 1):
            if not any(x.strip() for x in row): continue
            patient = row[0].strip()
            try: names = ast.literal_eval(','.join(x.strip() for x in row[1:] if x.strip()))
            except (SyntaxError, ValueError) as exc: raise ValueError(f'{path.name}: formato inesperado en fila {line}') from exc
            if not patient or not isinstance(names, list): raise ValueError(f'Mapeo invalido: {path.name}:{line}')
            # Group conservatively by the C identifier when present (e.g. C47P8thinOriginal).
            match = re.match(r'^C(\d+)', patient, re.I)
            group = 'C'+str(int(match.group(1))) if match else patient.casefold()
            for name in names:
                if not isinstance(name, str) or not name: raise ValueError('Nombre de celula invalido')
                if name in result and result[name] != group: raise ValueError(f'Mapeo contradictorio: {name}')
                result[name] = group
    return result

def collect(root):
    by_hash = defaultdict(list)
    for label, cls in enumerate(CLASSES):
        folder = root/'cell_images'/cls
        files = sorted(folder.glob('*.png'))
        if len(files) != 13779: raise ValueError(f'{cls}: se esperaban 13779 PNG y hay {len(files)}. Revisa la extraccion.')
        mapping = read_mapping(root/f'patientid_cellmapping_{cls.lower()}.csv')
        for path in files:
            if path.name not in mapping: raise ValueError(f'No existe paciente para {path.name}; no se entrenara sin mapeo.')
            key = hashlib.sha256(path.read_bytes()).hexdigest()
            by_hash[key].append((str(path.relative_to(root).as_posix()), label, mapping[path.name]))
    rows = []
    for group in by_hash.values():
        # Remove exact duplicates shared by different patient groups or labels; otherwise keep one.
        if len({(r[1],r[2]) for r in group}) == 1: rows.append(group[0])
    print(f'Imagenes unicas conservadas: {len(rows)} / 27558', flush=True)
    return sorted(rows)

def split_rows(rows):
    by_patient = defaultdict(list)
    for row in rows: by_patient[row[2]].append(row)
    strata = defaultdict(list)
    for patient, cells in sorted(by_patient.items()): strata[any(r[1] == 1 for r in cells)].append(patient)
    rng = random.Random(SEED)
    split = {k: [] for k in ('train','val','test')}
    for patients in strata.values():
        if len(patients) < 7: raise ValueError('Muy pocos grupos de pacientes para dividir con seguridad.')
        rng.shuffle(patients)
        n = max(1, round(len(patients)*.15))
        for k, subset in [('test',patients[:n]),('val',patients[n:2*n]),('train',patients[2*n:])]:
            for patient in subset: split[k].extend(by_patient[patient])
    groups = {k:{r[2] for r in v} for k,v in split.items()}
    assert not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test'])
    for k,v in split.items():
        if set(r[1] for r in v) != {0,1}: raise ValueError(f'{k}: faltan clases')
    return split

def audit(split):
    return {k:{'images':len(v),'patient_groups':len({r[2] for r in v}),'classes':{c:sum(r[1]==i for r in v) for i,c in enumerate(CLASSES)}} for k,v in split.items()}

def model_class():
    from torch import nn
    class MalariaCNN(nn.Module):
        def __init__(self):
            super().__init__()
            blocks=[]
            a=3
            for b in (16,32,64,96):
                blocks += [nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)]
                a=b
            self.features=nn.Sequential(*blocks)
            self.head=nn.Sequential(nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.25),nn.Linear(96*9,2))
        def forward(self,x): return self.head(self.features(x))
    return MalariaCNN

def image_tensor(path, augment=False):
    import numpy as np, torch
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im=ImageOps.pad(im.convert('RGB'), (SIZE,SIZE), method=Image.Resampling.BILINEAR, color=(0,0,0))
        if augment:
            if random.random()<.5: im=ImageOps.mirror(im)
            if random.random()<.5: im=ImageOps.flip(im)
            im=im.rotate(random.choice((0,90,180,270)))
        x=np.asarray(im,dtype=np.float32)/255
    return torch.from_numpy(((x-.5)/.5).transpose(2,0,1).copy())

def train(root, split, output, epochs, batch, threads):
    import numpy as np, torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    class Cells(Dataset):
        def __init__(self,rows,aug): self.rows,self.aug=rows,aug
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            path,label,_=self.rows[i]
            return image_tensor(root/path,self.aug),label
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Dispositivo: {device}',flush=True)
    loaders={k:DataLoader(Cells(v,k=='train'),batch_size=batch,shuffle=k=='train',num_workers=0) for k,v in split.items()}
    model=model_class()().to(device)
    counts=Counter(r[1] for r in split['train'])
    weights=torch.tensor([len(split['train'])/(2*counts[i]) for i in range(2)],device=device)
    criterion=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    def evaluate(loader):
        model.eval(); correct=0; total=0; cm=[[0,0],[0,0]]; loss=0
        with torch.inference_mode():
            for x,y in loader:
                x,y=x.to(device),y.to(device); pred=model(x); loss+=nn.functional.cross_entropy(pred,y,reduction='sum').item(); p=pred.argmax(1)
                for a,b in zip(y.tolist(),p.tolist()): cm[a][b]+=1
                correct+=(p==y).sum().item(); total+=len(y)
        tn,fp=cm[0];fn,tp=cm[1]
        sens=tp/(tp+fn);spec=tn/(tn+fp)
        return {'loss':loss/total,'accuracy':correct/total,'sensitivity':sens,'specificity':spec,'balanced_accuracy':(sens+spec)/2,'precision':tp/max(1,tp+fp),'f1':2*tp/max(1,2*tp+fp+fn),'confusion_matrix':cm,'n':total}
    output.mkdir(parents=True,exist_ok=False)
    manifest=output/'split.csv'
    with manifest.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['split','path','label','patient_group'])
        for k,v in split.items(): writer.writerows((k,*r) for r in v)
    best=-1;history=[]; best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0; seen=0
        for i,(x,y) in enumerate(loaders['train'],1):
            x,y=x.to(device),y.to(device);opt.zero_grad();loss=criterion(model(x),y);loss.backward();opt.step();loss_sum+=loss.item()*len(y);seen+=len(y)
            if i%50==0: print(f'Epoca {epoch}/{epochs} lote {i}/{len(loaders["train"])}',flush=True)
        val=evaluate(loaders['val']);history.append({'epoch':epoch,'train_loss':loss_sum/seen,'validation':val})
        print(f'Epoca {epoch}/{epochs}: val balanced accuracy={val["balanced_accuracy"]:.4f}',flush=True)
        if val['balanced_accuracy']>best:
            best=val['balanced_accuracy'];best_epoch=epoch;torch.save(model.state_dict(),output/'malaria_cnn.pth')
        (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    model.load_state_dict(torch.load(output/'malaria_cnn.pth',map_location=device,weights_only=True))
    test=evaluate(loaders['test'])
    report={'purpose':'Research-only cell-level classification; not a patient diagnosis','architecture':'MalariaCNN v1','classes':CLASSES,'input_size':SIZE,'seed':SEED,'best_epoch':best_epoch,'split':audit(split),'test':test,'device':str(device),'torch_version':torch.__version__,'limitations':['Internal patient-group holdout, not external clinical validation','Exact-byte duplicate filtering only','No out-of-distribution detection or calibrated confidence yet']}
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--audit',action='store_true');p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if not a.audit and (a.output is None or a.output.exists()): p.error('Indica --output con una carpeta nueva para proteger resultados anteriores.')
    if min(a.epochs,a.batch,a.threads)<1: p.error('epochs, batch y threads deben ser positivos')
    try:
        split=split_rows(collect(a.data.resolve()));print(json.dumps(audit(split),indent=2),flush=True)
        if not a.audit: train(a.data.resolve(),split,a.output.resolve(),a.epochs,a.batch,a.threads)
    except (ValueError,OSError) as e: p.exit(1,f'ERROR: {e}\n')
