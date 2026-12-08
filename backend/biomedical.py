"""Research-only classifier for cropped erythrocytes. Does not diagnose patients."""
import base64
import binascii
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / 'models' / 'malaria_cnn.pth'
METRICS = ROOT / 'models' / 'malaria_cnn.metrics.json'
LOCK = threading.Lock()
SIZE = 96
CLASSES = ('Uninfected', 'Parasitized')


def status():
    return {'available': WEIGHTS.is_file(), 'model': 'MalariaCNN v1',
            'metrics': json.loads(METRICS.read_text(encoding='utf-8')) if METRICS.is_file() else None,
            'scope': 'Solo recortes individuales de eritrocitos en frotis finos teñidos, compatibles con NIH/NLM. Uso de investigación.'}


@lru_cache(maxsize=1)
def load():
    import torch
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
    m=MalariaCNN()
    m.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True),strict=True)
    m.eval()
    return m


def read_image(value):
    from PIL import Image, ImageOps, UnidentifiedImageError
    if not isinstance(value,str) or len(value)>11_300_000:
        raise ValueError('Imagen demasiado grande. Máximo 8 MiB.')
    prefix, sep, encoded = value.partition(',')
    if not sep or prefix not in ('data:image/png;base64','data:image/jpeg;base64'):
        raise ValueError('Usa una imagen PNG o JPEG.')
    try:
        raw=base64.b64decode(encoded,validate=True)
        if not 0<len(raw)<=8*1024*1024: raise ValueError('Tamaño de imagen inválido.')
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG') or im.width*im.height>4_000_000 or min(im.size)<32:
                raise ValueError('Imagen incompatible: mínimo 32 px por lado, máximo 4 megapíxeles.')
            if getattr(im,'n_frames',1)!=1: raise ValueError('Selecciona una imagen fija.')
            rgb=im.convert('RGB')
            return ImageOps.pad(rgb,(SIZE,SIZE),method=Image.Resampling.BILINEAR,color=(0,0,0))
    except (UnidentifiedImageError,Image.DecompressionBombError,OSError,binascii.Error) as exc:
        raise ValueError('No se pudo leer una imagen válida.') from exc


def infer(data):
    import torch
    import numpy as np
    from PIL import Image
    if not isinstance(data,dict) or data.get('sample_confirmed') is not True:
        raise ValueError('Confirma que la muestra es un recorte de un solo eritrocito teñido.')
    if not WEIGHTS.is_file(): raise FileNotFoundError('Modelo biomédico no instalado.')
    im=read_image(data.get('image'))
    x=torch.from_numpy(((np.asarray(im,dtype=np.float32)/255-.5)/.5).transpose(2,0,1).copy()).unsqueeze(0)
    with LOCK, torch.enable_grad():
        m=load()
        x.requires_grad_(True)
        features=m.features[:-1](x)
        logits=m.head(m.features[-1](features))
        scores=logits.softmax(1).detach()[0]
        pred=int(scores.argmax())
        grads=torch.autograd.grad(logits[0,pred],features)[0]
        cam=(grads.mean(dim=(2,3),keepdim=True)*features).sum(1).relu()[0].detach()
        peak=float(cam.max())
        cam=(cam/peak if peak>1e-12 else torch.zeros_like(cam)).numpy()
    # Overlay on the padded 96x96 image actually seen by the model.
    heat=Image.fromarray(np.uint8(np.clip(cam,0,1)*255)).resize((SIZE,SIZE),Image.Resampling.BILINEAR)
    h=np.asarray(heat,dtype=np.float32)/255
    color=np.stack([np.ones_like(h),np.clip(h*2-0.45,0,1),np.clip(0.6-h,0,1)],axis=-1)*255
    orig=np.asarray(im,dtype=np.float32)
    overlay=Image.fromarray(np.uint8(np.clip(orig*(1-h[...,None]*.65)+color*h[...,None]*.65,0,255)))
    def png(img):
        b=io.BytesIO();img.save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
    raw_scores={name:float(scores[i]) for i,name in enumerate(CLASSES)}
    return {'class':CLASSES[pred], 'scores':raw_scores, 'input':png(im), 'gradcam':png(overlay),
            'heatmap_available':peak>1e-12, 'model':'MalariaCNN v1',
            'interpretation':('Patrón compatible con la clase de eritrocitos parasitados del conjunto de entrenamiento.' if pred else 'Patrón compatible con la clase de eritrocitos no parasitados del conjunto de entrenamiento.'),
            'limitations':['Clasificación experimental por célula; no confirma ni excluye malaria en una persona.','Puntuaciones softmax sin calibrar; no son probabilidades clínicas.','No identifica otras enfermedades, especies, ni la etapa del parásito.','No hay detección validada de imágenes fuera de distribución. La selección de muestra depende del usuario.','Grad-CAM muestra influencia en la predicción, no localiza ni confirma un parásito.']}
