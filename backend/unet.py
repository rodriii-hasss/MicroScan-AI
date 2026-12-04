"""Compact semantic U-Net; weights must be trained before use."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / 'models' / 'unet.pth'
SIZE = 128

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1),nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=block(1,16); self.e2=block(16,32); self.mid=block(32,64)
        self.pool=nn.MaxPool2d(2); self.u2=nn.ConvTranspose2d(64,32,2,2); self.d2=block(64,32)
        self.u1=nn.ConvTranspose2d(32,16,2,2); self.d1=block(32,16); self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.mid(self.pool(b))
        d=self.d2(torch.cat((self.u2(c),b),1)); e=self.d1(torch.cat((self.u1(d),a),1))
        return self.out(e)

def prepare(img):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
    return torch.from_numpy(cv2.resize(gray,(SIZE,SIZE),interpolation=cv2.INTER_AREA).astype(np.float32)/255)[None]

def load_model(path=DEFAULT_MODEL, device='cpu'):
    if not Path(path).is_file(): raise ValueError('U-Net todavía no está entrenada. Ejecuta scripts/train_unet.py primero.')
    model=UNet().to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True)); model.eval()
    return model

@torch.inference_mode()
def predict(img,model,device='cpu'):
    probs=model(prepare(img)[None].to(device)).sigmoid()[0,0].cpu().numpy()
    probs=cv2.resize(probs,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_LINEAR)
    return (probs>=0.5).astype(np.uint8)*255
