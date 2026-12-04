"""Higher-resolution semantic segmentation and predictive entropy (not calibrated)."""
from pathlib import Path
import cv2
import numpy as np
import torch
from unet import UNet, block
from analysis import analyze, encode

MODEL = Path(__file__).resolve().parents[1] / 'models' / 'unet_advanced.pth'
SIZE = 256

def prepare_advanced(img, size=SIZE):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return torch.from_numpy(cv2.resize(gray, (size,size), interpolation=cv2.INTER_AREA).astype(np.float32)/255)[None]

def load_advanced(path=MODEL, device='cpu'):
    if not Path(path).is_file(): raise ValueError('Entrena primero con scripts/train_advanced.py.')
    model=UNet().to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True)); model.eval()
    return model

@torch.inference_mode()
def probability(img, model, device='cpu'):
    p=model(prepare_advanced(img)[None].to(device)).sigmoid()[0,0].cpu().numpy()
    return cv2.resize(p,(img.shape[1],img.shape[0]),interpolation=cv2.INTER_LINEAR)

def entropy(p):
    p=np.asarray(p,dtype=np.float64); q=np.clip(p,1e-12,1-1e-12)
    return np.clip(-(q*np.log2(q)+(1-q)*np.log2(1-q)),0,1).astype(np.float32)

def advanced_analysis(img, model, min_area=25):
    p=probability(img,model); h=entropy(p)
    result=analyze(img,min_area=min_area,predicted_mask=(p>=.5).astype(np.uint8)*255)
    result['uncertainty_map']=encode(cv2.applyColorMap(np.rint(h*255).astype(np.uint8),cv2.COLORMAP_INFERNO))
    result['mean_entropy']=float(h.mean()); result['high_entropy_fraction']=float((h>=.8).mean())
    result['method']='unet_advanced'
    return result
