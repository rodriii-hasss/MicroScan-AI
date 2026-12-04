import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import torch
import numpy as np
from unet import UNet, prepare, predict, load_model
from analysis import analyze

class UNetTests(unittest.TestCase):
    def test_prediction_shape(self):
        torch.set_num_threads(1)
        img=np.zeros((45,80,3),np.uint8); model=UNet().eval()
        self.assertEqual(tuple(model(prepare(img)[None]).shape),(1,1,128,128))
        mask=predict(img,model); self.assertEqual(mask.shape,(45,80)); self.assertTrue(set(np.unique(mask))<={0,255})
        self.assertIsNone(analyze(img,predicted_mask=mask)['threshold'])
    def test_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'no está entrenada'): load_model(Path(d)/'missing.pth')
    def test_load_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.pth';torch.save(UNet().state_dict(),p);self.assertFalse(load_model(p).training)
