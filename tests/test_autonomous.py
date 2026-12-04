import sys,unittest,tempfile,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import numpy as np
import torch
from autonomous import orders,evaluate_order,experiment,validation_catalog
from unet import UNet
class TestAutonomous(unittest.TestCase):
    def test_order(self):
        preview=np.zeros((16,16),np.uint8);p=np.zeros_like(preview,dtype=float);p[4:8,8:12]=.5
        order,_,_=orders(preview,p);self.assertEqual(order['entropy'][0],6);self.assertEqual(order,orders(preview,p)[0]);self.assertTrue(all(sorted(v)==list(range(16)) for v in order.values()))
    def test_coverage(self):
        mask=np.zeros((17,19),np.uint8);mask[:4,:4]=255
        rows=evaluate_order(mask,list(range(16)),16);self.assertEqual(rows[0]['foreground_fraction'],1);self.assertEqual(rows[-1]['area_fraction'],1)
    def test_empty_mask(self):self.assertIsNone(evaluate_order(np.zeros((8,8)),list(range(16)),1)[0]['foreground_fraction'])
    def test_no_reference_leakage(self):
        torch.set_num_threads(2);model=UNet().eval();img=np.zeros((64,80),np.uint8);m=np.zeros_like(img);a=experiment(img,m,model,3,images=False);b=experiment(img,255-m,model,3,images=False)
        self.assertEqual(a['scores'],b['scores']);self.assertEqual({k:[r['region'] for r in v] for k,v in a['strategies'].items()},{k:[r['region'] for r in v] for k,v in b['strategies'].items()})
    def test_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=root/'report.json';report.write_text(json.dumps({'split':{'train':['a'],'validation':['b'],'test':['c']}}));(root/'manifest.csv').write_text('image_id\na\nb\nc\n');self.assertEqual(validation_catalog(root,report),['b'])
