import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from advanced import entropy,advanced_analysis,prepare_advanced
from unet import UNet
from train_advanced import split_ids
class AdvancedTests(unittest.TestCase):
    def test_entropy(self):
        np.testing.assert_allclose(entropy([0,.5,1]),[0,1,0],atol=1e-6)
    def test_split(self):
        old={'split':{'train':['a'],'validation':['b'],'test':['c']}};s=split_ids(['a','b','c']+[str(i) for i in range(20)],old,42)
        self.assertNotIn('c',sum(s.values(),[]));self.assertEqual(len(set(sum(s.values(),[]))),22);self.assertFalse(set(s['test'])&{'a','b','c'})
    def test_insufficient(self):
        with self.assertRaises(ValueError):split_ids(['a'],{'split':{'train':['a'],'validation':[],'test':[]}},42)
    def test_shape(self):self.assertEqual(tuple(prepare_advanced(np.zeros((31,41),np.uint8)).shape),(1,256,256))
    def test_analysis(self):
        torch.set_num_threads(2);d=advanced_analysis(np.zeros((32,48,3),np.uint8),UNet().eval());self.assertTrue(d['uncertainty_map'].startswith('data:image/png'));self.assertTrue(0<=d['mean_entropy']<=1)
