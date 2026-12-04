import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from evaluation import evaluate
from analysis import encode
import numpy as np
class EvaluationTests(unittest.TestCase):
    def test_perfect(self):
        a=np.array([[0,255],[255,0]],dtype=np.uint8)
        v=evaluate(encode(a),encode(a),2,2)
        self.assertEqual(v['iou'],1);self.assertEqual(v['dice'],1);self.assertEqual(v['count_error'],0)
    def test_partial(self):
        a=np.array([[255,255],[0,0]],dtype=np.uint8); b=np.array([[255,0],[255,0]],dtype=np.uint8)
        v=evaluate(encode(a),encode(b));self.assertAlmostEqual(v['iou'],1/3,places=5);self.assertEqual(v['dice'],.5)
    def test_empty(self):
        a=np.zeros((2,2),np.uint8);self.assertIsNone(evaluate(encode(a),encode(a))['iou'])
    def test_wrong_size(self):
        with self.assertRaises(ValueError):evaluate(encode(np.zeros((2,2),np.uint8)),encode(np.zeros((3,2),np.uint8)))
