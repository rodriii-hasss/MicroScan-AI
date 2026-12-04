import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import numpy as np
import cv2
from analysis import analyze, sample, decode, encode

class BaselineTests(unittest.TestCase):
    def test_synthetic_count(self):
        img, truth = sample()
        self.assertEqual(truth,35)
        self.assertEqual(analyze(img)['count'],truth)
    def test_calibration(self):
        img=np.zeros((100,100),np.uint8);cv2.circle(img,(50,50),15,255,-1)
        a=analyze(img,scale=2)
        self.assertEqual(a['count'],1)
        self.assertEqual(a['rows'][0]['area_nm2'],a['rows'][0]['area_px']*4)
        self.assertEqual(a['unit'],'nm')
    def test_dark_objects(self):
        img=np.full((100,100),255,np.uint8);cv2.circle(img,(50,50),15,0,-1)
        self.assertEqual(analyze(img,polarity='dark')['count'],1)
    def test_empty(self):
        self.assertEqual(analyze(np.zeros((100,100),np.uint8))['count'],0)
    def test_decode(self):
        img, _=sample();self.assertEqual(decode(encode(img)).shape[:2],img.shape)
    def test_bad_scale(self):
        with self.assertRaises(ValueError):analyze(np.zeros((10,10),np.uint8),scale=-1)
if __name__=='__main__':unittest.main()
