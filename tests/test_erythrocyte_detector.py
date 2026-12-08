import base64, importlib.util, sys, unittest
from pathlib import Path
import cv2,numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'backend'))
import erythrocyte_detector as d
spec=importlib.util.spec_from_file_location('evaluation_bbbc041',root/'scripts/evaluate_bbbc041.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
class DetectorTests(unittest.TestCase):
    def image(self):
        im=np.full((480,640,3),230,np.uint8)
        for x in (90,180,270,360,450,540):
            for y in (90,180,270,360):
                cv2.circle(im,(x,y),24,(60,70,90),3)
        return im
    def test_same_detector(self):
        im=self.image(); a=d.detect(im,d.BOUNDS,d.CONFIGS['v2_votes20']);b=e.detect(im,e.BOUNDS,e.CONFIGS['v2_votes20']);self.assertEqual(a,b);self.assertGreater(len(a),0)
    def test_payload(self):
        im=self.image();ok,buf=cv2.imencode('.png',im);self.assertTrue(ok)
        r=d.proposals({'image':'data:image/png;base64,'+base64.b64encode(buf).decode()})
        self.assertEqual((r['width'],r['height']),(640,480));self.assertEqual(r['count'],len(r['boxes']));self.assertEqual(r['boxes'],[list(b) for b in e.detect(im,e.BOUNDS,e.CONFIGS['v2_votes20'])])
    def test_invalid(self):
        for v in ({},None,{'image':'data:image/png;base64,???'},{'image':'data:image/gif;base64,AAAA'}):
            with self.assertRaises(ValueError):d.proposals(v)
    def test_blank(self):
        self.assertEqual(d.detect(np.zeros((480,640,3),np.uint8),d.BOUNDS,d.CONFIGS['v2_votes20']),[])
