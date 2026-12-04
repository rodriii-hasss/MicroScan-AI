import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from virtual_lab import bounds, overview, scan, load_image, catalog
import numpy as np
class VirtualLabTests(unittest.TestCase):
    def test_tiles_cover_image(self):
        a=np.zeros((37,49),int)
        for i in range(16):
            x,y,x2,y2=bounds(*a.shape,i); a[y:y2,x:x2]+=1
        self.assertTrue((a==1).all())
    def test_overview_priority(self):
        img=np.zeros((64,64),np.uint8);img[:16,:8]=255
        d=overview(img);self.assertEqual(len(d['tiles']),16);self.assertGreater(d['tiles'][0]['score'],d['tiles'][1]['score'])
    def test_scan(self):
        d=scan(load_image('synthetic'),0);self.assertEqual(d['index'],0);self.assertGreater(d['area_px'],0);self.assertTrue(d['overlay'].startswith('data:image/png'))
    def test_invalid(self):
        with self.assertRaises(ValueError):load_image('../secret')
        with self.assertRaises(ValueError):bounds(40,40,16)
    def test_empty_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:self.assertEqual(catalog(tmp,Path(tmp)/'none'),[{'id':'synthetic','split':'synthetic'}])
