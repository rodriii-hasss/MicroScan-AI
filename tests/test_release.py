import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import release
class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def write(self,path,content):
        p=self.root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content,encoding='utf-8')
    def test_missing(self):
        s=release.status(self.root);self.assertFalse(any(s['files'].values()));self.assertFalse(s['report_available'])
    def test_weights(self):
        self.write('models/unet.pth','test');s=release.status(self.root);self.assertTrue(s['files']['original_weights']);self.assertFalse(s['files']['original_metrics'])
    def test_bad_report(self):
        self.write('reports/final_validation/final_validation.json','{}');self.assertTrue(release.status(self.root)['invalid_report'])
    def test_valid_shape(self):
        d={'split':'fresh_image_ids','image_ids':list(range(60)),'segmentation':{m:{'iou':.5,'dice':.6,'processing_ms':10} for m in ('opencv_bright_otsu','unet_original','unet_advanced')}}
        self.write('reports/final_validation/final_validation.json',json.dumps(d));self.assertFalse(release.status(self.root)['report_available']);self.write('reports/final_validation/report.html','test');self.assertTrue(release.status(self.root)['report_available'])
    def test_nav(self):
        for p in (release.BASE/'frontend').glob('*.html'):
            self.assertIn('href="/project"',p.read_text(encoding='utf-8'))
