import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import research
class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);self.db=self.base/'db.sqlite3'
        self.report={'split':{'train':['a'],'validation':['b'],'test':['c']},'history':[{'epoch':1}],'seed':42,'input_size':128,'test_macro_average':{'unet':{'iou':.6,'dice':.75}}}
    def tearDown(self):self.tmp.cleanup()
    def test_empty(self):self.assertEqual(research.list_runs(self.db),[])
    def test_duplicate(self):
        a,new=research.record('training','a',self.report,self.db);self.assertTrue(new)
        b,new=research.record('training','b',self.report,self.db);self.assertFalse(new);self.assertEqual(a,b)
    def test_roundtrip(self):
        i,_=research.record('training','a',self.report,self.db);self.assertEqual(research.detail(i,self.db)['payload'],self.report);self.assertEqual(research.list_runs(self.db)[0]['samples'],1)
    def test_sync(self):
        (self.base/'models').mkdir();(self.base/'models'/'unet.metrics.json').write_text(json.dumps(self.report));self.assertEqual(research.sync(self.base,self.db)['added'],1);self.assertEqual(research.sync(self.base,self.db)['added'],0)
    def test_scan_and_csv(self):
        p={'image_id':'x','split':'validation','seed':42,'budget':1,'strategies':{'entropy':[{'step':1,'foreground_fraction':.7,'area_fraction':.0625}]},'preview':'large'}
        i=research.record_scan(p,self.db);self.assertNotIn('preview',research.detail(i,self.db)['payload']);self.assertIn('foreground_fraction',research.export_csv(self.db).decode('utf-8-sig'))
    def test_invalid(self):
        (self.base/'models').mkdir();(self.base/'models'/'broken.metrics.json').write_text('bad');self.assertEqual(len(research.sync(self.base,self.db)['errors']),1)
        with self.assertRaises(KeyError):research.detail(999,self.db)
