import sys, unittest, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from agent import interpret, training_summary
class AgentTests(unittest.TestCase):
    def test_no_reference(self):
        d=interpret(dict(count=0,border_count=0,coverage=0,unit='px',method='opencv'))
        self.assertTrue(any('no se puede estimar' in t for t in d['es']))
        self.assertEqual(len(d['es']),len(d['en']))
    def test_reference(self):
        d=interpret(dict(count=2,border_count=1,coverage=50,unit='nm',method='unet',evaluation=dict(iou=.5,dice=.67,fp=2,fn=4,count_error=1)))
        self.assertTrue(any('50.00%' in t for t in d['es']))
        self.assertTrue(any('Error absoluto' in t for t in d['es']))
    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'report.json';self.assertFalse(training_summary(p)['available'])
            p.write_text(json.dumps(dict(test_macro_average={'unet':{'iou':.5,'dice':.6},'opencv_bright_otsu':{'iou':.7,'dice':.8}},history=[{}],split={'train':[1],'test':[2]})))
            self.assertEqual(training_summary(p)['winner_by_iou'],'opencv')
