import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from validate_final import select_holdout,paired_ci,summarize,report_html,MODELS

class FinalTests(unittest.TestCase):
    def test_excludes_all_previous_splits(self):
        ids=[str(i) for i in range(90)];r={'split':{'train':['1'],'validation':['2'],'test':['3']}};s=select_holdout(ids,[r]);self.assertEqual(len(s),60);self.assertFalse(set(s)&{'1','2','3'});self.assertEqual(s,select_holdout(ids,[r]))
    def test_insufficient(self):
        with self.assertRaises(ValueError):select_holdout(['a'],[])
    def test_overlap(self):
        with self.assertRaises(ValueError):select_holdout([], [{'split':{'train':['a'],'validation':['a'],'test':['b']}}])
    def test_paired(self):
        r=paired_ci([.5,.7,None],[.2,.4,.9]);self.assertEqual(r['n'],2);self.assertAlmostEqual(r['difference'],.3);self.assertAlmostEqual(r['ci95'][0],.3)
    def test_empty(self):self.assertIsNone(paired_ci([None],[.2])['difference'])
    def test_report(self):
        r={m:{'iou':.2,'dice':.3,'processing_ms':4} for m in MODELS};s=summarize([r]);self.assertEqual(s[MODELS[0]]['iou'],.2);self.assertIn('Independent image-level evaluation',report_html({'image_ids':['a'],'segmentation':s,'acquisition':{},'paired_differences':{}}))
