import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import cloud
class CloudTests(unittest.TestCase):
    def test_read(self): self.assertTrue(cloud.allowed({},'/api/health','GET'))
    def test_cross_site(self): self.assertFalse(cloud.allowed({'Sec-Fetch-Site':'cross-site'},'/api/health','GET'))
    def test_bad_origin(self): self.assertFalse(cloud.allowed({'Origin':'https://other.example'},'/api/analyze','POST','https://demo.example'))
    def test_write(self): self.assertTrue(cloud.allowed({'Origin':'https://demo.example'},'/api/analyze','POST','https://demo.example'))
    def test_write_missing(self): self.assertFalse(cloud.allowed({},'/api/research/sync','POST'))
    def test_get_write(self): self.assertFalse(cloud.allowed({},'/api/autonomous/run','GET'))
    def test_fetch_metadata(self): self.assertTrue(cloud.allowed({'Sec-Fetch-Site':'same-origin'},'/api/autonomous/run','GET'))
    def test_static(self): self.assertTrue(cloud.allowed({'Sec-Fetch-Site':'cross-site'},'/project','GET'))
