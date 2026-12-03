import unittest
import numpy as np
from pilot_myofibril_z_candidates import candidates

class TestCandidates(unittest.TestCase):
    def test_empty(self):
        a=np.ones((40,80));self.assertFalse(candidates(a,np.zeros_like(a,bool),3,15).any())
    def test_dark_stripe_and_mask(self):
        a=np.full((40,80),100.);a[:,35:40]=20
        m=np.zeros(a.shape,bool);m[5:35,10:70]=True
        c=candidates(a,m,3,15)
        self.assertTrue(c[:,35:40].any());self.assertFalse(c[~m].any())
    def test_uniform(self):
        a=np.ones((40,80))*100;self.assertFalse(candidates(a,np.ones_like(a,bool),3,15).any())

if __name__=='__main__':unittest.main()
