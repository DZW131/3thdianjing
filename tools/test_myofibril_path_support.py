import unittest
import numpy as np
from myofibril_path_support import path_support,longest_gap

class Tests(unittest.TestCase):
    def field(self,direction='horizontal'):
        c=np.ones((100,200),np.float32);r=np.zeros_like(c);v=np.ones_like(c)
        return (c,r,v) if direction=='horizontal' else (c,v,r)
    def test_same_corridor(self):
        self.assertEqual(path_support([50,20],[50,180],[self.field()]*2)['path_status'],'supported_proxy')
    def test_perpendicular(self):
        self.assertEqual(path_support([50,20],[50,180],[self.field('vertical')]*2)['path_status'],'direction_conflict_proxy')
    def test_gap_refuses_support(self):
        f=self.field();f[0][:,65:130]=0
        self.assertEqual(path_support([50,20],[50,180],[f]*2)['path_status'],'uncertain_proxy')
    def test_empty_and_sign(self):
        f=self.field();f[0][:]=0
        self.assertEqual(path_support([50,20],[50,180],[f]*2)['path_status'],'uncertain_proxy')
        f=self.field();negative=(f[0],-f[1],-f[2])
        self.assertEqual(path_support([50,20],[50,180],[f,negative])['path_status'],'supported_proxy')
    def test_gap_and_coincident(self):
        self.assertEqual(longest_gap([True,False,False,True]),.5)
        with self.assertRaises(ValueError):path_support([1,1],[1,1],[self.field()])

if __name__=='__main__':unittest.main()
