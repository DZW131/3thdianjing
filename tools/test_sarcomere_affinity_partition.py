import unittest
import numpy as np
from partition_sarcomere_affinities import signed_partition


class PartitionTests(unittest.TestCase):
    def test_positive_chain(self):
        ids,_ = signed_partition(np.ones((1,4),bool),np.full((1,1,4),.9),[(0,1)])
        self.assertEqual(len(np.unique(ids)),1)

    def test_mutex_prevents_transitive_merge(self):
        aff = np.full((2,1,3),.5)
        aff[0,0,:2] = [.8,.7]
        aff[1,0,0] = .01
        ids,audit = signed_partition(np.ones((1,3),bool),aff,[(0,1),(0,2)])
        self.assertEqual(ids[0,0],ids[0,1])
        self.assertNotEqual(ids[0,0],ids[0,2])
        self.assertEqual(audit['attractive_rejected'],1)

    def test_background_stays_zero(self):
        mask = np.array([[True,False,True]])
        ids,_ = signed_partition(mask,np.ones((1,1,3)),[(0,1)])
        self.assertEqual(ids[0,1],0)
        self.assertNotEqual(ids[0,0],ids[0,2])

    def test_empty_is_empty(self):
        ids,_ = signed_partition(np.zeros((3,3),bool),np.ones((1,3,3)),[(0,1)])
        self.assertFalse(ids.any())

    def test_invalid_score_rejected(self):
        with self.assertRaises(ValueError):
            signed_partition(np.ones((2,2),bool),np.full((1,2,2),np.nan),[(0,1)])


if __name__ == '__main__':unittest.main()
