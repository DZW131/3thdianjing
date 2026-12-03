import unittest
import numpy as np
import torch
from pilot_sarcomere_weak_relations import targets, masked_loss, metrics


class WeakPilotTests(unittest.TestCase):
    def test_missing_is_not_background(self):
        a = np.zeros((192,192),np.uint8)
        _, valid, _ = targets(a,a)
        self.assertFalse(valid.any())

    def test_conflict_is_ignored(self):
        a = np.ones((192,192),np.uint8)
        _, valid, ids = targets(a,a)
        self.assertFalse(valid[0].any())
        self.assertTrue(np.all(ids == 65535))

    def test_known_z_and_mito_same_cell_ignored(self):
        a = np.zeros((192,192),np.uint8)
        a[0,0], a[0,1] = 10, 1
        _, valid, _ = targets(a,np.zeros_like(a))
        self.assertFalse(valid[1,0,0])

    def test_other_known_structures_are_z_negatives_only_when_enabled(self):
        a = np.zeros((192,192),np.uint8)
        a[0,0] = 12
        _, first, _ = targets(a,np.zeros_like(a))
        values, second, _ = targets(a,np.zeros_like(a),z_all_known=True)
        self.assertFalse(first[1,0,0])
        self.assertTrue(second[1,0,0])
        self.assertEqual(values[1,0,0],0)

    def test_unknown_does_not_change_loss(self):
        logits = torch.zeros((1,6,4,4),requires_grad=True)
        truth = torch.zeros_like(logits)
        valid = torch.zeros_like(logits,dtype=torch.bool)
        loss = masked_loss(logits,truth,valid)
        loss.backward()
        self.assertEqual(float(loss.detach()),0)
        self.assertEqual(float(logits.grad.abs().sum()),0)

    def test_perfect_masked_metrics(self):
        t = np.zeros((1,6,2,2),np.float32)
        t[:,:,0,0] = 1
        valid = np.ones_like(t,dtype=bool)
        self.assertEqual(metrics(t,t,valid)['region']['dice'],1)


if __name__ == '__main__':
    unittest.main()
