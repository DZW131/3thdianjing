import unittest
import torch
from sarcomere_relation_losses import pair_subtypes, pu_risk, subtype_affinity_loss


class LossTests(unittest.TestCase):
    def test_pu_formula(self):
        x = torch.zeros(4,requires_grad=True)
        p = torch.tensor([True,False,False,False])
        self.assertAlmostEqual(float(pu_risk(x,p,.1).detach()), .69314718, places=6)
        pu_risk(x,p,.1).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_pu_empty_no_fake_negative(self):
        x = torch.ones(3,requires_grad=True)
        loss = pu_risk(x,torch.zeros(3,dtype=torch.bool),.1)
        self.assertEqual(float(loss.detach()),0)
        loss.backward()
        self.assertFalse(x.grad.any())

    def test_pu_prior_checked(self):
        with self.assertRaises(ValueError):
            pu_risk(torch.zeros(3),torch.ones(3,dtype=torch.bool),0)

    def test_pair_categories(self):
        ids = torch.tensor([[[1,1,2,0,65535]]])
        actual = pair_subtypes(ids,[(0,1)])
        self.assertEqual(actual.tolist(),[[[[0,1,2,-1,-1]]]])

    def test_rare_cross_bundle_pair_not_diluted(self):
        x = torch.zeros((1,1,1,102),requires_grad=True)
        t = torch.ones_like(x);t[:,:,:,-2:]=0
        v = torch.ones_like(x,dtype=torch.bool)
        g = torch.zeros_like(x,dtype=torch.int8);g[:,:,:,-2]=1;g[:,:,:,-1]=2
        loss = subtype_affinity_loss(x,t,v,g)
        loss.backward()
        self.assertGreater(float(x.grad[0,0,0,-2]),50*abs(float(x.grad[0,0,0,0])))


if __name__ == '__main__':
    unittest.main()
