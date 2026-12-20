"""Analytic checks for the finite-difference regularizer and orientation barrier. by genAI"""
import unittest
import torch
from utils import bending_map, oriented_area, neg_Jdet_loss


class BendingTests(unittest.TestCase):
    def setUp(self):
        self.r,self.c = torch.meshgrid(torch.arange(9,dtype=torch.double),
                                      torch.arange(12,dtype=torch.double), indexing='ij')

    def test_affine(self):
        r,c=self.r,self.c
        field=torch.stack((2*r+c+400,c-r,3*c-2*r))[None]
        self.assertEqual(bending_map(field).max().item(),0.)

    def test_mixed_partial_and_gradient(self):
        r,c=self.r,self.c
        field=torch.stack((r*r,c*c,r*c))[None].requires_grad_()
        self.assertTrue((bending_map(field)==10).all())
        self.assertTrue(torch.autograd.gradcheck(lambda d:bending_map(d).mean(),
                                                 (field,),fast_mode=True))

    def test_orientation(self):
        r,c=self.r,self.c
        plane=torch.stack((r,c,0*r))[None]
        self.assertTrue((oriented_area(plane)==1).all())
        self.assertEqual(neg_Jdet_loss(plane).item(),0.)
        self.assertEqual(neg_Jdet_loss(plane.flip(2)).item(),2.25)


if __name__=='__main__':
    unittest.main()
