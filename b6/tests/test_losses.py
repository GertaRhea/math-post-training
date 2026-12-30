"""Numerical loss/gradient tests on tiny synthetic tensors only."""
import unittest
from types import SimpleNamespace
import torch
from trl.trainer.sft_trainer import dft_loss
from losses import make_loss, token_terms

class LossContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x=torch.randn(2,6,7,dtype=torch.float64,requires_grad=True)
        self.labels=torch.tensor([[-100,-100,2,3,4,-100],[-100,1,2,-100,-100,-100]])
    def test_dft_value_and_gradient(self):
        a=dft_loss(SimpleNamespace(logits=self.x),self.labels.clone())
        b=make_loss(0)(SimpleNamespace(logits=self.x),self.labels.clone())
        torch.testing.assert_close(a,b)
        ga=torch.autograd.grad(a,self.x,retain_graph=True)[0]
        gb=torch.autograd.grad(b,self.x)[0]
        torch.testing.assert_close(ga,gb)
    def test_mean_preservation_and_detached_weights(self):
        for lam in [0,.1,.25,1]:
            lp,mask,w,mu=token_terms(SimpleNamespace(logits=self.x),self.labels,lam)
            torch.testing.assert_close((w*mask).sum(-1)/mask.sum(-1),mu.squeeze(-1))
            self.assertFalse(w.requires_grad);self.assertFalse(mu.requires_grad)
    def test_mask_shift_and_eos(self):
        loss=make_loss(.1)(SimpleNamespace(logits=self.x),self.labels)
        grad=torch.autograd.grad(loss,self.x)[0]
        self.assertEqual(float(grad[0,0].abs().sum()),0.)
        self.assertEqual(float(grad[0,-1].abs().sum()),0.)
        self.assertGreater(float(grad[0,3].abs().sum()),0.) # predicts final supervised target
        self.assertEqual(float(grad[1,2:].abs().sum()),0.)
    def test_unequal_microbatch_gradient_accumulation(self):
        for lam in [0,.1,1]:
            full=make_loss(lam)(SimpleNamespace(logits=self.x),self.labels)
            total_tokens=5
            micro=sum(make_loss(lam)(SimpleNamespace(logits=self.x[i:i+1]),self.labels[i:i+1],total_tokens) for i in range(2))
            torch.testing.assert_close(full,micro)
            a=torch.autograd.grad(full,self.x,retain_graph=True)[0]
            b=torch.autograd.grad(micro,self.x,retain_graph=True)[0]
            torch.testing.assert_close(a,b)
    def test_empty_sequence_rejected(self):
        with self.assertRaises(ValueError):make_loss(.1)(SimpleNamespace(logits=self.x),torch.full_like(self.labels,-100))
    def test_lambda_bounds(self):
        for lam in [-.1,1.1]:
            with self.assertRaises(ValueError):make_loss(lam)

if __name__=='__main__':unittest.main()
