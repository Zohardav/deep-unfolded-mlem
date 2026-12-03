import unittest

import torch
from torch import nn

from repro.dense_deconnet import DenseDeconNet


class DenseDeconNetTests(unittest.TestCase):
    def test_2d_odd_size_and_backward(self):
        model = DenseDeconNet(spatial_dims=2)
        x = torch.randn(2, 1, 9, 10, requires_grad=True)
        output = model(x)
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_3d_reference_topology_and_shape(self):
        model = DenseDeconNet().eval()
        self.assertEqual(sum(isinstance(m, nn.Conv3d) for m in model.modules()), 13)
        self.assertEqual(sum(isinstance(m, nn.ConvTranspose3d) for m in model.modules()), 1)
        x = torch.randn(1, 1, 4, 6, 8)
        with torch.no_grad():
            self.assertEqual(model(x).shape, x.shape)

    def test_rejects_non_single_channel(self):
        with self.assertRaisesRegex(ValueError, "single-channel"):
            DenseDeconNet(2)(torch.randn(1, 2, 8, 8))


if __name__ == "__main__":
    unittest.main()
