import unittest

import torch
from torch import nn

from repro.compton_reference import ComptonNetReference


class ComptonNetArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._threads)

    def test_repository_shape_normalization_and_decoder(self):
        model = ComptonNetReference()
        with torch.no_grad():
            out = model(torch.rand(2, 9, 8))
        self.assertEqual(tuple(out.shape), (2, 1, 81, 81))
        self.assertTrue(torch.isfinite(out).all() and (out >= 0).all())
        torch.testing.assert_close(out.sum((-2, -1)), torch.ones(2, 1))
        self.assertEqual(sum(isinstance(m, nn.ConvTranspose2d) for m in model.modules()), 5)

    def test_permutation_and_padding_invariance(self):
        model = ComptonNetReference((13, 21)).eval()
        events = torch.rand(2, 4, 8)
        padded = torch.cat((events, torch.full((2, 3, 8), torch.nan)), dim=1)
        mask = torch.tensor([[True] * 4 + [False] * 3] * 2)
        permutation = torch.tensor([5, 2, 4, 0, 3, 6, 1])
        with torch.no_grad():
            expected = model(events)
            actual = model(padded[:, permutation], mask[:, permutation])
        torch.testing.assert_close(expected, actual)

    def test_training_gradient(self):
        torch.manual_seed(381)
        model = ComptonNetReference((9, 13))
        prediction = model(torch.rand(2, 7, 8))
        (-prediction[..., 4, 8].log().mean()).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(model.event_encoder[0].weight.grad.abs().max().item(), 0)

    def test_reject_invalid_mask_and_input(self):
        model = ComptonNetReference((7, 9))
        with self.assertRaises(ValueError):
            model(torch.rand(2, 4, 16))
        with self.assertRaises(ValueError):
            model(torch.rand(2, 4, 8), torch.zeros(2, 4, dtype=torch.bool))
