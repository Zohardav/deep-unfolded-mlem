import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data_and_operators import ConvolutionOperator, gaussian_psf
from models import conventional_reconstruct, nmse
from repro.data import Dataset, check_event_splits
from repro.networks import ComptonNetEventsAdapted, DenseDeconNet2DAdapted, UNetSmall, make_model, predict
from repro.run import DEFAULT, check_ood, evaluate_batches, seed_all, stages, train_trial


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(DEFAULT)
        self.cfg.update(layers=2, epochs=4, seq_epochs=1, joint_epochs=2, batch=4)
        seed_all(42, 1)
        self.data = Dataset(self.cfg, ".", torch.device("cpu"), fixture=True)

    def test_adjoint_and_edge_sensitivity(self):
        op = ConvolutionOperator(gaussian_psf(5, 1.))
        x, y = torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16)
        self.assertTrue(torch.allclose((op.forward(x)*y).sum(), (x*op.adjoint(y)).sum(), rtol=1e-5))
        s = op.sensitivity(2, (16, 16), torch.device("cpu"))
        self.assertLess(s[0, 0, 0, 0], s[0, 0, 8, 8])

    def test_dense_and_unet_odd_shapes_and_gradients(self):
        for model in (DenseDeconNet2DAdapted(), UNetSmall()):
            x = torch.rand(2, 1, 17, 19)
            y = model(x)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.allclose(y.sum((1, 2, 3)), torch.ones(2)))
            nmse(y, x).mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_event_model_permutation_invariance(self):
        model = ComptonNetEventsAdapted((9, 9))
        events = torch.randn(2, 12, 8)
        self.assertTrue(torch.allclose(model(events), model(events[:, torch.randperm(12)]), atol=1e-7))

    def test_no_correction_is_exactly_bypassed(self):
        model = make_model("no-correction", self.cfg, self.data.shape)
        batch = self.data.batch("train", np.array([0, 1]))
        a = predict(model, "no-correction", batch, 2)
        with torch.no_grad():
            for layer in model.layers:
                for param in layer.cnn.parameters():
                    param.fill_(100.)
        self.assertTrue(torch.equal(a, predict(model, "no-correction", batch, 2)))

    def test_gamma_only_update_preserves_frozen_parameters(self):
        model = make_model("gamma-only", self.cfg, self.data.shape)
        old = {k: p.detach().clone() for k, p in model.named_parameters()}
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.01)
        batch = self.data.batch("train", np.array([0, 1]))
        nmse(predict(model, "gamma-only", batch, 2), batch["target"]).mean().backward(); opt.step()
        changed = []
        for k, p in model.named_parameters():
            if not torch.equal(old[k], p):
                changed.append(k)
        self.assertTrue(changed)
        self.assertTrue(all(k.endswith("raw_gamma") for k in changed))

    def test_fixed_matches_penalized_updates(self):
        model = make_model("fixed", self.cfg, self.data.shape)
        batch = self.data.batch("train", np.array([0]))
        expected = conventional_reconstruct(batch["op"], batch["y"], self.data.shape, 2, self.cfg["gamma_init"])[-1]
        self.assertTrue(torch.allclose(predict(model, "fixed", batch, 2), expected, atol=1e-6, rtol=1e-5))

    def test_budget_matching_and_validation(self):
        direct = stages(self.cfg, "direct", True)
        progressive = stages(self.cfg, "progressive", True)
        self.assertEqual(sum(x[2] for x in direct), sum(x[2] for x in progressive))
        with self.assertRaises(ValueError):
            stages({**self.cfg, "epochs": 5}, "progressive", True)

    def test_event_leakage_rejected(self):
        check_event_splits({"train": [[1, 2]], "test": [[3, 4]]})
        for bad in ({"train": [[1, 2]], "test": [[2, 3]]}, {"train": [[1, 1]]}):
            with self.assertRaises(ValueError):
                check_event_splits(bad)

    def test_ood_target_overlap_rejected(self):
        old = {"truth_hashes": {"train": self.data.provenance["truth_hashes"]["test"]}}
        with self.assertRaises(ValueError):
            check_ood(old, self.data)

    def test_compton_changed_cache_rejected(self):
        data = Dataset({**self.cfg, "task": "compton"}, ".", torch.device("cpu"), fixture=True)
        data.provenance.update(files={"raw": "same"}, cache_files={"weights": "changed"})
        with self.assertRaises(ValueError):
            check_ood({"files": {"raw": "same"}, "cache_files": {"weights": "original"}}, data)

    def test_training_does_not_read_test_and_reloads_best(self):
        original = self.data.batches
        def guarded(split, *args):
            self.assertNotEqual(split, "test")
            return original(split, *args)
        self.data.batches = guarded
        with tempfile.TemporaryDirectory() as d:
            model, score, info = train_trial("gamma-only", self.cfg, self.data, "progressive", .001, Path(d))
            last = [r["validation_nmse"] for r in info["history"] if r["stage"] == 3]
            self.assertEqual(score, min(last))
            restored = evaluate_batches(model, "gamma-only", original("validation", 4), self.cfg)
            self.assertAlmostEqual(score, restored["mean"]["nmse"], places=6)
            self.assertEqual(info["data_passes"], 4)

    def test_seed_repeatability(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "a"), Path(d, "b"); a.mkdir(); b.mkdir()
            m1, s1, _ = train_trial("gamma-only", self.cfg, self.data, "direct", .001, a)
            m2, s2, _ = train_trial("gamma-only", self.cfg, self.data, "direct", .001, b)
            self.assertEqual(s1, s2)
            self.assertTrue(all(torch.equal(v, m2.state_dict()[k]) for k, v in m1.state_dict().items()))

    def test_compton_fixture_forward_backward(self):
        data = Dataset({**self.cfg, "task": "compton"}, ".", torch.device("cpu"), fixture=True)
        for name in ("compton-adapted", "unfolded"):
            model = make_model(name, self.cfg, data.shape)
            batch = data.batch("train", np.array([0, 1]))
            loss = nmse(predict(model, name, batch, 2), batch["target"]).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_nonzero_background_activates_beta(self):
        data = Dataset({**self.cfg, "background": .001}, ".", torch.device("cpu"), fixture=True)
        model = make_model("unfolded", self.cfg, data.shape)
        batch = data.batch("train", np.array([0, 1]))
        nmse(predict(model, "unfolded", batch, 2), batch["target"]).mean().backward()
        self.assertGreater(abs(float(model.layers[0].raw_beta.grad)), 0)

    def test_geometry_uses_only_test_pool(self):
        data = Dataset({**self.cfg, "task": "compton", "bag_events": 100}, ".", torch.device("cpu"), fixture=True)
        data.fixture = False
        data.parts["test"] = {"ids": np.arange(10000, 10490).reshape(49, 10), "sources": np.arange(49)}
        data.raw_events = np.zeros((10490, 8), np.float32)
        class DummyCache:
            def operator(self, ids, device):
                return object()
        data.cache = DummyCache()
        # Cross uses 13 sources; at most 8 test events required per source.
        batch, ids = data.geometry("cross")
        self.assertEqual(ids.shape, (1, 100))
        self.assertEqual(len(np.unique(ids)), 100)
        self.assertTrue(np.isin(ids, data.parts["test"]["ids"]).all())
        self.assertAlmostEqual(float(batch["target"].sum()), 1., places=6)

    def test_manifest_reuse_checks_seed_and_overlap(self):
        from data_and_operators import make_compton_manifest
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / "outputs").mkdir()
            path = root / "outputs/compton_split_manifest_nonempty_2_balanced.npz"
            np.savez(path, seed=123, train_event_indices=[[1, 2]], validation_event_indices=[[3, 4]], test_event_indices=[[5, 6]])
            self.assertEqual(make_compton_manifest(root, seed=123, bag_events=2), path)
            with self.assertRaises(ValueError):
                make_compton_manifest(root, seed=124, bag_events=2)
            np.savez(path, seed=123, train_event_indices=[[1, 2]], validation_event_indices=[[2, 4]], test_event_indices=[[5, 6]])
            with self.assertRaises(ValueError):
                make_compton_manifest(root, seed=123, bag_events=2)


if __name__ == "__main__":
    unittest.main()
