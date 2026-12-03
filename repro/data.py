"""Explicit frozen split adapters and intentionally tiny synthetic test fixtures."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data_and_operators import (ComptonBatchOperator, ComptonRowCache, ConvolutionOperator,
                                build_compton_cache, gaussian_psf, make_compton_manifest,
                                point_targets)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def check_event_splits(splits):
    seen = set()
    for name, x in splits.items():
        flat = np.asarray(x).ravel()
        ids = set(flat.tolist())
        if len(ids) != len(flat) or seen.intersection(ids):
            raise ValueError(f"Repeated event within or across splits: {name}")
        seen.update(ids)


class Dataset:
    def __init__(self, cfg, root, device, *, fixture=False, test_only=False):
        self.cfg, self.device, self.task = cfg, device, cfg["task"]
        self.fixture, self.test_only = fixture, test_only
        self.parts, self.provenance = {}, {"kind": "synthetic_smoke_fixture" if fixture else "external_frozen_data"}
        self.shape = (16, 16) if fixture and self.task == "rl" else (32, 32) if self.task == "rl" else (81, 81)
        self.background = cfg["background"]
        splits = ("test",) if test_only else ("train", "validation", "test")
        root = Path(root)
        if fixture:
            self._fixture(splits)
        elif self.task == "rl":
            self._rl(root, splits)
        else:
            self._compton(root, splits)
        self.provenance["sizes"] = {s: len(p["target"]) for s, p in self.parts.items()}
        self.provenance["shape"] = list(self.shape)
        self.provenance["split_seed"] = cfg["split_seed"]
        self.provenance["background"] = self.background
        for s, p in self.parts.items():
            t = p["target"]
            if not len(t) or not np.isfinite(t).all() or (t < 0).any() or (t.sum(axis=(1, 2, 3)) <= 0).any():
                raise ValueError(f"Invalid targets in {s}")
        if self.task == "rl":
            hashes = {s: [array_hash(x) for x in p["target"]] for s, p in self.parts.items()}
            seen = set()
            for s, values in hashes.items():
                if seen.intersection(values):
                    raise ValueError(f"Identical truth images cross split boundary in {s}; audit source/scene groups")
                seen.update(values)
            self.provenance["truth_hashes"] = hashes
        else:
            check_event_splits({s: p["ids"] for s, p in self.parts.items()})
            self.provenance["event_disjoint"] = True

    def _rl(self, root, splits):
        self.provenance["files"] = {}
        metadata = root / "dataset.json"
        if metadata.exists():
            self.provenance["dataset_metadata_sha256"] = file_hash(metadata)
            info = json.loads(metadata.read_text(encoding="utf-8"))
            self.provenance["source_files"] = info.get("source_files", {})
            seen = set()
            for entries in self.provenance["source_files"].values():
                hashes = {e["sha256"] for e in entries}
                if seen.intersection(hashes):
                    raise ValueError("Source image overlaps across dataset partitions")
                seen.update(hashes)
        psf = None
        for split in splits:
            path = root / f"{split}.npz"
            with np.load(path, allow_pickle=False) as z:
                truth, counts = z["truth"].astype(np.float32), z["counts"].astype(np.float32)
                kernel = z["psf"].astype(np.float32)
                if truth.ndim != 4 or truth.shape[1] != 1 or truth.shape != counts.shape:
                    raise ValueError("truth/counts must both have shape [N,1,H,W]")
                if not np.isfinite(counts).all() or (counts < 0).any():
                    raise ValueError("counts must be finite and nonnegative")
                if kernel.ndim != 4 or kernel.shape[:2] != (1, 1) or kernel.shape[-1] != kernel.shape[-2] or kernel.shape[-1] % 2 != 1:
                    raise ValueError("psf must be [1,1,K,K] with odd K")
                if not np.isfinite(kernel).all() or (kernel < 0).any() or not np.isclose(kernel.sum(), 1):
                    raise ValueError("psf must be finite, nonnegative and unit-sum")
                if psf is not None and not np.array_equal(psf, kernel):
                    raise ValueError("All split PSFs must agree; use a separate OOD dataset for changed acquisition")
                if self.parts and tuple(truth.shape[-2:]) != self.shape:
                    raise ValueError("Image shape differs between splits")
                self.shape, psf = tuple(truth.shape[-2:]), kernel
                self.parts[split] = {"target": truth, "counts": counts}
                if "background" in z and not np.isclose(float(z["background"]), self.background):
                    raise ValueError("Stored background disagrees with explicit config")
                if "exposure" in z and not np.isclose(float(z["exposure"]), self.cfg["exposure"]):
                    raise ValueError("Stored exposure disagrees with explicit config")
            self.provenance["files"][path.name] = file_hash(path)
        self._set_rl_operator(torch.from_numpy(psf))

    def _set_rl_operator(self, psf):
        self.provenance["acquisition_psf_sha256"] = array_hash(psf.numpy())
        sigma = self.cfg["nominal_psf_sigma"]
        self.op = ConvolutionOperator(psf if sigma is None else gaussian_psf(psf.shape[-1], sigma)).to(self.device)
        self.provenance["nominal_psf_sigma"] = sigma

    def _compton(self, root, splits):
        if self.background != 0:
            raise ValueError("List-mode background requires an independent rate model; only zero is supported")
        raw_path = root / "data/compton_camera_preprocessed/compton_events_processed.npz"
        self.cache = ComptonRowCache(build_compton_cache(root, self.cfg["mu_t_per_mm"]))
        path = make_compton_manifest(root, seed=self.cfg["split_seed"], bag_events=self.cfg["bag_events"])
        with np.load(path, allow_pickle=False) as manifest:
            if int(manifest["seed"]) != self.cfg["split_seed"]:
                raise ValueError("Cached manifest seed differs: use a fresh data/cache directory")
            check_event_splits({s: manifest[f"{s}_event_indices"] for s in ("train", "validation", "test")})
            for split in splits:
                ids = manifest[f"{split}_event_indices"].copy()
                target = point_targets(manifest[f"{split}_source_ids"], torch.device("cpu")).numpy()
                self.parts[split] = {"ids": ids, "target": target,
                                     "sources": manifest[f"{split}_source_ids"].copy()}
        with np.load(raw_path, allow_pickle=False) as raw:
            # Detector coordinates and energies only, never source positions.
            self.raw_events = np.concatenate((raw["first_interaction_positions"] / 200.0,
                raw["second_interaction_positions"] / 200.0,
                raw["first_interaction_energy"][:, None] / 662.0,
                raw["second_interaction_energy"][:, None] / 662.0), axis=1).astype(np.float32)
        if not np.isfinite(self.raw_events).all():
            # Unused invalid raw events may exist; validate selected events only below.
            for p in self.parts.values():
                if not np.isfinite(self.raw_events[p["ids"]]).all():
                    raise ValueError("Nonfinite selected detector features")
        self.provenance.update({"files": {"raw_events": file_hash(raw_path), "manifest": file_hash(path)},
                                "sensitivity": "uniform approximation, independent of observed events"})
        self.provenance["cache_files"] = {name: file_hash(self.cache.path / name)
            for name in ("event_indices.npy", "cols.npy", "weights.npy", "counts.npy", "metadata.json")}

    def _fixture(self, splits):
        self.provenance["warning"] = "Software test only. Not paper data; CC rows/features are not a physical simulator."
        rng = np.random.default_rng(self.cfg["split_seed"])
        for split_index, split in enumerate(("train", "validation", "test")):
            n = 8 if split == "train" else 4
            if self.task == "rl":
                truth = np.zeros((n, 1, *self.shape), np.float32)
                for image in truth[:, 0]:
                    y, x = rng.integers(2, 7, 2); h, w = rng.integers(4, 8, 2)
                    image[y:y+h, x] = rng.uniform(.5, 1.5, h)
                    image[y:y+h, x+w-1] = rng.uniform(.5, 1.5, h)
                    image[y, x:x+w] = 1; image[y+h-1, x:x+w] = 1
                    image /= image.sum()
                psf = gaussian_psf(5, 1.0)
                op = ConvolutionOperator(psf)
                rate = self.cfg["exposure"] * (op.forward(torch.from_numpy(truth)).numpy() + self.background)
                part = {"target": truth, "counts": rng.poisson(rate).astype(np.float32)}
            else:
                sources = rng.integers(0, 49, n)
                truth = point_targets(sources, torch.device("cpu")).numpy()
                ids = np.arange(split_index * 10000, split_index * 10000 + n * 12).reshape(n, 12)
                part = {"target": truth, "ids": ids, "sources": sources,
                        "cols": rng.integers(0, 6561, (n, 12, 16)),
                        "weights": rng.uniform(.001, .01, (n, 12, 16)).astype(np.float32),
                        "events": rng.normal(size=(n, 12, 8)).astype(np.float32)}
            if split in splits:
                self.parts[split] = part
        if self.task == "rl":
            self._set_rl_operator(psf)

    def batch(self, split, ids):
        part = self.parts[split]
        target = torch.from_numpy(part["target"][ids]).to(self.device)
        if self.task == "rl":
            op, events = self.op, None
            y = torch.from_numpy(part["counts"][ids]).to(self.device) / self.cfg["exposure"]
        else:
            if self.fixture:
                op = ComptonBatchOperator(torch.from_numpy(part["cols"][ids]).to(self.device),
                                          torch.from_numpy(part["weights"][ids]).to(self.device))
                events = torch.from_numpy(part["events"][ids]).to(self.device)
            else:
                op = self.cache.operator(part["ids"][ids], self.device)
                events = torch.from_numpy(self.raw_events[part["ids"][ids]]).to(self.device)
            y = torch.ones(len(ids), part["ids"].shape[1], device=self.device)
        return {"op": op, "y": y, "target": target, "events": events,
                "background": self.background, "task": self.task}

    def batches(self, split, batch_size, seed=None):
        ids = np.arange(len(self.parts[split]["target"]))
        if seed is not None:
            np.random.default_rng(seed).shuffle(ids)
        for start in range(0, len(ids), batch_size):
            yield self.batch(split, ids[start:start+batch_size])

    def geometry(self, name, seed=20260923):
        """One held-out mixture per geometry, disjoint from all train/val events.

        Reuses test events across geometry evaluations, so those results are
        correlated. Does not claim independent acquisitions or new camera layouts.
        """
        if self.task != "compton" or self.fixture:
            raise ValueError("Source geometry mixtures require real Compton test events")
        xy = np.array([(x, y) for x in range(-15, 16, 5) for y in range(-15, 16, 5)])
        masks = {"two-points": (xy[:, 1] == 0) & (np.abs(xy[:, 0]) == 10),
                 "line": xy[:, 1] == 0,
                 "cross": (xy[:, 0] == 0) | (xy[:, 1] == 0),
                 "frame": (np.abs(xy[:, 0]) == 15) | (np.abs(xy[:, 1]) == 15)}
        if name not in masks:
            raise ValueError(name)
        sources = np.flatnonzero(masks[name]); p = self.parts["test"]
        counts = np.full(len(sources), self.cfg["bag_events"] // len(sources))
        counts[:self.cfg["bag_events"] % len(sources)] += 1
        rng = np.random.default_rng(seed); selected = []
        target = torch.zeros(1, 1, 81, 81)
        for sid, count in zip(sources, counts):
            pool = p["ids"][p["sources"] == sid].ravel()
            if len(pool) < count:
                raise ValueError(f"Insufficient held-out events for source {sid}")
            selected.append(rng.choice(pool, int(count), replace=False))
            x, y = xy[sid]; target[0, 0, (y+200)//5, (x+200)//5] = count
        ids = np.concatenate(selected)[None]
        target /= target.sum()
        return {"op": self.cache.operator(ids, self.device), "y": torch.ones(1, ids.shape[1], device=self.device),
                "target": target.to(self.device), "events": torch.from_numpy(self.raw_events[ids]).to(self.device),
                "background": 0., "task": self.task}, ids
