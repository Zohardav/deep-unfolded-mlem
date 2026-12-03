"""Train/select on validation only; evaluate a frozen checkpoint separately."""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from models import DeepUnfoldedMLEM, conventional_reconstruct, nmse, normalize_image
from repro.data import Dataset, file_hash
from repro.networks import make_model, predict

DEFAULT = dict(task="rl", seed=20260920, split_seed=20260920, layers=10,
               gamma_init=.1, correction_init=.001, exposure=5000., background=0.,
               nominal_psf_sigma=None, bag_events=1000, mu_t_per_mm=.035,
               batch=32, epochs=60, seq_epochs=4, joint_epochs=20,
               lr_grid=[.001, .0003, .0001], gamma_grid=[.001, .01, .1, 1., 10., 100.],
               iterations=300, scheduler_factor=.5, scheduler_patience=5,
               early_stopping_patience=15, min_delta=0., clip_norm=5.,
               timing_warmup=5, timing_repetitions=20, threads=2)
NAMES = ["dense-reference", "compton-reference", "dense-adapted", "compton-adapted", "unet", "unfolded", "no-correction", "gamma-only", "fixed", "mlem", "penalized"]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def seed_all(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def environment(device):
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    files = list((root / "repro").glob("*.py")) + [root / "models.py", root / "data_and_operators.py"]
    return {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
            "platform": platform.platform(), "cpu": platform.processor(), "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "threads": torch.get_num_threads(), "git_commit": commit, "git_dirty": dirty,
            "source_sha256": {str(p.relative_to(root)): file_hash(p) for p in files},
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def stages(cfg, schedule, unfolded):
    if schedule == "direct":
        return [("joint", cfg["layers"], cfg["epochs"])]
    if not unfolded:
        raise ValueError("Progressive training applies only to unfolded models")
    if cfg["layers"] * cfg["seq_epochs"] + cfg["joint_epochs"] != cfg["epochs"]:
        raise ValueError("Progressive and direct maximum data-pass budgets must match")
    return [("seq", k, cfg["seq_epochs"]) for k in range(1, cfg["layers"]+1)] + [("joint", cfg["layers"], cfg["joint_epochs"])]


def epoch(model, name, data, split, cfg, depth, shuffle_seed=None, optimizer=None):
    model.train(optimizer is not None); total, n, steps = 0., 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in data.batches(split, cfg["batch"], shuffle_seed):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pred = predict(model, name, batch, depth)
            loss = nmse(pred, batch["target"]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss; experiment aborted without selecting a checkpoint")
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["clip_norm"], error_if_nonfinite=True)
                optimizer.step(); steps += 1
            total += float(loss.detach()) * len(batch["target"]); n += len(batch["target"])
    return total / n, steps


def train_trial(name, cfg, data, schedule, lr, out):
    # Every LR candidate starts from the same initialization and shuffle sequence.
    seed_all(cfg["seed"], cfg["threads"])
    model = make_model(name, cfg, data.shape).to(data.device)
    enabled = {key for key, p in model.named_parameters() if p.requires_grad}
    history, steps, passes, final_best = [], 0, 0, None
    stage_plan = stages(cfg, schedule, isinstance(model, DeepUnfoldedMLEM))
    start = time.perf_counter()
    if not enabled:
        score, _ = epoch(model, name, data, "validation", cfg, cfg["layers"])
        return model, score, {"history": [], "optimizer_steps": 0, "data_passes": 0, "training_seconds": 0., "best_epoch": None}
    for stage_index, (kind, depth, budget) in enumerate(stage_plan):
        for key, p in model.named_parameters():
            active = key in enabled
            if isinstance(model, DeepUnfoldedMLEM):
                index = int(key.split(".")[1])
                active &= index == depth-1 if kind == "seq" else index < depth
            p.requires_grad_(active)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr,
                                     betas=(.9, .999), eps=1e-8, weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=cfg["scheduler_factor"],
            patience=cfg["scheduler_patience"], threshold=0., threshold_mode="abs", min_lr=0., eps=1e-8)
        best, stale, best_state, best_epoch = float("inf"), 0, None, None
        for e in range(1, budget+1):
            used_lr = optimizer.param_groups[0]["lr"]
            train_loss, updates = epoch(model, name, data, "train", cfg, depth, cfg["seed"] + passes, optimizer)
            val_loss, _ = epoch(model, name, data, "validation", cfg, depth)
            passes += 1; steps += updates
            scheduler.step(val_loss)
            row = dict(stage=stage_index+1, kind=kind, depth=depth, epoch=e, global_epoch=passes,
                       lr=used_lr, next_lr=optimizer.param_groups[0]["lr"], train_nmse=train_loss,
                       validation_nmse=val_loss, optimizer_steps=steps)
            history.append(row)
            with (out / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            if val_loss < best - cfg["min_delta"]:
                best, stale, best_epoch = val_loss, 0, passes
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= cfg["early_stopping_patience"]:
                break
        model.load_state_dict(best_state)
        # Stage-local checkpoints are explicitly not candidates across depths.
        torch.save({"model": model.state_dict(), "depth": depth, "validation_nmse": best,
                    "best_epoch": best_epoch}, out / f"stage_{stage_index+1:02d}.pt")
        final_best = best
    metadata = {"history": history, "optimizer_steps": steps, "data_passes": passes,
                "training_seconds": time.perf_counter()-start, "best_epoch": best_epoch,
                "stage_plan": stage_plan}
    return model, final_best, metadata


def forward(model, name, batch, cfg):
    if name in ("mlem", "penalized"):
        return conventional_reconstruct(batch["op"], batch["y"], batch["target"].shape[-2:], cfg["iterations"],
                                        cfg["selected_gamma"], b=batch["background"], keep_trajectory=False)[-1]
    return predict(model, name, batch, cfg["layers"])


@torch.no_grad()
def evaluate_batches(model, name, batches, cfg):
    if model is not None:
        model.eval()
    rows = []
    for batch in batches:
        pred = forward(model, name, batch, cfg)
        if not torch.isfinite(pred).all() or (pred < 0).any() or (pred.flatten(1).sum(1) <= 0).any():
            raise RuntimeError("Invalid reconstruction")
        p, t = normalize_image(pred), normalize_image(batch["target"])
        mse = (p-t).square().mean((1, 2, 3))
        yy, xx = torch.meshgrid(torch.arange(p.shape[-2], device=p.device), torch.arange(p.shape[-1], device=p.device), indexing="ij")
        distance = (((p-t)[:, 0]*xx).sum((1, 2)).square() + ((p-t)[:, 0]*yy).sum((1, 2)).square()).sqrt()
        for n, m, d in zip(nmse(p, t).tolist(), mse.tolist(), distance.tolist()):
            rows.append({"nmse": n, "unit_mass_mse": m, "centroid_error_pixels": d})
    return {"n": len(rows), "per_sample": rows,
            "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
            "std_population": {k: float(np.std([r[k] for r in rows])) for k in rows[0]}}


@torch.no_grad()
def timing(model, name, data, cfg):
    # Includes input normalization and (for image CNNs) backprojection, excludes
    # disk IO, sparse-operator construction and host/device transfer, batch one.
    batch = data.batch("test", np.array([0]))
    if model is not None:
        model.eval()
    def sync():
        if data.device.type == "cuda":
            torch.cuda.synchronize(data.device)
    for _ in range(cfg["timing_warmup"]):
        forward(model, name, batch, cfg)
    sync(); values = []
    for _ in range(cfg["timing_repetitions"]):
        sync(); start = time.perf_counter()
        forward(model, name, batch, cfg); sync()
        values.append(time.perf_counter()-start)
    return {"batch_size": 1, "warmup": cfg["timing_warmup"], "seconds": values,
            "median_seconds": float(np.median(values)), "mean_seconds": float(np.mean(values)),
            "scope": "resident tensors/operator; includes normalization/backprojection, excludes IO/operator setup/transfers"}


def save_curves(history, out, *, fixture=False):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for key in ("train_nmse", "validation_nmse"):
        ax.plot([r["global_epoch"] for r in history], [r[key] for r in history], label=key)
    for prev, row in zip(history, history[1:]):
        if prev["stage"] != row["stage"]:
            ax.axvline(row["global_epoch"]-.5, color="gray", alpha=.4)
    ax.set(xlabel="Data passes (stage boundaries marked)", ylabel="Mean unit-mass NMSE",
           title="Synthetic software smoke test (not paper results)" if fixture else "New reproduction (not submitted experiment)")
    ax.legend(); fig.savefig(out / "validation_curve.png", dpi=140); plt.close(fig)


def check_ood(train_provenance, data):
    if data.task == "rl":
        old = train_provenance.get("truth_hashes", {})
        used = set(old.get("train", []) + old.get("validation", []))
        if used.intersection(data.provenance["truth_hashes"]["test"]):
            raise ValueError("Evaluation images overlap training/validation targets")
        sources = train_provenance.get("source_files", {})
        used_sources = {e["sha256"] for split in ("train", "validation") for e in sources.get(split, [])}
        new_sources = {e["sha256"] for e in data.provenance.get("source_files", {}).get("test", [])}
        if used_sources.intersection(new_sources):
            raise ValueError("Evaluation source images overlap training/validation")
    elif (data.provenance.get("files") != train_provenance.get("files")
          or data.provenance.get("cache_files") != train_provenance.get("cache_files")):
        raise ValueError("Compton external acquisitions need an explicit event identity audit; use the original held-out pool")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--task", choices=["rl", "compton"])
    p.add_argument("--model", choices=NAMES, default="unfolded")
    p.add_argument("--schedule", choices=["direct", "progressive"], default="direct")
    p.add_argument("--data", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluate", type=Path, help="Trusted checkpoint created by this runner; no training or selection")
    p.add_argument("--geometry", choices=["two-points", "line", "cross", "frame"])
    args = p.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Use a new output directory; overwriting experiment evidence is disabled")
    cfg = copy.deepcopy(DEFAULT)
    if args.config:
        extra = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if set(extra)-set(cfg):
            raise ValueError(f"Unknown config keys: {set(extra)-set(cfg)}")
        cfg.update(extra)
    if args.task:
        cfg["task"] = args.task
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.smoke:
        cfg.update(layers=2, epochs=4, seq_epochs=1, joint_epochs=2, batch=4,
                   lr_grid=[.001, .0003], iterations=3, timing_warmup=1, timing_repetitions=3)
    state = None
    if args.evaluate:
        state = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        if args.config or args.task or args.seed is not None:
            raise ValueError("Evaluation uses checkpoint config; do not override training settings")
        cfg = state["config"]; args.model = state["model_name"]
        if bool(args.smoke) != bool(state["fixture"]):
            raise ValueError("Synthetic checkpoints must stay in --smoke mode")
    if args.geometry and (not args.evaluate or cfg["task"] != "compton" or args.smoke):
        raise ValueError("Geometry is evaluation-only with a real-data Compton checkpoint")
    if args.model in ("compton-adapted", "compton-reference") and cfg["task"] != "compton":
        raise ValueError(f"{args.model} requires detector-event features (--task compton)")
    positive = ("layers", "batch", "epochs", "seq_epochs", "joint_epochs", "exposure", "bag_events",
                "iterations", "early_stopping_patience", "timing_repetitions", "threads", "gamma_init", "correction_init")
    if any(cfg[k] <= 0 for k in positive) or cfg["background"] < 0 or not cfg["lr_grid"] or any(lr <= 0 for lr in cfg["lr_grid"]):
        raise ValueError("Invalid positive parameter/grid or negative background")
    seed_all(cfg["seed"], cfg["threads"])
    device = torch.device(args.device)
    data = Dataset(cfg, args.data, device, fixture=args.smoke, test_only=state is not None)
    if state and tuple(state["shape"]) != data.shape:
        raise ValueError("Evaluation shape must match training; crop natural images to the training shape")
    args.output.mkdir(parents=True)
    write_json(args.output / "environment.json", environment(device))
    write_json(args.output / "data_provenance.json", data.provenance)
    name = args.model
    if state:
        check_ood(state["data_provenance"], data)
        model = None if name in ("mlem", "penalized") else make_model(name, cfg, data.shape).to(device)
        if model is not None:
            model.load_state_dict(state["model"])
        selection = {"source_checkpoint_sha256": file_hash(args.evaluate), "selection": "none; frozen checkpoint evaluation"}
    elif name in ("mlem", "penalized"):
        model, trials = None, []
        for gamma in ([0.] if name == "mlem" else cfg["gamma_grid"]):
            cfg["selected_gamma"] = gamma
            metric = evaluate_batches(None, name, data.batches("validation", cfg["batch"]), cfg)
            trials.append({"gamma": gamma, "validation_nmse": metric["mean"]["nmse"]})
        best = min(trials, key=lambda r: r["validation_nmse"])
        cfg["selected_gamma"] = best["gamma"]
        selection = {"trials": trials, "selected": best, "selection": "validation NMSE only"}
    else:
        trials = []
        for index, lr in enumerate(cfg["lr_grid"] if name != "fixed" else [cfg["lr_grid"][0]]):
            out = args.output / f"trial_{index:02d}"; out.mkdir()
            candidate, score, details = train_trial(name, cfg, data, args.schedule, lr, out)
            torch.save(candidate.state_dict(), out / "model.pt")
            save_curves(details["history"], out, fixture=args.smoke)
            write_json(out / "training.json", details)
            trials.append({"trial": index, "lr": lr, "validation_nmse": score,
                           "optimizer_steps": details["optimizer_steps"], "data_passes": details["data_passes"],
                           "training_seconds": details["training_seconds"], "best_epoch": details["best_epoch"]})
        best = min(trials, key=lambda r: r["validation_nmse"])
        model = make_model(name, cfg, data.shape).to(device)
        model.load_state_dict(torch.load(args.output / f"trial_{best['trial']:02d}" / "model.pt", weights_only=True, map_location=device))
        selection = {"trials": trials, "selected": best, "selection": "validation NMSE only; first minimum wins ties",
                     "schedule": args.schedule}
    # Freeze selection on disk BEFORE accessing held-out test metrics.
    write_json(args.output / "selection.json", selection)
    write_json(args.output / "config.json", cfg)
    if not state:
        torch.save({"model": model.state_dict() if model is not None else None, "config": cfg,
                    "model_name": name, "shape": data.shape, "fixture": args.smoke,
                    "data_provenance": data.provenance, "selection": selection}, args.output / "best.pt")
    if args.geometry:
        batch, event_ids = data.geometry(args.geometry)
        np.save(args.output / "geometry_event_ids.npy", event_ids)
        metric = evaluate_batches(model, name, [batch], cfg)
    else:
        metric = evaluate_batches(model, name, data.batches("test", cfg["batch"]), cfg)
    report = {"status": "synthetic_smoke_only" if args.smoke else "new_reproduction_not_submitted_experiment",
              "model": name, "geometry": args.geometry, "metrics": metric,
              "parameters": sum(p.numel() for p in model.parameters()) if model is not None else 0,
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad) if model is not None else 0,
              "timing": timing(model, name, data, cfg),
              "timing_dataset": "first ordinary test sample (not geometry mixture)"}
    if isinstance(model, DeepUnfoldedMLEM):
        write_json(args.output / "learned_parameters.json", model.learned_parameters())
    write_json(args.output / "test_metrics.json", report)
    print(json.dumps({"output": str(args.output), "status": report["status"], "test_mean_nmse": metric["mean"]["nmse"]}))


if __name__ == "__main__":
    main()
