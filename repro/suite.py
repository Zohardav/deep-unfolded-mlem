"""Explicit experiment matrix; every job writes to a distinct directory."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["rl", "compton"], required=True)
    p.add_argument("--data", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[20260920, 20260921, 20260922])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    jobs = [(m, "direct") for m in ("dense-adapted", "unet", "unfolded", "no-correction", "gamma-only", "fixed", "mlem", "penalized")]
    if args.task == "compton":
        jobs.insert(1, ("compton-adapted", "direct"))
    jobs.append(("unfolded", "progressive"))
    for seed in args.seeds:
        for model, schedule in jobs:
            cmd = [sys.executable, "-m", "repro.run", "--config", f"configs/{args.task}.json", "--model", model,
                   "--schedule", schedule, "--data", str(args.data), "--output", str(args.output / f"s{seed}_{model}_{schedule}"),
                   "--device", args.device, "--seed", str(seed)]
            if args.smoke:
                cmd.append("--smoke")
            print(subprocess.list2cmdline(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
