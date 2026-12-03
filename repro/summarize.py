"""Aggregate completed runs without using test results to select models/seeds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    groups = defaultdict(list)
    for path in sorted(a.root.glob("*/test_metrics.json")):
        result = json.loads(path.read_text()); run = path.parent
        cfg = json.loads((run / "config.json").read_text())
        selection = json.loads((run / "selection.json").read_text())
        provenance = json.loads((run / "data_provenance.json").read_text())
        # Never combine different tasks, data, training budgets, or OOD geometry.
        data_key = json.dumps(provenance, sort_keys=True)
        budget = tuple(cfg[k] for k in ("layers", "epochs", "iterations", "background", "nominal_psf_sigma"))
        key = (cfg["task"], result["model"], selection.get("schedule", "none"), result["status"],
               result["geometry"], data_key, budget)
        groups[key].append((cfg["seed"], result["metrics"]["mean"]["nmse"], result["timing"]["median_seconds"]))
    if not groups:
        raise ValueError("No completed runs found")
    if a.output.exists():
        raise FileExistsError("Refusing to replace an existing summary")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "model", "schedule", "status", "geometry", "seeds", "n_runs", "mean_test_nmse", "sample_sd_across_seeds", "mean_median_seconds"])
        for key, values in groups.items():
            seeds, scores, seconds = zip(*values)
            if len(set(seeds)) != len(seeds):
                raise ValueError("Duplicate seed in a comparison group; do not double-count runs")
            writer.writerow([*key[:5], ";".join(map(str, seeds)), len(values), np.mean(scores),
                             np.std(scores, ddof=1) if len(values)>1 else "not estimated (one seed)", np.mean(seconds)])


if __name__ == "__main__":
    main()
