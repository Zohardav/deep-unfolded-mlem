"""New plotting helpers to repair the legacy runner's missing import.

These are not recovered publication plotting code; titles make no outcome claims.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _images(path, images, titles, title):
    fig, axes = plt.subplots(1, len(images), figsize=(3*len(images), 3.5), layout="constrained")
    for ax, im, label in zip(axes, images, titles):
        q = np.asarray(im); q = q / max(float(q.sum()), 1e-8)
        ax.imshow(q, cmap="magma"); ax.set_title(label); ax.axis("off")
    fig.suptitle(title); fig.savefig(path, dpi=150); plt.close(fig)


def figure1(path, target, observed, classical, penalized, unfolded, gamma, sample):
    _images(path, [target, observed, classical, penalized, unfolded],
            ["Target", "Observed", "MLEM", f"Penalized gamma={gamma:g}", "Unfolded"],
            f"Compact reproduction: RL sample {sample}; per-panel color scaling")


def figure3(path, target, recons, gamma, sample):
    _images(path, [target, *recons], ["Target", "MLEM 10", "MLEM 100", "Penalized 10", "Penalized 100", "Unfolded 10"],
            f"Compact reproduction: CC sample {sample}, gamma={gamma:g}; per-panel color scaling")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for q, label in zip([target, *recons], ["Target", "MLEM 10", "MLEM 100", "Penalized 10", "Penalized 100", "Unfolded 10"]):
        q = np.asarray(q); q = q / max(float(q.sum()), 1e-8)
        ax.plot(q[q.shape[0]//2], label=label)
    ax.set(xlabel="Pixel column", ylabel="Unit-mass central-row intensity"); ax.legend()
    fig.savefig(Path(path).with_name(Path(path).stem + "_profiles.png"), dpi=150); plt.close(fig)


def nmse_figure(path, curves, iterations, title):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, curve in curves.items():
        mean, std = np.asarray(curve["mean"]), np.asarray(curve["std"])
        x = np.arange(1, len(mean)+1)
        ax.plot(x, mean, label=name); ax.fill_between(x, np.maximum(mean-std, 0), mean+std, alpha=.15)
    ax.set(xlabel="Iteration / unfolded layer", ylabel="Mean NMSE ± sample SD", title=title, xlim=(1, iterations))
    ax.legend(); fig.savefig(path, dpi=150); plt.close(fig)


def runtime_tables(output, timing):
    Path(output, "runtime_table.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
