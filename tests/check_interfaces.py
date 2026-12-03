"""Optional end-to-end CLI checks using generated data, never natural/real data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "software_interface_tests_only", "commands": []}
    def call(args, expected=0):
        completed = subprocess.run([sys.executable, *args], text=True, capture_output=True)
        report["commands"].append({"argv": args, "exit_code": completed.returncode,
                                   "stdout": completed.stdout, "stderr": completed.stderr})
        (root / "interface_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if (completed.returncode == 0) != (expected == 0):
            raise RuntimeError(completed.stdout + completed.stderr)
    data, run = root / "rectangles", root / "trained"
    call(["-m", "repro.prepare_rl", "--output", str(data), "--sizes", "8", "4", "4", "--background", "0.0001"])
    cfg = root / "short_config.json"
    cfg.write_text(json.dumps(dict(layers=2, epochs=4, seq_epochs=1, joint_epochs=2, batch=4,
        lr_grid=[.001], background=.0001, nominal_psf_sigma=2.64, timing_repetitions=3, timing_warmup=1)))
    call(["-m", "repro.run", "--config", str(cfg), "--model", "unfolded", "--schedule", "progressive",
          "--data", str(data), "--output", str(run)])
    call(["-m", "repro.run", "--evaluate", str(run / "best.pt"), "--data", str(data), "--output", str(root / "reload")])
    a = json.loads((run / "test_metrics.json").read_text())["metrics"]
    b = json.loads((root / "reload/test_metrics.json").read_text())["metrics"]
    if a != b:
        raise AssertionError("Reload changed test metrics")
    # Synthetic grayscale files exercise the image adapter, NOT natural-image generalization.
    images = root / "generated_pngs"; images.mkdir()
    rng = np.random.default_rng(123)
    for i in range(3):
        Image.fromarray(rng.integers(1, 255, (40, 48), dtype=np.uint8)).save(images / f"test_{i}.png")
    ood = root / "image_adapter"
    call(["-m", "repro.prepare_rl", "--images", str(images), "--test-only", "--background", "0.0001", "--output", str(ood)])
    call(["-m", "repro.run", "--evaluate", str(run / "best.pt"), "--data", str(ood), "--output", str(root / "ood_evaluation")])
    call(["-m", "repro.run", "--smoke", "--output", str(run)], expected=1)
    # Evaluate training truths masquerading as test data: must reject leakage.
    leakage = root / "leakage"; leakage.mkdir()
    (leakage / "test.npz").write_bytes((data / "train.npz").read_bytes())
    call(["-m", "repro.run", "--evaluate", str(run / "best.pt"), "--data", str(leakage), "--output", str(root / "leakage_output")], expected=1)
    call(["run_all.py", "--help"])
    report["checkpoint_metrics_equal"] = True
    report["passed"] = True
    (root / "interface_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Interface checks passed; generated images are not natural-image evidence.")


if __name__ == "__main__":
    main()
