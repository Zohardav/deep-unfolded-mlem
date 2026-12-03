# Executed checks — 2026-12-03

These are **software tests, not the submitted experiments or full-budget
scientific comparisons**. No recovered historical number was presented as a
new measurement. Full original-data training, real natural-image generalization,
real Compton geometries and diffusion experiments remain unrun.

## Local environment

Windows 11, Python 3.13.5 (Anaconda), PyTorch 2.13.0+cu130, NumPy 2.3.3.
CPU runs used two PyTorch threads. CUDA checks used an NVIDIA GeForce RTX 5060
Laptop GPU. Exact environment, resolved config, source-file hashes, data hashes,
validation selection and raw timings are archived per run in
[`evidence/2026-12-03/smoke_runs.jsonl`](evidence/2026-12-03/smoke_runs.jsonl).

Testing occurred in the uncommitted working branch based on `599765e...`;
`git_dirty=true` is recorded. Source hashes identify each execution snapshot.
Later changes to provenance safeguards and plot labels do not retroactively
change those hashes. The two displayed curves were regenerated from the logged
numeric histories solely to give them an explicit standalone smoke-test title.

## Automated checks

Final local result: **16 tests passed** (3.687 seconds of unittest test time).

```powershell
python -m unittest discover -s tests -v
python -m compileall -q models.py data_and_operators.py run_all.py plotting.py repro tests
git diff --check
```

Coverage includes adjoint identity and boundary sensitivity, odd-sized CNN
outputs and gradients, event permutation invariance, exact correction bypass,
frozen-parameter updates, fixed-model/penalized-update equivalence, equal maximum
data-pass budgets, event overlap rejection, manifest reuse validation, OOD
target overlap rejection, cache identity protection, test-data exclusion from
training, best-checkpoint restoration, deterministic repeated training,
nonzero-background beta gradients, held-out geometry construction and CC
forward/backward paths. A geometry test's initial 1e-7 mass-sum tolerance was
too strict for float32 (observed error 1.19e-7); it was changed to 1e-6 precision.

## CPU experiment matrix (actually executed)

```powershell
python -m repro.suite --task rl --smoke --seeds 20260920 --output work/smoke-rl
python -m repro.suite --task compton --smoke --seeds 20260920 --output work/smoke-compton
python -m repro.summarize work/smoke-rl --output work/rl-summary.csv
python -m repro.summarize work/smoke-compton --output work/compton-summary.csv
```

All 9 RL jobs and 10 Compton jobs completed. They use only 8 training, 4
validation and 4 test examples, two unfolded layers, four maximum data passes,
two LR candidates (.001,.0003) and three conventional iterations. Each
trainable candidate logs real train/validation NMSE. Fixed and conventional
models correctly have no training history. CPU summaries:

- [RL measured smoke metrics/timing](evidence/2026-12-03/rl-summary.csv)
- [Compton measured smoke metrics/timing](evidence/2026-12-03/compton-summary.csv)

Representative values (not accuracy benchmarks):

| Software fixture | Mean test NMSE | Median CPU inference seconds |
|---|---:|---:|
| RL dense-adapted | 0.819798 | 0.001828 |
| RL U-Net | 0.863886 | 0.001393 |
| RL unfolded direct | 0.521938 | 0.002018 |
| RL unfolded progressive | 0.521947 | 0.002364 |
| Compton event-adapted | 0.997144 | 0.0006765 |

These numbers establish that the pipeline executes and records measurements.
They do **not** establish convergence, baseline competitiveness, sensitivity
benefit, or a progressive-training benefit. Compton fixtures have random rows
and detector features and are not physically simulated acquisitions.
Some checks ran concurrently, warmup/repetition counts are tiny, and timing
noise is substantial. Do not infer speed rankings from these smoke durations.

![RL dense-adapted measured smoke history](evidence/2026-12-03/rl_dense_smoke_curve.png)

![Compton event-adapted measured smoke history](evidence/2026-12-03/compton_event_smoke_curve.png)

## CUDA and checkpoint reload checks

```powershell
python -m repro.run --task compton --model compton-adapted --smoke --device cuda --output work/smoke-compton-cuda
python -m repro.run --smoke --config configs/compton.json --model unfolded --device cuda --output work/smoke-unfolded-cuda-preset
python -m repro.run --smoke --evaluate work/smoke-rl/s20260920_dense-adapted_direct/best.pt --output work/reload-dense
```

Both CUDA training/validation/evaluation paths completed with strict deterministic
algorithms enabled. CPU/GPU floating-point results are not asserted bit-identical.
The RL checkpoint reload reproduced the full per-test-example metrics exactly
(mean NMSE 0.8197979927062988). The event-adapted CUDA command used generic
defaults plus `--task compton`; its resolved config is archived. Differences
in unused unfolded-model parameters do not affect that event MLP.

## File-based interfaces

```powershell
python tests/check_interfaces.py work/interfaces
```

Passed: generated 8/4/4 external NPZ data, nonzero background, nominal/acquisition
PSF mismatch (2.64/2.2), short progressive training, frozen-checkpoint reload
with identical metrics, PNG ingestion/center-crop preparation, frozen evaluation,
rejection of output overwrite, and rejection of training targets reused as test
targets. `run_all.py --help` succeeds with the restored plotting module.
The input PNGs were generated noise fixtures: **this did not test actual
natural-image generalization**. See the captured
[interface report](evidence/2026-12-03/interface_report.json); local absolute
workspace paths in tracebacks were normalized. Expected failure cases retain
nonzero exit codes and are marked as passed rejection checks by the driver.

## Not executed

- Full 60-epoch, three-seed experiments on original RL or Compton datasets.
- Original DenseDeconNet/ComptonNet experiments, or authors' 3D TensorFlow code.
- Real Compton cache construction and held-out geometry accuracy measurements.
  Geometry construction has a synthetic unit test only.
- Licensed natural-photo evaluation or retraining.
- Diffusion comparison, calibrated sensitivity study or new camera geometry.
- Full legacy `run_all.py`, because its frozen datasets are absent.

The GitHub Actions workflow adds CPU smoke checks for future changes. Its
execution status is separate from these local observations and must be checked
on the PR; this file does not claim a CI run succeeded.

## Reference baseline checks

Verified on CPU with Python 3.12 and PyTorch 2.15.0+cpu: the 23-test unit suite,
both reference CLI training smoke commands, and frozen-checkpoint evaluation for
each resulting checkpoint. The reloaded checkpoints reproduced their smoke
test metrics. This checks that training, validation selection, and evaluation
run end to end; it is not a benchmark or a substitute for the original results.
