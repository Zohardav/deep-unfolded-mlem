# Deep-unfolded penalized MLEM

Code accompanying the ICASSP work on Poisson reconstruction. The original public
source was a **compact reproduction**, not a verified archive of the submitted
experiments. The reviewer additions are **new experiments**, not recovered
DenseDeconNet/ComptonNet results. No paper-level performance claim is made here.

## Start here

- [Reproducibility protocol and commands](docs/REPRODUCIBILITY.md): architectures,
  data, training, validation selection, ablations, generalization, metrics, timing.
- [Provenance and discrepancy audit](docs/PROVENANCE.md): original commits,
  historical evidence, unresolved paper/code differences and limitations.
- [Executed checks](docs/EXECUTED.md): what was actually run and measured.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m repro.run --smoke --model dense-adapted --output experiments/smoke-dense
python -m repro.run --smoke --task compton --model compton-adapted --output experiments/smoke-compton
```

The smoke commands need no downloaded data. Compton smoke data are artificial
operator/feature fixtures, **not a Compton simulator**. Use new output directories
for every run; existing experiment evidence is never overwritten.

## New reproducible experiments

```powershell
# New synthetic RL dataset (not the original manuscript dataset).
python -m repro.prepare_rl --output data/new-rectangles
# Full predeclared LR search and three-seed experiment matrix.
python -m repro.suite --task rl --data data/new-rectangles --output experiments/rl --device cuda
python -m repro.summarize experiments/rl --output experiments/rl-summary.csv
```

`dense-adapted` is a new 2D densely connected CNN inspired by DenseDeconNet;
`compton-adapted` is a new accepted-event MLP adaptation inspired by direct
Compton reconstruction. **Neither is an exact implementation of the named
published model or the submitted baseline.** A small U-Net is also included.

The original `run_all.py` remains available, requires external frozen datasets,
and has its own older training objective/schedule. The missing `plotting.py` has
been replaced with new plotting helpers. Legacy rectangle evaluation now uses
test events only; legacy execution no longer overwrites this README with
hard-coded outcome claims. See the audit before using legacy results.
