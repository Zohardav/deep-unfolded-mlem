# Reviewer-requested reproduction protocol

## Status and reviewer coverage

All code in `repro/` is newly written for this revision. Its defaults are
predeclared experimental choices, not recovered original hyperparameters.
`docs/EXECUTED.md` distinguishes software tests from research experiments.

| Request | Runnable support | Remaining evidence needed |
|---|---|---|
| 8004: baseline architecture/configuration and validation | DenseDeconNet and ComptonNet reference variants, legacy adaptations and U-Net; JSON configs, trial logs, curves and checkpoint metadata | Original baseline source/configs/checkpoints and submitted-data runs |
| 8004: baseline optimization | Identical splits/objective, three LR candidates, all trial validation logs | Adequate-budget multi-seed runs and validation convergence assessment |
| 8004 and 77B5: learned components/sensitivity | Full, no correction, gamma only, fixed scalars, classical/penalized MLEM | Matched and mismatched full experiments; calibrated CC sensitivity unavailable |
| 8004: progressive versus direct | Same architecture/initialization and maximum data passes | Actual optimization effort and accuracy across seeds |
| 77B5: natural images | Source-disjoint preparation, frozen-checkpoint evaluation, optional retraining | Licensed natural images and completed experiments |
| 77B5: Compton geometries | Held-out two-point, line, cross, frame mixtures | Real event data; new detector geometry/continuous-source acquisitions |
| Diffusion comparison | Protocol/limitations below | Not implemented or measured |

## Legacy reproduction architectures

All convolutions include bias. All CNN outputs use softplus followed by unit-mass
normalization. There is no dropout, batch normalization, or augmentation. Layer
weights use PyTorch module defaults unless the existing unfolded layer specifies
otherwise. Parameter counts are computed at runtime in `test_metrics.json`.

- **`dense-adapted` / `DenseDeconNet2DAdapted`:** input 1 channel; 3x3 stem
  1→32 + ReLU; three dense blocks, each with four 3x3 same-padded convolutions
  producing 8 new channels + ReLU and concatenating all previous features
  (32→40→48→56→64); each block has a 1x1 64→32 transition + ReLU;
  3x3 32→1 head. No spatial downsampling. This is a new **2D task adaptation**
  of dense deconvolution ideas, not the original 3D TensorFlow DenseDeconNet
  (which has normalization, different activations and down/up-sampling).
- **`compton-adapted` / `ComptonNetEventsAdapted`:** input `[B,E,8]` is the two
  3D detector interaction positions divided by 200 mm and two deposited
  energies divided by 662 keV. Source coordinates never enter the network.
  Shared event MLP 8→64→128, ReLU after both layers; mean over events;
  MLP 128→256→6561, ReLU after the hidden layer; reshape 81x81. This new
  permutation-invariant accepted-event adapter is **not ComptonNet-v1/v2**:
  it lacks scatterer-only/absorber-only event branches and does not reproduce
  their original layout or training protocol. No upstream code was copied.
- **`unet` / `UNetSmall`:** two 3x3+ReLU convolutions per block; encoder
  widths 16,32 with 2x2 average pooling; bottleneck width 64; nearest-neighbor
  interpolation to exact skip sizes; concatenate skips; decoder widths 32,16;
  1x1 head. Works on even and odd image sizes.
- **Unfolded models:** reuse `models.py` with K=10 independent layers,
  positive softplus alpha/beta/gamma and the 4→8→1 3x3 correction CNN;
  original per-channel RMS feature scaling and multiplicative update retained.

Image CNN inputs are the observed RL image or CC backprojection `A^T y`,
clamped nonnegative, normalized to unit mass, then multiplied by H*W (mean 1).
CC image CNNs therefore receive a physics-derived image whereas the event MLP
receives detector features. This input difference is explicit, not a controlled
architecture-only comparison. Timing includes those input transformations.

## Data, partitions and preprocessing

### RL

Pass a directory containing `train.npz`, `validation.npz`, `test.npz`.
Required arrays: `truth` and `counts`, float arrays `[N,1,H,W]`; `psf`,
nonnegative unit-sum `[1,1,K,K]` with odd K. Counts are divided by the configured
exposure (default 5000). Optional scalar `exposure` and `background` metadata
must match config. The background is in **rate units before exposure**.
The known measurement model is `counts ~ Poisson(exposure*(A truth + b))`.
Boundary handling is zero padding with exact transpose convolution and exact
`A^T 1` sensitivity. All split PSFs and shapes must agree. Nonfinite, negative,
zero-mass targets and cross-split identical target images are rejected.

The original frozen RL data were not recovered; their exact partition sizes
cannot be inferred from this code. The new generator's defaults are explicitly
512/128/128 random weighted thin frames, 32x32, 9x9 Gaussian PSF sigma=2.2,
seed 20260920, unit-mass truth, exposure 5000, zero background. This is not a
reconstruction of the manuscript's data generator. Run:

```powershell
python -m repro.prepare_rl --output data/new-rectangles
python -m repro.run --config configs/rl.json --model dense-adapted --data data/new-rectangles --output experiments/dense --device cuda
```

For nonzero background, generate with `--background 0.0001` and set the same
value in a copied JSON config. To study operator mismatch, keep the acquisition
PSF stored in NPZ unchanged and set `nominal_psf_sigma` in that config, for
example 2.64 versus an acquisition sigma of 2.2. Record both. Run all model
variants with identical data/config and predeclare mismatch conditions. No
numerical benefit of the correction under mismatch has yet been established.

### Compton

Pass the root containing
`data/compton_camera_preprocessed/compton_events_processed.npz` with original
arrays `source_positions [N,3]`, `first_interaction_positions [N,3]`,
`second_interaction_positions [N,3]`, `first_interaction_energy [N]`,
`second_interaction_energy [N]`, `incident_compton_angles [N]` (radians), and
`valid_incident_compton_angle_mask [N]`.

The original cache builder selects 49 source locations on [-15,15]^2 in 5 mm
steps at z=200 mm, valid angles, and both energies >=15 keV. Detector hits for
the analytical operator are voxelized to 5x5x1 mm; each cone has 360 sampled
rays; image plane is 81x81 at 5 mm spacing; attenuation is 0.035/mm. These
assumptions are inherited, not independently calibrated. Event MLP features
use raw detector coordinates (explicitly different from voxelized operators).

Each source requires at least 8,000 eligible nonempty events. The seeded
manifest allocates 272/56/64 **event-disjoint** bags of 1,000 events to
train/validation/test. A cached manifest with another seed/bag size or repeated
events is rejected. Source positions appear in every split: this tests new
event realizations at seen positions, **not unseen source-location generalization**.
Point targets are unit-mass Gaussians sigma=5 mm. The list-mode observation is
one per event. Sensitivity remains an explicitly uniform approximation;
the sum over observed rows is **not** substituted for detection sensitivity.
List-mode nonzero background is rejected because an independent rate model is
not available. Data files, manifest and cache files are hashed into provenance.

```powershell
python -m repro.suite --task compton --data path/to/compton-root --output experiments/compton --device cuda
```

Cache construction can be large; use a fresh root/cache when changing raw data
or reconstruction assumptions. Cache hashes record the exact used artifact;
the legacy cache does not establish a cryptographic linkage to the raw input.
No original Compton data were downloaded or synthesized as real measurements.

## Objective, optimization and selection

All new trainable models minimize the **same mean normalized-image NMSE**:
`mean(||normalize(pred)-normalize(truth)||² / max(||normalize(truth)||²,1e-8))`.
This is intentionally a new common objective, distinct from the legacy hybrid
shape/localization/Poisson loss. Absolute activity recovery is not measured.

| Setting | New full-run protocol |
|---|---|
| Optimizer | Adam; betas=(0.9,0.999), eps=1e-8, weight decay=0 |
| LR candidates | 0.001, 0.0003, 0.0001, separate fresh same-seed initializations |
| Batch | 32, final partial batch retained, deterministic epoch shuffling |
| Direct budget | 60 epochs/data passes, all eligible parameters trained together |
| Progressive budget | 4 epochs at each depth 1..10, only newest layer enabled; then 20 full-depth joint epochs |
| Optimizer reset | At each progressive stage; direct has one optimizer |
| Scheduler | ReduceLROnPlateau(validation NMSE), factor=.5, patience=5, threshold=0 (absolute), min_lr=0, eps=1e-8 |
| Early stop | 15 consecutive epochs without strict validation improvement, per stage; min_delta=0 |
| Best checkpoint | Strict minimum validation NMSE per stage; restore before next stage; final full-depth stage supplies trial checkpoint |
| Trial selection | Lowest final-stage validation NMSE across LR candidates; first candidate wins ties |
| Gradient clip | Global norm 5; nonfinite loss/gradient fails the run |
| Seeds | Matrix defaults 20260920, 20260921, 20260922; fixed split seed 20260920 |
| RNGs | Python, NumPy, PyTorch CPU/CUDA; deterministic algorithms required; cuDNN benchmark disabled |

Four-epoch sequential stages cannot trigger patience=15 stopping. Direct and
progressive runs have equal **maximum data passes**, not equal FLOPs or optimizer
state histories. Early stopping can make actual budgets unequal. Logs report
actual steps/passes/training time; do not call this a compute-matched result.
The full-depth final stage alone selects each progressive trial. Validation
scores across different depths are not mixed to choose a shallower network.
Resume is deliberately not implemented; output directories are immutable.

Test metrics are computed only after `selection.json`, the resolved config,
and `best.pt` have been saved. Test files are structurally inspected during
dataset validation, but **test errors never enter training, LR selection,
scheduling, stopping or checkpoint choice**. Do not tune this preset after
seeing its test results. For further architecture/loss search, predeclare a
larger validation-only search and retain all trials.

## Ablations

`repro.suite` runs all models below, three seeds, shared data and LR grid.
`--dry-run` prints the complete commands. `--smoke --seeds 20260920` reduces
the matrix to software checks (8/4/4 samples, 2 layers, 4 total epochs,
two LR candidates, batch 4, 3 MLEM iterations). CC fixtures contain 12 fake
events/bag and random compatible-pixel rows/features; their scores are meaningless
as reconstruction evidence.

| CLI model | Trainable components | Correction |
|---|---|---|
| unfolded | alpha, beta, gamma, CNN per layer | learned positive denominator term |
| no-correction | alpha, beta, gamma | exactly bypassed, not merely frozen |
| gamma-only | gamma only; alpha=beta approximately 1 | exactly bypassed |
| fixed | none; gamma=0.1, alpha=beta approximately 1 | bypassed |
| mlem | none; gamma=0 | no CNN; 300 RL / 100 CC iterations |
| penalized | none; gamma selected from six-value validation grid | no CNN; same iteration budgets as mlem |

At background zero, beta is mathematically inactive and should not be claimed
as an empirically supported contribution. Total parameter counts include
unused frozen CNN tensors in unfolded ablations; `trainable_parameters` gives
the optimized count. Inference bypasses those frozen CNNs.

```powershell
python -m repro.run --config configs/rl.json --model unfolded --schedule progressive --data data/new-rectangles --output experiments/progressive --device cuda
python -m repro.run --config configs/rl.json --model unfolded --schedule direct --data data/new-rectangles --output experiments/direct --device cuda
python -m repro.suite --task rl --smoke --seeds 20260920 --output experiments/smoke-rl
python -m repro.summarize experiments/smoke-rl --output experiments/smoke-summary.csv
```

## Natural-image and source-geometry generalization

Supply appropriately licensed local PNG/JPEG images. Do not select images based
on reconstruction quality. The preparation tool sorts files, shuffles by seed,
applies EXIF orientation and PIL L grayscale (gamma-encoded, not calibrated
linear radiance), takes one center crop per source, makes it unit mass, applies
the specified PSF and Poisson counts. No resize or augmentation. File hashes
and relative source paths are recorded. Exact duplicate image bytes and known
cross-split target overlaps are rejected; near-duplicate scenes still require
a manual dataset audit. Ensure evaluation source images are absent from all
training/validation sources, including external pretraining.

```powershell
# Frozen checkpoint from a full 32x32 rectangle run; NO retraining.
python -m repro.prepare_rl --images path/to/held-out-photos --test-only --output data/natural-ood
python -m repro.run --evaluate experiments/dense/best.pt --data data/natural-ood --output experiments/dense-natural-ood --device cuda
# Optional new natural-image training study: split source files BEFORE cropping.
python -m repro.prepare_rl --images path/to/photos --sizes 512 128 128 --output data/natural-splits
python -m repro.suite --task rl --data data/natural-splits --output experiments/natural-trained --device cuda
```

Evaluation reloads checkpoint settings and rejects training-setting overrides,
overlap and incompatible shapes. Real data cannot be evaluated with synthetic
smoke checkpoints. Report zero-shot and newly trained studies separately.

```powershell
python -m repro.run --evaluate experiments/compton/s20260920_compton-adapted_direct/best.pt --data path/to/compton-root --geometry cross --output experiments/cross --device cuda
```

Repeat with `two-points`, `line`, `frame`. Each constructs one reproducible
1,000-event mixture from the original **test pool only**, apportioned as evenly
as possible across selected sources. Its exact ids are saved. Truth is a
unit-mass weighted set of point pixels, not the training Gaussian labels;
this target change is intentional and must be reported. Geometry runs reuse
test events across conditions, hence are correlated and do not supply
independent uncertainty estimates. They change **source layouts**, not detector
geometry, source depth or the 49-position support. New camera layouts require
new data, operator calibration and source-held-out manifests; those experiments
are not implemented. Geometry-mode timing currently uses the first ordinary
held-out point bag and is labeled accordingly.

## Outputs, metrics and timing

Each new run saves resolved `config.json`, `environment.json` (versions/device,
git revision, dirty state and source-file hashes), `data_provenance.json`,
`selection.json`, `best.pt`, and `test_metrics.json`. Each LR trial has
`history.jsonl`, `training.json`, validation-curve PNG, final selected model and
stage checkpoints. Unfolded runs save learned scalars. Fixed/MLEM models have
no fabricated training logs. Plots show measured values and stage boundaries.

Metrics: per-sample and mean unit-mass NMSE, unit-mass pixel MSE, centroid error
in pixels (multiply CC values by 5 for mm), and population SD across test
samples. Centroid error alone cannot assess multi-source resolution. Seed
aggregation reports sample SD across seeds, not a confidence interval; one seed
is explicitly insufficient to estimate that variation. No claims of statistical
superiority should be based on smoke runs or correlated geometry mixtures.

Inference timing: batch one, eval/no-grad, 5 warmups and 20 repetitions, CUDA
synchronized immediately before/after each sample. Raw durations, mean and median
are recorded. Includes CNN input normalization/backprojection and reconstruction;
excludes disk I/O, operator/cache construction, model loading and transfers.
Measure end-to-end deployment latency separately and use idle matched hardware
for scientific comparisons. Smoke uses 1 warmup and 3 repeats.

## Optional diffusion comparison

Not implemented, not measured. A future comparison should specify the exact
licensed pretrained checkpoint and its training data, nonnegative intensity
transform, Poisson likelihood/background/operator, sampling guidance strength,
step schedule, seeds, validation-only selection, and domain suitability.
Compare at both a fixed latency budget and a reported quality budget, including
all projections, prior evaluations, preprocessing and memory usage. Report whether
external natural-image pretraining overlaps test sources. A generic denoising
diffusion model is not by itself a valid Poisson inverse-problem baseline.

## Reference architecture baselines

See [DenseDeconNet and ComptonNet implementations](REFERENCE_BASELINES.md)
for the independently written reference variants and runnable commands.
The existing `repro.suite` experiment matrix is unchanged; train these variants
separately with `repro.run` to preserve comparability with prior suite outputs.

## References and attribution boundary

- Guo et al., [Rapid image deconvolution and multiview fusion for optical microscopy](https://doi.org/10.1038/s41587-020-0560-x).
  [Authors' 3D TensorFlow implementation](https://github.com/eguomin/regDeconProject/tree/3ca800fce083f2e936105f8334bf5ecc6ee8438b/DeepLearning)
  was inspected for provenance; it is not the missing ICASSP experiment code.
- Sato, Tanaka and Kataoka, [ComptonNet: A direct reconstruction model for Compton camera](https://doi.org/10.1063/5.0213950).
  The original implementation/configuration used for the submitted comparison
  was not recovered. The new event MLP must be cited as an adaptation, not used
  to assert that the published ComptonNet has been faithfully reproduced.
