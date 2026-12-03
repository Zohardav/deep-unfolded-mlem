# Provenance and discrepancies

Audit date: 2026-12-03. This document distinguishes verified public source,
recovered historical artifacts, secondary descriptions, and newly written code.
It does not certify the submitted manuscript's experiments.

## Sources inspected before implementation

1. Target repository at `599765e8afaaadefd18dc413b11c18544e3283f4` (main).
   All fetched branches and reachable history were inspected. Three reachable
   commits: initial `a06c255cfc4bf7ecde29a32fe94ab0766f25b6a2`, source publication
   `7b5a2782aded155f4b498776ac24f063a1a31bf6`, merge `599765e...`. Source publication
   adds `data_and_operators.py`, `models.py`, `run_all.py`, `requirements.txt`.
   No DenseDeconNet/ComptonNet, frozen data, baseline configuration, checkpoints
   or numerical training logs were present in that history. Remote source
   branch `codex/code-only-source` was also fetched.
2. [Related Poisson playground](https://github.com/Zohardav/Deep-Unrolled-Poisson-EM-Algorithm)
   at `4867e9ee0dedffdd86e4e010653a4d61f744f852`, including reachable history.
   Its notebook contains other unfolded-model configurations and saved output,
   but searches found no DenseDeconNet or ComptonNet implementation. Those
   settings/logs cannot be assigned to the missing submitted baselines.
3. [GroupedCC](https://github.com/Zohardav/GroupedCC) at
   `dd00e1e506975e49ed30a6c2dce146a2e65bb6bf`, including reachable history.
   No matches for DenseDeconNet/ComptonNet; notebooks and two event files do not
   supply the required 49-source frozen experiment dataset.
4. Connected research Drive: searched MLEM, DenseDeconNet, ComptonNet,
   DEEP-UNFOLDED and ICASSP. Inspected `Unfoled_MLEM_CC`, its
   `RL thin rectangle - direct CNN comparison` subfolder and `DDN mismatch
   comparisons`. Found figures and CSV tables, but no model source, saved
   checkpoints, machine-readable per-epoch baseline logs or training configs
   in those inspected folders. This is a bounded search, not proof that
   original artifacts do not exist elsewhere.
5. The referenced reviewer-response conversation was read. Its returned
   attachment list was empty, and no manuscript PDF or raw reviewer reports
   were recovered from it. Its earlier descriptions are **secondary evidence**,
   not proof of manuscript text or submitted experiment identity.
6. DenseDeconNet authors' public source was inspected at
   [`eguomin/regDeconProject@3ca800f`](https://github.com/eguomin/regDeconProject/tree/3ca800fce083f2e936105f8334bf5ecc6ee8438b/DeepLearning).
   `Single_Input_DL.py` and `Dual_Input_DL.py` implement 3D TensorFlow networks;
   their microscopy configuration is not the user's ICASSP configuration.
   No third-party source was vendored or executed. ComptonNet's publisher
   page/full implementation could not be retrieved; no fidelity claim is made.

## Historical evidence recovered (not rerun)

`historical/comparison_table.csv` preserves the fetched text of a 531-byte Drive
file named `comparison_table.csv`, modified 2026-09-21 11:35:08 UTC, within the
direct-CNN comparison folder. Original Drive file id:
`1OJuyaiwZWy8DBqkGRYjxYsJF_Mo2rrFn`. Line endings are normalized to LF in this
archive; this is not an assertion of original-byte identity.

The table contains four methods and 64 test scenes, including a row labeled
**Direct CNN (one pass)**. Its numerical values are historical reported values,
not measurements made for this PR. It does not identify an architecture,
optimizer, split hashes, checkpoint, seed or training budget. Therefore it
cannot substantiate DenseDeconNet training or be relabeled DenseDeconNet.

A file named `training_validation_nmse.png` was located by metadata in that
folder (id `1bZeu03McK0NYCq6CltHDI6BP0TX3ixMA`, modified 2026-09-21).
It was not digitized; its numerical curve and model identity were not verified.
The mismatch folder's `combined_summary.csv` was read (id
`1rA2B-nLXNm7ZDzG0B_PbF8gR_Sc57HbJ`); it contains mixed studies/methods and
test-best-iteration columns. It was not used to choose new hyperparameters or
to claim recovered validation history. Historical figures remain separate
from the new runner's generated figures.

## Paper-versus-code discrepancy register

The manuscript-side entries below are reported by the earlier conversation;
the manuscript itself was **not available for independent verification**.
They must be checked against the actual submitted PDF before rebuttal use.

| Topic | Reported manuscript | Verified original public code | Treatment in this revision |
|---|---|---|---|
| CC sample counts | 10,880 train / 2,240 validation / 500 test | 272/56/64 bags at 1,000 events; rectangle evaluator uses 30 realizations | Preserve and document; no scaling of counts or fabricated matches |
| RL dataset size | Not verified | Runner loads external files; counts not encoded | Original unknown; new generator explicitly 512/128/128 |
| Generated README CC counts | Not a manuscript claim | Old `write_readme` text says 10,880/2,240/2,560 **25-event** bags despite active 1,000-event setting | Remove automatic README replacement; write measured JSON report |
| Background | Known additive RL background | Both tasks pass b=0; beta is inactive | Retain legacy default; explicit new RL nonzero-background option; no CC background model invented |
| Sensitivity | Formulation uses A-transpose-one | RL exact transpose-one; CC uniform ones independent of observed event bag | Preserve approximation and disclose absent calibration; correction ablation exactly bypasses CNN |
| Training schedule | Sequential initialization then joint fine-tuning | Interleaved seq1, seq2/joint2, ..., seq10/joint10 (19 stages) | Legacy retained; new progressive protocol separately labeled and paired with direct training |
| CNN baselines | DenseDeconNet and ComptonNet | Neither implemented | Add new explicitly named adaptations plus U-Net, not original experiment replacements |
| Validation results | Requested by reviewer | Code can produce history, but no original result files tracked | Log real new runs; preserve unverified historical table separately |
| CC geometry evaluation | Held-out interpretation requires verification | Legacy rectangle sampler uses full eligible event pool | Repair to test-pool-only sampling; new mixtures save event ids |
| Plots and narrative | Publication figures not supplied | `plotting.py` absent; generated README contains fixed performance statements and unexplained percentages | Add new generic plotting code; remove automatic outcome prose |

The old `run_all.py` configuration is still distinguishable from new experiments:
Adam LR .002/.001 and batch 64/32 for RL/CC, 6/3 epochs per stage, plateau
factor .5 patience 2, clipping norm 5, early-stop patience 20, seed 20260920.
Its loss weights are shape 1, localization .1, data .01; best validation loss
is restored per stage. Patience 20 cannot fire within 6/3 epochs. Penalized
MLEM gamma is validation-selected from .001,.01,.1,1,10,100 with 300/100
iterations. **These public settings are not certified submitted settings.**

## Changes to existing source

- `models.py`: optional `use_correction=False` bypass; default math unchanged.
- `data_and_operators.py`: cached manifest checks seed, bag shape and event
  uniqueness; legacy rectangle sampler now restricts itself to the test pool.
  Test events can still recur across different rectangle realizations; do not
  claim acquisition-level independence.
- `run_all.py`: quick validation limits now clamp to actual split length
  (previously Compton attempted 128 indices on 56 validation bags); replace
  README-overwriting prose with measured `legacy_run_report.json`.
- `plotting.py`: newly implemented helpers; not recovered publication artwork.
- `requirements.txt`: explicit Pillow dependency for local image preparation;
  Matplotlib was already listed. The missing dependency was a local Python
  module, not an absent Matplotlib package.

All new experiment code is isolated under `repro/`; architecture/configuration
choices and test-only measurements must not be attributed to the original
submission. Public git history and this audit preserve the pre-change source.

## What still prevents a submitted-experiment reproduction

Original submitted PDF and exact reviewer reports; original baseline source and
configuration files; original split data/ids; original trained checkpoints;
per-epoch validation logs; calibrated CC sensitivity/background; and a mapping
from those artifacts to each manuscript table/figure. Full-budget research
runs, natural-image experiments, real-data source-layout tests and diffusion
comparisons were not completed here. The added infrastructure makes those
experiments runnable but does not supply their scientific conclusions.
