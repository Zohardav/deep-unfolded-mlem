# DenseDeconNet and ComptonNet reference baselines

These are independent PyTorch implementations for **new** experiments, not the
source, weights, training settings, or validation runs behind the submitted
ICASSP results. There are no upstream weights or source files bundled here.
The previous `dense-adapted` and `compton-adapted` options are unchanged.

## DenseDeconNet

[`repro/dense_deconnet.py`](../repro/dense_deconnet.py) follows the single-view
architecture in [Guo et al.](https://doi.org/10.1038/s41587-020-0560-x) and the
[pinned author implementation](https://github.com/eguomin/regDeconProject/blob/3ca800fce083f2e936105f8334bf5ecc6ee8438b/DeepLearning/Single_Input_DL.py):
dense convolutional connections, stride-two learned downsampling, learned
upsampling, an early additive skip, and a signed leaky-ReLU output. The
standalone module has 3D and 2D variants and restores odd sizes by padding and
cropping. The `dense-reference` runner uses 2D convolutions and adds a softplus
and unit-mass normalization for the Poisson image task. It is an architecture
port, not a TensorFlow checkpoint conversion or a replication of the authors'
microscopy training protocol.

## ComptonNet

[`repro/compton_reference.py`](../repro/compton_reference.py) implements the shared
event MLP, global max pooling, and five learned transposed-convolution layers
described by [Sato et al., 2026](https://doi.org/10.3847/1538-4357/ae422f),
§2.2 and Fig. 2(b). The `compton-reference` runner uses eight scaled
features per accepted coincidence (two interaction positions and two deposited
energies); it never uses source coordinates as network inputs. The seed-grid
projection, decoder widths, spatial crop, and softmax are adaptation choices.

The [2024 ComptonNet paper](https://doi.org/10.1063/5.0213950) uses all measured
events in v1 and separate encoders for event categories in v2. This repository's
accepted-coincidence data lack the scatterer-only and absorber-only events needed
for those protocols and differ from the 16-channel arrangement in the 2026
paper. Treat this as a ComptonNet architecture adaptation for the available
data, not a reproduction of either published configuration.

## Smoke tests

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m repro.run --smoke --model dense-reference --output experiments/smoke-dense-reference
python -m repro.run --smoke --task compton --model compton-reference --output experiments/smoke-compton-reference
```

These use small software fixtures; the Compton fixture does not simulate the
camera. Do not cite their NMSE as experimental evidence.

## Train and evaluate a new run

Use the frozen inputs described in the [data protocol](REPRODUCIBILITY.md).
For a standalone new RL dataset, run `python -m repro.prepare_rl --output
data/rl-splits` before the first command. Use the same dataset and config for
comparisons, and use a fresh output directory for each run.

```sh
python -m repro.run --config configs/rl.json --model dense-reference --data data/rl-splits --output experiments/dense-reference
python -m repro.run --config configs/compton.json --model compton-reference --data path/to/compton-root --output experiments/compton-reference
```

By default these new configurations use Adam, batch size 32, a maximum of 60
epochs per trial, and an initial learning-rate grid of 0.001, 0.0003, and 0.0001.
The checkpoint and LR are selected on validation NMSE, not test data. Runs save
the resolved config, data and source hashes, per-epoch train/validation NMSE,
selected checkpoint and separate test metrics. The runner's software checks
do not establish the performance of the original submission.
