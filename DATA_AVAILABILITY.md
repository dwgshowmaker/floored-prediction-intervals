# Data and code availability

This repository contains the simulation and training code, experiment settings, random seeds, test fixtures and numerical reference values. The [training workflow](REPRODUCE.md#train-and-calibrate-new-models) generates new trajectories, fits the networks and calibrates them. The original checkpoints are unnecessary for a new training run.

## Original experiments

The complete simulation blocks, fitted weights and plotting inputs are retained locally. This code release has no public download for those files. `study_assets` is a suggested local directory name. The commands `scripts.quick` and `scripts.reproduce` read saved outputs from those runs. A new training run can produce different fitted weights and does not regenerate every archived experiment. See [reproduction limits](REPRODUCE.md#limits).

## Wind-tunnel data

The [Causal Chamber records](https://github.com/juangamella/causal-chamber/tree/main/datasets/wt_changepoints_v1) are independently available. The [wind guide](docs/wind.md) gives the download, checksum, license, citation and transformation steps. Neither raw records nor third-party R sources are part of this distribution.

## Licenses

The original software uses the [BSD 3-Clause License](LICENSE). Original numerical reference data, example datasets and any separately distributed original model weights use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit **Floored Prediction Intervals**, retain attribution to the original data providers where applicable and identify any changes. See [third-party notices](THIRD_PARTY_NOTICES.md).
