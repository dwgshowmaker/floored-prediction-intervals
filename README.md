# Floored prediction intervals under delayed feedback

Research software for studying how a lower bound on prediction intervals affects subsequent coverage under delayed feedback and drift.

**Version 1.0.0** · [Reproduction guide](REPRODUCE.md) · [Data and weights](DATA_AVAILABILITY.md) · [Numerical differences](docs/discrepancies.md)

## Research question

An adaptive interval widens after a miss. A floor can prevent that miss and change the information driving later intervals. We use a drifting Kuramoto–Sivashinsky field to separate two effects. The shadow policy W expands a copy of the unrestricted interval X while leaving X's feedback intact. The self-updated policy P uses the outcomes of its own expanded intervals. Both use the same offline reference O.

For each fit and trajectory family, we average site coverage over the first h issues after onset, then give equal weight to leads 8 and 16. The amplitude experiment uses five fits and 160 families at 1.5 times the calibration radius.

| Predictor | Baseline X | Shadow W | Self-updated P | Recovery by W / P | Score crossover |
|---|---:|---:|---:|---:|---:|
| AC | 72.81% | 85.03% | 54.26% | 67.97% / 2.12% | 23.90 |
| MP | 79.19% | 89.57% | 54.64% | 77.69% / 2.94% | 28.24 |

Recovery measures the fraction of O's misses covered by the policy. P has lower coverage and a lower standard interval score than W. The standard penalty is 20. The crossover is the penalty above which W has a lower generalized score in this comparison. These are findings for the specified experiment.

## Quick start

Download the software and the [companion data archive](DATA_AVAILABILITY.md) for version 1.0.0. Extract `zenodo_assets/` beside the software directory. Run the following commands from the directory containing `pyproject.toml` with [uv](https://docs.astral.sh/uv/). The project pins Python 3.12.4.

```sh
uv sync --locked
uv run --locked python -m scripts.quick
uv run --locked python -m pytest -q
```

The quick check hashes the data, reads the N36 family blocks, reconstructs the main results, checks the Python and C++ implementations when g++ is available, and draws Fig. 1. Use `--no-figure` without Arial and `--no-native` without OpenMP. The data are required even for the numerical-only route. For the full figure and table build, see [REPRODUCE.md](REPRODUCE.md).

## Contents

| Directory | Purpose |
|---|---|
| [models](models/) | ETDRK4 and RK4 solvers, neural networks, training, calibration and physical branches |
| [controllers](controllers/) | Scalar reference, accelerated prediction and two-tail updates |
| [benchmarks](benchmarks/) and [scan](scan/) | Cross-system comparisons, history lengths and initializations |
| [wind](wind/) | Pressure processing and replay from independently distributed records |
| [scripts](scripts/) and [src](src/) | Data verification, paired analyses, table checks and figure generation |
| [configs](configs/) | Protocols and published reference values for comparison |
| [examples](examples/) and [tests](tests/) | Stored parity inputs, one-family replays and offline tests |
| [docs](docs/) | [Figure and table index](docs/figure_table_map.csv), algorithms, data interpretation and limitations |

## Computing requirements and models

The numerical checks use CPU NumPy, pandas and SciPy. Drawing uses Matplotlib and Arial. The complete table build requires g++ with C++17 and OpenMP. The software targets Windows x64 and Linux x86-64. Testing was on Windows. The [model package](docs/models.md) contains 30 selected radius networks and 30 paired centres in the companion data. Install the `cpu` extra for model checks or `cu130` for the original CUDA family. Only the training path requires a CUDA GPU. No training starts during verification.

## Citation and licenses

Use [CITATION.cff](CITATION.cff) to cite the software. Cite the data and weights separately when using them. The [wind-tunnel guide](docs/wind.md) lists the original data providers and the transformations applied to their measurements.

- The original software, including the tests and analysis scripts, uses the [BSD 3-Clause License](LICENSE).
- Original research data, including numerical reference tables and example datasets, and the companion model weights use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit **Floored Prediction Intervals**, link to the source and license, and indicate changes. See [data and code availability](DATA_AVAILABILITY.md).
- Third-party material retains its own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
