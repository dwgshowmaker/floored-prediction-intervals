# Reproducing the study

All commands start in the software directory. Use a fresh output folder for each complete run. The workflow does not edit the supplied scientific assets. Configuration files record the original seeds and budgets.

## Install and verify

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and a 64-bit Python 3.12.4 runtime. Use `uv python install 3.12.4` if needed. The lock supports Windows AMD64 and Linux x86-64. Use a fresh environment and keep the provided lock file.
2. Install g++ with C++17 and OpenMP for the native checks. MinGW-w64 GCC 14.2 was exercised. Arial is needed for reference plots. On a machine without it, use the numerical routes below. The software does not supply fonts.

```sh
uv sync --locked
uv run --locked python -m pytest -q
```

The base workflow uses NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, Matplotlib 3.11.2 and PyYAML 6.0.5. All model commands add PyTorch 2.10.0. Choose one extra, `--extra cpu` or `--extra cu130`. Pass the same extra to subsequent uv runs that need PyTorch. The original CUDA 13.0 environment used an RTX 4060 Laptop GPU. These release checks used CPU inference on Windows. Linux and fresh GPU training are unverified.

To run a new experiment, start with [training and calibration](README.md#train-and-calibrate-new-models). The tests above skip checks with missing optional inputs.

## Replaying the original runs

Levels 1 and 2 require the original experiment files described in [data availability](DATA_AVAILABILITY.md). If you have these files, place the `zenodo_assets/` directory beside the software directory and run `uv run --locked python -m scripts.assets` to check its contents. This directory name is a local path. The files are not downloaded automatically.

The default data layout requires no environment variables. The study entry points quick and reproduce also accept an absolute asset root through FLOOR_DATA. The default outputs stay in outputs/. The checked software archive carries SHA256SUMS covering its source files. To verify it before building, use `sha256sum -c SHA256SUMS` on Linux or compare ZIP digests with `Get-FileHash` on Windows.

## Level 1 — Quick verification

```sh
uv run --locked python -m scripts.quick
uv run --locked --extra cpu python -m models.verify --assets ../zenodo_assets
```

The first command validates the file set, reads all 50 regular N36 blocks, recomputes the primary comparisons, tests controller parity when g++ is present and redraws Fig. 1. See outputs/quick/numerical_checks.csv. The measured first run after environment setup took about eight seconds. The separate model check opens every frozen tensor pair and verifies 60 calibration ranks. With a compiler, append `--dynamics` for an independent integration and inference check in each system.

With the original data, use `uv run --locked python -m scripts.quick --no-native --no-figure` to omit compilation and plotting. Follow the [controller guide](docs/controller.md) for the compiler-free NumPy oracle, exact g++ commands and the optional external R check. An omitted native comparison is a skip.

## Level 2 — All figures and tables

```sh
uv run --locked python -m scripts.reproduce --out outputs/study
uv run --locked python -m scripts.reproduce --out outputs/from_blocks --recompute --tables-only --strict
```

The first command exports all 13 figures to PDF, PNG and SVG, and reconstructs the four main and 32 supplementary tables as numerical CSVs, including separate panels. It requires g++/OpenMP. It uses the publication plot inputs and the archived and regenerated statistics. Table 1 is the protocol design. Table S22a is represented by behavioral and parameter checks. S32a uses the measured clock entries for the selected networks. See the [per-item index](docs/figure_table_map.csv) for exact output names, upstream programs and commands. Timings after setup were about 43 seconds for the first route and 108 seconds for the second on the validation machine. Installation, model checks and raw wind replay are separate.

The second command reaggregates N36, N37 and N38 before table construction, including the original crossed paired resampling, Holm adjustments, history and curvature analyses. It retains frozen inputs for the online benchmarks, direct paired hit counts, pressure summaries and model training clocks. It skips typesetting and plots. Use a new output directory for each run. To select a separate input directory, set `FLOOR_DATA` to the absolute path containing `SHA256SUMS` and `simulation_data/`. The plot workflow always uses the matched figure inputs. It does not overwrite them with newly aggregated data.

| Output or study | Guide |
|---|---|
| Any one plot | Run `uv run --locked python -m scripts.n38_v15_draw S6 --out outputs/plates`, replacing S6 with 1–6 or S1–S7. Fig. 5 and S5 share a routine, as do Fig. 6 and S7. |
| Figure equality | Run `uv run --locked python -m scripts.check_figures outputs/study/figures`. Compare against the article PDF asset digests. |
| 1, 2, 4, S28–S30 | `uv run --locked python -m scripts.scores` |
| 3, S2–S8, S14–S21, S23–S27 | [KS analyses](docs/ks_tables.md) |
| S1, S9–S12, S32b | [Benchmark and interior-grid routines](docs/benchmarks.md) |
| S13, S31 | [Wind-tunnel download and independent replay](docs/wind.md) |
| S22, S32a | [Reference software](docs/controller.md) and [model metadata](docs/models.md) |

Review checks.csv even after a normal exit. Default mode writes all results and reports differences. Add `--strict` to the reproduction commands to return a nonzero status for any mismatch. The strict tables-only run with the archived data passed all 3,649 checks. See the [reference corrections](docs/discrepancies.md). Figure hashes in the index come from a separate figure run. A different font file or backend may change PDF bytes. Do not infer a numerical failure from a rendering difference alone.

For a new computation from all ten upstream records, run the following separately. The third-party ZIP is pinned and checked before extraction. The numerical pressure tables in this audit matched the outputs of the offline export byte for byte.

```sh
uv run --locked python scripts/fetch_wind.py
uv run --locked python -m wind.replay --out outputs/raw_wind
```

## Level 3 — Computational routes

The following small checks use the original seeds and supplied weights. They integrate real fields and process delayed outcomes. They run only one family per example.

```sh
uv run --locked --extra cpu python -m examples.ks_online --assets ../zenodo_assets --study N36 --output outputs/online
uv run --locked --extra cpu python -m examples.ks_online --assets ../zenodo_assets --study N37 --output outputs/online
uv run --locked --extra cpu python -m scan.run smoke --assets ../zenodo_assets
```

For a separately resourced run, first install the CUDA extra with a compatible NVIDIA driver and the CUDA compilation libraries in [models.md](docs/models.md). Use the following order. These commands are intentionally separate from verification.

1. Run `uv run --locked --extra cu130 python -m models.train --output outputs/retraining` to generate training branches, fit centres and timed radii, and select seed pairs. Use an empty output path. The original centre update count is 1,000. Radius training uses a 1.5 s CUDA clock per candidate. A new run can produce different counts and selections.
2. Follow [calibration and branch generation](docs/models.md) for exact commands on the new or frozen networks. For the published fits, run `uv run --locked --extra cu130 python -m models.calibrate --assets ../zenodo_assets --device cuda --output outputs/calibration`. The calibration study has 256 families, four origins and 21 offsets. Use the archived N30 ranks for the frozen analysis.
3. Use the indexed [online examples](docs/online.md) for each of five panels and 160 families. Preserve pairing, history, verification time and observation noise within a family. The examples cover the principal amplitude, delay, duration, reset and gain comparisons. They report family-level comparisons and do not generate every auxiliary block of the original campaign.
4. Follow the [scan guide](docs/scan.md) for 79 history lengths, 256 phase pairs and eight additional initialization paths. The full command is `uv run --locked --extra cu130 python -m scan.run full --assets ../zenodo_assets --device cuda --output outputs/scan`. It requires substantial computation. Keep newly produced files separate from frozen outputs and verify shapes and metric definitions before comparing them.
5. For the paper's reported statistics use Level 2 with the frozen block summaries. N36 uses seed 1241000000 for resampling, N37 uses 1364000000 and N38 uses 1560040000. Each preserves the fit and trajectory-family pairing across outcomes. Average directions within families and respect the first-h window. The two analyses of the same contrast in Table 2 and S28 use distinct bootstrap streams.

## Limits

The package supports verification from frozen outputs. It includes individual training, inference, calibration and robustness programs. It does not implement an unattended new campaign from training through every legacy experiment, intermediate stream, plate export and paper page. Cross-system benchmark trials, some curvature, containment, budget and refinement inputs, reference R outputs and plot extracts are supplied at their analysis boundary. The optional R comparison needs additional software. Full retraining, complete network recalibration and a repeat of the entire scan have not been run for this version.

Allow several GB of free space for data, environment and outputs, with extra space for CUDA and fresh simulation. Long simulations amplify small changes in floating-point arithmetic. Model input and parameter tensors preserve the study precision. Physical evolution and controller states use float64. CPU replays of one family each matched the archived aggregate hit counts for 192 N36 and 816 N37 comparisons. Width and outside distance differed slightly. See the respective guides for scope. One-family results cannot establish equality over the full population.
