# Running the experiments

Run commands from the repository root. Use a new directory for each training, calibration or table run. The examples and tests can run before you choose a dataset or install PyTorch.

| Goal | Inputs | Hardware |
|---|---|---|
| [Try the controller and KS solver](#cpu-tests) | Repository files | CPU |
| [Fit new networks](#train-and-calibrate-new-models) | Simulations generated from the configured seeds | NVIDIA GPU |
| [Replay wind-tunnel measurements](docs/wind.md) | Ten public records from Causal Chamber | CPU |
| [Check the paper tables](#check-the-paper-tables) | Original study files held separately | CPU |

## CPU tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The project pins Python 3.12.4 and locks dependencies for Windows AMD64 and Linux x86-64. Install g++ with C++17 and OpenMP for the native kernels. On Windows, add MinGW-w64's `bin` directory to `PATH`.

```sh
uv sync --locked
uv run --locked python -m examples.delayed_feedback
uv run --locked python -m examples.ks_field
uv run --locked python -m pytest -q -rs
```

The first example should give X, W and P hit counts of 3, 4 and 2. The second generates a 32 × 64 field from seed 60402000. If you already have Python and NumPy, you can run either example with `python -m examples.delayed_feedback` or `python -m examples.ks_field`.

With a compiler, run the [controller comparison](docs/controller.md) across 1,296 steps and 56 reference checks. The [CI workflow](.github/workflows/ci.yml) runs it on Ubuntu and Windows along with the examples, source checksums and pytest. The N36 amplitude test skips when the original simulation blocks are absent. Local pytest also skips native tests if g++ is missing.

```sh
g++ --version
uv run --locked python -m controllers.checks --output outputs/controllers
```

In a clean Git checkout, `uv run --locked python -m scripts.manifest` verifies the tracked files against `SHA256SUMS`. After editing, stage new paths and use `uv run --locked python -m scripts.manifest --write` to refresh the list before staging `SHA256SUMS`.

## Train and calibrate new models

Training generates its own data. The [training configuration](models/training.json) specifies seeds, optimizer settings and model selection. The [calibration configuration](models/calibration.json) defines independent trajectories and parameter ranges.

### 1. Check CUDA

Use a compatible NVIDIA driver, CUDA 13.0 with NVRTC and g++. Keep `--extra cu130` on GPU commands. For inference or calibration on CPU, use `--extra cpu` with `--device cpu`. Choose one extra per command.

```sh
uv run --locked --extra cu130 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Check that the last value is `True`. This checks PyTorch device access. Training also uses CUDA graphs, fused AdamW and runtime compilation.

### 2. Fit and inspect the selected networks

```sh
uv run --locked --extra cu130 python -m models.train --output outputs/retraining
```

Inspect `outputs/retraining/model_weights/pairs.csv` for 30 selections across three systems, five fits and two seeds. Check `valid_timing`, `radius_updates` and `elapsed_seconds` before comparing fits. Each centre gets 1,000 updates. Radius candidates have a 1.5 s time budget, so GPU speed and load can change the update count and selected networks even with fixed seeds.

### 3. Calibrate and generate KS inputs

Pass the directory **containing** `model_weights/` as `--assets`. Calibration writes 15 files named `{system}_{panel}_cal.npz` directly under `outputs/recalibrated/`. The separate branch command generates a 16-family block from the selected networks.

```sh
uv run --locked --extra cu130 python -m models.calibrate --assets outputs/retraining --device cuda --output outputs/recalibrated
uv run --locked --extra cu130 python -m models.branches --assets outputs/retraining --device cuda --role regular --panel 0 --start 0 --output outputs/regular_0_0
```

See the [model guide](docs/models.md) for tensor axes, calibration ranks and branch roles. For a [history-length scan](docs/scan.md), supply the **matching** new weights and calibration directory together. This computation covers 79 history lengths and eight additional initializations and needs substantial time and storage.

```sh
uv run --locked --extra cu130 python -m scan.run full --assets outputs/retraining --calibration outputs/recalibrated --device cuda --output outputs/history_new
```

## Check the paper tables

This section requires the [original study files](DATA_AVAILABILITY.md#original-experiments). They are outside the public repository. The training outputs above cover a subset of the study and cannot replace these inputs.

Use `../study_assets/` beside the checkout or set `FLOOR_DATA` to the directory containing the study's `SHA256SUMS`, `simulation_data/`, `aggregated_data/`, `figure_data/` and `model_weights/`. For a custom path, replace the example below and use the same path in any explicit `--assets` or `--input` arguments.

```powershell
$env:FLOOR_DATA = (Resolve-Path '../study_assets').Path
```

```sh
export FLOOR_DATA="$HOME/research/study_assets"
```

### Verify inputs and headline statistics

```sh
uv run --locked python -m scripts.assets
uv run --locked python -m scripts.quick --no-figure
```

The verifier checks file membership and SHA-256 digests. The quick check reads all 50 regular N36 blocks and writes `outputs/quick/numerical_checks.csv`. Append `--no-native` to omit controller parity. To check all frozen tensor pairs and 60 calibration ranks, run `uv run --locked --extra cpu python -m models.verify --assets ../study_assets`.

### Recompute table statistics

```sh
uv run --locked python -m scripts.reproduce --out outputs/from_blocks --recompute --tables-only --strict
```

This command requires g++ with OpenMP. It rebuilds N36–N38 aggregates, including paired resampling and Holm adjustments. It reads stored benchmark, paired hit, pressure and timing inputs for other analyses. Check `outputs/from_blocks/checks.csv`. Strict mode exits with a nonzero status on a mismatch. The [recorded run](docs/discrepancies.md) passed all 3,649 table checks.

N36, N37 and N38 use resampling seeds 1241000000, 1364000000 and 1560040000 respectively. Preserve the fit and trajectory pairing, average directions within families and use the first `h` issues per lead. Table 2 and S28 use distinct bootstrap streams.

### Render figures and export tables

```sh
uv run --locked python -m scripts.reproduce --out outputs/study
uv run --locked python -m scripts.check_figures outputs/study/figures
```

The export uses the original plot inputs and Arial for 13 figures in PDF, PNG and SVG. It also produces numerical CSVs for the four main and 32 supplementary tables. Figure digests depend on the font and rendering backend. The strict tables-only check excludes figures.

| Task | Details |
|---|---|
| Find an output or upstream program | [Figure and table index](docs/figure_table_map.csv) |
| Render one plate | `uv run --locked python -m scripts.n38_v15_draw S6 --out outputs/plates` with a number 1–6 or S1–S7 |
| Tables 1, 2, 4 and S28–S30 | `uv run --locked python -m scripts.scores` |
| Tables 3, S2–S8, S14–S21 and S23–S27 | [KS statistics](docs/ks_tables.md) |
| Tables S1, S9–S12 and S32b | [Benchmarks](docs/benchmarks.md) |
| Tables S13 and S31 | [Wind-tunnel replay](docs/wind.md) |
| Tables S22 and S32a | [Controller checks](docs/controller.md) and [model metadata](docs/models.md) |

## Limits

The [online examples](docs/online.md) compare one family at a time against saved N36 or N37 results. In the CPU checks, aggregate hit counts agreed for 192 N36 and 816 N37 comparisons. Width and outside distance differed slightly. A single family cannot establish agreement across the full population.

The training, calibration and scan commands produce new experiments. Reconstructing every paper result also requires the original auxiliary experiments, tuning results, reference R output and figure inputs. Public CI covers the CPU examples and regression tests. It does not launch GPU training or evaluate the private study files.
