# Wind-tunnel pressure replay

## Source and attribution

The measurements come from Juan L. Gamella, Jonas Peters and Peter Bühlmann, [`wt_changepoints_v1`](https://github.com/juangamella/causal-chamber/tree/main/datasets/wt_changepoints_v1), Causal Chamber Dataset Repository, v1.0, 15 April 2024. Cite the dataset and their paper [Causal chambers as a real-world physical testbed for AI methodology](https://doi.org/10.1038/s42256-024-00964-x), *Nature Machine Intelligence* **7**, 107–118 (2025).

The [dataset authors](https://raw.githubusercontent.com/juangamella/causal-chamber/main/datasets/wt_changepoints_v1/README.md) distribute the records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the upstream software under [MIT](https://raw.githubusercontent.com/juangamella/causal-chamber/main/datasets/wt_changepoints_v1/LICENSE_SOFTWARE.txt). The [dataset license](https://raw.githubusercontent.com/juangamella/causal-chamber/main/datasets/wt_changepoints_v1/LICENSE_DATASETS.txt) requires attribution, a license link and an indication of changes where applicable. The data come without warranties. No endorsement is implied.

The analysis package contains derived pressure statistics. It excludes the source records and the authors' software. The replay reads the original CSVs locally, standardizes two pressure channels, estimates predictive intervals and aligns evaluations to load changes. These transformations leave the downloaded files intact.

## Two ways to reconstruct Tables S13 and S31

Run the following commands from the repository root with the locked environment. Choose a new output directory on each run.

**From aggregate data**. This route uses `wind/summary.csv` and `wind/wp6_windtunnel_twosided.csv` under the aggregate directory. It needs no network connection, compiler or model weights.

```sh
uv run --frozen python -m wind.tables --input ../zenodo_assets/aggregated_data --out outputs/wind_tables
```

**From the official measurements**. The download helper uses the Python standard library. The full replay runs on CPU and builds the rolling forecast and two-tail kernels from `controllers/dynamic34.cpp` and `controllers/n36.cpp` with GNU C++17 and OpenMP. Set `CXX` to the compiler executable if needed. The scalar branch can run without a compiler.

```sh
uv run --frozen python scripts/fetch_wind.py
uv run --frozen python scripts/fetch_wind.py --check
uv run --frozen python -m wind.replay --out outputs/wind
uv run --frozen python -m wind.replay --scalar-only --out outputs/wind_scalar
```

The default input directory is `data/external/wt_changepoints_v1`. Set `--root PATH` on both the downloader and the replay to change its parent. For offline installation, give the downloader `--archive PATH_TO_ZIP` with the [official ZIP](https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_changepoints_v1.zip). The script checks the 739,333-byte archive before unpacking a fixed list of ten records and refuses to replace different files.

| Integrity check | Value |
|---|---|
| MD5 published upstream | `7e9f26d192674f2aaa6481f4415007eb` |
| SHA-256 computed from the verified ZIP | `a247ecd867aadb99f524f4cfcb22ded28e550b069ffd10f4df477c036e8a3979` |
| CSV digests, sizes, row and switch counts | [records.csv](../wind/records.csv) |

## Processing and interpretation

Each `load_in_seed_i.csv` contains 37 columns. The [upstream schema](https://raw.githubusercontent.com/juangamella/causal-chamber/main/datasets/wt_changepoints_v1/variables.csv) describes the acquisition fields. We use `timestamp` differences in seconds, `load_in` as the inlet fan setting, and `pressure_upwind` and `pressure_downwind` in [pascals](https://arxiv.org/html/2404.11341v2). Row 0 sets the initial condition. A switch is the first subsequent row where `load_in` differs from the preceding sample. The model uses only the 16 most recent pairs of pressure values, including the current row. The load and intervention flag never enter the predictors.

| Records | Role | Rows | Switches |
|---|---|---:|---:|
| 0–2 | Fit standardization, direct ridge predictions and separate tail radii | 5,901 | 27 |
| 3–4 | Calibrate the offline multiplier, pooling both sensors per lead | 4,560 | 18 |
| 5–6 | Choose targets, scales and gains | 3,952 | 18 |
| 7–9 | Held-out replay | 5,884 | 27 |

[Protocol](../wind/protocol.yaml) fixes the roles, leads 1, 2, 4 and 8, ridge penalty, scalar gain and development grids. All numerical calculations use float64. Ridge coefficients have shape `(32, 2)` per lead. The scalar controller resets once per record. The two-tail replay starts from the last 256 fully verified calibration issues of record 4. At each issue, verification precedes forecasting. The onset window starts at the switch and spans one lead. Switches are nested within three test records. We report descriptive results without treating switches as independent replicates.

| Output | Interpretation |
|---|---|
| `table_S13.csv` | Seven scalar policies. Coverage columns are percentages, `gap` is the relative pre-change width difference in percent, `score` covers the full record. |
| `table_S31.csv` | Two predictors, two rules, two gains. `O X W P` are onset coverages in percent. `G Psi N` are contrasts in percentage points. `w` and `IS` denote width and interval score in fitting pressure SD. |
| `numerical_checks.csv` | Comparisons to the displayed precision, using half a final decimal unit or exact counts. Relative differences are fractions and remain blank for a zero reference. |
| `roles.csv`, `events.csv`, `model.json` | Record inventory, switch locations and calibrated regression parameters from raw replay. |
| `match.json`, `selection.json` | Development choices for scalar policies and two-sided gains. |
| `wp6_event_detail.csv`, `wp6_records.csv` | Two-sided aggregates by event and record. Event 0 denotes the full record. |
| `intermediate/` | Local derived arrays, including pressure readings, and native build products. Exclude this directory from redistribution. |

## Numerical discrepancy

The raw replay reproduces 49 of 49 numerical cells of Table S13 and 102 of 104 of Table S31. In Table S31 both AC baselines at gain 0.10 give **64.00462963%**. The reported value is **64.01%**, a difference of 0.00537037 percentage points against a tolerance of 0.005. For both rules the onset hit counts are 48/54, 68/108, 105/216 and 240/432 at increasing leads. Their equal-weight mean is 1,106/1,728. The next possible value on this grid is 1,107/1,728 or 64.0625%. No attainable mean rounds directly to 64.01%. The cause of the discrepancy remains unresolved. Both implementations retain the computed values and flag the two cells.

Append `--strict` to either reconstruction command to exit with status 1 when a comparison fails. The default mode writes all tables and reports failures on screen. The scalar-only replay checks S13 and the corresponding S8 values.


