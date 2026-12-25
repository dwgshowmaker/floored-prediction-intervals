# History-length scan on the KS field

The optional `scan` package generates the N38 history-length outputs from the KS solver, frozen neural predictors and the signed-tail controller. It covers the 79 history lengths and eight additional initializations used for the phase windows. The separate statistical analysis uses the [original scan summaries](../DATA_AVAILABILITY.md#original-experiments). A full run is computationally expensive.

## Check one input path

Run from the repository root with the CPU PyTorch extra installed. The native kernels need g++, C++17 and OpenMP. On Windows use MinGW-w64. The build uses `-O3 -fopenmp -march=native -ffp-contract=off` and writes shared libraries to `outputs/scan_build`. On a CPU with AVX-512F the smoke check compares the lane-per-site implementation with the scalar rolling forecast. Other CPUs use the scalar C++ implementation.

```sh
uv run --locked --extra cpu python -m scan.run smoke --assets ../study_assets
```

This generates one family with its original seed and stationary branch, uses fit 0 and the last 48 issues of the shared history, and compares the results with the corresponding slice of `simulation_data/N38/scan_0_0_0.npz`. It checks the signed-tail identities and tests that the shadow and self-updated intervals cover at least the respective nested intervals. It prints numerical differences without applying a new acceptance threshold.

In the Windows CPU smoke test, scalar and AVX-512 forecasts agreed exactly. The maximum internal identity residual was 2.84 × 10⁻¹⁴. Coverage matched the frozen slice for both methods and both leads. Among the 21 metrics, the largest absolute difference was 3.00 × 10⁻⁷ in shadow width. A separate audit of this family reproduced the original field and observation noise exactly and located the difference in the neural outputs. Replaying the original saved neural inputs gave exact equality for all 21 metrics. Those large intermediate caches are omitted from the data package. The one-family CPU check is not a bitwise reproduction of the complete experiment.

## Optional full computation

The following two routes are alternatives. Use a new output directory. Each runs the full history scan.

```sh
uv run --locked --extra cu130 python -m scan.run full --assets ../study_assets --device cuda --output outputs/history
uv run --locked --extra cu130 python -m scan.run full --assets ../study_assets --device cuda --calibration ../study_assets/simulation_data/N30 --output outputs/history_new_initial
```

The first route reads the common and eight independent initial states from `simulation_data/N38/ini.npz`. The second reconstructs the initial states using the inherited N34 source stream and the eight N38 initial fields. It reads per-fit `origin` multipliers from the selected calibration directory and writes a new `ini.npz`. For a fully recomputed chain, substitute the [new training and calibration outputs](models.md) for the assets root and calibration directory together. Any change to the newly selected networks or multipliers can affect all downstream results.

The full computation uses the original 160 families in blocks of 16, five fits and three branches. A single block of neural inputs and its forecast arrays can require hundreds of MB. Allow several GB of RAM, ample scratch space and a CUDA-capable GPU for the original inference backend. The scalar fallback is considerably slower. The driver passes one length's forecasts to replay in memory. This avoids a large temporary stream of forecasts and preserves the original shared prefix and 15-issue suffix. It leaves the archived inputs untouched.

### Experimental design and array layout

- `scan.inputs.rng()` returns the original prefix, observation noise, initialization, bootstrap and phase streams. They start at 1,560,000,000 in blocks spaced 10,000 apart. The common N34 KS source uses seed 1,033,000,000 and a noise offset of 10,000.
- The run uses 512 shared pre-change issues and the physical branches 0, −8 and +8 in that order. The two signed ramps take eight samples. The analysis uses the suffix appropriate to each history length. The network retains all four original leads, including the shorter leads used by the rolling predictor.
- Initialization 0 uses all 79 lengths specified in `scan.inputs.Hs`. Initializations 1 through 8 use the windows 40–55 and 184–199. Their 16 × 16 phase pairs are formed downstream. The rolling predictor uses 256 verified scores. MP smoothing uses the original 101-point grid. The replay gain is 0.4.
- Each file is named `scan_{initialization}_{block_start}_{fit}.npz`. A complete run writes 450 such files. Open with `numpy.load(path, allow_pickle=False)`. Keys consist of a rule and a history length, for example `R48`. The B rule is also evaluated at lengths 48, 192, 256 and 512 for initialization 0.
- Arrays have shape (3, 2, 2, 16, 21), with axes branch, method (AC, MP), lead (8, 16), family within block and metric. `scan.kernels.metrics` lists the exact column order. O, X, W and P denote the offline, baseline, shadow and self-updated intervals. Coverage is a fraction. Widths and outside distances use training standard deviations. Other fields cover recent and full pre-change windows.
- The driver ends at the numerical summaries. It does not calculate the separate paired N36/N37 replays, budget-matching or curvature experiments. Use the repository's frozen-data analyses for those results. No claim of matching new and archived outputs should be made without checking each relevant array.
