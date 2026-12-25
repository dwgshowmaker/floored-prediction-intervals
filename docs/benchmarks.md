# Reproducing the supplementary benchmarks

Run both commands from the repository root. Set `--assets` to the [original study directory](../DATA_AVAILABILITY.md#original-experiments) containing `simulation_data`.

```sh
uv run --locked python -m benchmarks --assets ../study_assets --output outputs/benchmarks
uv run --locked python -m benchmarks.interior --assets ../study_assets --output outputs/benchmarks
```

The first command uses NumPy and pandas on stored trial summaries. The second additionally requires a C++17 compiler to reintegrate the selected Rössler and two-scale Lorenz–96 examples. Neither command requires training or GPU inference.

Each CSV preserves the precision of the computed estimates. The program checks numeric entries and decisions by row identifier against separate reference files extracted from the final supplementary tables. The tolerance is half a unit in the final printed decimal place. Counts and decisions require exact agreement. The comparison files are `numerical_checks.csv` and `S1_checks.csv`. Relative errors use the magnitude of the reference in the denominator and are left empty for nonzero differences from zero.

| Output | Trial files in simulation_data | Recalculation |
|---|---|---|
| S1 | N12, three system files | Seven-offset calibration, search over piecewise-linear targets and direct integration of selected offsets |
| S9 | N35, five KS breach files | Six earlier lead contrasts for each of AC and MP, with 12-test Holm correction |
| S10a–c | N31, 30 files | Scalar width budget, sustained recovery and nine comparisons |
| S11 | N34, 30 trial files | Coverage, interval score and width of six methods |
| S12 | N34, same files | 36 method contrasts, including fixed rescaling |
| S32b | N34, same files | Six B2 comparisons with raw p, adjusted p and width-match decision |

## Arrays and units

Read each file with `numpy.load(path, allow_pickle=False)` in a context manager. The suffix p denotes fit 0–4. System identifiers rossler, two and ks use 1, 8 and 64 observed sites, respectively. The four leads are (5, 14, 27, 54), (1, 3, 6, 12) and (1, 4, 8, 16). H is the largest lead. Time is in observation steps. Input coverage is a proportion or a site hit count, as specified below. Output coverage and width gaps are percentages, coverage differences are percentage points, and widths, outside distances and interval scores are in training standard deviations. Boolean decisions are coded as 1 or 0 in the reference files.

**N12.** The three float64 files are named for the systems. They retain data from the earlier first fit and seed 139. These fixed-history simulations use a different training protocol from the final paired networks. There are four origins per path and 96 calibration and 128 evaluation paths. Each prefix cal or eval has arrays B and R of shape (origins, 2, 4, sites). The first B channel is the centre. The two R channels are unconstrained radii mapped through softplus plus 0.0001. Arrays cal_y and eval_y have shape (origins, offsets, 4, sites) in physical units. The seven stored calibration offsets follow `n12.json` support order. The 101 evaluation offsets span −1.25 to +1.25 in steps of 0.025 times the system radius. Scalar mean and sd normalise targets. The state array holds 512 initial states with 3, 72 or 64 physical coordinates. The script retains the first ten origin/lead pairs per system whose interpolated minimum falls below the endpoint minimum, or all such pairs when fewer occur. It then solves at the identified offsets. This is a reproduction from frozen earlier forecasts and trajectories, with new integration for 17 checks.

**N31.** For each system and fit, `system_periodic_p.npz` and `system_breach_p.npz` store forecasts reduced to trial summaries. For each lead h, `direct{h}` gives coverage, width and score by method, trajectory and phase. Breach phases are full, pre-change, onset and sustained. The first four methods of `hits{h}` give integer site counts indexed by method, 640 trajectories and 12H issues. Sliding H-issue windows starting at 5H determine worst sustained coverage. Two adjacent H-issue windows at or above 0.89 establish recovery, with 9H + 1 as the failure code.

**N34.** In `system_p_periodic.npz` and `system_p_breach.npz`, names identifies methods. The hit array contains integer site counts over (methods, 4, 160, 12H). For each method, lead, trajectory and phase, parts contains sums of width, outside distance, lower misses and upper misses, averaged over sites. The script checks coverage against the two miss rates. It uses equal weights for the two evaluation regimes in the score. Match requires the pre-change width-gap interval to lie within ±2%. All 36 raw probabilities enter the Holm calculation before the match gate on B2. Passing a B test also requires an effect of at least one percentage point.

**N35.** The `eval_ks_breach_p.npz` files contain v with shape (summaries, 160), indexed by the names in cols. Each name specifies lead, method and statistic. The test uses earlyC and the C00, C10 and C11 indicator replays. H1–H4 are directional and H5–H6 are two-sided.

The N31, N34 and N35 analyses draw 10,000 crossed bootstrap replicates using the original stage-specific seed plus system index in the order given above. For every stage the fit counts precede the periodic and breach trajectory counts, including the unused periodic draw for S9. Paired estimates reuse the same weights. Confidence intervals are pointwise 2.5th and 97.5th percentiles. The archives already contain held-out outputs at the selected settings. This analysis does not repeat tuning.
