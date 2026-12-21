# Comparing the KS tables with the manuscript

From the repository root, use the packaged aggregate tables and associated arrays. Both commands run on CPU. The first command also reads `simulation_data` and `figure_data` in the same asset tree. If the aggregate data have been recomputed elsewhere, use `--assets PATH` on the first command to specify that tree.

```sh
uv run --frozen python scripts/compare_ks.py --input ../zenodo_assets/aggregated_data --out outputs/ks --strict
uv run --frozen python scripts/compare_history.py --input ../zenodo_assets/aggregated_data --out outputs/history
```

Each directory contains full-precision `table_*.csv` files, one per table or panel, and a cell-level `numerical_checks.csv`. Each script calculates numerical rows before loading the printed references in `configs/ks_reference.csv` or `configs/history_reference.csv`. Comparisons use half of the last displayed decimal unit and exact integer agreement. Relative errors are fractions of the absolute reference, left blank for zero. The output reports all differences before `--strict` returns a nonzero status for a failed comparison. Without that flag, failed comparisons are still printed and recorded.

## Data and row definitions

| Tables | Input and calculation |
|---|---|
| 3 | `N37/crossings.csv`, first issue, AC lead 16. Average the two ramp signs and sum entries and exits across tails. |
| S2, S7 | `N36/tests.csv` and `direction.csv`. Check the 20-test Holm adjustment and panel votes. S2 uses 1 for a pass and 0 for a non-pass. K09 is opposite in direction for AC and ineligible for MP. S7 reverses the sign of K01 to recover the net effect. |
| S3–S5 | `N36/cells.csv`. S3 retains individual leads. S4–S5 average leads 8 and 16. Pre-change width and full-record interval score refer to P. |
| S6 | `figure_data/legacy/direct.csv` supplies paired X-only and P-only counts. The difference divided by the total is checked against N36. |
| S8 | `N36/bridge.csv`. Average each replay and indicator contrast over leads 8 and 16. |
| S14–S16 | N37 tests, sensitivity estimates, policy components, absolute levels and effects. S14 recovers the raw test numerator from the recorded probability and 10,001 denominator. S16 reports the range from omitting one fit at a time. |
| S17, S18 | N37 exposure, displacement, crossings and first-issue changes, then the exploratory AC lead-16 timeline. |
| S19, S21b | N37 effects, policy levels and the six-gain sweep. Each interval in the second panel of S19 is the empirical range across gains. |
| S20 | N36 cell means for (a) and (b). Panel (c) reselects families with recent X coverage of 88–92% after averaging five fits over the last 16 verifications in `warm_144_*`. |
| S21a | Five N35 KS breach blocks, averaging leads within each fit and family. Recompute the paired 10,000-draw bootstrap using the KS stream in `configs/nova35.yaml` and the original ordering of resamples. |
| S23, S24 | N38 `wp1_*` summaries for the phase scans and eight initializations. Verify the fixed-to-ramp difference and the sum of seven variance shares. |
| S25, S26 | N38 `wp2_*` summaries of curvature quartiles, gradients, outward extensions, mode energies and family correlations. Verify the 32-test Holm family. |
| S27 | N38 `wp3_theory_audit.csv` for containment, and `wp3_theory_links.csv` for weighted-gap associations. |

Coverage is a percentage, coverage differences are percentage points and widths and scores use training SD. In N36, `R M V B` denote original, midpoint, write-back and conditional repairs. `i8 i16` delay indicators, `f8 f16` delay both streams, `S0 D0 L0` denote short, reset and long histories, `BS BL` apply conditional updates and `tuned` uses the development-selected gain. `narrow wide` correspond to calibration amplitudes 0.5A and 1.5A. `z50 z75` scale the original multiplier by 0.50 and 0.75.

The N37 labels S, L and D denote short, long and partial reset. Blank fields denote values omitted in the printed table. In S27, `n37` and `reg` denote the duration and amplitude samples.

## Discrepancies to review

The first command matched 1,572 of 1,572 checked entries. The second matched 746 of 758. The checks compare stored aggregate estimates, derived quantities and displayed intervals. They do not rerun the simulations or refit the networks.

Four S25b width-gradient entries exceed the display tolerance under the stated definition of the width gap. `S25b_width_diagnostic.csv` shows both quantities side by side. With endpoints `l` and `u`, the signed difference is `(uW - lW) - (uP - lP)`. The uniform extension control uses `max(lP - lW, 0) + max(uW - uP, 0)` at each site. The two can differ when W does not contain P. All eight displayed last-column entries agree with the latter calculation at the printed precision. For AC, 192 steps and lead 16, the two Q4-minus-Q1 gradients are 0.407390 and 0.417674 SD. The table prints 0.418. The script checks the signed difference and retains the discrepancy.

Eight further values in S25a, S25b, S26b and S27a lie just outside the rounding tolerance. Their cause is unconfirmed. The tables retain the computed values. Inspect the `FAIL` rows in `numerical_checks.csv` for the individual comparisons.
