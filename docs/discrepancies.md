# Table verification and reference corrections

The [strict tables-only run](../REPRODUCE.md#level-2--all-figures-and-tables) with the original study inputs passed all 3,649 checks. Each item occurs once. The [list of unresolved differences](display_differences.csv) contains the header only. The run recomputed N36–N38 aggregates and used saved inputs for other analyses. It did not regenerate figures or train models.

## Changes since `792adb4`

The earlier references passed 3,633 of 3,649 checks. The 16 corrected entries now match the supplement. Computed values, item identifiers and tolerances were unchanged in every comparison.

| Source of the correction | Entries | Location |
|---|---:|---|
| Net width difference at the first forecast | 4 | S25b, last column |
| Direct rounding to the displayed precision | 12 | S25a (1), S25b (1), S26b (1), S27a (5), S29a (2), S31 (2) |

For each of the eight S25b rows, the last column reports the Q4 minus Q1 gradient of `(uW − lW) − (uP − lP)`. The [width diagnostic](S25b_width_diagnostic.csv) shows how this differs from summing the positive outward extensions of the two endpoints. The uniform-buffer control still uses the outward extensions.

The remaining entries use full-precision estimates rounded once to the original number of decimal places. The [KS guide](ks_tables.md#verification) describes the history and curvature checks. The [wind-tunnel guide](wind.md#numerical-verification) explains the S31 baseline.
