# Display precision and outstanding differences

The table workflow compares full-precision derived quantities with the displayed values. Unless a discrete or method-specific check applies, tolerance is half a unit in the last printed place. Check counts and decisions exactly. The output checks.csv lists the expected and calculated values, absolute error, relative error as a fraction when defined, tolerance and status.

In the verification run, 3,633 of 3,649 checks passed. Sixteen entries exceeded the original display tolerances. They are concentrated in five supplementary tables. The main comparisons and reported score crossovers passed.

| Table | Entries | Interpretation |
|---|---:|---|
| S25 | 6 | Four width-gradient entries require a definition check. Two other values are close to rounding boundaries. |
| S26 | 1 | First-issue loss in the lowest separation-rate quartile is 14.14453125 pp. The table shows 14.15. |
| S27 | 5 | Five empirical percentages lie just outside the display bounds. |
| S29 | 2 | The upper ends of two W ranges are 0.36446547 and 1.30946087 SD. The table gives 0.365 and 1.310. |
| S31 | 2 | Both AC baselines at gain 0.10 give 64.00462963%. The table gives 64.01%. |

For S25b, the stated width gap subtracts total interval widths. The uniform-extension experiment adds the positive parts of the two outward extensions. These differ where the intervals are not nested. All eight printed gradients agree with the positive-extension calculation at printed precision. Four differ from the signed-width calculation. For AC with 192 history steps at lead 16 the latter gives 0.407390 SD and the former gives 0.417674 SD, compared with 0.418. The comparison retains the signed definition. See [the diagnostic](S25b_width_diagnostic.csv), [KS checks](ks_tables.md), [wind replay](wind.md) and [all exceptions](display_differences.csv). The cause of the other twelve differences has not been established. No value, formula or display threshold was adjusted to force agreement.
