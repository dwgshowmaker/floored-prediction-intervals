# Replay one KS family with frozen networks

These CPU examples require the [original study files](../DATA_AVAILABILITY.md#original-experiments). For a standalone example, run `uv run --locked python -m examples.ks_field`.

The online examples generate physical fields and noisy observations, load both trained seeds of a selected model fit, compute centre and radius forecasts, predict signed errors, update both tails and evaluate the resulting intervals. They compare a single family with its corresponding archived run. The two experiments use independent streams, so the same family index identifies different trajectories across studies.

```sh
uv run --locked --extra cpu python -m examples.ks_online --study N36 --assets ../study_assets --output outputs/online
uv run --locked --extra cpu python -m examples.ks_online --study N37 --assets ../study_assets --output outputs/online
```

GCC with OpenMP is required. The optional arguments `--panel` and `--family` default to zero and accept 0–4 and 0–159. For the CUDA environment use `--extra cu130` with `--device cuda`. The model forwards use float32, and physical evolution and the feedback states use float64.

The programs obtain the 256 initial scores and fitted smoothing parameters from `simulation_data/N34/ks{panel}.npz` using False and False0–False3. The origin-calibrated threshold for each lead comes from `simulation_data/N30/ks_{panel}_cal.npz`. Scores at all four leads inform AC. Outputs cover leads 8 and 16 for both AC and MP.

- N36 uses 48 issues of history and a signed eight-step ramp. Amplitudes are 0, 0.5, 1 and 1.5 in units of A. R denotes ordinary verification. For the fixed and largest branches, i8 and i16 delay the miss indicators alone by 8 or 16 steps. The corresponding f arms delay the scores as well. Each output is compared to the onset slice of the corresponding sums array in the regular block.
- N37 uses the fixed branch and both ramp directions at durations 4, 8 and 16. S and L denote 48 and 192 pre-onset issues. D retains the long score history and restarts the controller 48 issues before onset. The script uses the N36 reference controller with the appropriate start and reset times. All seven branches are evaluated at gain 0.4. The remaining five diagnostic gains are evaluated at the fixed branch and both eight-step ramps under S and L. The references are hits, width, dist and gains in the matching N37 block.

Each CSV row is one policy, lead and predictor at a particular setting. O is the fixed reference interval. X is unrestricted, W expands a copy of X, and P updates from its own expanded interval. Coverage averages binary hits over 64 sites and the first h issues. Width, mean outside distance and the interval score use training standard deviations. The score is width plus 20 times the mean distance.

The comparison records absolute differences from the original batch evaluation. Exact equality of the aggregated hit count does not establish sitewise agreement. Replaying one family on a different device or with a different batch shape can change neural outputs at floating-point precision and may change marginal hit decisions. The script reports the observed differences directly and applies no relaxed threshold. One family is an implementation check. Paper estimates require all five fits and 160 paired families.
