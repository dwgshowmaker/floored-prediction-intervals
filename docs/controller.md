# Feedback controllers and score prediction

The two implementations receive the same signed score forecasts. The scalar NumPy update in `controllers/reference.py` and the C++17 kernel in `controllers/n36.cpp` maintain separate proportional and integral states at both tails. All controller arrays use float64. Network inputs in the [online example](online.md) use float32.

## Check the two implementations

Run from the repository root after installing the locked dependencies.

```sh
uv run --locked python -m controllers.checks --output outputs/controllers
uv run --locked python -m controllers --output outputs/controllers/regression.csv
uv run --locked python -m pytest -q tests/test_controller.py
```

The first command processes 9 artificial sequences, 2 score predictors (AC and MP), 3 tested leads (1, 2, 4), and 24 issues per sequence. This gives 1,296 controller steps. AC also needs the intermediate lead 3 for its score regression. The comparison uses rule R, unrestricted intervals and ordinary verification. Every step checks 24 state columns, with absolute tolerance 1e-10, zero relative tolerance and exact equality of both miss indicators. The output includes `controller_parity.csv`, `controller_S22b.csv` and `controller_checks.csv`. The second command covers separate engineering cases for delayed indicators, gain updates and pre-onset feedback substitutions, using the original test seed 1240000000.

GCC with OpenMP is required for the native checks. The wrapper compiles automatically in a temporary directory once per Python process. Equivalent manual build commands are below. Manual builds are useful for inspecting the kernels and are independent of the temporary build.

```sh
# Linux
g++ -std=c++17 -O3 -fopenmp -shared -fPIC controllers/n36.cpp controllers/dynamic34.cpp -o core.so
# Windows with MinGW-w64
g++ -std=c++17 -O3 -fopenmp -shared -static controllers/n36.cpp controllers/dynamic34.cpp -o core.dll
```

The kernels request six OpenMP threads where parallel work is enabled. The small single-site parity cases take the serial path. The 64-site example exercises parallel execution.

## Without a compiler

The following four issues reproduce the worked example in Supplement S1.3. X updates from its unrestricted endpoints. W expands copies of X to contain the offline interval. P updates using its own expanded endpoints.

```python
import numpy as np
from controllers import oracle

source = np.tile([-0.99, 0.99], 128)
z = np.array([0.995, 0.0, 1.1, 1.1])
d = np.zeros_like(z)
x = oracle(source, z, d, h=2, q=0, rule="R")
p = oracle(source, z, d, h=2, q=1, rule="R")
w = np.column_stack([np.minimum(x[:, 0], -1), np.maximum(x[:, 1], 1)])
for state in (x, w, p):
    print(np.count_nonzero((state[:, 0] <= z) & (z <= state[:, 1])))
```

The respective hit counts are 3, 4 and 2. For the NumPy AC diagnostic, call `slow(history, leads, scores, 1)` with shapes (256, 4) and (issues, 4). The final axis of the return value contains the combined prediction, moving-average component and regression component. NumPy and native solvers can make different rank decisions on nearly singular inputs. The original parity test uses native AC for both controllers. MP is available with `casts(history, leads, scores, mp_parameters(history))[1]` using the multi-site shapes below.

## Input and state layout

- `dyn` takes a (256, 4, sites) history, four increasing leads, and (families, issues, 4, sites) signed scores. It returns one array per lead. The first coordinate on the final axis is AC. The native rolling buffer supports at most 768 issues and lead 54.
- `ctrl` takes a (256, sites) source history and two aligned arrays of shape (families, issues, sites) for the realized and predicted scores. The source is sorted to initialise thresholds from ranks 13 and 244. The 256 most recent scores set the gain. The result has an additional last axis of length 24. `oracle` takes the corresponding one-dimensional streams at one site and returns (issues, 24).
- The realized score is the target error divided by its positive or negative radius according to its sign. The floor is the interval from −q to q in these units. A zero q disables the floor. Set `lag` for extra indicator delay, `dl` for extra score delay and `reset` for the first controller issue. The supplied predictions must already obey the score delay. `path=-1` uses own feedback. Paths 0–3 select the two feedback sources by verification time as in Supplement S5. Supply the baseline tensor in `ref` for these paths.
- Rule R collapses crossed bounds to the predicted score. M uses their midpoint. V writes a common correction to both proportional states. B additionally suppresses inward updates for expanded tails on hits.

| Zero-based index | Meaning |
|---|---|
| 0–1 | Issued lower and upper bounds |
| 2–4 | Any expansion, proposal crossing, integrator clipping |
| 5–8 | Lower and upper proportional terms before write-back, then both integral states |
| 9 | Integral argument reaches the tangent singularity |
| 10–11 | Proposed bounds before repair |
| 12–13 | Strict lower and upper misses |
| 14–15 | Gain, write-back correction |
| 16–19 | Two expansion flags and two suppression flags |
| 20–21 | Signed proposal width and projection diagnostic |
| 22–23 | Repaired width at most 1e-10 and exactly zero before adding the floor |

## Reference software and Table S22

The implementation comparison is distinct from the Python/C++ parity check. `examples/fixtures.csv` contains 2,520 records, nine cases indexed 0–8 with 280 ordered origins each. Columns x0–x3 contain dimensionless signed errors at consecutive leads 1–4. The first 256 rows of each case set the source state. The fixture series are frozen inputs. Their generation script is unavailable.

`examples/r_original.csv` holds 1,134 stored R outputs, indexed by case, method, h and t. The remaining fields are lower and upper bounds L/U, score forecast D, gain eta, proportional states pL/pU and error indicators eL/eU. For the paired comparison use t = 255 + h through 276, with local issue t − 256. Missing D does not remove an eligible pair with valid bounds. A crossed interval is a miss. Each predictor has 531 eligible comparisons. The R functions and the local predictors intentionally differ in their history, gain and crossing rules.

Table S22a describes six implementation differences. The checks probe source ranks, the local gain, crossing repair, both clipping limits and the stored R gain at case 0, lead 1, t = 256 for both predictors. These checks complement source inspection. The R procedures initialise zero thresholds, use a rolling range and integrate valid errors with saturation at signed infinity. Their crossed proposals remain uncorrected. AcMCP uses CSS–ML and archived shorter-lead predictions. PID refits Theta. AC uses a two-stage Hannan–Rissanen fit with current shorter-lead predictions. MP fixes the source smoothing coefficient and updates the trend over the growing record. Table S22b is computed from paired decisions, including the reference software's crossed and missing-score cases.

For an optional new R run, use R 4.5.3 with forecast 9.1.0. Retrieve and review the unmodified [pid.R](https://raw.githubusercontent.com/xqnwang/conformalForecast/5dc9cc3/R/pid.R) and [acmcp.R](https://raw.githubusercontent.com/xqnwang/conformalForecast/5dc9cc3/R/acmcp.R) from [conformalForecast 0.2.1.9000, revision 5dc9cc3](https://raw.githubusercontent.com/xqnwang/conformalForecast/5dc9cc3/DESCRIPTION) by Xiaoqian Wang, Rob Hyndman and Daniele Girolimetto (GPL-3). These external sources are excluded from this package. Save them in a new directory named `outputs/reference`. Verify SHA-256 before running them.

| Upstream file | SHA-256 |
|---|---|
| pid.R | 7f1f4612c9835dfe4fa7136e30b1dabc07390fe88e9f6bc4a41edea7906081b4 |
| acmcp.R | 20f716b664c888a3437bcf9341a936703a976be2decbcf0a1afbf209afc0225d |

```sh
Rscript --vanilla controllers/reference.R outputs/reference/pid.R outputs/reference/acmcp.R examples/fixtures.csv outputs/reference/rerun.csv
uv run --locked python -m controllers --fixtures examples/fixtures.csv --reference outputs/reference/rerun.csv --table-output outputs/reference/S22b.csv
```

The verification for this version uses the stored R output. The optional R command has not been rerun.
