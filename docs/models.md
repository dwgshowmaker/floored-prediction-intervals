# Frozen predictors, simulation and offline calibration

Paths in these commands are relative to the repository root. For [new training and calibration](../REPRODUCE.md#train-and-calibrate-new-models), use the generated model directory. The verification commands below require the [original study files](../DATA_AVAILABILITY.md#original-experiments). The dynamics in `models.sampling` and `models.nova_flow` can also run independently with NumPy.

## Verify the model package

```sh
uv run --locked --extra cpu python -m models.verify --assets ../study_assets
uv run --locked --extra cpu python -m models.verify --assets ../study_assets --dynamics
```

The first command runs on CPU without a compiler. It loads every pair, predicts from zero-valued test inputs, checks positive radii and exact order statistics for the four reference multipliers in each calibration file. The second substitutes one real simulated history from each system's calibration stream. This small test does not measure coverage. The C++17 RK4 solvers compile under `outputs/model_build` with g++ and contraction disabled. On Linux the shared library uses `-fPIC`. On Windows use MinGW-w64. KS uses a NumPy spectral ETDRK4 solver with the original mode cutoff and 32 quadrature points.

### Reading the files

The `model_weights` folder contains 30 matched pairs. Each system has five fits, indexed 0 to 4, with seeds 173 and 641. A fit averages its two seeds. `pairs.csv` links each centre (B) to its selected radius network (R for mean loss, M for maximum loss). The clock fields give the initialization seed, completed AdamW updates for the radius network, elapsed seconds and the clock validity flag. The selection follows Table S32(a). The count of 30 selected radius networks excludes the centres and unselected candidates. The [configuration](../models/training.json) specifies the candidate order and optimizer parameters.

Each NPZ is a tensor dictionary. `tensor_shapes.csv` records the archive, PyTorch key, dimensions and type for every entry. The 60 files contain 1,300 float32 parameter and buffer arrays, including Fourier basis buffers. Read with `numpy.load(path, allow_pickle=False)`. Original checkpoint metadata, pickle payloads and optimizer state are absent. During export, all array bytes, keys, shapes, dtypes and zero-input CPU outputs were checked against the original restricted CPU loads. This test compares two file formats on one device. It does not establish CPU–GPU equivalence.

`normalization.json` supplies training means and population standard deviations by system and fit. Rössler uses one statistic per channel. The field systems share statistics across sites. For Rössler the target uses the first channel. Simulation time and state variables follow the dimensionless model equations.

| Key | State size | History (time × channels) | Leads in saved samples | Sites predicted |
|---|---:|---|---|---:|
| rossler | 3 | 54 × 3 | 5, 14, 27, 54 | 1 |
| two | 72 | 16 × 8 slow variables | 1, 3, 6, 12 | 8 |
| ks | 64 | 16 × 64 | 1, 4, 8, 16 | 64 |

```python
from pathlib import Path
import numpy as np
from models.inference import Frozen, config
from models.sampling import streams, raw, windows

assets = Path("../study_assets")
frozen = Frozen(assets, device="cpu")
c = config("calibration")
g = c["systems"]["ks"]
ids, obs = streams(c, "ks", 8, "cal")
full = raw("ks", g, ids[:1], g["L"] + max(g["H"]))
x, y, _ = windows(c, "ks", (full, obs[:1]), frozen.info("ks", 0)["stats"])
z = frozen.infer("ks", 0, x)
with np.load(assets / "simulation_data/N30/ks_0_cal.npz", allow_pickle=False) as cal:
    q = cal["origin"][:, None]
lower, upper = z[:, 0] - q*z[:, 2], z[:, 0] + q*z[:, 3]
```

The network input has float32 entries with axes (case, time, channel). Output `z` has axes (case, component, lead, site). Components are centre, baseline scale, left radius and right radius in training standard deviations. Floating-point conversion, softplus evaluation, the additive radius offset and seed averaging follow the original inference order. Models keep the original forward mode with zero dropout.

## Optional computation from seeds

Use a new output directory for each command. The first two commands start from seeds. The third is an alternative for readers with the original weights.

```sh
uv run --locked --extra cu130 python -m models.train --output outputs/retraining
uv run --locked --extra cu130 python -m models.calibrate --assets outputs/retraining --device cuda --output outputs/recalibrated
uv run --locked --extra cu130 python -m models.calibrate --assets ../study_assets --device cuda --output outputs/frozen_calibration
```

1. Training uses [training.json](../models/training.json) and the original streams of 32 training and 32 validation families, clean targets, 0.02 observation noise and seven parameter branches. For each system, fit and seed, it trains the B model for 1,000 updates, then times R, M and an auxiliary H objective. The 64-family selection stream scores RR, RM, MR and MM by mean calibrated width across four leads using a 21-point grid. The training driver writes fresh candidate arrays, timing records, normalization, candidate widths and selected pairs under `model_weights/`. Review clock validity flags before interpreting a new run.
2. The original hardware recorded for training was an RTX 4060 Laptop GPU with PyTorch 2.10.0+cu130 and CUDA 13.0. Training requires CUDA graphs, fused AdamW, NVRTC, the CUDA driver and g++. Each timed candidate has a 1.5 s budget, including a timing acceptance test and a possible retry. Across 90 nominal candidate runs this is at least 135 s of timed GPU work, plus simulation, centre fits, compilation, warmup and selection. GPU speed and load affect step counts, the learning-rate path, fitted weights and selection. The paper reports results for the original selected weights.
3. The two calibration commands use newly trained or frozen models respectively. [calibration.json](../models/calibration.json) describes the independent 256 families with four origins and 21 branches per parameter range. Each output `{system}_{panel}_cal.npz` contains dimensionless multipliers by lead. `origin` uses the maximum across branches after sorting sites, `pool` pools sites and branches, and `site` takes the maximum at each site before ranking. `narrow`, `wide`, `latent` and `coarse` use the corresponding altered calibration conditions. The sorted `table` has shape (4, 1024 × sites). Its zero-based reference index is `ceil(0.9 × 257 × 4 × sites) − 1`. Compare outputs to the files in `simulation_data/N30`. CPU calibration is available with `--device cpu`. Allow several GB of working memory. Numerical drift can accumulate under changes in backend, CPU, FFT library or compiler.

## Generate KS inputs for delayed feedback

```sh
uv run --locked --extra cu130 python -m models.branches --assets outputs/retraining --device cuda --role regular --start 0 --panel 0 --output outputs/regular_0_0
uv run --locked --extra cu130 python -m models.branches --assets outputs/retraining --device cuda --role n --start 0 --panel 0 --output outputs/paired_0_0
```

These examples write one 16-family block per call. For full coverage iterate over panels 0–4 and block starts 0, 16, …, 144. Use CUDA for the closest match to the original forward computation. N36 roles `regular` and `warm` use the short and extended prefix, respectively. Its `dev` stream has only 64 families, with starts through 48. N37 role `n` shares a 192-step prefix across the seven signed ramps in [protocol37.json](../models/protocol37.json). The physical simulation uses the original five midpoint microsteps per sample. [protocol36.json](../models/protocol36.json) records the amplitudes, sign streams and role counts.

The generated blocks contain standardized errors `e`, positive radii `lower` and `upper`, and signed scores `x` obtained by division by the radius on the side of the error. Axes are family, issue, lead and site, preceded by branch for N37. The N36 development path masks late errors as in the original implementation. These files are inputs to controller analysis. The commands end before controller evaluation, tuning and statistical inference. A single screening family and panel were exercised for each protocol, including all four N36 amplitudes and seven N37 branches.
