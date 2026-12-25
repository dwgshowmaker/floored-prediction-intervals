# Floored prediction intervals under delayed feedback

A floor on prediction intervals can prevent a miss today and remove the signal to widen tomorrow. This repository studies that feedback loop in a drifting Kuramoto–Sivashinsky (KS) field and includes a wind-tunnel replay.

**Version 1.0.0** · [Training and reproduction](REPRODUCE.md) · [Data availability](DATA_AVAILABILITY.md) · [Citation](CITATION.cff)

## Try four forecasts

Run from the repository root with [uv](https://docs.astral.sh/uv/). Both examples generate their own inputs on the CPU using Python and NumPy.

```sh
uv sync --locked
uv run --locked python -m examples.delayed_feedback
```

```text
Hits: X=3/4   W=4/4   P=2/4
```

The baseline **X** misses the first score, 0.995. The shadow policy **W** widens X while retaining X's feedback. The self-updated policy **P** records a hit and loses the signal to widen. Two forecasts later, W covers 1.1 and P misses it.

Disable the floor to make all three policies agree, or simulate a 32-step field at 64 sites with the KS solver.

```sh
uv run --locked python -m examples.delayed_feedback --floor 0
uv run --locked python -m examples.ks_field
```

## Coverage after drift

In the KS amplitude experiment, W improved onset coverage while P reduced it relative to X. At 1.5 times the calibration radius, we averaged site coverage across five fits and 160 trajectory families. Leads 8 and 16 have equal weight, each over its first 8 or 16 forecasts after onset.

| Score predictor | Baseline X | Shadow W | Self-updated P |
|---|---:|---:|---:|
| AC | 72.81% | 85.03% | 54.26% |
| MP | 79.19% | 89.57% | 54.64% |

## Where to start

- [Run the CPU tests](REPRODUCE.md#cpu-tests) or inspect the [controller implementation](docs/controller.md).
- [Train and calibrate new models](REPRODUCE.md#train-and-calibrate-new-models) from simulated trajectories on a CUDA GPU.
- [Replay the wind-tunnel study](docs/wind.md) using measurements from the original provider.
- [Check the paper tables](REPRODUCE.md#check-the-paper-tables) with the original study files. The [3,649 reported checks](docs/discrepancies.md) require inputs outside this repository.

## License

Code is licensed under [BSD 3-Clause](LICENSE). Original reference data and example datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and data terms](DATA_AVAILABILITY.md#licenses) and [third-party notices](THIRD_PARTY_NOTICES.md).
