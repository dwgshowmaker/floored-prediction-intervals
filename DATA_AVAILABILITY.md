# Data and code availability

Version 1.0.0 pairs the software in this repository with `floored-data-v1.0.0.zip`. The software uses the [BSD 3-Clause License](LICENSE). The original data and model weights use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The two packages are distributed separately.

The companion archive includes family and fit summaries, reference calibration arrays, selected physical fields, derived pressure statistics, plotting data, protocols and tensor-only model weights. Its README and manifests give fields, shapes, dtypes and checksums. Unselected models, most raw integration steps, intermediate inference caches and compiler binaries are omitted. See [reproduction limits](REPRODUCE.md#limits).

The [Causal Chamber records](https://github.com/juangamella/causal-chamber/tree/main/datasets/wt_changepoints_v1) are independently available. The [wind guide](docs/wind.md) gives the download, checksum, license, citation and transformation steps. Neither raw records nor third-party R sources are part of this distribution.

## Verify and install the data

This version identifies the matching file by its name and SHA-256 digest. A public data record link is pending. The quick check and study reproductions require the companion archive.

Save the ZIP in the parent of the software directory. With the project environment installed, run the following from the software directory.

```sh
uv run --locked python -m scripts.assets --source ../floored-data-v1.0.0.zip --sha256 f559b85df1b0131c5d73e91eff3c980e19a7794cd4cc39731fd661b53481d1cc
```

The installer verifies the ZIP, checks every extracted file and refuses to replace an existing data directory. To check a manually extracted copy in the sibling directory `zenodo_assets/`, run `uv run --locked python -m scripts.assets`.

## Attribution

Copyright © 2026 Floored Prediction Intervals. When reusing the data or model weights, credit **Floored Prediction Intervals**, include the source and license links where available, and identify changes. Retain the separate [wind-tunnel attribution](docs/wind.md) for the derived pressure statistics. The companion package includes the full data license and a suggested citation.
