"""Post-opening W25 arithmetic. Not part of the twelve tests. No new simulations."""

import numpy as np
import pandas as pd
from scripts.stats37 import draws, with_intervals, read_blocks, paired_vectors
from scripts.stats37 import RUN as r, OUT as o, ROOT, yaml

c = yaml.safe_load((ROOT / "configs/nova37.yaml").read_bytes())


def main():
    data, _ = read_blocks()
    p, f = draws(c)
    joint = (p[:, :, None] * f[:, None, :]).reshape(len(p), -1)
    labels = ["O", "X", "W", "P", "C10", "C01"]
    rows = []
    for name in labels:
        # Compute the same contrasts for policy coverage by taking that policy
        # as the response. paired_vectors computes columns 3 minus 1.
        single = {}
        for key, t in data.items():
            z = np.zeros_like(t[..., :4])
            z[..., 3] = t[..., labels.index(name)]
            single[key] = z
        early = paired_vectors(single, "early", 0)
        common = paired_vectors(single, "common8", 0)
        for m, method in enumerate(["AC", "MP"]):
            for key in early:
                u, w = early[key][m], common[key][m]
                rows.append(
                    (
                        dict(method=method, id=key, component=name),
                        dict(full=u, common=w, windowShift=u - w),
                    )
                )
    ref = paired_vectors(data, "early", 0)
    ref8 = paired_vectors(data, "common8", 0)
    for m, method in enumerate(["AC", "MP"]):
        for key in ref:
            u, w = ref[key][m], ref8[key][m]
            rows.append(
                (dict(method=method, id=key, component="N"), dict(full=u, common=w, windowShift=u - w))
            )
    res = with_intervals(rows, joint)
    tab = res.set_index(["method", "id", "component"])
    official = pd.read_csv(o / "tests.csv").set_index(["method", "id"])
    for m, k in official.index:
        loc = tab.loc[(m, k, "N")]
        assert abs(loc.full - official.loc[(m, k), "pp"]) < 1e-10
        for col in ["full", "common", "windowShift"]:
            assert abs(loc[col] - tab.loc[(m, k, "P"), col] + tab.loc[(m, k, "X"), col]) < 1e-10
    raw = np.zeros((5, 160, 16, 6))
    for i in range(0, 160, 16):
        for j in range(5):
            with np.load(r / f"b{i:03d}_p{j}.npz") as d:
                raw[j, i : i + 16] = d["hits"][3:5, 0, 0, 3].mean(0) * 100 / 64
    moment = []
    for t in range(16):
        _, x, w, p, ten, one = np.moveaxis(raw[:, :, t], -1, 0)
        moment.append(
            (
                dict(t=t),
                dict(
                    N=p - x,
                    G=w - x,
                    Psi=p - w,
                    preOnlyMinusX=ten - x,
                    bridgeOnlyMinusX=one - x,
                    bridgeLast=p - ten,
                    preLast=p - one,
                ),
            )
        )
    instant = with_intervals(moment, joint)
    timeline = pd.read_csv(o / "timeline.csv").query(
        'method=="AC" and history=="S" and h==16 and sign==0 and ramp==8'
    )
    np.testing.assert_allclose(instant.N, timeline.N, atol=1e-10)
    res.to_csv(o / "exploratory_components.csv", index=False)
    instant.to_csv(o / "exploratory_ac16.csv", index=False)


if __name__ == "__main__":
    main()
