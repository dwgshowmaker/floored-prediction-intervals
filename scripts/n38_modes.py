from scripts.n38_stats import *


def main():
    with np.load(R / "mode_terms.npz") as f:
        out = f["raw"]
        nf = f["labels"].tolist()
    rows = []
    for k, H in enumerate([48, 192]):
        for m, method in enumerate(methods):
            for j, h in enumerate(hs):
                for i, ramp in enumerate([4, 8, 16]):
                    v = out[:, :, k, m, j, 2 * i : 2 * i + 2].mean(2)
                    a = boot(v)
                    a[..., :8] *= 100
                    for u, label in enumerate(["Q1", "Q2", "Q3", "Q4", "all", "Q4-Q1"]):
                        z = a[:, u] if u < 4 else a.mean(1) if u == 4 else a[:, -1] - a[:, 0]
                        rows.append(
                            measures(
                                dict(H=H, method=method, h=h, ramp=ramp, group=label), dict(zip(nf, z.T))
                            )
                        )
    table = write("wp2_mode_buffer", rows)
    np.testing.assert_allclose(table.phi123 + table.phiRest, table.loss - table.lossFixed, atol=1e-10)
    assert table.query("group=='Q4-Q1'").uniformExtra.abs().max() < 1e-12


if __name__ == "__main__":
    main()
