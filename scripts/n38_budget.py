"""Development-only width calibration. Preserve self-updates. Scale *issued copies* of P."""

from scripts.n38_stats import *


def develop():
    output = R / "dev_caps.npz"
    v0 = np.load(output)["pre"].mean((0, 1))
    rows = []
    for j, H in enumerate([48, 192]):
        for m, name in enumerate(methods):
            for l, h in enumerate(hs):
                for k, rho in enumerate(gains):
                    w = v0[j, k, m, l, 2]
                    p = v0[j, -1, m, l, 3]
                    rows.append(
                        dict(
                            H=H, method=name, h=h, rhoW=rho, rhoP=0.4, dev_W=w, dev_P=p, multiplier=w / p
                        )
                    )
    out = O / "wp4_dev_scaling.csv"
    if not out.exists():
        write("wp4_dev_scaling", rows)
    else:
        np.testing.assert_allclose(pd.read_csv(out).multiplier, [a["multiplier"] for a in rows])
    return v0[..., 2] / v0[:, -1:, :, :, 3]


def compare(scale):
    # e, endpoints are expressed relative to the neural centre in training SD.
    path = R / "dev_scaled_test.npz"
    test = np.load(path)["test"]
    rows = []
    for j, H in enumerate([48, 192]):
        y = readpair("n37", "R", H, "y")[:, :, :, 1:].mean(3)
        for m, name in enumerate(methods):
            for l, h in enumerate(hs):
                w = y[:, :, :, m, l]
                p = y[:, :, -1:, m, l]
                s = test[:, :, j, :, m, l]
                b = boot(
                    np.stack(
                        [
                            w[..., 19],
                            p[..., 20] * scale[j, :, m, l],
                            w[..., 2],
                            s[..., 0],
                            w[..., 6],
                            s[..., 1],
                            w[..., 6] + 20 * w[..., 10],
                            s[..., 1] + 20 * s[..., 2],
                        ],
                        -1,
                    )
                )
                for k, rho in enumerate(gains):
                    a = b[:, k].T
                    row = dict(H=H, method=name, h=h, rhoW=rho, rhoP=0.4, multiplier=scale[j, k, m, l])
                    measures(
                        row,
                        dict(
                            preW=a[0],
                            prePstar=a[1],
                            gap_pct=100 * (a[0] / a[1] - 1),
                            W=a[2] * 100,
                            Pstar=a[3] * 100,
                            deltaC=100 * (a[2] - a[3]),
                            deltaWidth=a[4] - a[5],
                            deltaIS=a[6] - a[7],
                        ),
                    )
                    row["match"] = bool(-2 <= row["gap_pct_lo"] <= row["gap_pct_hi"] <= 2)
                    rows.append(row)
    write("wp4_dev_matched", rows)


if __name__ == "__main__":
    compare(develop())
