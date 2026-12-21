from scripts.n38_stats import *


def summarize():
    rows = []
    physical = []
    for kind in ["time", "space"]:
        mse, y = [
            np.concatenate(
                [np.load(R / f"grid_{i}.npz")[kind + key] for i in range(0, 160, 16)], axis=axis
            )
            for key, axis in [("mse", 1), ("", 4)]
        ]
        for b, sg in [
            (slice(1, None), "both"),
            (slice(1, 2), "minus"),
            (slice(2, None), "plus"),
            (slice(0, 1), "fixed"),
        ]:
            for t in [0, 1, 4, 8, 16]:
                sq = mse[b, :, t].mean(0)
                a = np.sqrt(boot(np.broadcast_to(sq, (5, 160))))
                physical.append(
                    measures(
                        dict(grid=kind, sign=sg, lead=t, max_family_rms=np.sqrt(sq).max()), dict(RMS=a)
                    )
                )
            z = np.moveaxis(y[:, b].mean(1), 3, 1)
            for m, name in enumerate(methods):
                for j, h in enumerate(["8", "16", "equal"]):
                    v = z[:, :, m]
                    x = boot(v[:, :, j] if j < 2 else v.mean(2))
                    a, d = met(x[..., 0]), met(x[..., 1])
                    row = dict(grid=kind, sign=sg, method=name, h=h)
                    for key in a:
                        row["base_" + key] = a[key][0]
                        row[key] = d[key][0]
                        value(row, "delta_" + key, d[key] - a[key])
                    for k, pol0 in enumerate(pol):
                        value(row, "flip_" + pol0, 100 * x[:, k, 2])
                    rows.append(row)
    write("wp5_convergence", rows)
    write("wp5_physical", physical)


if __name__ == "__main__":
    summarize()
