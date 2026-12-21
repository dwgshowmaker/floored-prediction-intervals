"""Run controller parity on the original unit tests or supplied N36 fixtures."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import casts, ctrl, dyn, mp_parameters, oracle

KS_LEADS = (1, 4, 8, 16)
TOL = 1e-10


def _check(name, method, h, src, z, d, q, rule="R", **options):
    baseline = options.get("ref")
    native = ctrl(
        src[:, None], z[None, :, None], d[None, :, None], h, q, rule, **options
    )
    if baseline is not None:
        options["ref"] = baseline[0, :, 0]
    scalar = oracle(src, z, d, h, q, rule, **options)
    actual = native[0, :, 0]
    mismatches = (actual[:, 12:14] != scalar[:, 12:14]).sum(0)
    delta = float(np.max(np.abs(actual - scalar)))
    result = dict(
        case=name,
        method=method,
        h=h,
        rule=rule,
        floor=q,
        path=options.get("path", -1),
        lag=options.get("lag", 0),
        dl=options.get("dl", 0),
        issues=len(z),
        max_abs_error=delta,
        atol=TOL,
        lower_mismatches=int(mismatches[0]),
        upper_mismatches=int(mismatches[1]),
        status="PASS" if delta <= TOL and not mismatches.any() else "FAIL",
    )
    return result, native


def regression():
    """Keep smoke tests separate from the nine sequences of Supplement S3.6."""
    rng = np.random.default_rng(1240000000)
    src = rng.normal(size=(256, 1))
    x = rng.normal(size=(1, 192, 1))
    d = np.sin(x)
    rows = []
    for h in KS_LEADS:
        args = ("test_base", "sine", h, src[:, 0], x.ravel(), d.ravel())
        row, X = _check(*args, 0)
        rows.append(row)
        for path in [-1, 0, 1, 2, 3, 4]:
            rows.append(_check(*args, 1, path=path, ref=X)[0])
    s = np.tile([-0.2, 0.2], 128)
    z = np.zeros(96)
    z[0] = 3
    for h in KS_LEADS:
        for lag, dl in ((0, 0), (8, 0), (8, 8), (16, 0), (16, 16)):
            row, result = _check(
                "extra36", "zero", h, s, z, np.zeros(96), 1, "B", lag=lag, dl=dl
            )
            state = result[0, :, 0]
            np.testing.assert_array_equal(state[h + lag, 7:9], [0, 0.95])
            np.testing.assert_array_equal(state[: h + lag, 18:20], 0)
            np.testing.assert_allclose(state[: h + dl, 14], 0.08, atol=1e-12, rtol=0)
            np.testing.assert_allclose(state[h + dl, 14], 1.2, atol=1e-12, rtol=0)
            rows.append(row)
    return rows


def parity(fixtures):
    """Use all 24 local issues at three leads and two methods in each case."""
    import pandas as pd

    data = pd.read_csv(
        fixtures,
        converters={k: float for k in ("x0", "x1", "x2", "x3")},
        dtype={"case": str},
    )
    if (
        data.shape != (9 * 280, 6)
        or data.columns[0] != "case"
        or data["case"].nunique() != 9
    ):
        raise ValueError(
            "Expected nine cases, 280 rows per case, with four consecutive score columns."
        )
    rows = []
    targets = []
    for case, group in data.groupby("case"):
        time = group.iloc[:, 1].to_numpy(dtype=float)
        if len(group) != 280 or not (np.diff(time) == 1).all():
            raise ValueError(f"Invalid ordering or length for case {case}.")
        a = group.iloc[:, 2:].to_numpy(dtype=float)[:, :, None]
        src, v = a[:256], a[None, 256:]
        leads = [1, 2, 3, 4]
        ac = dyn(src, leads, v, 1)
        mp = casts(src, leads, v, mp_parameters(src))[1]
        for method in ("AC", "MP"):
            for h in (1, 2, 4):
                j = h - 1
                D = ac[j][..., 0] if method == "AC" else mp[j]
                z = v[0, :, j, 0]
                row, V = _check(case, method, h, src[:, j, 0], z, D[0, :, 0], 0)
                rows.append(row)
                # R reference outputs have a shorter, lead-dependent support.
                for t in range(255 + h, 277):
                    i = t - 256
                    hit = not V[0, i, 0, 12:14].any()
                    targets.append(
                        dict(case=case, method=method, h=h, t=t, target=z[i], local=hit)
                    )
    if sum(r["issues"] for r in rows) != 9 * 24 * 3 * 2:
        raise ValueError("Incomplete parity run.")
    return rows, targets


def s22(targets, reference):
    """Summarise reference hit decisions on exactly the matched S10.3 rows."""
    import pandas as pd

    keys = ["case", "method", "h", "t"]
    base = pd.read_csv(reference, dtype={"case": str, "L": str, "U": str, "D": str})
    for col in ("L", "U", "D"):
        base[col] = base[col].astype(float)
    joined = pd.DataFrame(targets).merge(
        base[keys + ["L", "U", "D"]], on=keys, how="left", validate="one_to_one"
    )
    if joined[["L", "U"]].isna().any().any():
        raise ValueError("Missing reference pair or endpoint at an eligible issue.")
    joined["reference"] = (joined.L <= joined.target) & (joined.target <= joined.U)
    rows = []
    for method, group in joined.groupby("method"):
        for h, z in [*group.groupby("h"), ("All", group)]:
            rows.append(
                dict(
                    method=method,
                    lead=h,
                    pairs=len(z),
                    reference_only=int((z.reference & ~z.local).sum()),
                    local_only=int((~z.reference & z.local).sum()),
                    disagree=int((z.reference != z.local).sum()),
                    crossed=int((z.L > z.U).sum()),
                    missing_D=int(z.D.isna().sum()),
                )
            )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="CSV of Python/C++ comparisons")
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Original nine-case score CSV (otherwise run unit-test signals)",
    )
    parser.add_argument(
        "--reference", type=Path, help="R output from reference.R for S22b"
    )
    parser.add_argument("--table-output", type=Path, help="Separate CSV for S22b")
    args = parser.parse_args()
    if args.reference and not args.fixtures:
        parser.error("--reference requires --fixtures")
    if args.table_output and not args.reference:
        parser.error("--table-output requires --reference")
    paths = [p.resolve() for p in vars(args).values() if p]
    if len(set(paths)) != len(paths):
        parser.error("Choose distinct input and output paths.")
    if args.fixtures:
        print("N36 parity on supplied sequences. Verify the provenance of this input.")
        print("Fixture SHA-256", sha256(args.fixtures.read_bytes()).hexdigest())
        rows, targets = parity(args.fixtures)
    else:
        print(
            "Regression on test_base and extra36 signals. The nine S3.6 sequences require --fixtures."
        )
        rows = regression()
    if args.output:
        write_csv(args.output, rows)
    print(
        "Comparisons",
        len(rows),
        "issues",
        sum(r["issues"] for r in rows),
        "maximum absolute error",
        max(r["max_abs_error"] for r in rows),
        "per-tail disagreements",
        sum(r["lower_mismatches"] + r["upper_mismatches"] for r in rows),
    )
    if any(r["status"] != "PASS" for r in rows):
        raise SystemExit("Controller parity failed.")
    if args.reference:
        print("Reference SHA-256", sha256(args.reference.read_bytes()).hexdigest())
        table = s22(targets, args.reference)
        for row in table:
            print(row)
        if args.table_output:
            write_csv(args.table_output, table)


if __name__ == "__main__":
    main()
