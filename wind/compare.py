"""Compare the replay with printed values at half a unit in the last displayed place."""

import csv
from decimal import Decimal
from pathlib import Path

import pandas as pd

from . import scalar


def report(table13, table31=None, *, tables_only=False):
    checks = []

    def add(item, expected, reproduced):
        # Integral counts are exact. Published percentages are checked in percentage points.
        x = Decimal(expected)
        y = Decimal(str(reproduced))
        tolerance = (
            Decimal(0)
            if "." not in expected
            else Decimal(5).scaleb(x.as_tuple().exponent - 1)
        )
        delta = abs(y - x)
        checks.append(
            {
                "item": item,
                "expected": expected,
                "reproduced": y,
                "absolute_difference": delta,
                "relative_difference": delta / abs(x) if x else "",
                "tolerance": tolerance,
                "status": "PASS" if delta <= tolerance else "FAIL",
            }
        )

    def compare_table(name, results, keys):
        indexed = results.set_index(keys, verify_integrity=True)
        with (
            Path(__file__)
            .with_name(f"reference_{name}.csv")
            .open(encoding="utf-8", newline="") as f
        ):
            expected = list(csv.DictReader(f))
        if len(expected) != len(results):
            raise ValueError(f"Unexpected row count for {name}")
        for row in expected:
            labels = [row[k] for k in keys]
            key = (
                labels[0]
                if len(keys) == 1
                else (labels[0], labels[1], float(labels[2]))
            )
            for column in indexed.columns:
                add(
                    " ".join(["Table", name, *labels, column]),
                    row[column],
                    indexed.loc[key, column],
                )

    compare_table("S13", table13, ["method"])
    if not tables_only:
        roles = pd.read_csv(scalar.R / "roles.csv")
        test = roles[roles.role == "test"]
        add("S8 rows", "20297", roles.n.sum())
        add("S8 switches", "90", roles.events.sum())
        add("S8 held-out rows", "5884", test.n.sum())
        add("S8 held-out switches", "27", test.events.sum())
        model = scalar.read("model.json")
        for label, values in [
            ("mu", ["96050.54619", "96037.66973"]),
            ("sd", ["7.92893", "7.49501"]),
        ]:
            for j, target in enumerate(scalar.C["targets"]):
                add(f"S8 {target} {label}", values[j], model[label][j])
        match = scalar.read("match.json")
        for h, a, c in zip(
            ["0", "1", "2", "4", "8"],
            ["0.065", "0.080", "0.075", "0.065", "0.055"],
            ["1.156260", "1.068559", "1.088945", "1.142622", "1.258805"],
        ):
            add(f"S8 T target h={h}", a, match[h]["alpha"])
            add(f"S8 S multiplier h={h}", c, match[h]["c"])
        add(
            "S8 T development gap",
            "-0.58",
            100 * (match["0"]["T"] / match["0"]["F"] - 1),
        )
        summed = pd.read_csv(scalar.R / "summary.csv", float_precision="round_trip")
        all_records = summed[
            (summed["mask"] == "all") & (summed.axis == "all")
        ].set_index("method")
        add("S8 F onset gain over U", "3.88", all_records.loc["U", "early_pp"])
        add(
            "S8 F pre-width increase over U",
            "18.85",
            100 * (all_records.loc["F", "pre_W"] / all_records.loc["U", "pre_W"] - 1),
        )
        omitted = summed[
            (summed["mask"] == "all") & (summed.axis == "omit") & (summed.method == "T")
        ]
        add("S8 T min omit-one gap", "-4.64", omitted.budget_pct.min())
        add("S8 T max omit-one gap", "-3.38", omitted.budget_pct.max())
        events = pd.read_csv(
            scalar.R / "event_metrics.csv", float_precision="round_trip"
        )
        selected = events[
            (events["mask"] == "all") & (events.method == "F") & (events.site == "both")
        ]
        add("S8 F switch-lead pairs", "108", len(selected))
        add("S8 F failures", "1", selected.steps.isna().sum())
        add("S8 F recovery steps", "23.62", all_records.loc["F", "steps"])
    if table31 is not None:
        compare_table("S31", table31, ["method", "rule", "rho"])
        if not tables_only:
            for name, value in scalar.read("selection.json")["selection"].items():
                add(f"S11.6 selected gain {name}", "0.10", value)
    result = pd.DataFrame(checks)
    scalar.table("numerical_checks.csv", result)
    failures = result[result.status == "FAIL"]
    print(f"{len(result) - len(failures)}/{len(result)} numerical checks passed")
    if not failures.empty:
        print(failures.to_string(index=False))
    return len(failures)
