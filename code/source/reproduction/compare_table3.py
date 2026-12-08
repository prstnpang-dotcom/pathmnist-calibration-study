"""Compare the author-style numeric table to the published PathMNIST values."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd


# Overall then groups G1–G5, plus the five group sizes. The paper omits size
# SEs below .01, so use the preregistered .01 upper bound for omitted values.
PAPER = {
    "cp": (
        [.901, .888, .885, .879, .935, .895], [.001] * 6,
        [1.00] * 5, [.01] * 5,
    ),
    "fedcp": (
        [.905, .892, .889, .883, .937, .900], [.001] * 6,
        [1.01, 1.01, 1.02, 1.01, 1.02], [.01] * 5,
    ),
    "gcfcp_delta_25": (
        [.876, .891, .890, .880, .895, .853], [.002, .002, .003, .003, .004, .003],
        [1.12, 1.14, 1.15, 1.07, 1.01], [.01, .01, .09, .09, .05],
    ),
    "gcfcp_delta_250": (
        [.908, .913, .910, .911, .911, .898], [.001] * 6,
        [1.07, 1.08, 1.11, .98, 1.03], [.01] * 5,
    ),
    "gcfcp_delta_2500": (
        [.909, .913, .910, .910, .912, .900], [.001] * 6,
        [1.07, 1.08, 1.11, .98, 1.03], [.01] * 5,
    ),
}
GROUPS = [f"G{i}" for i in range(1, 6)]


def compare(method, group, metric, paper_value, paper_se, row):
    if group == "overall":
        prefix = "marg_cov"
    else:
        prefix = f"{group}_{'cov' if metric == 'coverage' else 'set_size'}"
    run_value = float(row[f"{prefix}_mean"])
    run_se = float(row[f"{prefix}_se"])
    digits, floor = (3, .005) if metric == "coverage" else (2, .05)
    tolerance = max(floor, 2 * math.hypot(paper_se, run_se))
    return {
        "method": method,
        "group": group,
        "metric": metric,
        "paper_value": paper_value,
        "paper_se": paper_se,
        "run_value": run_value,
        "run_se": run_se,
        "difference": run_value - paper_value,
        "rounded_difference": round(round(run_value, digits) - paper_value, digits),
        "tolerance": tolerance,
        "within_tolerance": abs(run_value - paper_value) <= tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numeric_table", type=Path)
    parser.add_argument("raw_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = pd.read_csv(args.raw_results)
    numeric = pd.read_csv(args.numeric_table).set_index("method_key", verify_integrity=True)
    required_seeds = set(range(114514, 114564))
    if set(raw.method_key) != PAPER.keys() or any(
        len(group) != 50 or set(group.seed) != required_seeds
        for _, group in raw.groupby("method_key")
    ):
        raise ValueError("This comparison requires all 50 author seeds for each Table 3 method.")
    if set(raw.n_cal) != {8592} or set(raw.n_test) != {8592}:
        raise ValueError("The run did not use the two 8,592-row author splits.")

    records = []
    for method, (cov, cov_se, size, size_se) in PAPER.items():
        row = numeric.loc[method]
        for group, value, error in zip(["overall", *GROUPS], cov, cov_se):
            records.append(compare(method, group, "coverage", value, error, row))
        for group, value, error in zip(GROUPS, size, size_se):
            records.append(compare(method, group, "set_size", value, error, row))

    by_metric = pd.DataFrame(records)
    by_metric.to_csv(args.output / "table3-comparison.csv", index=False)
    fedcp = numeric.loc["fedcp"]
    group_cov = [f"{group}_cov_mean" for group in GROUPS]
    patterns = {
        "fedcp_overall_at_least_90_some_groups_below_90": bool(
            fedcp.marg_cov_mean >= .90 and fedcp[group_cov].min() < .90
        ),
        "delta25_worst_group_below_delta250": bool(
            numeric.loc["gcfcp_delta_25", group_cov].min()
            < numeric.loc["gcfcp_delta_250", group_cov].min()
        ),
        "delta2500_G3_above_fedcp_G3": bool(
            numeric.loc["gcfcp_delta_2500", "G3_cov_mean"] > fedcp.G3_cov_mean
        ),
    }
    summary = {
        "rows_within_tolerance": int(by_metric.within_tolerance.sum()),
        "comparison_rows": len(by_metric),
        "rounded_exact_matches": int(by_metric.rounded_difference.eq(0).sum()),
        "patterns": patterns,
        "numeric_acceptance": bool(by_metric.within_tolerance.all()),
        "pattern_acceptance": all(patterns.values()),
        "measured_method_seconds": raw.groupby("method_key").runtime_sec.agg(
            ["sum", "mean", "min", "max"]
        ).to_dict(orient="index"),
    }
    (args.output / "table3-acceptance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
