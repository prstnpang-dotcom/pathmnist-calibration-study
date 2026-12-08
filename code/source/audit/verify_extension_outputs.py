"""Verify signed-off extension scores, prediction sets, and effect estimates."""

import argparse
import csv
import gzip
from hashlib import file_digest
from itertools import groupby
import json
from math import ceil, inf, isclose, isnan
from pathlib import Path

import numpy as np


GROUPS = {"Overall": tuple(range(9)), "G1": (0, 1, 2), "G2": (1, 2, 3),
          "G3": (2, 3, 4), "G4": (3, 4, 5), "G5": (4, 5, 6, 7, 8)}
BUDGETS = (32, 64, 128, 256)
METHODS_A = ("FedCP", "GC-FCP-25", "GC-FCP-250", "GC-FCP-2500")
METHODS_B = ("local_split_cp", "source_plus_correction")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_approved_run(args):
    plan = args.design.parent.parent / "EXPERIMENT_PLAN.md"
    approval = load_json(plan.with_name("APPROVAL.json"))
    if not approval.get("confirmed_by_user") or approval.get("plan_sha256") != digest(plan):
        raise ValueError("No authorization that matches the current project plan")
    started = load_json(args.run / "run_started.json")
    if started["approval"] != approval:
        raise ValueError("Run did not use this approval record")
    design = load_json(args.design / "design.json")
    if started["data_evidence"] != design or digest(args.archive) != design["archive_sha256"]:
        raise ValueError("Run does not match checked design and archive hashes")
    done = load_json(args.run / "run_completed.json")
    for stem, name in (
        ("source_model", "source_model.pt"), ("source_thresholds", "source_thresholds.json"),
        ("predictions_a", "predictions_a.csv.gz"), ("predictions_b", "predictions_b.csv.gz"),
        ("scores", "scores.npz"),
    ):
        if done[f"{stem}_sha256"] != digest(args.run / name):
            raise ValueError(f"Completed-run hash mismatch: {name}")


def role_ids(design):
    metadata = load_json(design / "design.json")
    for name, field in (("assignments.csv.gz", "assignments_sha256"),
                        ("target_budget_order.csv", "target_budget_order_sha256")):
        if metadata[field] != digest(design / name):
            raise ValueError(f"Design hash mismatch: {name}")
    with gzip.open(design / "assignments.csv.gz", "rt", newline="", encoding="utf-8") as source:
        return {role: [int(row["archive_index"]) for row in rows]
                for role, rows in groupby(csv.DictReader(source), key=lambda row: row["role"])}


def set_masks(condition):
    result = np.zeros(condition.shape[0], dtype=int)
    for label in range(9):
        result |= condition[:, label].astype(int) << label
    return result


def measures(masks, labels):
    return np.column_stack((
        (masks >> labels) & 1,
        [int(x).bit_count() for x in masks],
        masks == 0,
    )).astype(float)


def metric_map(values, predictions):
    result = {}
    for group, classes in GROUPS.items():
        selected = values[np.isin(predictions, classes)]
        averages = selected.mean(axis=0) if len(selected) else [np.nan] * 3
        for name, mean in zip(("coverage", "size", "empty"), averages):
            result[f"{name}_{group}"] = float(mean)
    minimum = np.min([result[f"coverage_{group}"] for group in GROUPS if group != "Overall"])
    result["worst_coverage"] = minimum
    result["worst_shortfall"] = np.maximum(0, 0.90 - minimum)
    return result


def verify_arrays(archive, arrays, roles):
    label_keys = {"source_cal": "val_labels", "source_test": "val_labels", "target": "test_labels"}
    with np.load(archive, allow_pickle=False) as source:
        for kind, key in label_keys.items():
            base_labels = source[key].reshape(-1)
            expected_ids = np.arange(len(base_labels)) if kind == "target" else roles[kind]
            if not np.array_equal(arrays[f"{kind}_indices"], expected_ids):
                raise ValueError(f"Score IDs differ from design for {kind}")
            if not np.array_equal(arrays[f"{kind}_labels"], base_labels[expected_ids]):
                raise ValueError(f"Labels differ from archive for {kind}")
            matrix = arrays[f"{kind}_scores"]
            if (matrix.shape != (len(expected_ids), 9) or not np.isfinite(matrix).all()
                    or not ((0 <= matrix) & (matrix <= 1)).all()):
                raise ValueError(f"Invalid score matrix for {kind}")


def verify_rows(rows, ids, labels, predicted, masks, threshold=None):
    rows = list(rows)
    if len(rows) != len(ids):
        raise ValueError(f"Expected {len(ids)} per-test rows, found {len(rows)}")
    for i, (row, label, pred, mask) in enumerate(zip(rows, labels, predicted, masks)):
        actual = (row["record_id"], int(row["true_label"]), int(row["pred_label"]), int(row["set_mask"]))
        expected = (ids[i], label, pred, mask)
        if actual != expected or (threshold is not None and float(row["threshold"]) != threshold[i]):
            raise ValueError(f"Wrong label, predicted membership, threshold or mask: {actual} != {expected}")


def cp_quantile(scores):
    rank = ceil((len(scores) + 1) * .9)
    return sorted(scores)[rank - 1] if rank <= len(scores) else inf


def verify_a(run, arrays, thresholds):
    metrics = {}
    n_verified = 0
    cohort_map = {"source": ("source_test", "val"), "external": ("target", "test")}
    with gzip.open(run / "predictions_a.csv.gz", "rt", newline="", encoding="utf-8") as source:
        for (cohort, method), rows in groupby(csv.DictReader(source), key=lambda row: (row["cohort"], row["method"])):
            if method not in METHODS_A or (cohort, method) in metrics:
                raise ValueError(f"Unexpected A cohort and method group: {cohort}, {method}")
            kind, prefix = cohort_map[cohort]
            ids = [f"{prefix}:{i}" for i in arrays[f"{kind}_indices"]]
            labels, scores = (arrays[f"{kind}_{suffix}"] for suffix in ("labels", "scores"))
            prediction = scores.argmin(axis=1)
            cutoff = thresholds[method][prediction]
            masks = set_masks(scores <= cutoff[:, None])
            verify_rows(rows, ids, labels, prediction, masks, cutoff)
            metrics[(cohort, method)] = metric_map(measures(masks, labels), prediction)
            n_verified += len(ids)
    if set(metrics) != {(cohort, method) for cohort in cohort_map for method in METHODS_A}:
        raise ValueError("Missing A cohort and method combination")
    return metrics, n_verified


def verify_b(run, arrays, thresholds, roles):
    test = np.asarray(roles["target_test"])
    ids = [f"test:{i}" for i in test]
    scores, labels = arrays["target_scores"], arrays["target_labels"]
    predicted = scores.argmin(axis=1)
    residual_matrix = scores - thresholds["GC-FCP-250"][predicted, None]
    reserved = sorted(roles["target_reserve"])
    with (run / "target_thresholds.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    actual_thresholds = {(int(x["repeat"]), int(x["budget"])): (float(x["local_q"]), float(x["correction_q"]))
                         for x in rows}
    if len(actual_thresholds) != len(rows) or set(actual_thresholds) != {(r, b) for r in range(30) for b in BUDGETS}:
        raise ValueError("Wrong number of B threshold pairs")
    true_scores = scores[np.arange(len(labels)), labels]
    true_residuals = residual_matrix[np.arange(len(labels)), labels]
    all_thresholds = {}
    for repeat in range(30):
        permutation = np.random.default_rng(271200 + repeat).permutation(reserved)
        for budget in BUDGETS:
            selected = permutation[:budget]
            local = cp_quantile(true_scores[selected])
            correction = cp_quantile(true_residuals[selected])
            if (local, correction) != actual_thresholds[(repeat, budget)]:
                raise ValueError(f"Wrong B cutoff from {budget} calibration labels at repeat {repeat}")
            all_thresholds[(repeat, budget, "local_split_cp")] = local
            all_thresholds[(repeat, budget, "source_plus_correction")] = correction
    all_thresholds[(-1, 0, "source_direct")] = 0
    observed = set()
    sums = {}
    with gzip.open(run / "predictions_b.csv.gz", "rt", newline="", encoding="utf-8") as source:
        for key, rows in groupby(csv.DictReader(source), key=lambda row: (int(row["repeat"]), int(row["budget"]), row["method"])):
            if key not in all_thresholds or key in observed:
                raise ValueError(f"Wrong or repeated B configuration in rows: {key}")
            _, budget, method = key
            matrix = scores if method == "local_split_cp" else residual_matrix
            mask = set_masks(matrix[test] <= all_thresholds[key])
            verify_rows(rows, ids, labels[test], predicted[test], mask)
            values = measures(mask, labels[test])
            sums[(budget, method)] = sums.get((budget, method), 0) + values
            observed.add(key)
    if observed != set(all_thresholds):
        raise ValueError("Missing B prediction configuration")
    metrics = {key: metric_map(value / (1 if key[0] == 0 else 30), predicted[test])
               for key, value in sums.items()}
    return metrics, len(observed) * len(test)


def compare_report(report, metrics_a, metrics_b):
    def verify_contrast(csv_name, key_column, expected):
        checked = set()
        with (report / csv_name).open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                key = row[key_column], row["metric"]
                if key in checked or key not in expected:
                    raise ValueError(f"Duplicate or unknown report estimate: {csv_name}, {key}")
                checked.add(key)
                estimate = float("nan") if row["estimate"] == "NA" else float(row["estimate"])
                expected_value = expected[key]
                if not ((isnan(estimate) and isnan(expected_value)) or isclose(estimate, expected_value, rel_tol=0, abs_tol=1e-12)):
                    raise ValueError(f"Analysis estimate mismatch: {row}, expected {expected_value}")
        if checked != set(expected):
            raise ValueError(f"Missing report estimates: {csv_name}, {set(expected) - checked}")
    a_pairs = {(method, metric): value - metrics_a[("source", method)][metric]
               for method in METHODS_A for metric, value in metrics_a[("external", method)].items()}
    b_pairs = {(str(budget), metric): value - metrics_b[(budget, "local_split_cp")][metric]
               for budget in BUDGETS for metric, value in metrics_b[(budget, "source_plus_correction")].items()}
    verify_contrast("a_shift.csv", "method", a_pairs)
    verify_contrast("b_paired_difference.csv", "budget", b_pairs)


def json_number(value):
    return None if isnan(value) else float(value)


def verify(args):
    verify_approved_run(args)
    roles = role_ids(args.design)
    thresholds = {key: np.asarray(value) for key, value in
                  load_json(args.run / "source_thresholds.json")["by_predicted_class"].items()}
    with np.load(args.run / "scores.npz", allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    verify_arrays(args.archive, arrays, roles)
    a, n_a = verify_a(args.run, arrays, thresholds)
    b, n_b = verify_b(args.run, arrays, thresholds, roles)
    if args.report:
        compare_report(args.report, a, b)
    primary = b[(128, "source_plus_correction")]
    reference = b[(128, "local_split_cp")]
    print(json.dumps({
        "status": "verified", "A_prediction_rows": n_a, "B_prediction_rows": n_b,
        "B_verified_threshold_pairs": 30 * len(BUDGETS), "report_point_estimates_checked": bool(args.report),
        "A_primary_shortfall_shift": json_number(a[("external", "GC-FCP-250")]["worst_shortfall"]
                                               - a[("source", "GC-FCP-250")]["worst_shortfall"]),
        "B_primary_coverage_difference": json_number(primary["coverage_Overall"] - reference["coverage_Overall"]),
        "B_primary_set_size_difference": json_number(primary["size_Overall"] - reference["size_Overall"]),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--report", type=Path)
    verify(parser.parse_args())
