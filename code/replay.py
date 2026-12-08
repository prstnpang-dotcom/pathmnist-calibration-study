"""Recalculate the paper's point estimates from retained predictions and thresholds."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
GROUPS = (range(3), range(1, 4), range(2, 5), range(3, 6), range(4, 9))
METHODS = ("local_split_cp", "source_plus_correction", "penalized")
CHECKS = []


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(name, actual, expected, tolerance=1e-10):
    difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if not np.isfinite(difference) or difference > tolerance:
        raise ValueError(f"{name}: difference {difference} exceeds {tolerance}")
    CHECKS.append({"check": name, "max_absolute_difference": difference})


def verify_inputs():
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())
    for item in manifest:
        digest = hashlib.sha256((ROOT / item["file"]).read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Changed retained file: {item['file']}")
    return len(manifest)


def group_flags(prediction):
    return [np.ones(len(prediction), dtype=bool)] + [
        np.isin(prediction, list(group)) for group in GROUPS
    ]


def source_transfer():
    raw = rows(ROOT / "data/main/predictions_a.csv.gz")
    expected = rows(ROOT / "results/main/table2_source_external.csv")
    output = []
    for cohort, method in sorted({(r["cohort"], r["method"]) for r in raw}):
        block = [r for r in raw if (r["cohort"], r["method"]) == (cohort, method)]
        truth = np.array([int(r["true_label"]) for r in block])
        prediction = np.array([int(r["pred_label"]) for r in block])
        masks = np.array([int(r["set_mask"]) for r in block])
        hit = (masks & (1 << truth)) != 0
        size = np.array([int(m).bit_count() for m in masks])
        for group, member in zip(("Overall", "G1", "G2", "G3", "G4", "G5"), group_flags(prediction)):
            reference = next(r for r in expected if (r["cohort"], r["method"], r["group"]) == (cohort, method, group))
            coverage, set_size = hit[member].mean(), size[member].mean()
            check(f"A/{cohort}/{method}/{group}", [coverage, set_size],
                  [float(reference["coverage"]), float(reference["set_size"])])
            output.append(dict(cohort=cohort, method=method, group=group,
                               coverage=float(coverage), set_size=float(set_size)))
    return output


def target_masks():
    reference = rows(ROOT / "data/main/c_test.csv")
    truth = np.array([int(r["true_label"]) for r in reference])
    prediction = np.array([int(r["pred_label"]) for r in reference])
    matrices = {}
    with gzip.open(ROOT / "data/main/c_masks.csv.gz", "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader)[3:] != [r["record_id"] for r in reference]:
            raise ValueError("Prediction columns do not match the test record order")
        for draw, budget, method, *values in reader:
            key = (method, int(budget))
            if key not in matrices:
                matrices[key] = np.full((30, len(truth)), -1, dtype=np.int16)
            index = int(draw)
            if not 0 <= index < 30 or np.any(matrices[key][index] != -1):
                raise ValueError("Duplicate or invalid labeling draw")
            matrices[key][index] = np.asarray(values, dtype=np.int16)
    if len(matrices) != 24 or any(np.any((m < 0) | (m > 511)) for m in matrices.values()):
        raise ValueError("Incomplete or invalid six-method, four-budget prediction sets")
    check("test patch count", len(truth), 5744, 0)
    size_lookup = np.array([i.bit_count() for i in range(512)])
    expected = rows(ROOT / "results/main/c_budget_summary.csv")
    summary = []
    for (method, budget), masks in sorted(matrices.items()):
        hit = (masks & (1 << truth)) != 0
        size = size_lookup[masks]
        rates = np.array([hit[:, g].mean(axis=1) for g in group_flags(prediction)[1:]])
        gap = np.maximum(0, .9 - rates.min(axis=0))
        for name, member in zip(("Overall", "G1", "G2", "G3", "G4", "G5"), group_flags(prediction)):
            ref = next(r for r in expected if (r["method"], int(r["budget"]), r["group"]) == (method, budget, name))
            values = [hit[:, member].mean(), size[:, member].mean(), gap.mean()]
            check(f"BC/{method}/{budget}/{name}", values,
                  [float(ref[k]) for k in ("coverage", "set_size", "mean_repeated_gap")])
            summary.append(dict(method=method, budget=budget, group=name,
                                coverage=float(values[0]), set_size=float(values[1]),
                                mean_repeated_gap=float(values[2])))
    return reference, truth, prediction, matrices, summary


def review_metrics(reference, truth, prediction, matrices):
    patches = {int(r["id"]): r for r in rows(ROOT / "data/followup/patches.csv")}
    ids = np.array([int(r["record_id"].split(":")[1]) for r in reference])
    confidence_score = np.array([float(patches[i]["min_score"]) for i in ids])
    order = np.lexsort((ids, -confidence_score))
    error = prediction != truth
    expected = {(r["method"], r["policy"], int(r["draw"])): r
                for r in rows(ROOT / "results/followup/review_per_draw.csv")}
    output = []
    for method in METHODS:
        for draw, mask in enumerate(matrices[(method, 128)]):
            referred = ~np.isin(mask, 1 << np.arange(9))
            count = int(referred.sum())
            for policy, hits in (("singleton", error[referred].sum()),
                                 ("confidence", error[order[:count]].sum())):
                missed = int(error.sum() - hits)
                values = [count / len(error), hits, missed / (len(error) - count),
                          hits / error.sum(), 1000 * missed / len(error)]
                fields = ("review", "hits", "auto_risk", "captured", "missed_per1000")
                ref = expected[(method, policy, draw)]
                check(f"review/{method}/{policy}/{draw}", values, [float(ref[k]) for k in fields])
                output.append(dict(method=method, policy=policy, draw=draw, **dict(zip(fields, map(float, values)))))
    return output


def batch_risk():
    patches = rows(ROOT / "data/followup/patches.csv")
    test = [r for r in patches if int(r["test"]) == 1]
    score = np.array([float(r["true_score"]) for r in test])
    atom = np.array([int(r["atom"]) for r in test])
    prediction = np.array([int(r["pred"]) for r in test])
    cuts = rows(ROOT / "data/followup/refit_thresholds.csv")
    expected = {r["method"]: r for r in rows(ROOT / "results/followup/risk_summary.csv")}
    output = []
    for method in METHODS:
        block = [r for r in cuts if r["method"] == method]
        check(f"risk/{method}/draws", len(block), 500, 0)
        threshold = np.array([[float(r[f"a{i}"]) for i in range(7)] for r in block])
        hit = score[None, :] <= threshold[:, atom]
        rates = np.array([hit[:, g].mean(axis=1) for g in group_flags(prediction)[1:]])
        gap = np.maximum(0, .9 - rates.min(axis=0))
        events = int(np.sum(gap > .02 + 1e-12))
        lo = beta.ppf(.025, events, 501 - events) if events else 0.
        hi = beta.ppf(.975, events + 1, 500 - events) if events < 500 else 1.
        ref = expected[method]
        check(f"risk/{method}/events-and-interval", [events, lo, hi, gap.mean()],
              [float(ref[k]) for k in ("events", "MC_lower", "MC_upper", "mean_gap")])
        output.append(dict(method=method, events=events, draws=500,
                           lower=float(lo), upper=float(hi), mean_group_coverage=rates.mean(axis=1).tolist()))
    return output


def refit_check():
    sys.path.insert(0, str(ROOT / "source/extension"))
    from v3_methods import fit_budget, method_selftest

    fixture = method_selftest()
    patches = {int(r["id"]): r for r in rows(ROOT / "data/followup/patches.csv")}
    orders = {}
    for row in rows(ROOT / "data/followup/label_ledger.csv"):
        orders.setdefault(int(row["seed"]), []).append(int(row["id"]))
    config = json.loads((ROOT / "data/main/c_config.json").read_text())
    source = np.array(config["source_by_atom"])
    mapping = dict(zip(METHODS, ("local", "uniform", "penalized")))
    thresholds = {(int(r["seed"]), r["method"]): np.array([float(r[f"a{i}"]) for i in range(7)])
                  for r in rows(ROOT / "data/followup/refit_thresholds.csv")}
    for seed, ids in orders.items():
        records = [patches[i] for i in ids]
        fitted, _ = fit_budget(np.array([float(r["true_score"]) for r in records]),
                               np.array([int(r["atom"]) for r in records]), source)
        for method, key in mapping.items():
            check(f"refit/{seed}/{method}", fitted[key], thresholds[(seed, method)], 1e-9)
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "replayed")
    parser.add_argument("--refit", action="store_true", help="also refit all 500 saved label allocations")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a fresh output directory to retain previous evidence")
    file_count = verify_inputs()
    a = source_transfer()
    reference, truth, prediction, matrices, bc = target_masks()
    review = review_metrics(reference, truth, prediction, matrices)
    risk = batch_risk()
    fixture = refit_check() if args.refit else None
    args.out.mkdir(parents=True)
    report = dict(status="PASS", retained_files_checked=file_count, checks=CHECKS,
                  source_transfer=a, target_summary=bc, review_per_draw=review,
                  batch_risk=risk, method_fixture=fixture,
                  scope=("Recalculation from retained predictions and thresholds. "
                         + ("All 500 saved label allocations refitted. " if args.refit else "No refitting requested. ")
                         + "No classifier retraining or patch-bootstrap regeneration in this Python entry point."))
    (args.out / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS: {len(CHECKS)} comparisons; report: {args.out / 'replay.json'}")


if __name__ == "__main__":
    main()
