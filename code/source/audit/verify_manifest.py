"""Check original pooled split identities and labels against the official archive."""

import argparse
import csv
import gzip
from hashlib import file_digest
from itertools import groupby
import json

import numpy as np


def verify_manifest(args):
    with np.load(args.dataset, allow_pickle=False) as source:
        val = source["val_labels"].reshape(-1)
        external = source["test_labels"].reshape(-1)
    if (len(val), len(external)) != (10004, 7180):
        raise ValueError("Unexpected source label array lengths")
    all_labels = np.concatenate((val, external))
    expected_seeds = list(range(args.base_seed, args.base_seed + args.times))
    seen = []
    validated_rows = 0
    with gzip.open(args.manifest, "rt", encoding="utf-8", newline="") as fh:
        for seed, rows in groupby(csv.DictReader(fh), key=lambda row: int(row["seed"])):
            seen.append(seed)
            permutation = np.random.default_rng(seed).permutation(len(all_labels))
            expected_ids = permutation[: args.n_per_role * 2]
            rows = list(rows)
            if len(rows) != len(expected_ids):
                raise ValueError(f"Manifest length mismatch for seed {seed}")
            for row_num, (row, expected_id) in enumerate(zip(rows, expected_ids)):
                label = int(all_labels[expected_id])
                is_cal = row_num < args.n_per_role
                expected = (
                    int(expected_id), label,
                    "calibration" if is_cal else "test",
                    "val" if expected_id < len(val) else "test",
                    str(label // 2) if is_cal else "",
                )
                actual = (
                    int(row["record_id"]), int(row["true_label"]), row["role"],
                    row["source_cohort"], row["client_id"],
                )
                if actual != expected:
                    raise ValueError(f"Seed {seed}, manifest row {row_num}: {actual} differs from source {expected}")
            validated_rows += len(rows)
    if seen != expected_seeds:
        raise ValueError(f"Missing or out-of-order seeds: expected {expected_seeds}, got {seen}")
    with open(args.dataset, "rb") as fh:
        data_sha256 = file_digest(fh, "sha256").hexdigest()
    print(json.dumps({
        "status": "verified", "scope": "original_pooled_reproduction",
        "data_sha256": data_sha256, "seeds": seen,
        "n_per_role": args.n_per_role, "validated_rows": validated_rows,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Official PathMNIST 28 by 28 NPZ")
    parser.add_argument("manifest", help="Gzip CSV split manifest")
    parser.add_argument("--base-seed", type=int, default=114514)
    parser.add_argument("--times", type=int, default=50)
    parser.add_argument("--n-per-role", type=int, default=8592)
    arguments = parser.parse_args()
    if not 0 < arguments.n_per_role <= 8592 or not 0 < arguments.times:
        parser.error("Expected 1..8592 records per role and a positive number of seeds")
    verify_manifest(arguments)
