"""Verify the precommitted extension designs using only archive images and IDs."""

import argparse
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


ARCHIVE_SHA = "81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72"
EXPECTED = {"train": ("fit", "select", .90, 271101, 89996),
            "val": ("source_cal", "source_test", .70, 271102, 10004),
            "test": ("target_reserve", "target_test", .20, 271104, 7180)}


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_images(dataset):
    hashes = {}
    with np.load(dataset, allow_pickle=False) as archive:
        for partition, (*_, count) in EXPECTED.items():
            images = archive[partition + "_images"]
            if images.dtype != np.uint8 or images.shape != (count, 28, 28, 3):
                raise ValueError(f"Wrong shape or dtype for {partition}")
            hashes[partition] = [sha256(image.tobytes()).hexdigest() for image in images]
    return hashes


def expected_roles(hashes):
    expected = {}
    external = set(hashes["test"])
    for partition, (first, second, fraction, seed, _) in EXPECTED.items():
        excluded = {"train": external | set(hashes["val"]), "val": external, "test": set()}[partition]
        units = {}
        for row, image in enumerate(hashes[partition]):
            if image not in excluded:
                units.setdefault(image, []).append(row)
        shuffled = np.random.default_rng(seed).permutation(sorted(units)).tolist()
        rows = [row for image in shuffled for row in units[image]]
        breakpoints = [0]
        for image in shuffled:
            breakpoints.append(breakpoints[-1] + len(units[image]))
        cutoff = min(breakpoints, key=lambda size: abs(size - fraction * len(rows)))
        expected[first] = set(rows[:cutoff])
        expected[second] = set(rows[cutoff:])
    return expected


def verify(args):
    dataset_sha = digest_file(args.dataset)
    if dataset_sha != ARCHIVE_SHA:
        raise ValueError(f"Unexpected official PathMNIST archive hash {dataset_sha}")
    hashes = read_images(args.dataset)
    expected = expected_roles(hashes)
    observed = {role: set() for role in expected}
    verified_memberships = {}
    manifest = args.design / "assignments.csv.gz"
    with gzip.open(manifest, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            partition, role, record_id = row["archive_split"], row["role"], row["record_id"]
            index = int(row["archive_index"])
            allowed_roles = EXPECTED[partition][:2]
            if not 0 <= index < len(hashes[partition]) or role not in allowed_roles:
                raise ValueError(f"Invalid design record {row}")
            digest = hashes[partition][index]
            if record_id != f"{partition}:{index}" or digest != row["image_sha256"]:
                raise ValueError(f"Wrong archive identity for {record_id}")
            if index in observed[role]:
                raise ValueError(f"Repeated design assignment for {record_id}")
            previous = verified_memberships.setdefault(digest, role)
            if previous != role:
                raise ValueError(f"Identical image crosses roles at {record_id}")
            observed[role].add(index)
    if observed != expected:
        raise ValueError("Assigned role IDs differ from the fixed design seeds")

    budget_file = args.design / "target_budget_order.csv"
    with budget_file.open(encoding="utf-8", newline="") as stream:
        rows = iter(csv.DictReader(stream))
        for repeat in range(30):
            ids = np.random.default_rng(271200 + repeat).permutation(sorted(observed["target_reserve"]))[:256]
            if len(set(ids)) != 256:
                raise ValueError(f"Incomplete unique calibration selection in repeat {repeat}")
            for rank, index in enumerate(ids, 1):
                row = next(rows)
                if (int(row["repeat"]), int(row["rank"]), row["record_id"]) != (repeat, rank, f"test:{index}"):
                    raise ValueError(f"Wrong target calibration ID in repeat {repeat}, rank {rank}")
        if next(rows, None) is not None:
            raise ValueError("Unexpected extra rows in budget manifest")

    print(json.dumps({
        "status": "verified", "scope": "preapproval_design_only", "labels_accessed": False,
        "official_archive_sha256": dataset_sha, "role_counts": {key: len(value) for key, value in observed.items()},
        "no_exact_duplicate_image_crosses_roles": True, "fixed_seed_manifests_match": True,
        "target_budget_prefixes_verified": [32, 64, 128, 256], "target_budget_sequences_verified": 30,
        "assignments_sha256": digest_file(manifest), "target_budget_order_sha256": digest_file(budget_file),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("design", type=Path)
    verify(parser.parse_args())
