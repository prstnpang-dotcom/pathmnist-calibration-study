"""Prepare the predeclared patch assignments without accessing labels or predictions."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT / "reproduction" / "data" / "pathmnist.npz"
EXPECTED_DATA_SHA256 = "81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72"
EXPECTED_LENGTHS = {"train": 89996, "val": 10004, "test": 7180}


def file_sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def image_digests(data_path):
    digests = {}
    with np.load(data_path, allow_pickle=False) as archive:
        for original_split, count in EXPECTED_LENGTHS.items():
            images = archive[f"{original_split}_images"]
            if images.shape != (count, 28, 28, 3) or images.dtype != np.uint8:
                raise ValueError(f"Unexpected PathMNIST image shape or dtype: {original_split}")
            digests[original_split] = [hashlib.sha256(image).hexdigest() for image in images]
    return digests


def assign_by_digest(digests, indices, first_fraction, seed):
    """Use a random order of exact-image units and choose the nearest count cut."""
    units = {}
    for index in indices:
        units.setdefault(digests[index], []).append(index)
    keys = sorted(units)
    permutation = np.random.default_rng(seed).permutation(len(keys))
    ordered = [units[keys[index]] for index in permutation]
    counts = np.cumsum([0] + [len(group) for group in ordered])
    cut = int(np.argmin(np.abs(counts - first_fraction * len(indices))))
    return (
        {index for group in ordered[:cut] for index in group},
        {index for group in ordered[cut:] for index in group},
    )


def prepare(data_path, output):
    data_hash = file_sha256(data_path)
    if data_hash != EXPECTED_DATA_SHA256:
        raise ValueError(f"Unexpected official archive hash: {data_hash}")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")

    digests = image_digests(data_path)
    external = set(digests["test"])
    official_validation = set(digests["val"])
    usable_train = [
        i for i, digest in enumerate(digests["train"])
        if digest not in external and digest not in official_validation
    ]
    usable_val = [i for i, digest in enumerate(digests["val"]) if digest not in external]

    fit, select = assign_by_digest(digests["train"], usable_train, 0.90, 271101)
    source_cal, source_test = assign_by_digest(digests["val"], usable_val, 0.70, 271102)
    reserve, final_test = assign_by_digest(
        digests["test"], range(EXPECTED_LENGTHS["test"]), 0.20, 271104
    )
    assigned = {
        "fit": ("train", fit),
        "select": ("train", select),
        "source_cal": ("val", source_cal),
        "source_test": ("val", source_test),
        "target_reserve": ("test", reserve),
        "target_test": ("test", final_test),
    }

    if not all(indices for _, indices in assigned.values()) or len(reserve) < 256:
        raise ValueError("A required role has insufficient rows.")
    digest_roles = {}
    for role, (split, indices) in assigned.items():
        for dig in {digests[split][i] for i in indices}:
            if dig in digest_roles:
                raise RuntimeError(f"Exact image assigned to both {digest_roles[dig]} and {role}")
            digest_roles[dig] = role

    output.mkdir(parents=True)
    fields = ["archive_split", "archive_index", "record_id", "image_sha256", "role"]
    with (
        (output / "assignments.csv.gz").open("wb") as compressed,
        gzip.GzipFile(fileobj=compressed, filename="", mode="wb", mtime=0) as gzip_stream,
        io.TextIOWrapper(gzip_stream, newline="", encoding="utf-8") as stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for role, (split, indices) in assigned.items():
            for index in sorted(indices):
                writer.writerow({
                    "archive_split": split,
                    "archive_index": index,
                    "record_id": f"{split}:{index}",
                    "image_sha256": digests[split][index],
                    "role": role,
                })

    with (output / "target_budget_order.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeat", "rank", "record_id"])
        for repeat in range(30):
            order = np.random.default_rng(271200 + repeat).permutation(sorted(reserve))
            writer.writerows((repeat, rank, f"test:{idx}") for rank, idx in enumerate(order[:256], 1))

    summary = {
        "archive_sha256": data_hash,
        "fields_accessed": [f"{split}_images" for split in EXPECTED_LENGTHS],
        "unit": "patch (exact image hashes grouped only for role assignment)",
        "archive_counts": EXPECTED_LENGTHS,
        "counts": {role: len(indices) for role, (_, indices) in assigned.items()},
        "within_split_duplicate_records": {
            split: len(values) - len(set(values)) for split, values in digests.items()
        },
        "train_records_matching_original_val": sum(dig in official_validation for dig in digests["train"]),
        "train_records_matching_external": sum(dig in external for dig in digests["train"]),
        "val_records_matching_external": sum(dig in external for dig in digests["val"]),
        "assignments_sha256": file_sha256(output / "assignments.csv.gz"),
        "target_budget_order_sha256": file_sha256(output / "target_budget_order.csv"),
    }
    (output / "design.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.out)

