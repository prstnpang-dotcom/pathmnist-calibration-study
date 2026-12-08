"""Cross-check every recomputed R cell against the author-script raw records."""

import argparse
import csv
import json
from math import isclose, isnan


def keys_and_metrics(path, r_output):
    cells = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            seed = int(row["seed"])
            if r_output:
                candidates = [(
                    (seed, row["method"], row["group"]),
                    (int(row["n"]), *[float("nan") if row[name] == "NA" else float(row[name])
                                      for name in ("coverage", "set_size")]),
                )]
            else:
                sizes = json.loads(row["group_size_json"])
                coverages = json.loads(row["group_cov_json"])
                average_sizes = json.loads(row["group_avg_set_size_json"])
                if not (len(sizes) == len(coverages) == len(average_sizes) == 5):
                    raise ValueError(f"Wrong number of group metrics in seed {seed}")
                values = [(None, float(row["marg_cov"]), float(row["avg_set_size"]))]
                values.extend(zip(sizes, coverages, average_sizes))
                candidates = [
                    ((seed, row["method_key"], group), metrics)
                    for group, metrics in zip(("Marginal", "G1", "G2", "G3", "G4", "G5"), values)
                ]
            for key, metrics in candidates:
                if key in cells:
                    raise ValueError(f"Duplicate metric cell in {path}: {key}")
                cells[key] = metrics
    return cells


def compare(args):
    r_cells = keys_and_metrics(args.recomputed, r_output=True)
    original_cells = keys_and_metrics(args.original, r_output=False)
    if not r_cells or r_cells.keys() != original_cells.keys():
        raise ValueError(f"Missing cells: R-only {sorted(r_cells.keys() - original_cells.keys())}, "
                         f"author-only {sorted(original_cells.keys() - r_cells.keys())}")
    for key, (n, coverage, size) in r_cells.items():
        author_n, author_coverage, author_size = original_cells[key]
        if author_n is not None and n != author_n:
            raise ValueError(f"Group denominator differs at {key}: R {n} vs author {author_n}")
        for name, actual, expected in (("coverage", coverage, author_coverage), ("set_size", size, author_size)):
            if expected is None:
                expected = float("nan")
            if not ((isnan(actual) and isnan(expected)) or isclose(actual, expected, rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"{name} differs at {key}: R {actual} vs author {expected}")
    print(json.dumps({"status": "verified", "cells": len(r_cells), "absolute_tolerance": 1e-12}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recomputed", help="R recomputed_by_seed.csv")
    parser.add_argument("original", help="Author raw_results.csv")
    compare(parser.parse_args())
