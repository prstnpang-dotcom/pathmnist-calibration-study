"""Compare two author-code paths for strong compression on three fixed seeds."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tdigest import TDigest


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
N_TRIALS = 3
BASE_SEED = 114514


class UniquePatternPool:
    """Memoize the legacy deterministic LP across duplicate test patterns."""

    def __init__(self, processes):
        if processes != 1:
            raise ValueError("The diagnostic uses one solver process.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starmap(self, function, calls):
        cached = {}
        common = calls[0][1:]
        for args in calls:
            if len(args[1:]) != len(common) or any(a is not b for a, b in zip(args[1:], common)):
                raise ValueError("Only the test-group input may vary among solver calls.")
            pattern = args[0]
            if pattern not in cached:
                value = function(*args)
                if not cached and value != function(*args):
                    raise ValueError("The same solver input returned different thresholds.")
                cached[pattern] = value
        return [cached[args[0]] for args in calls]


def run_legacy(output):
    import realdata_alpha_exp_table as legacy

    legacy.Pool = UniquePatternPool
    exp = legacy.TableExperiment(
        dataset="pathmnist", overlap=True, K=5, num_mc=N_TRIALS, n_jobs=1,
        gcfcp_deltas=[1.0], tdigest_K=25, model_path=str(ROOT / "upstream/checkpoints/path_cnn.pt"),
        base_seed=BASE_SEED,
    )
    exp.run()
    # The legacy formatter omits UTF-8 on the markdown output. Retain the
    # native raw and numeric frames independently of OS text encoding.
    exp.to_raw_results_dataframe().to_csv(output / "raw_results.csv", index=False)
    exp.to_summary_stats_dataframe().to_csv(output / "summary.csv", index=False)
    exp.to_table_dataframe().to_csv(output / "table.csv", index=False)


def sequential_merge(scores_by_client, weights_by_client, phi_by_client, paper_delta, tdigest_K=25):
    """Keep the v4 client digests and replace just the server merge operation."""

    import realdata_rebuttal_v4 as v4

    local_parts = {}
    parameter = float(tdigest_K) / float(paper_delta)
    keys = sorted({key for phi in phi_by_client for key in v4.row_tuples(phi)})
    communicated = 0
    for scores, weights, phi in zip(scores_by_client, weights_by_client, phi_by_client):
        client_keys = v4.row_tuples(phi)
        for key in keys:
            mask = np.array([value == key for value in client_keys], dtype=bool)
            mask &= np.isfinite(scores) & np.isfinite(weights) & (weights > 0)
            if not mask.any():
                continue
            local = TDigest(delta=parameter, K=tdigest_K)
            for score, weight in zip(scores[mask], weights[mask]):
                local.update(float(score), float(weight))
            local_parts.setdefault(key, []).append(local)
            communicated += len(local.centroids_to_list())

    pseudo_scores, pseudo_weights, pseudo_features = [], [], []
    for key in keys:
        if key not in local_parts:
            continue
        merged = TDigest(delta=parameter, K=tdigest_K)
        for local in local_parts[key]:
            merged = merged + local
        for centroid in merged.centroids_to_list():
            pseudo_scores.append(centroid["m"])
            pseudo_weights.append(centroid["c"])
            pseudo_features.append(key)

    return (
        np.asarray(pseudo_scores, dtype=float),
        np.asarray(pseudo_weights, dtype=float),
        np.asarray(pseudo_features, dtype=int).reshape(-1, phi_by_client[0].shape[1]),
        len(keys), communicated, "tdigest_sequential_server_merge_diagnostic",
    )


def run_sequential(output):
    import realdata_rebuttal_v4 as v4

    v4.compress_by_atoms_federated = sequential_merge
    v4.main([
        "run", "--dataset", "pathmnist", "--clients", "5", "--scores", "thr",
        "--x_feature", "pred_label", "--group_mode", "pred_window", "--client_split", "label",
        "--n_cal", "8592", "--n_test", "8592", "--times", str(N_TRIALS),
        "--base_seed", str(BASE_SEED), "--deltas", "25", "--methods", "cp,fedcp,gcfcp",
        "--pathmnist_model_path", str(ROOT / "upstream/checkpoints/path_cnn.pt"),
        "--lp_max_iter", "50", "--n_jobs", "1", "--data_root", str(ROOT / "data"),
        "--out_dir", str(output),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("legacy", "sequential"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    if args.mode == "legacy":
        if Path.cwd() != ROOT:
            raise ValueError("Run the legacy diagnostic from the reproduction directory.")
        run_legacy(output)
    else:
        run_sequential(output)
    (output / "diagnostic.json").write_text(json.dumps({
        "mode": args.mode, "paper_delta": 25, "seed_start": BASE_SEED, "trials": N_TRIALS,
        "wall_seconds": time.perf_counter() - started,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
