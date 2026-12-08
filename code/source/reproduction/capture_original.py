"""Capture trial-level evidence while running the unchanged author entrypoint."""

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd


RUN_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_ROOT / "upstream"))
import realdata_rebuttal_v4 as original  # noqa: E402


def main():
    flags = sys.argv[1:]
    config = original.build_parser().parse_args(flags)
    if (config.command, config.dataset, config.scores, config.client_split) != (
        "run", "pathmnist", "thr", "label"
    ):
        raise ValueError("Capture only supports the author PathMNIST THR label-split run.")

    output = Path(config.out_dir).resolve() / "capture"
    output.mkdir(parents=True, exist_ok=False)
    get_data = original.make_real_data
    get_record = original.make_record
    split = {}

    with np.load(Path(config.data_root) / "pathmnist.npz", allow_pickle=False) as source:
        counts = [len(source[f"{name}_labels"]) for name in ("val", "test")]

    with gzip.open(output / "split-manifest.csv.gz", "wt", newline="", compresslevel=3) as splits, gzip.open(
        output / "per-test.csv.gz", "wt", newline="", compresslevel=3
    ) as cases:

        def capture_data(*args, **kwargs):
            data = get_data(*args, **kwargs)
            seed = kwargs["seed"]
            order = np.random.default_rng(seed).permutation(sum(counts))
            cal_ids = order[:data.n_cal]
            test_ids = order[data.n_cal:data.n_cal + data.n_test]
            cache_key = next(reversed(original._REAL_PROBS_CACHE))
            cached = original._REAL_PROBS_CACHE[cache_key]
            if cache_key[6:8] != (tuple(cal_ids), tuple(test_ids)):
                raise ValueError("Evidence IDs did not match the author probability cache IDs.")
            if not np.array_equal(cached["test_labels"], data.test_labels):
                raise ValueError("Evidence labels did not match the author evaluation labels.")

            cal_labels = cached["cal_labels_all"]
            client_rows, _ = original.make_label_partition_client_indices(cal_labels, 9, data.K)
            client_ids = np.full(data.n_cal, -1, dtype=int)
            for client_id, rows in enumerate(client_rows):
                if not np.array_equal(cal_labels[rows], data.client_labels[client_id]):
                    raise ValueError("Evidence client allocation did not match the author labels.")
                client_ids[rows] = client_id
            if np.any(client_ids < 0):
                raise ValueError("At least one calibration record has no client ID.")

            ids = np.concatenate((cal_ids, test_ids))
            manifest = pd.DataFrame({
                "seed": seed,
                "role": np.repeat(("calibration", "test"), (data.n_cal, data.n_test)),
                "record_id": ids,
                "true_label": np.concatenate((cal_labels, data.test_labels)),
                "source_cohort": np.where(ids < counts[0], "val", "test"),
                "client_id": pd.array([*client_ids, *([None] * data.n_test)], dtype="Int64"),
            })
            manifest.to_csv(splits, index=False, header=not split)
            splits.flush()
            split.update(seed=seed, test_ids=test_ids, pred=np.argmax(cached["probs_test"], axis=1), methods=0)
            return data

        def capture_record(data, seed, mc, method_key, method, taus, **kwargs):
            record = get_record(data, seed, mc, method_key, method, taus, **kwargs)
            if seed != split["seed"]:
                raise ValueError("Evidence record did not match the current split seed.")
            included = data.test_scores_all <= np.asarray(taus)[:, None] + 1e-12
            set_masks = included @ (1 << np.arange(included.shape[1], dtype=np.uint16))
            rows = pd.DataFrame({
                "seed": seed,
                "method": method_key,
                "test_id": split["test_ids"],
                "true_label": data.test_labels,
                "pred_label": split["pred"],
                "set_mask": set_masks,
                "score_true": data.test_scores_true,
                "threshold": taus,
                **{f"G{g + 1}": data.test_phi[:, g] for g in range(data.n_groups)},
            })
            rows.to_csv(cases, index=False, header=mc == 0 and split["methods"] == 0)
            cases.flush()
            split["methods"] += 1
            return record

        original.make_real_data = capture_data
        original.make_record = capture_record
        original.main(flags)


if __name__ == "__main__":
    main()
