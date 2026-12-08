"""Run independent PathMNIST experiments using a source-only CNN and threshold fit."""

import argparse
import csv
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from prepare_design import DEFAULT_DATA, EXPECTED_DATA_SHA256, PROJECT, file_sha256


UPSTREAM = PROJECT / "reproduction" / "upstream"
UPSTREAM_COMMIT = "611a7f7eaf2924fd53183bc507fe32f8143fd928"
GROUPS = ((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6, 7, 8))
PHI_BY_LABEL = np.asarray([[label in group for group in GROUPS] for label in range(9)])
CLASS_BITS = 1 << np.arange(9, dtype=np.uint16)
N_EPOCHS = 40
ALPHA = 0.1
BUDGETS = (32, 64, 128, 256)
PRIMARY_DELTA = 250


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_checkout():
    actual = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    touched = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "status", "--short", "--untracked-files=no"], text=True
    ).strip()
    if actual != UPSTREAM_COMMIT or touched:
        raise ValueError("Extension expects the unmodified, pinned author checkout.")


def read_authorization():
    approval = PROJECT / "APPROVAL.json"
    if not approval.exists():
        raise PermissionError("Formal A/B requires the user's confirmed plan and recorded digest.")
    details = json.loads(approval.read_text(encoding="utf-8"))
    if not details.get("confirmed_by_user"):
        raise PermissionError("A/B user confirmation is missing.")
    current_digest = file_sha256(PROJECT / "EXPERIMENT_PLAN.md")
    if details.get("plan_sha256") != current_digest:
        raise PermissionError("The confirmed design digest differs from EXPERIMENT_PLAN.md.")
    return details


def read_roles(design, data):
    evidence = json.loads((design / "design.json").read_text(encoding="utf-8"))
    if evidence["archive_sha256"] != EXPECTED_DATA_SHA256 or file_sha256(data) != EXPECTED_DATA_SHA256:
        raise ValueError("Archive differs from prepared official data.")
    for name, key in (
        ("assignments.csv.gz", "assignments_sha256"),
        ("target_budget_order.csv", "target_budget_order_sha256"),
    ):
        if file_sha256(design / name) != evidence[key]:
            raise ValueError(f"Prepared design hash differs for {name}.")
    roles = {}
    with gzip.open(design / "assignments.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            roles.setdefault(row["role"], []).append(int(row["archive_index"]))
    if {key: len(value) for key, value in roles.items()} != evidence["counts"]:
        raise ValueError("Manifest counts do not match the recorded design.")
    return roles, evidence


def set_reproducible_training():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(271103)
    np.random.seed(271103)
    torch.manual_seed(271103)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return torch


def get_models():
    sys.path.insert(0, str(UPSTREAM))
    from medmnist_train import SimpleCNN

    return SimpleCNN


def get_data_loader(torch, images, labels, shuffle=False, gpu=False):
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(images), torch.from_numpy(labels.astype(np.int64))
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=128,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=gpu,
        generator=torch.Generator().manual_seed(271103) if shuffle else None,
    )


def input_tensor(images, device):
    return images.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)


def train_model(torch, device, data_path, roles, output, smoke):
    started = time.perf_counter()
    model = get_models()(n_classes=9).to(device)
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0)
    rng = np.random.default_rng(271103)
    fit = rng.choice(roles["fit"], 512, replace=False) if smoke else roles["fit"]
    select = rng.choice(roles["select"], 256, replace=False) if smoke else roles["select"]
    with np.load(data_path, allow_pickle=False) as archive:
        images = archive["train_images"]
        labels = archive["train_labels"].reshape(-1)
        fit_loader = get_data_loader(torch, images[fit], labels[fit], True, device.type == "cuda")
        select_loader = get_data_loader(torch, images[select], labels[select], False, device.type == "cuda")
    del images, labels

    best_accuracy = -1
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "selection_loss", "selection_accuracy", "elapsed_sec"])
        for epoch in range(1, (1 if smoke else N_EPOCHS) + 1):
            model.train()
            train_loss = 0.0
            for images, labels in fit_loader:
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad()
                loss = loss_function(model(input_tensor(images, device)), labels)
                loss.backward()
                optimizer.step()
                train_loss += float(loss.detach()) * len(labels)

            model.eval()
            select_loss, correct = 0.0, 0
            with torch.inference_mode():
                for images, labels in select_loader:
                    labels = labels.to(device, non_blocking=True)
                    logits = model(input_tensor(images, device))
                    select_loss += float(loss_function(logits, labels)) * len(labels)
                    correct += int((logits.argmax(1) == labels).sum())
            accuracy = correct / len(select)
            row = [epoch, train_loss / len(fit), select_loss / len(select), accuracy, time.perf_counter() - started]
            writer.writerow(row)
            stream.flush()
            print(f"epoch={epoch} selection_accuracy={accuracy:.6f} elapsed={row[-1]:.1f}s", flush=True)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                torch.save({
                    "model_state": model.state_dict(),
                    "selection_accuracy": accuracy,
                    "epoch": epoch,
                    "training_seed": 271103,
                    "is_smoke": smoke,
                }, output / "source_model.pt")

    checkpoint = torch.load(output / "source_model.pt", weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def score_images(torch, model, device, images):
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(images))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=device.type == "cuda",
    )
    batches = []
    with torch.inference_mode():
        for (batch,) in loader:
            probabilities = model(input_tensor(batch, device)).softmax(dim=1)
            batches.append((1.0 - probabilities).cpu().numpy())
    return np.concatenate(batches).astype(np.float64)


def source_cutoffs(scores, true_labels):
    import realdata_rebuttal_v4 as upstream

    original_linprog = upstream.linprog

    def checked_linprog(*args, **kwargs):
        result = original_linprog(*args, **kwargs)
        if not result.success:
            raise RuntimeError(f"Source threshold LP failed: {result.message}")
        return result

    upstream.linprog = checked_linprog
    try:
        return fit_source_cutoffs(upstream, scores, true_labels)
    finally:
        upstream.linprog = original_linprog


def fit_source_cutoffs(upstream, scores, labels):
    pred = scores.argmin(axis=1)
    features = PHI_BY_LABEL[pred].astype(np.uint8)
    true_scores = scores[np.arange(len(labels)), labels]
    indices, _ = upstream.make_label_partition_client_indices(labels, 9, 5)
    if any(len(ind) == 0 for ind in indices):
        raise ValueError("Every prescribed source client must have calibration records.")
    per_client_scores = [true_scores[ind] for ind in indices]
    per_client_phi = [features[ind] for ind in indices]
    per_client_weights = [np.full(len(ind), 0.2 / (len(ind) + 1)) for ind in indices]
    test_weight = sum(0.2 / (len(ind) + 1) for ind in indices)
    global_cutoff = upstream.weighted_quantile_target(
        np.concatenate(per_client_scores), np.concatenate(per_client_weights), 1 - ALPHA
    )

    patterns, pattern_of_class = np.unique(PHI_BY_LABEL.astype(np.uint8), axis=0, return_inverse=True)
    cutoffs = {"FedCP": np.full(9, global_cutoff)}
    diagnostics = {"n_source_clients": [len(ind) for ind in indices], "deltas": {}}
    for delta in (25, 250, 2500):
        compressed_scores, weights, phi, atoms, comm, implementation = upstream.compress_by_atoms_federated(
            per_client_scores, per_client_weights, per_client_phi, delta, 25
        )
        if not len(compressed_scores):
            raise ValueError("Source GC-FCP coreset is empty.")
        by_pattern = []
        absent = []
        for pattern in patterns:
            if np.any(np.all(features == pattern, axis=1)):
                threshold = upstream.solve_lp_threshold_for_phi(
                    pattern, phi, compressed_scores, weights, test_weight, ALPHA, 1.0, max_iter=50,
                )
            else:
                absent.append(pattern.tolist())
                threshold = global_cutoff
            by_pattern.append(threshold)
        cutoffs[f"GC-FCP-{delta}"] = np.asarray(by_pattern)[pattern_of_class]
        diagnostics["deltas"][str(delta)] = {
            "sketch": implementation, "atoms": atoms, "summary_points": len(compressed_scores),
            "communication_units": comm, "fallback_patterns": absent,
        }
    return cutoffs, diagnostics


def masks_from_membership(membership):
    return np.sum(membership * CLASS_BITS, axis=1, dtype=np.uint16)


def cp_quantile(scores):
    count = len(scores)
    order = math.ceil((count + 1) * (1 - ALPHA))
    return float(np.partition(scores, order - 1)[order - 1]) if order <= count else math.inf


def read_target_budgets(design, reserve):
    with (design / "target_budget_order.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    master = {}
    for row in rows:
        repeat, rank = int(row["repeat"]), int(row["rank"])
        label, index = row["record_id"].split(":")
        if label != "test" or int(index) not in reserve:
            raise ValueError("Target label selection must stay in the untouched reserve.")
        master.setdefault(repeat, []).append((rank, int(index)))
    if set(master) != set(range(30)):
        raise ValueError("Target budget manifest does not contain exactly 30 repeats.")
    for repeat, values in master.items():
        ranks, items = zip(*sorted(values))
        if list(ranks) != list(range(1, 257)) or len(set(items)) != 256:
            raise ValueError(f"Incorrect nesting or duplicate label in repeat {repeat}.")
        master[repeat] = np.array(items)
    return master


def write_predictions_a(path, cutoffs, cohorts):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cohort", "method", "record_id", "true_label", "pred_label", "set_mask", "threshold"])
        for cohort, (ids, labels, scores) in cohorts.items():
            pred = scores.argmin(axis=1)
            for method, by_label in cutoffs.items():
                threshold = by_label[pred]
                masks = masks_from_membership(scores <= threshold[:, None])
                writer.writerows(zip(
                    [cohort] * len(ids), [method] * len(ids), ids, labels, pred, masks, threshold
                ))


def write_predictions_b(path, scalar_path, target_indices, target_labels, target_scores, cutoffs, budgets):
    pred = target_scores.argmin(axis=1)
    starting_cutoff = cutoffs[f"GC-FCP-{PRIMARY_DELTA}"][pred]
    residuals = target_scores - starting_cutoff[:, None]
    true_scores = target_scores[np.arange(len(pred)), target_labels]
    true_residuals = residuals[np.arange(len(pred)), target_labels]
    records = [f"test:{idx}" for idx in target_indices]
    truth, predictions = target_labels[target_indices], pred[target_indices]
    target_residuals = residuals[target_indices]
    with (
        gzip.open(path, "wt", newline="", encoding="utf-8") as raw,
        scalar_path.open("w", newline="", encoding="utf-8") as scalars,
    ):
        writer, scalar_writer = csv.writer(raw), csv.writer(scalars)
        writer.writerow(["repeat", "budget", "method", "record_id", "true_label", "pred_label", "set_mask"])
        scalar_writer.writerow(["repeat", "budget", "local_q", "correction_q"])
        zero_label = masks_from_membership(target_residuals <= 0)
        writer.writerows((-1, 0, "source_direct", *row) for row in zip(records, truth, predictions, zero_label))
        for repeat, order in sorted(budgets.items()):
            for budget in BUDGETS:
                calibration = order[:budget]
                local_q = cp_quantile(true_scores[calibration])
                correction_q = cp_quantile(true_residuals[calibration])
                scalar_writer.writerow([repeat, budget, local_q, correction_q])
                local = masks_from_membership(target_scores[target_indices] <= local_q)
                modified = masks_from_membership(target_residuals <= correction_q)
                writer.writerows(
                    (repeat, budget, method, *row)
                    for method, masks in (("local_split_cp", local), ("source_plus_correction", modified))
                    for row in zip(records, truth, predictions, masks)
                )


def reuse_source_fit(torch, device, old_output, new_output, expected_fit):
    observed = json.loads((old_output / "source_fit_completed.json").read_text(encoding="utf-8"))
    if any(observed.get(key) != value for key, value in expected_fit.items()):
        raise ValueError("Previous source fit was not produced by this frozen design and run version.")
    if file_sha256(old_output / "source_model.pt") != observed["source_model_sha256"]:
        raise ValueError("Previous source model SHA-256 differs.")
    with (old_output / "training.csv").open(newline="", encoding="utf-8") as stream:
        if len(list(csv.DictReader(stream))) != N_EPOCHS:
            raise ValueError("Previous source fit did not complete the required epoch budget.")
    for filename in ("training.csv", "source_model.pt", "source_fit_completed.json"):
        shutil.copyfile(old_output / filename, new_output / filename)
    model = get_models()(n_classes=9).to(device)
    state = torch.load(new_output / "source_model.pt", weights_only=True, map_location=device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model


def run(data, design, output, device_name, smoke=False, reuse_fit=None, joint_v3=False):
    t0 = time.perf_counter()
    approval = None if smoke else read_authorization()
    if approval and approval.get("version") == "v3" and not joint_v3:
        raise PermissionError("Start v3 through the joint A/B/C entry in ide/run_v3.py.")
    validate_checkout()
    roles, evidence = read_roles(design, data)
    torch = set_reproducible_training()
    device = torch.device(device_name)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_started.json", {
        "argv": sys.argv, "device": str(device), "torch": torch.__version__, "python": sys.version,
        "dataset": str(data.resolve()), "design": str(design.resolve()), "data_evidence": evidence,
        "upstream_commit": UPSTREAM_COMMIT, "source_training_smoke": smoke, "approval": approval,
        "reused_source_fit": str(reuse_fit.resolve()) if reuse_fit else None,
    })
    if smoke:
        if reuse_fit is not None:
            raise ValueError("A source training smoke must exercise training.")
        train_model(torch, device, data, roles, output, smoke=True)
        print("SOURCE_TRAINING_SMOKE_OK No external labels or predictions used.")
        return

    expected_fit = {
        "plan_sha256": approval["plan_sha256"],
        "archive_sha256": evidence["archive_sha256"],
        "assignments_sha256": evidence["assignments_sha256"],
        "device": str(device),
        "torch": torch.__version__,
    }
    if reuse_fit is None:
        model = train_model(torch, device, data, roles, output, smoke=False)
        write_json(output / "source_fit_completed.json", {
            **expected_fit,
            "source_model_sha256": file_sha256(output / "source_model.pt"),
        })
    else:
        model = reuse_source_fit(torch, device, reuse_fit, output, expected_fit)

    with np.load(data, allow_pickle=False) as archive:
        source_val_images = archive["val_images"]
        source_val_labels = archive["val_labels"].reshape(-1).astype(np.int64)
        calibration = roles["source_cal"]
        calibration_labels = source_val_labels[calibration]
        calibration_scores = score_images(torch, model, device, source_val_images[calibration])
    cutoffs, diagnostics = source_cutoffs(calibration_scores, calibration_labels)
    write_json(output / "source_thresholds.json", {
        "by_predicted_class": {key: values.tolist() for key, values in cutoffs.items()},
        "diagnostics": diagnostics,
    })
    print("SOURCE_THRESHOLDS_FROZEN", flush=True)
    source_test = roles["source_test"]
    heldout_source_labels = source_val_labels[source_test]
    heldout_source_scores = score_images(torch, model, device, source_val_images[source_test])
    del source_val_images, source_val_labels

    target_indices = np.asarray(roles["target_test"])
    target_budgets = read_target_budgets(design, set(roles["target_reserve"]))
    with np.load(data, allow_pickle=False) as archive:
        target_scores = score_images(torch, model, device, archive["test_images"])
        target_labels = archive["test_labels"].reshape(-1).astype(np.int64)
    np.savez_compressed(output / "scores.npz",
        source_cal_indices=np.asarray(calibration), source_cal_labels=calibration_labels,
        source_cal_scores=calibration_scores, source_test_indices=np.asarray(source_test),
        source_test_labels=heldout_source_labels, source_test_scores=heldout_source_scores,
        target_indices=np.arange(len(target_labels)), target_labels=target_labels,
        target_scores=target_scores,
    )
    write_predictions_a(output / "predictions_a.csv.gz", cutoffs, {
        "source": ([f"val:{i}" for i in source_test], heldout_source_labels, heldout_source_scores),
        "external": ([f"test:{i}" for i in range(len(target_labels))], target_labels, target_scores),
    })
    write_predictions_b(
        output / "predictions_b.csv.gz", output / "target_thresholds.csv",
        target_indices, target_labels, target_scores, cutoffs, target_budgets,
    )
    receipt = "ab_prepared.json" if joint_v3 else "run_completed.json"
    write_json(output / receipt, {
        "wall_clock_seconds": time.perf_counter() - t0,
        "source_model_sha256": file_sha256(output / "source_model.pt"),
        "source_thresholds_sha256": file_sha256(output / "source_thresholds.json"),
        "predictions_a_sha256": file_sha256(output / "predictions_a.csv.gz"),
        "predictions_b_sha256": file_sha256(output / "predictions_b.csv.gz"),
        "scores_sha256": file_sha256(output / "scores.npz"),
    })
    print("A_B_PREDICTIONS_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--design", type=Path, default=PROJECT / "extension" / "prepared-design")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--source-training-smoke", action="store_true")
    parser.add_argument("--reuse-source-fit", type=Path)
    opts = parser.parse_args()
    run(opts.data, opts.design, opts.out, opts.device, opts.source_training_smoke, opts.reuse_source_fit)

