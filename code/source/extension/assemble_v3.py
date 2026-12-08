"""Construct the six locked target-label methods and retain patch-level masks without reporting outcomes."""
import csv
import gzip
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from run_extension import BUDGETS, PHI_BY_LABEL, masks_from_membership, write_json
from v3_methods import fit_budget

METHODS = {
    "local": "local_split_cp",
    "uniform": "source_plus_correction",
    "matched_uniform": "matched_correction",
    "unpenalized": "unpenalized",
    "penalized": "penalized",
    "target_penalized": "target_only",
}

def json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)

def emit(output, target_scores, reserve_labels, test_labels, test, budgets, source_cutoff, sizes=BUDGETS):
    patterns, atom_by_class = np.unique(PHI_BY_LABEL.astype(np.uint8), axis=0, return_inverse=True)
    source_by_atom = np.array([source_cutoff[atom_by_class == i][0] for i in range(len(patterns))])
    if not np.array_equal(source_by_atom[atom_by_class], source_cutoff):
        raise ValueError("Source cutoff must be constant within an atom.")
    predicted = target_scores.argmin(axis=1)
    atoms = atom_by_class[predicted]
    test_ids = [f"test:{i}" for i in test]
    write_json(output / "c_config.json", {
        "alpha": 0.1, "budgets": list(sizes), "source_delta": 250, "repeats": len(budgets),
        "atom_by_class": atom_by_class.tolist(), "patterns": patterns.tolist(),
        "source_by_atom": source_by_atom.tolist(), "methods": list(METHODS.values()),
        "folds": "prefix adaptation rank modulo 4 (zero-based)",
        "lambda_grid": [0.001, 0.003, 0.01, 0.03, 0.10, "common"],
        "selection_tolerance": 1e-10, "threshold_inclusive": True,
    })
    with (output / "c_test.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "true_label", "pred_label"])
        writer.writerows(zip(test_ids, test_labels, predicted[test]))
    with ExitStack() as stack:
        def table(name, fields):
            opener = gzip.open if name.endswith(".gz") else open
            stream = stack.enter_context(opener(output / name, "wt", newline="", encoding="utf-8"))
            writer = csv.writer(stream)
            writer.writerow(fields)
            return writer
        ledger = table("label_ledger.csv.gz", ["repeat","budget","method","rank","record_id","role"])
        masks = table("c_masks.csv.gz", ["repeat","budget","method",*test_ids])
        atom_table = table("c_atom_fits.csv", ["repeat","budget","method","atom","adapt_n","b","selected_lambda"])
        fits = stack.enter_context((output / "c_fits.jsonl").open("w", encoding="utf-8"))
        heldout_scores = target_scores[test]
        heldout_atoms = atoms[test]
        for repeat, order in sorted(budgets.items()):
            for budget in sizes:
                prefix = np.asarray(order[:budget])
                if len(set(prefix)) != budget or not set(prefix).issubset(reserve_labels):
                    raise ValueError("Target label outside reserve or repeated within prefix.")
                labels = np.array([reserve_labels[i] for i in prefix], dtype=int)
                thresh, info = fit_budget(target_scores[prefix, labels], atoms[prefix], source_by_atom)
                for key, method in METHODS.items():
                    cutoff = np.asarray(thresh[key])
                    if cutoff.shape != source_by_atom.shape or np.any(np.isnan(cutoff)):
                        raise ValueError(f"Invalid cutoffs for {method}")
                    mask = masks_from_membership(heldout_scores <= cutoff[heldout_atoms,None])
                    masks.writerow([repeat,budget,method,*mask])
                    diag = info[key]
                    fits.write(json.dumps(dict(repeat=repeat,budget=budget,method=method,
                        thresholds=cutoff,diagnostics=diag),default=json_value,allow_nan=False)+"\n")
                    for ix, record in enumerate(prefix):
                        if key == "matched_uniform" and ix < budget//2:
                            continue
                        fitting = key in ("unpenalized","penalized","target_penalized") and ix < budget//2
                        ledger.writerow([repeat,budget,method,ix+1,f"test:{record}",
                                         "fit_select" if fitting else "calibration"])
                    if key in ("unpenalized","penalized","target_penalized"):
                        for a, (count, offset) in enumerate(zip(diag["counts"],diag["b"])):
                            atom_table.writerow([repeat,budget,method,a,count,offset,diag["lambda"]])

def assemble(output, roles, orders):
    cutoff = json.loads((output / "source_thresholds.json").read_text())["by_predicted_class"]["GC-FCP-250"]
    test = np.asarray(roles["target_test"])
    with np.load(output / "scores.npz", allow_pickle=False) as raw:
        labels = raw["target_labels"]
        reserve = {i: int(labels[i]) for i in roles["target_reserve"]}
        emit(output, raw["target_scores"], reserve, labels[test], test, orders, np.asarray(cutoff))

def smoke(output):
    rng = np.random.default_rng(271110)
    scores = 1-rng.dirichlet(np.ones(9),size=166)
    truth = rng.integers(9,size=len(scores))
    test = np.arange(128,166)
    prefix = {r:rng.permutation(128) for r in range(2)}
    constant = np.full(9,0.60)
    emit(output,scores,{i:int(truth[i]) for i in range(128)},truth[test],test,prefix,constant,(32,128))
    with gzip.open(output/"c_masks.csv.gz","rt",encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    assert len(rows)==1+2*2*6 and len(rows[0])==3+len(test)
    for i in range(1,len(rows),6):
        assert rows[i][3:]==rows[i+1][3:], "constant source threshold equivalence"
    print("Synthetic six-method ledger and patch mask smoke passed.",flush=True)

