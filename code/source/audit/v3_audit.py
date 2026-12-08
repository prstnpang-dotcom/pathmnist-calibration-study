"""Verify the prospectively approved v3 package inside VS Code.

preseal validates structure, role isolation and fixed budgets without computing
evaluation outcomes. verify independently derives effects only after unblinding.
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import groupby, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import verify_extension_outputs as original

PROJECT = Path(__file__).resolve().parents[1]
PLAN_HASH = "2d651c078f049e614eb17da0a419e219695d9d5856f6153d90ca3666ad2ef7f0"
DESIGN = PROJECT / "extension/prepared-design"
ARCHIVE = PROJECT / "reproduction/data/pathmnist.npz"
BUDGETS = (32, 64, 128, 256)
METHODS = ("local_split_cp", "source_plus_correction", "matched_correction",
           "unpenalized", "penalized", "target_only")
ALIASES = ("local", "uniform", "matched_uniform", "unpenalized", "penalized", "target_penalized")
CONFIGS = set(product(range(30), BUDGETS, METHODS))
GROUPS = dict(original.GROUPS)
KEY_NAMES = ("repeat", "budget", "method")
REQUIRED = ("scores.npz", "source_model.pt", "source_thresholds.json", "predictions_a.csv.gz",
            "predictions_b.csv.gz", "target_thresholds.csv", "run_started.json",
            "source_fit_completed.json", "training.csv", "c_config.json", "c_fits.jsonl",
            "c_test.csv", "c_masks.csv.gz", "label_ledger.csv.gz")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, message, tol=2e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, equal_nan=True, err_msg=message)


def load_csv(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def config_key(row):
    return int(row["repeat"]), int(row["budget"]), row["method"]


def read_fit_rows(run):
    with (run / "c_fits.jsonl").open(encoding="utf-8-sig") as stream:
        rows = list(map(json.loads, stream))
    fits = {config_key(row): row for row in rows}
    require(len(rows) == len(fits) and fits.keys() == CONFIGS, "Missing, duplicated or unexpected fits")
    return fits


def rank(n):
    return (9 * (n + 1) + 9) // 10


def quant(values):
    order = rank(len(values))
    return float(sorted(values)[order - 1]) if order <= len(values) else math.inf


def shortfall(rates):
    return np.maximum(0.0, 0.9 - np.min(rates, axis=-1))


def gap_interval(rates, radius):
    return shortfall(np.minimum(1, rates + radius)), shortfall(np.maximum(0, rates - radius))


def gap_diff_band(first, second, radius):
    first_lo, first_hi = gap_interval(first, radius)
    second_lo, second_hi = gap_interval(second, radius)
    return np.mean(first_lo - second_hi), np.mean(first_hi - second_lo)


def expected_roles(order, budget, method):
    start = budget // 2 if method == "matched_correction" else 0
    for i in range(start, budget):
        role = "fit_select" if method in METHODS[3:] and i < budget // 2 else "calibration"
        yield i + 1, f"test:{order[i]}", role


def design_and_ledger(run):
    roles = original.role_ids(DESIGN)
    expected_counts = {"fit": 80996, "select": 9000, "source_cal": 7003, "source_test": 3001,
                       "target_reserve": 1436, "target_test": 5744}
    require({k: len(v) for k, v in roles.items()} == expected_counts, "Role sizes differ from v3")
    for first, second in (("fit", "select"), ("source_cal", "source_test"), ("target_reserve", "target_test")):
        require(set(roles[first]).isdisjoint(roles[second]), f"Intersecting roles {first}/{second}")
    reserve = sorted(roles["target_reserve"])
    order = {r: np.random.default_rng(271200 + r).permutation(reserve)[:256] for r in range(30)}
    design_rows = list(load_csv(DESIGN / "target_budget_order.csv"))
    design_keys = set()
    for row in design_rows:
        r, k = int(row["repeat"]), int(row["rank"])
        require((r, k) not in design_keys and 1 <= k <= 256, "Repeated or invalid budget rank")
        require(row["record_id"] == f"test:{order[r][k-1]}", "Target order does not match seed")
        design_keys.add((r, k))
    require(len(design_keys) == 30 * 256, "Incomplete budget order")
    ledger = defaultdict(list)
    for row in load_csv(run / "label_ledger.csv.gz"):
        ledger[config_key(row)].append((int(row["rank"]), row["record_id"], row["role"]))
    require(ledger.keys() == CONFIGS, "Unexpected or missing ledger configurations")
    unions = defaultdict(set)
    for (r, budget, method), rows in ledger.items():
        require(sorted(rows) == list(expected_roles(order[r], budget, method)),
                f"Budget, independent calibration or label ordering failed: {(r, budget, method)}")
        unions[(budget, method)].update(row[1] for row in rows)
    return roles, order, {f"{b}/{m}":len(vals) for (b,m), vals in sorted(unions.items())}


def masks_file(run, ids):
    found = set()
    with gzip.open(run / "c_masks.csv.gz", "rt", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        require(next(reader) == [*KEY_NAMES, *ids], "Shared mask columns differ from exact test order")
        for fields in reader:
            key = (int(fields[0]), int(fields[1]), fields[2])
            require(key in CONFIGS and key not in found, f"Invalid mask configuration {key}")
            found.add(key)
            require(len(fields) == len(ids)+3, f"Missing or extra masks {key}")
            mask = np.asarray(fields[3:], dtype=np.int32)
            require(np.all((0 <= mask) & (mask < 512)), f"Masks outside 9-bit support {key}")
            yield key, mask
    require(found == CONFIGS, "Missing candidate masks")


def training_witness(run):
    import torch

    rows=list(load_csv(run/"training.csv"))
    require([int(row["epoch"]) for row in rows]==list(range(1,41)),"Source model must finish all 40 epochs once")
    accuracy=np.array([float(row["selection_accuracy"]) for row in rows])
    require(np.isfinite(accuracy).all() and np.all((accuracy >= 0) & (accuracy <= 1)), "Invalid selection accuracy")
    selected=int(np.argmax(accuracy))+1
    model=torch.load(run/"source_model.pt",map_location="cpu",weights_only=True)
    require(model["is_smoke"] is False and model["training_seed"]==271103 and model["epoch"]==selected,
            "Source checkpoint differs from earliest maximizer on the source selection set")
    same(model["selection_accuracy"],accuracy[selected-1],"Selected accuracy")
    fit=original.load_json(run/"source_fit_completed.json")
    design=original.load_json(DESIGN/"design.json")
    require(fit["plan_sha256"]==PLAN_HASH and fit["source_model_sha256"]==original.digest(run/"source_model.pt")
            and fit["archive_sha256"]==design["archive_sha256"] and fit["assignments_sha256"]==design["assignments_sha256"],
            "Source model hash, plan or roles do not match completion receipt")
    return {"epochs":40,"selected_earliest_best_epoch":selected,"selection_seed":271103}


def raw_identity(rows, ids, expected_masks, predicted_classes, thresholds=None):
    # The caller deliberately never references the test label or derives outcomes.
    count=0
    for row in rows:
        require(count<len(ids), "Extra test row")
        if (row["record_id"]!=ids[count] or int(row["set_mask"])!=int(expected_masks[count])
                or int(row["pred_label"])!=int(predicted_classes[count])):
            raise ValueError(f"Sealed per-patch ID, class, or mask mismatch at position {count}")
        if thresholds is not None and float(row["threshold"])!=thresholds[count]:
            raise ValueError("Recorded A threshold differs from frozen source threshold")
        count+=1
    require(count==len(ids),"Missing test row(s)")


def preseal_ab(run,roles,order):
    with np.load(run/"scores.npz",allow_pickle=False) as raw:
        target_scores=raw["target_scores"]
        source_scores=raw["source_test_scores"]
        require(np.array_equal(raw["source_test_indices"],roles["source_test"])
                and np.array_equal(raw["source_cal_indices"],roles["source_cal"])
                and np.array_equal(raw["target_indices"],np.arange(7180)), "Score row roles differ from design")
        reserve=np.asarray(roles["target_reserve"])
        # Only calibration-reserve labels are consulted for verifying B cutoffs.
        reserve_truth=raw["target_labels"][reserve]
    with np.load(ARCHIVE,allow_pickle=False) as archive:
        require(np.array_equal(archive["test_labels"].reshape(-1)[reserve],reserve_truth),
                "Calibration reserve labels differ from official archive")
    cutoffs={k:np.asarray(v) for k,v in original.load_json(run/"source_thresholds.json")["by_predicted_class"].items()}
    require(set(cutoffs)==set(original.METHODS_A) and all(v.shape==(9,) and np.isfinite(v).all() for v in cutoffs.values()),
            "A source threshold configurations")
    sets={"source":(source_scores,[f"val:{i}" for i in roles["source_test"]]),
          "external":(target_scores,[f"test:{i}" for i in range(7180)])}
    a_seen=set()
    for key,rows in groupby(load_csv(run/"predictions_a.csv.gz"),key=lambda x:(x["cohort"],x["method"])):
        require(key not in a_seen,"Duplicate A configuration")
        a_seen.add(key)
        scores,ids=sets[key[0]]
        pred=scores.argmin(axis=1)
        thresholds=cutoffs[key[1]][pred]
        raw_identity(rows,ids,original.set_masks(scores<=thresholds[:,None]),pred,thresholds)
    require(a_seen==set(product(sets,cutoffs)), "Missing A configuration(s)")
    predicted=target_scores.argmin(axis=1)
    threshold=cutoffs["GC-FCP-250"][predicted]
    reserved_scores=dict(zip(reserve,target_scores[reserve,reserve_truth]))
    q={}
    for row in load_csv(run/"target_thresholds.csv"):
        key=(int(row["repeat"]),int(row["budget"]))
        require(key not in q and key in set(product(range(30),BUDGETS)),"Duplicate or invalid B cutoff")
        ids=order[key[0]][:key[1]]
        s=np.array([reserved_scores[i] for i in ids])
        expected=(quant(s),quant(s-threshold[ids]))
        same([float(row["local_q"]),float(row["correction_q"])],expected,"Frozen B cutoff from budget prefix",tol=0)
        q[key]=expected
    require(len(q)==120,"Missing B threshold configurations")
    test=np.asarray(roles["target_test"])
    ids=[f"test:{i}" for i in test]
    target=target_scores[test]
    residual=target-threshold[test,None]
    b_seen=set()
    for key,rows in groupby(load_csv(run/"predictions_b.csv.gz"),key=config_key):
        require(key not in b_seen,"Duplicate B configuration")
        b_seen.add(key)
        repeat,budget,method=key
        if key==(-1,0,"source_direct"):
            membership=residual<=0
        elif method=="local_split_cp":
            membership=target<=q[(repeat,budget)][0]
        elif method=="source_plus_correction":
            membership=residual<=q[(repeat,budget)][1]
        else:
            raise ValueError(f"Unexpected B configuration {key}")
        raw_identity(rows,ids,original.set_masks(membership),predicted[test])
    require(b_seen==set(product(range(30),BUDGETS,original.METHODS_B)).union({(-1,0,"source_direct")}),
            "Missing B prediction configuration(s)")
    return {"A_configurations":len(a_seen),"B_configurations":len(b_seen),"B_cutoff_pairs":len(q),
            "A_records":sum(len(ids)*len(cutoffs) for _,ids in sets.values()),
            "B_records":len(test)*len(b_seen)}


def preseal(run):
    require(not (run / "UNBLINDED.json").exists(), "Preseal must precede unblinding")
    current = original.digest(PROJECT / "EXPERIMENT_PLAN.md")
    approval = original.load_json(PROJECT / "APPROVAL.json")
    require(current == approval["plan_sha256"] == PLAN_HASH and approval["confirmed_by_user"] is True,
            "Plan approval mismatch")
    require(all((run / name).is_file() for name in REQUIRED), "Required A/B/C artifacts missing")
    require(original.load_json(run / "run_started.json")["approval"] == approval, "Run approval differs")
    roles, order, unions = design_and_ledger(run)
    train_record=training_witness(run)
    ab_record=preseal_ab(run,roles,order)
    ids = [f"test:{i}" for i in roles["target_test"]]
    require([row["record_id"] for row in load_csv(run / "c_test.csv")] == ids,
            "C test sequence differs from fixed test IDs")
    for _ in masks_file(run, ids):
        pass
    for key, row in read_fit_rows(run).items():
        require(len(row["thresholds"]) == 7 and not np.any(np.isnan(row["thresholds"])),
                f"Seven atom thresholds missing for {key}")
    receipt = {"status":"pass", "stage":"preseal_structure_only", "plan_sha256":current,
               "evaluated_outcomes":False, "configurations":len(CONFIGS), "common_test_ids":len(ids),
               "audit_dependency_sha256":original.digest(Path(original.__file__)),
               "rstudio_reporting_fixture_sha256":{rel:original.digest(PROJECT/rel) for rel in
                   ("ide/outputs/v3-r-fixture/reporting/RSTUDIO_REPORT_FIXTURE.txt","ide/v3_reporting_fixture.R")},
               "training":train_record,"AB_validation":ab_record,
               "unique_labels_over_repeats":unions, "file_hashes":{n:original.digest(run/n) for n in REQUIRED}}
    path=run/"preseal_audit.json"
    if path.exists():
        require(original.load_json(path)==receipt,"Preseal inputs or evidence changed across retry")
    else:
        with path.open("x", encoding="utf-8") as out:
            json.dump(receipt,out,indent=2)
    print("PRESEAL_STRUCTURE_OK", len(CONFIGS), "configurations;", len(ids), "shared test IDs")


def handcheck():
    rates = np.array([[0.8, 1], [1, 0.8]])
    same(shortfall(rates), [.1, .1], "Repeat-level worst gap")
    same(shortfall(rates.mean(axis=0)), 0.0, "Auxiliary averaged-group gap")
    a = np.array([[.8, .94], [.96, .84]])
    b = np.array([[.86, .96], [.83, .95]])
    same(gap_diff_band(a,b,.01), [.005,.045], "Direction of primary gap band")
    same(gap_diff_band(b,a,.01), [-.045,-.005], "Direction of secondary gap band")
    same(shortfall([[.88, np.nan]]), [np.nan], "Undefined group propagated")
    require(rank(16)==16 and rank(32)==30 and rank(64)==59 and rank(128)==117 and rank(256)==232,
            "Split conformal ranks")
    require(math.isinf(quant([.2]*8)) and quant([.2]*9)==.2, "Small samples and ties")
    for m in METHODS:
        rows = list(expected_roles(np.arange(128),128,m))
        counts = Counter(row[2] for row in rows)
        require(counts["calibration"] == (128 if m in METHODS[:2] else 64), "Calibration budget")
        require(counts["fit_select"] == (64 if m in METHODS[3:] else 0), "Fit budget")
        require(len({row[1] for row in rows})==len(rows), "Calibration overlap")
    print("V3_AUDIT_HANDCHECK_OK two-repeat gap=.10 auxiliary=0 primary_band=[.005,.045] reversed=[-.045,-.005]")


def pinball(residuals):
    return np.maximum(0.9*residuals, -0.1*residuals)


def independent_fit(values, atoms, total_atoms, strength):
    """Enumerate knots on the LP's optimal faces for a small independent rerun.

    For fixed a, each group loss as a function of t=a+b has knots at its
    observations and at a. Between adjacent observations the profiled objective
    is linear in a. Minimizing the L1 norm on the optimum face adds knots only
    where a meets an observation. The smallest optimal a can be selected from
    the resulting grid. This deliberately does not call the production LP.
    """
    common_knots = np.unique(np.r_[-1, values, 1])
    if strength == math.inf:
        losses = pinball(values[:, None] - common_knots[None, :]).sum(axis=0)
        anchor = common_knots[np.flatnonzero(losses <= np.min(losses)+1e-13)[0]]
        return anchor, np.zeros(total_atoms)
    anchor_count = len(common_knots)
    primary = np.zeros(anchor_count)
    norm = np.zeros(anchor_count)
    locations = np.empty((anchor_count, total_atoms))
    for atom in range(total_atoms):
        group = values[atoms == atom]
        if not len(group):
            locations[:,atom] = common_knots
            continue
        # All common knots include a itself and every group observation.
        distance = np.abs(common_knots[:,None] - common_knots[None,:])
        loss = pinball(group[:,None] - common_knots[None,:]).sum(axis=0)/len(values)
        cost = loss[None,:] + strength * distance
        minimum = cost.min(axis=1)
        best = cost <= minimum[:,None] + 3e-14
        # Among optimal t choose the closest to a. The profile optimum is convex.
        chosen = np.where(best, distance, np.inf).argmin(axis=1)
        locations[:,atom] = common_knots[chosen]
        primary += minimum
        norm += np.abs(locations[:,atom] - common_knots)
    optimal = primary <= primary.min() + 1e-13
    min_norm = np.min(norm[optimal])
    idx = np.flatnonzero(optimal & (norm <= min_norm+2e-11))[0]
    return common_knots[idx], locations[idx]-common_knots[idx]


def independent_penalty(values, atoms, total_atoms):
    candidates = (math.inf, .10, .03, .01, .003, .001)
    folds = np.arange(len(values)) % 4
    losses = []
    for penalty in candidates:
        score = 0.0
        for fold in range(4):
            test = folds == fold
            a,b = independent_fit(values[~test], atoms[~test], total_atoms, penalty)
            score += pinball(values[test] - (a + b[atoms[test]])).sum()
        losses.append(score/len(values))
    selected = next(i for i, loss in enumerate(losses) if loss <= min(losses) + 1e-10)
    return candidates[selected]


def independent_replay(scores, atoms, source_by_atom):
    start = len(atoms)//2
    n_atoms = len(source_by_atom)
    thresholds = {"local_split_cp": np.full(n_atoms,quant(scores))}
    residual = scores-source_by_atom[atoms]
    thresholds["source_plus_correction"] = source_by_atom + quant(residual)
    thresholds["matched_correction"] = source_by_atom + quant(residual[start:])
    selected = {}
    for method in METHODS[3:]:
        base = np.zeros(n_atoms) if method == "target_only" else source_by_atom
        residual = scores-base[atoms]
        strength = 0.0 if method == "unpenalized" else independent_penalty(residual[:start],atoms[:start],n_atoms)
        selected[method] = str(strength)
        _, b = independent_fit(residual[:start],atoms[:start],n_atoms,strength)
        thresholds[method] = base + b + quant(residual[start:] - b[atoms[start:]])
    return thresholds, selected


def verify_joint_seal(run):
    seal_file = run / "SEALED.json"
    opened = original.load_json(run / "UNBLINDED.json")
    seal = original.load_json(seal_file)
    require(opened["seal_sha256"] == original.digest(seal_file)
            and opened["plan_sha256"] == seal["plan_sha256"] == PLAN_HASH,
            "Unblinding must match the approved joint seal")
    from datetime import datetime
    parse_time = lambda s: datetime.fromisoformat(s.replace("Z","+00:00"))
    require(parse_time(opened["opened_utc"]) >= parse_time(seal["sealed_utc"]), "Unblinding predates seal")
    require(set(REQUIRED).union({"preseal_audit.json"}) <= set(seal["files"]), "Partial seal")
    for kind, base in (("files",run),("inputs",PROJECT),("code",PROJECT)):
        require(seal[kind], f"No {kind} hashes registered")
        for rel, digest in seal[kind].items():
            require(original.digest(base / rel)==digest, f"Modified {kind} after joint seal: {rel}")
    pre = original.load_json(run / "preseal_audit.json")
    require(pre["evaluated_outcomes"] is False and pre["status"]=="pass", "Missing structural check")
    require(pre["audit_dependency_sha256"]==original.digest(Path(original.__file__)),"A/B audit dependency changed")
    require(all(digest==original.digest(PROJECT/rel) for rel,digest in pre["rstudio_reporting_fixture_sha256"].items()),
            "RStudio reporting fixture receipt or entry changed since preseal")
    require(all(seal["files"][n] == d for n,d in pre["file_hashes"].items()), "Files changed after preseal")
    return opened["seal_sha256"]


def optional_num(x):
    return np.nan if x in ("", "NA", "NaN", None) else float(x)


def summaries(mask, labels, classes):
    hits = ((mask >> labels) & 1)
    # A lookup table avoids Python bit-count loops over millions of masks.
    pop = np.fromiter((n.bit_count() for n in range(512)), np.uint8, count=512)[mask]
    result = {}
    for name, indices in classes.items():
        n = len(indices)
        if n:
            p, size, empty, full = hits[indices].mean(),pop[indices].mean(),(mask[indices]==0).mean(),(mask[indices]==511).mean()
        else:
            p = size = empty = full = np.nan
        result[name] = (n,p,size,empty,full)
    return result


def verify_c(run, arrays, roles, order):
    scores, targets = arrays["target_scores"], arrays["target_labels"]
    pred = scores.argmin(axis=1)
    patterns = np.asarray([[label in members for name,members in GROUPS.items() if name != "Overall"]
                           for label in range(9)],dtype=np.uint8)
    _, atom_by_class = np.unique(patterns,axis=0,return_inverse=True)
    atom_by_class=atom_by_class.ravel()
    atoms=atom_by_class[pred]
    cfg=original.load_json(run/"c_config.json")
    require(np.array_equal(atom_by_class,cfg["atom_by_class"]), "Atom definition inconsistent")
    all_source=np.asarray(original.load_json(run/"source_thresholds.json")["by_predicted_class"]["GC-FCP-250"])
    source=np.asarray(cfg["source_by_atom"])
    same(source[atom_by_class],all_source,"Source atom thresholds")
    test=np.asarray(roles["target_test"])
    test_ids=[f"test:{i}" for i in test]
    rows=list(load_csv(run/"c_test.csv"))
    require([(r["record_id"], int(r["true_label"]), int(r["pred_label"])) for r in rows]
            == list(zip(test_ids,targets[test],pred[test])), "C raw record identity, labels or predicted class")
    fits=read_fit_rows(run)
    indices=order[0][:128]
    true_scores = scores[indices,targets[indices]]
    expected, selected = independent_replay(true_scores,atoms[indices],source)
    for method, thresholds in expected.items():
        same(fits[(0,128,method)]["thresholds"],thresholds,
             f"Independent finite-knot replay differs: repeat 0, 128 labels, {method}",tol=5e-8)
    for method,strength in selected.items():
        actual=fits[(0,128,method)]["diagnostics"]["lambda"]
        expected_lambda="common" if strength=="inf" else float(strength)
        require(actual == expected_lambda, f"Independent four-fold penalty choice differs: {method}")
    classes={g:np.flatnonzero(np.isin(pred[test],member)) for g,member in GROUPS.items()}
    values={}
    material={}
    for r in range(30):
        for key in ((r,128,"penalized"),(r,128,"source_plus_correction"),(r,256,"source_plus_correction")):
            material[key]=None
    true_scores = scores[np.arange(len(targets)),targets]
    for key,mask in masks_file(run,test_ids):
        r,budget,method=key
        fit=fits[key]
        diag=fit["diagnostics"]
        thresholds=np.asarray(fit["thresholds"])
        use_fit=method in METHODS[3:]
        prefix=order[r][:budget]
        cal=prefix if method in METHODS[:2] else prefix[budget//2:]
        require(diag["m"]==diag["n_cal"]==len(cal) and diag["k"]==rank(len(cal)), f"Final calibration rank {key}")
        require(diag["n_fit"]==(budget//2 if use_fit else 0),f"Fit count {key}")
        counts=np.bincount(atoms[prefix[:budget//2]],minlength=7) if use_fit else np.zeros(7)
        require(np.array_equal(diag["counts"],counts),f"Wrong atom counts {key}")
        offset=np.asarray(diag["b"])
        require(np.all(offset[counts==0]==0),f"Nonzero empty atom effect {key}")
        if diag["lambda"]=="common":
            require(np.all(offset==0),f"Common fit has nonzero atom effects {key}")
        baseline=np.zeros(7) if method in ("local_split_cp","target_only") else source
        base=baseline+offset
        corrected=quant(true_scores[cal]-base[atoms[cal]])
        same(thresholds,base+corrected,f"Incorrect independent final-calibration quantile {key}")
        same(diag["q"],corrected-diag["a"],f"Full-f signed residual correction {key}")
        reference = original.set_masks(scores[test] <= thresholds[atoms[test],None])
        require(np.array_equal(reference,mask),f"Raw candidate scores and masks disagree {key}")
        values[key]=summaries(mask,targets[test],classes)
        if key in material:
            material[key]=mask.astype(np.uint16)
    return values,selected,(material,classes,targets[test],test_ids)


def compare_c(report, summaries_by_key):
    rows=list(load_csv(report/"c_by_repeat.csv"))
    seen=set()
    for row in rows:
        key=(int(row["repeat_index"]),int(row["budget"]),row["method"])
        g=row["group"]
        if key not in CONFIGS:  # Some presentations additionally retain zero-label references.
            require(key[1]==0 and key[2]=="source_direct", f"Unknown reported row {key}")
            continue
        require((key,g) not in seen,f"Repeated C result {key}/{g}")
        seen.add((key,g))
        same([optional_num(row[name]) for name in ("n","coverage","set_size","empty_fraction","full_fraction")],
             summaries_by_key[key][g],f"Raw-mask vs R estimates {key}/{g}")
    require(seen==set(product(CONFIGS,GROUPS)), "Missing method, repeat, budget or group in R table")
    gap_rows=list(load_csv(report/"c_gap_by_repeat.csv"))
    gap_keys=set()
    for row in gap_rows:
        key=(int(row["repeat_index"]),int(row["budget"]),row["method"])
        if key not in CONFIGS:
            require(key[1]==0 and key[2]=="source_direct","Unknown reported gap row")
            continue
        rates=[summaries_by_key[key][g][1] for g in GROUPS if g!="Overall"]
        same([float(np.min(rates)),float(shortfall(rates))],
             [optional_num(row["worst_coverage"]),optional_num(row["gap"])],f"Repeat-level gap {key}")
        require(key not in gap_keys,"Duplicate repeat gap")
        gap_keys.add(key)
    require(gap_keys==CONFIGS,"Missing per-repeat worst-group gap")
    bands={r["contrast"]:r for r in load_csv(report/"c_band_diagnostics.csv")}
    contrasts={(r["contrast"],r["metric"]):r for r in load_csv(report/"c_effects.csv")}
    details={}
    for name, budget in (("primary_128",128),("secondary_128v256",256)):
        diag=bands[name]
        require(int(diag["draws"])==10000 and int(diag["seed"])==271106,"Locked C bootstrap count or seed")
        valid=int(diag["valid_draws"])
        same(1-valid/10000, float(diag["invalid_fraction"]), "Missing-group bootstrap fraction")
        matrices=[]
        for method,b in (("penalized",128),("source_plus_correction",budget)):
            matrices.append(np.asarray([list(summaries_by_key[(r,b,method)].values()) for r in range(30)]))
        cmat,bmat=matrices
        c_rates,b_rates=cmat[:,1:,1],bmat[:,1:,1]
        first,second=(b_rates,c_rates) if name=="primary_128" else (c_rates,b_rates)
        paired = shortfall(first) - shortfall(second)
        effects={"gap":np.mean(paired), "coverage":np.mean(cmat[:,0,1]-bmat[:,0,1]),
                 "set_size":np.mean(cmat[:,0,2]-bmat[:,0,2])}
        effects.update({f"coverage_G{i}":np.mean(cmat[:,i,1]-bmat[:,i,1]) for i in range(1,6)})
        for metric,value in effects.items():
            same(optional_num(contrasts[(name,metric)]["estimate"]),value,f"R point estimate {name}/{metric}")
        radius=optional_num(diag["radius"])
        interval = gap_diff_band(first,second,radius) if valid>=9500 else (np.nan,np.nan)
        gap_row=contrasts[(name,"gap")]
        same([optional_num(gap_row["lower_95"]),optional_num(gap_row["upper_95"])],interval,
             f"Direction and mapping of R joint band {name}")
        details[name]={k:float(v) if math.isfinite(v) else None for k,v in effects.items()}
    pool=list(load_csv(report/"c_budget_summary.csv"))
    require(len(pool)==len(METHODS)*len(BUDGETS)*len(GROUPS),"Incomplete C budget table")
    for row in pool:
        budget,method=int(row["budget"]),row["method"]
        values=[summaries_by_key[(r,budget,method)] for r in range(30)]
        rates=np.asarray([[v[g][1] for g in GROUPS if g!="Overall"] for v in values])
        gaps=shortfall(rates)
        g=row["group"]
        group_metrics=np.asarray([v[g] for v in values]).mean(axis=0)
        same([optional_num(row[name]) for name in ("n","coverage","set_size","empty_fraction","full_fraction")],
             group_metrics,"Budget table group results")
        frequency=np.count_nonzero(gaps>.02+1e-12) if np.isfinite(gaps).all() else np.nan
        same([optional_num(row[name]) for name in ("mean_repeated_gap","gap_of_mean_rates","count_gap_over_2pp","freq_gap_over_2pp")],
             [np.mean(gaps),shortfall(rates.mean(axis=0)),frequency,frequency/30],"Primary vs auxiliary gap")
    rules=list(load_csv(report/"c_predeclared_criteria.csv"))
    expected_rules=set()
    for name,budget in (("primary_128",128),("secondary_128v256",256)):
        p=np.mean([summaries_by_key[(r,128,"penalized")]["Overall"][1] for r in range(30)])
        checks={"C_coverage":(p,">=",.90),
                "C_minus_B_coverage_lower":(optional_num(contrasts[(name,"coverage")]["lower_95"]),">",-.01),
                "C_minus_B_size_upper":(optional_num(contrasts[(name,"set_size")]["upper_95"]),"<=",.03)}
        if name=="primary_128":
            checks["B_minus_C_gap_point"]=(details[name]["gap"],">=",.02)
            checks["B_minus_C_gap_lower"]=(optional_num(contrasts[(name,"gap")]["lower_95"]),">",0.)
        else:
            pb=np.mean([summaries_by_key[(r,budget,"source_plus_correction")]["Overall"][1] for r in range(30)])
            checks["B_coverage"]=(pb,">=",.90)
            checks["C_minus_B_gap_upper"]=(optional_num(contrasts[(name,"gap")]["upper_95"]),"<=",.02)
        for criterion,(value,op,limit) in checks.items():
            expected_rules.add((name,criterion))
            row=next(r for r in rules if r["contrast"]==name and r["criterion"]==criterion)
            if value is None:
                value=np.nan
            same([optional_num(row["value"]),float(row["limit"])],[value,limit],"Declared effect gate values")
            require(row["comparator"]==op,"Incorrect threshold comparator")
            success="NA" if not np.isfinite(value) else str({">=":np.greater_equal,">":np.greater,"<=":np.less_equal}[op](value,limit)).upper()
            require(row["met"]==success,f"Prespecified gate failed to reproduce: {name}/{criterion}")
    require(len(rules)==len(expected_rules),"Unplanned C criteria in formal result")
    return details


def bootstrap_witness(report, material):
    masks, groups, labels, ids=material
    recorded=defaultdict(dict)
    for row in load_csv(report/"c_boot_witness.csv"):
        key=(row["contrast"],int(row["draw"]))
        require(row["record_id"] not in recorded[key],f"Duplicate bootstrap ID {key}")
        recorded[key][row["record_id"]]=int(row["weight"])
    diagnostics={r["contrast"]:r for r in load_csv(report/"c_band_diagnostics.csv")}
    raw=defaultdict(list)
    for row in load_csv(report/"c_bootstrap_draws.csv"):
        raw[row["contrast"]].append(row)
    effects={(r["contrast"],r["metric"]):r for r in load_csv(report/"c_effects.csv")}
    pop=np.asarray([i.bit_count() for i in range(512)])
    for name,budget in (("primary_128",128),("secondary_128v256",256)):
        paired=np.stack([masks[(r,b,m)] for b,m in ((128,"penalized"),(budget,"source_plus_correction"))
                         for r in range(30)]).astype(np.int32)
        hits=(paired >> labels) & 1
        sizes=pop[paired]
        rows=sorted(raw[name],key=lambda x:int(x["draw"]))
        require([int(x["draw"]) for x in rows]==list(range(1,10001)),f"Wrong draws: {name}")
        for draw in (1,2):
            record=recorded[(name,draw)]
            require(set(record)==set(ids),f"Bootstrap witness missing test IDs {name}/{draw}")
            weights=np.array([record[i] for i in ids])
            require(np.all(weights>=0) and weights.sum()==len(ids),"Invalid resampling multiplicities")
            differences=[]
            for g, ix in groups.items():
                if g=="Overall":
                    continue
                if not len(ix) or not weights[ix].sum():
                    differences.append(np.nan)
                else:
                    differences.extend(hits[:,ix] @ weights[ix]/weights[ix].sum() - hits[:,ix].mean(axis=1))
            row=rows[draw-1]
            same(optional_num(row["max_abs_dev"]), np.max(np.abs(differences)),f"All 300 weighted group rates {name}/{draw}")
            for field,values in (("coverage",hits),("set_size",sizes)):
                part=values[:30].mean(axis=0)-values[30:].mean(axis=0)
                same(optional_num(row[field]),part @ weights/len(ids),f"Shared bootstrap weights {name}/{field}/{draw}")
        deviations=np.array([optional_num(row["max_abs_dev"]) for row in rows])
        valid=np.isfinite(deviations)
        require(int(diagnostics[name]["valid_draws"])==valid.sum(),"Valid bootstrap count")
        radius=np.quantile(deviations[valid],.95) if valid.mean()>=.95 else np.nan
        same(optional_num(diagnostics[name]["radius"]),radius,"Bootstrap maximum-deviation quantile")
        for col in ("coverage","set_size"):
            vec=np.asarray([optional_num(r[col]) for r in rows])
            finite=np.isfinite(vec)
            interval=np.quantile(vec[finite],[.025,.975]) if finite.mean()>=.95 else (np.nan,np.nan)
            same([optional_num(effects[(name,col)][k]) for k in ("lower_95","upper_95")],interval,f"Percentile interval {name}/{col}")


def verify_simulation(directory,report):
    raw_path=directory/"s_predictions.csv.gz"
    receipt=original.load_json(directory/"s_complete.json")
    cfg=original.load_json(directory/"s_config.json")
    require(receipt["complete"] and receipt["scenario_count"]==20 and receipt["rows"]==48000
            and receipt["repeats"]==300 and not cfg["smoke"] and cfg["plan_sha256"]==PLAN_HASH,"Incomplete formal S")
    for filename,field in (("s_predictions.csv.gz","prediction_sha256"),("s_draws.npz","draws_sha256"),("s_config.json","config_sha256")):
        require(original.digest(directory/filename)==receipt[field],f"Simulation hash mismatch {filename}")
    with np.load(directory/"s_draws.npz",allow_pickle=False) as seeds_file:
        seeds=seeds_file["seeds"]
        uniforms=seeds_file["atom_uniform"]
        noise=seeds_file["epsilon"]
    require(np.array_equal(seeds,np.arange(271300,271600)),"S seed range")
    for i,seed in enumerate(seeds):
        rng=np.random.default_rng(seed)
        require(np.array_equal(uniforms[i],rng.uniform(0,1,256)) and np.array_equal(noise[i],rng.uniform(-.18,.02,256)),
                f"Simulation input regeneration {seed}")
    base=np.array([.35,.45,.55,.65])
    mixes={"balanced":np.array([.25,.25,.25,.25]),"imbalanced":np.array([.40,.30,.25,.05])}
    groups=np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1],[0,0,0,1]])
    scenarios={("common",0.)}
    scenarios.update(product(("rare_positive","rare_negative","multi"),(.04,.08,.12)))
    visited=set()
    flat=defaultdict(dict)
    mechanism_detail={}
    for keys, it in groupby(load_csv(raw_path),lambda row:(row["composition"],row["mechanism"],float(row["eta"]),
                                                            int(row["budget"]),row["method"])):
        comp,mech,eta,budget,method=keys
        require(keys not in visited,"Duplicate S condition")
        visited.add(keys)
        ordered=sorted(it,key=lambda row:int(row["seed"]))
        require([int(row["seed"]) for row in ordered] == list(seeds),"Missing S repeats")
        mix=mixes[comp]
        atom=np.searchsorted(mix.cumsum(),uniforms,side="right")
        delta=np.full(4,.04)
        if mech=="multi":
            delta+=eta*np.array([1,.5,-.5,-1])
        elif mech=="rare_positive":
            delta[-1]+=eta
        elif mech=="rare_negative":
            delta[-1]-=eta
        require((mech,eta) in scenarios and method in ("uniform","penalized"),"S scenario outside plan")
        vals=base[atom]+delta[atom]+noise
        final=np.array([[float(row[f"threshold{j}"]) for j in range(1,5)] for row in ordered])
        b=np.array([[float(row[f"b{j}"]) for j in range(1,5)] for row in ordered])
        ncal=budget if method=="uniform" else budget//2
        start=budget-ncal
        for i,row in enumerate(ordered):
            require(int(row["k"])==rank(ncal) and int(row["m"])==ncal, "S rank or budget")
        offset=base+b
        res=vals[:,start:budget]-np.take_along_axis(offset,atom[:,start:budget],axis=1)
        q=np.sort(res,axis=1)[:,rank(ncal)-1]
        same(final,offset+q[:,None],f"Independent S calibration {keys}")
        coverage=np.clip((final-base-delta+.18)/.20,0,1)
        probabilities=groups*mix
        grouped=coverage @ (probabilities/probabilities.sum(axis=1,keepdims=True)).T
        saved=np.array([[float(row[f"G{j}"]) for j in range(1,5)] for row in ordered])
        same(grouped,saved,f"Weighted overlapping group coverage {keys}")
        for j in range(4):
            same(coverage[:,j],[float(row[f"atom{j+1}_coverage"]) for row in ordered],f"S atom {keys}")
        same(coverage@mix,[float(row["overall_coverage"]) for row in ordered],f"S mixture {keys}")
        flat[(comp,mech,eta,budget)][method]=shortfall(grouped)
        mechanism_detail[keys]={"overall":float(np.mean(coverage@mix)),
                                "worst_below_80":float(np.mean(np.min(grouped,axis=1)<.80)),
                                "atom4_miscoverage":float(np.mean(1-coverage[:,-1])),
                                "atom4_shortfall":float(np.maximum(0,.90-coverage[:,-1]).mean())}
    expected={(comp,mech,eta,b,m) for comp in mixes for mech,eta in scenarios for b in BUDGETS for m in ("uniform","penalized")}
    require(visited==expected,"Missing formal S condition(s)")
    sens=list(load_csv(report/"s_sensitivity.csv"))
    sens_keys=set()
    for row in sens:
        key=row["composition"],row["mechanism"],float(row["eta"]),int(row["budget"])
        require(int(row["n"])==300 and key not in sens_keys and key in flat,"Invalid R simulation summary")
        sens_keys.add(key)
        b,c=flat[key]["uniform"],flat[key]["penalized"]
        delta=b-c
        same([float(row[k]) for k in ("gap_B","gap_C","gap_improvement","mcse","gap_B_mcse","gap_C_mcse")],
             [b.mean(),c.mean(),delta.mean(),delta.std(ddof=1)/math.sqrt(300),
              b.std(ddof=1)/math.sqrt(300),c.std(ddof=1)/math.sqrt(300)],"S sensitivity and paired MCSE")
        for method,suffix in (("uniform","B"),("penalized","C")):
            detail=mechanism_detail[(*key,method)]
            for measure,reference in detail.items():
                actual=float(row[f"{measure}_{suffix}"])
                same(actual,reference,f"S mechanism {measure}")
    require(sens_keys==set(flat),"Missing R sensitivity row")
    contrast={}
    for comp in mixes:
        baseline=flat[(comp,"common",0.,128)]
        common=baseline["uniform"]-baseline["penalized"]
        for mech in ("rare_positive","rare_negative"):
            m=flat[(comp,mech,.08,128)]
            changes=m["uniform"]-m["penalized"]-common
            contrast[comp+"/"+mech]={"delta_H_vs_common":float(changes.mean()),
                                     "paired_mcse":float(changes.std(ddof=1)/math.sqrt(300))}
    table=list(load_csv(report/"s_mechanism_contrasts.csv"))
    require(len(table)==4 and {r["composition"]+"/"+r["mechanism"] for r in table}==set(contrast),
            "Four paired mechanism contrasts must be reported")
    for row in table:
        require(int(row["n"])==300 and float(row["eta"])==.08 and int(row["budget"])==128,
                "Primary S sample count, shift, budget")
        value=contrast[row["composition"]+"/"+row["mechanism"]]
        same([float(row["mean_difference"]),float(row["mcse"])],
             [value["delta_H_vs_common"],value["paired_mcse"]],"S paired by-seed contrast and MCSE")
    return {"verified_raw_rows":48000,"matched_seeds":300,"primary_mechanism":contrast}


def verify_run(run,report,simulation=None):
    seal_hash=verify_joint_seal(run)
    roles, order, unions=design_and_ledger(run)
    args=SimpleNamespace(run=run,design=DESIGN,archive=ARCHIVE)
    original.verify_approved_run(args)
    thresholds={k:np.asarray(v) for k,v in original.load_json(run/"source_thresholds.json")["by_predicted_class"].items()}
    with np.load(run/"scores.npz",allow_pickle=False) as raw:
        arrays={name:raw[name] for name in raw.files}
    original.verify_arrays(ARCHIVE,arrays,roles)
    a,n_a=original.verify_a(run,arrays,thresholds)
    b,n_b=original.verify_b(run,arrays,thresholds,roles)
    original.compare_report(report,a,b)
    c,selection,material=verify_c(run,arrays,roles,order)
    effects=compare_c(report,c)
    bootstrap_witness(report,material)
    result={"status":"pass","plan_sha256":PLAN_HASH,"seal_sha256":seal_hash,
            "A_rows":n_a,"B_rows":n_b,"C_patch_masks":len(CONFIGS)*len(roles["target_test"]),
            "independent_fit_repeat":0,"independent_fit_budget":128,
            "independent_fit_selection":selection,"unique_labels_over_repeats":unions,
            "C_contrasts":effects,"semantic_review":"same-family provisional"}
    if simulation:
        result["simulation"]=verify_simulation(simulation,report)
    evidence=report/"v3_independent_audit.json"
    with evidence.open("w",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    receipt_lines=[
        "# Independent verification of the locked v3 run", "",
        f"Plan SHA-256 `{PLAN_HASH}`", "", f"Unified seal SHA-256 `{seal_hash}`", "",
        "| Check | Evidence reproduced in VS Code |", "|---|---|",
        f"| Source fit | All 40 epochs, independent source splits, first epoch attaining best selection accuracy. See [preseal verification](../preseal_audit.json). |",
        f"| Official source and external A labels, test IDs, source thresholds, masks | {n_a:,} patch predictions |",
        f"| B target-label allocation, calibration ranks, cutoffs and masks | 120 cutoff pairs and {n_b:,} patch predictions |",
        f"| C allocation, source atoms, final calibration cutoffs and candidate-score masks | 720 method/repeat/budget combinations and {result['C_patch_masks']:,} patch predictions |",
        "| C independent fit | All six 128-label methods at repeat 0. A separate knot-enumeration implementation reselected penalties in four folds and refit all thresholds from the original score archive. Absolute threshold tolerance 5e-8. |",
        "| C aggregate | All per-repeat measures and worst-group gaps independently reproduced from nine-bit prediction masks. Primary direction B128 minus C128 for gap, secondary C128 minus B256 for gap, C minus comparator for coverage/size. |",
        "| Bootstrap | Replayed the two retained patch-weight vectors for each contrast across both methods, all five groups and 30 repeats. Recomputed the joint radius from every saved draw and transformed group bands; checked percentile intervals. |",
    ]
    if simulation:
        receipt_lines.extend([
            "| S | Regenerated all 300 input seeds; reconstructed every finite-budget calibration correction and analytic overlapping-group coverage in 48,000 method rows. Recomputed four predeclared by-seed mechanism effects and Monte Carlo SEs. |",
        ])
    receipt_lines.extend(["","The 2,000-draw A/B intervals use the existing audited R entry. Independent A/B checks here reproduce the raw masks, labels and point contrasts. The two retained C bootstrap witnesses test the common-index calculation on actual draws; quantiles use all 10,000 stored draws per contrast.",
        "", "Official archive labels were the observed classification outcomes. The simulated outcomes follow the locked four-atom mechanism. The role manifests establish patch identity and exclude byte-identical cross-role patches. Patient and slide relationships cannot be reconstructed from these records. Bootstrap intervals describe patch variation conditional on the trained system and the label draws.",
        "", "Deterministic checks passed. Semantic review was performed in the same model family and remains provisional.", "",
        "[Machine-readable verification](v3_independent_audit.json) · [Per-repeat estimates](c_by_repeat.csv) · [C contrasts](c_effects.csv) · [Bootstrap diagnostics](c_band_diagnostics.csv)"])
    (report/"V3_INDEPENDENT_AUDIT.md").write_text("\n".join(receipt_lines)+"\n",encoding="utf-8")
    print("V3_INDEPENDENT_AUDIT_PASS",evidence)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("selftest","preseal","verify"))
    parser.add_argument("--run",type=Path,default=PROJECT/"extension/formal-v3-20261127")
    parser.add_argument("--report",type=Path)
    parser.add_argument("--simulation",type=Path)
    args=parser.parse_args()
    if args.stage == "selftest":
        handcheck()
        test_a,test_b=independent_fit(np.array([-.5,-.5,.5,.5]),np.array([0,0,1,1]),3,0.)
        same(test_a,-.5,"Tie on anchor resolved at smallest minimizer")
        same(test_b,[0,1,0],"Unobserved atom and minimum absolute offset")
        sample=np.random.default_rng(271110)
        ids=sample.integers(0,4,128)
        fit,chosen=independent_replay(sample.uniform(.1,.9,128),ids,np.array([.25,.35,.45,.55]))
        require(set(fit)==set(METHODS) and all(np.isfinite(x).all() for x in fit.values()),
                "Independent synthetic budget replay")
        print("V3_AUDIT_SYNTHETIC_REPLAY_OK",chosen)
    elif args.stage == "preseal":
        preseal(args.run)
    else:
        if args.report is None:
            parser.error("verify requires --report")
        verify_run(args.run,args.report,args.simulation)
