"""Run the preregistered S mechanism experiment. No PathMNIST inputs."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from v3_methods import CV_TOL, SOLVER, corrected_threshold, order90, penalty_label, rank90, select_fit


PLAN_HASH = "2d651c078f049e614eb17da0a419e219695d9d5856f6153d90ca3666ad2ef7f0"
SRC = np.array([.35,.45,.55,.65])
MIX = {"balanced": np.array([.25,.25,.25,.25]), "imbalanced": np.array([.40,.30,.25,.05])}
GROUPS = np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1],[0,0,0,1]])
FIELDS = ["composition","mechanism","eta","seed","budget","method","overall_coverage",
          *[f"G{i}" for i in range(1,5)], *[f"atom{i}_coverage" for i in range(1,5)],
          *[f"threshold{i}" for i in range(1,5)], "m","k","q","a","lambda",
          *[f"b{i}" for i in range(1,5)], *[f"adapt_n{i}" for i in range(1,5)]]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def scenarios():
    yield "common", 0., np.full(4,.04)
    for eta in (.04,.08,.12):
        for sign, name in ((1,"rare_positive"),(-1,"rare_negative")):
            d = np.full(4,.04)
            d[3] += sign*eta
            yield name, eta, d
        yield "multi", eta, .04 + eta*np.array([1.,.5,-.5,-1.])


def base_draws(seeds):
    uniforms, epsilon = [], []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed))
        uniforms.append(rng.uniform(0,1,256))
        epsilon.append(rng.uniform(-.18,.02,256))
    return np.array(uniforms), np.array(epsilon)


def simulated_rows(composition, mechanism, eta, delta, seeds, atoms, epsilon, budgets):
    mix = MIX[composition]
    groups = GROUPS * mix
    groups = groups / groups.sum(axis=1,keepdims=True)
    all_scores = SRC[atoms] + delta[atoms] + epsilon
    if not np.all((all_scores >= 0) & (all_scores <= 1)):
        raise ValueError("S score left [0,1].")
    for budget in budgets:
        half = budget//2
        aid = atoms[:,:half]
        residual = all_scores[:,:half] - SRC[aid]
        a, b, selected, _ = select_fit(residual, aid, 4)
        counts = np.stack([(aid == atom).sum(axis=1) for atom in range(4)],axis=1)
        final_c, q_c = corrected_threshold(all_scores[:,half:budget],atoms[:,half:budget],
                                            SRC,a,b)
        full_q = order90(all_scores[:,:budget]-SRC[atoms[:,:budget]])
        final_b = SRC[None,:]+full_q[:,None]
        for method, final, q in (("uniform",final_b,full_q),("penalized",final_c,q_c)):
            coverage = np.clip((final-SRC-delta+.18)/.20,0.,1.)
            overall = coverage @ mix
            group_coverage = coverage @ groups.T
            m = budget if method == "uniform" else half
            for i,seed in enumerate(seeds):
                if method == "uniform":
                    pars = [0., "", 0.,0.,0.,0., 0,0,0,0]
                else:
                    pars = [a[i],penalty_label(selected[i]), *b[i], *counts[i]]
                yield [composition,mechanism,eta,int(seed),budget,method,overall[i],
                       *group_coverage[i],*coverage[i],*final[i],m,rank90(m),q[i],*pars]


def locked_plan():
    project = Path(__file__).resolve().parents[1]
    approval = json.loads((project/"APPROVAL.json").read_text(encoding="utf-8-sig"))
    if (digest(project/"EXPERIMENT_PLAN.md") != PLAN_HASH
            or approval.get("plan_sha256") != PLAN_HASH
            or approval.get("confirmed_by_user") is not True):
        raise PermissionError("Formal S requires the approved v3 plan.")


def run_simulation(out, smoke=False):
    start = time.perf_counter()
    out = Path(out)
    if not smoke:
        locked_plan()
    out.mkdir(parents=True,exist_ok=True)
    chunks = out/"chunks"
    chunks.mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    contract = {"plan_sha256":PLAN_HASH,"method_sha256":digest(script.with_name("v3_methods.py")),
                "simulation_sha256":digest(script),"smoke":bool(smoke),"solver":SOLVER,
                "cv_tolerance":CV_TOL,"python":platform.python_version(),"numpy":np.__version__,
                "scipy":scipy.__version__,"generator":"PCG64","budgets":[32,64,128,256],
                "seeds":[271300,271302 if smoke else 271599],"ide":os.getenv("STAT_PROJECT_IDE")}
    config = out/"s_config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != contract:
        raise ValueError("Simulation directory already holds a different design, runtime, or implementation.")
    if not config.exists():
        dump(config,contract)
    seeds = np.arange(contract["seeds"][0],contract["seeds"][1]+1)
    uniforms,eps = base_draws(seeds)
    inputs = out/"s_draws.npz"
    if not inputs.exists():
        tmp = out/"s_draws.tmp.npz"
        np.savez_compressed(tmp,seeds=seeds,atom_uniform=uniforms,epsilon=eps)
        tmp.replace(inputs)
    with np.load(inputs,allow_pickle=False) as saved:
        for name,expected in (("seeds",seeds),("atom_uniform",uniforms),("epsilon",eps)):
            if not np.array_equal(saved[name],expected):
                raise ValueError(f"Retained {name} differs from seed regeneration.")
    files = []
    for comp,mix in MIX.items():
        atoms = np.searchsorted(np.cumsum(mix),uniforms,side="right")
        for mech,eta,shift in scenarios():
            if smoke and (mech,eta) not in (("common",0.),("rare_positive",.08),("rare_negative",.08)):
                continue
            name = f"{comp}-{mech}-{round(eta*100):02d}"
            chunk = chunks/(name+".csv.gz")
            receipt = chunks/(name+".json")
            if receipt.exists():
                info = json.loads(receipt.read_text(encoding="utf-8"))
                if (not chunk.exists() or digest(chunk) != info["sha256"]
                        or info["config_sha256"] != digest(config)
                        or info["rows"] != len(seeds)*len(contract["budgets"])*2):
                    raise ValueError(f"Simulation chunk verification failed: {name}")
            else:
                tmp = chunk.with_suffix(".tmp")
                with gzip.open(tmp,"wt",compresslevel=3,encoding="utf-8",newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    nrows = 0
                    for row in simulated_rows(comp,mech,eta,shift,seeds,atoms,eps,contract["budgets"]):
                        writer.writerow(row)
                        nrows += 1
                if nrows != len(seeds)*len(contract["budgets"])*2:
                    raise RuntimeError("Incomplete simulation chunk.")
                tmp.replace(chunk)
                dump(receipt,{"sha256":digest(chunk),"config_sha256":digest(config),"rows":nrows})
            files.append(chunk)
            print(f"S chunk complete: {name}", flush=True)
    final = out/"s_predictions.csv.gz"
    tmp = final.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf-8",newline="",compresslevel=4) as dst:
        writer = csv.writer(dst)
        writer.writerow(FIELDS)
        for chunk in files:
            with gzip.open(chunk,"rt",encoding="utf-8",newline="") as src:
                header = next(src)
                if header.strip().split(",") != FIELDS:
                    raise ValueError("Invalid simulation header.")
                shutil.copyfileobj(src,dst)
    tmp.replace(final)
    report = {"complete":True,"rows":len(files)*len(seeds)*len(contract["budgets"])*2,
              "scenario_count":len(files),"repeats":len(seeds),
              "elapsed_seconds_this_invocation":time.perf_counter()-start,
              "prediction_sha256":digest(final),"config_sha256":digest(config),"draws_sha256":digest(inputs)}
    dump(out/"s_complete.json",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    kwargs = vars(parser.parse_args())
    print(json.dumps(run_simulation(**kwargs),indent=2))
