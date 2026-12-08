"""Native VS Code entry. Stage new fits and validate archived sets without changing v3."""
import csv, gzip, hashlib, json, os, sys, time, platform
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parent
OLD = ROOT / "extension/formal-v3-20261127"
sys.path.insert(0,str(ROOT/"extension"))
from v3_methods import fit_budget, method_selftest
from prepare_design import file_sha256
from datetime import datetime, timezone

def main():
    assert os.environ.get("STAT_PROJECT_IDE")=="VS Code debugpy"
    plan=file_sha256(D/"PLAN.md")
    assert plan=="63a8f2d27ef45c4b379cab00e9f67c41fbb813989d94833646a10c7a733e3897"
    seal=json.loads((OLD/"SEALED.json").read_text())
    assert file_sha256(OLD/"SEALED.json")==json.loads((OLD/"UNBLINDED.json").read_text())["seal_sha256"]
    for name in ("scores.npz","c_masks.csv.gz","c_fits.jsonl","c_config.json","c_test.csv"):
        assert file_sha256(OLD/name)==seal["files"][name]
    assert file_sha256(ROOT/"extension/v3_methods.py")==seal["code"]["extension/v3_methods.py"]
    fixture=method_selftest()
    t=time.monotonic()
    cfg=json.loads((OLD/"c_config.json").read_text())
    refs=list(csv.DictReader((OLD/"c_test.csv").open()))
    test=np.array([int(x["record_id"].split(":")[1]) for x in refs])
    with np.load(OLD/"scores.npz") as raw:
        scores=raw["target_scores"]; y=raw["target_labels"]
    ix=np.arange(len(y)); pred=scores.argmin(1)
    assert len(y)==7180 and len(set(test))==5744
    assert np.array_equal(y[test],[int(x["true_label"]) for x in refs])
    assert np.array_equal(pred[test],[int(x["pred_label"]) for x in refs])
    atom=np.array(cfg["atom_by_class"])[pred]; source=np.array(cfg["source_by_atom"])
    true=scores[ix,y]; reserve=np.setdiff1d(ix,test)
    fits={(a["repeat"],a["method"]):a["thresholds"] for a in map(json.loads,(OLD/"c_fits.jsonl").open()) if a["budget"]==128}
    methods={"local_split_cp":"local","source_plus_correction":"uniform","penalized":"penalized"}
    counts=[]
    with gzip.open(OLD/"c_masks.csv.gz","rt",newline="") as g:
        rows=csv.reader(g); assert next(rows)[3:]==[r["record_id"] for r in refs]
        for rid,b,m,*fields in rows:
            if int(b)!=128 or m not in methods: continue
            cut=np.array(fits[int(rid),m])[atom[test]]
            inside=scores[test]<=cut[:,None]
            assert np.array_equal(inside @ (1<<np.arange(9)),np.array(fields,int))
            single=inside.sum(1)==1
            assert np.all(inside[single,pred[test][single]])
            counts.append((int(rid),m,int(single.sum()),int(np.sum(single & (pred[test]!=y[test])))))
    assert len(counts)==len(set((a,b) for a,b,*_ in counts))==90
    def writer(path,header,rows):
        with (D/path).open("w",newline="") as f:
            w=csv.writer(f); w.writerow(header); w.writerows(rows)
    writer("mask_witness.csv",["draw","method","accepted","wrong_accepted"],counts)
    writer("patches.csv",["id","label","pred","atom","true_score","min_score","test"],
        zip(ix,y,pred,atom,true,scores.min(1),np.isin(ix,test).astype(int)))
    with (D/"refit_thresholds.csv").open("w",newline="") as f,(D/"label_ledger.csv").open("w",newline="") as g:
        out=csv.writer(f); ledger=csv.writer(g)
        out.writerow(["seed","method",*[f"a{i}" for i in range(7)]])
        ledger.writerow(["seed","rank","id"])
        for seed in range(610001,610501):
            prefix=np.random.default_rng(seed).permutation(reserve)[:128]
            assert len(set(prefix))==128
            cut,_=fit_budget(true[prefix],atom[prefix],source)
            ledger.writerows((seed,j+1,i) for j,i in enumerate(prefix))
            for m,key in methods.items():out.writerow([seed,m,*cut[key]])
            if seed%100==0: print("paired label draws completed:",seed-610000,flush=True)
    paths=["mask_witness.csv","patches.csv","refit_thresholds.csv","label_ledger.csv","prepare.py"]
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),v3seal=file_sha256(OLD/"SEALED.json"),
        plan_sha256=plan,ide=os.environ["STAT_PROJECT_IDE"],python=sys.version,numpy=np.__version__,
        fixture=fixture,verified_old_masks=len(test)*len(counts),seconds=time.monotonic()-t,
        files={p:file_sha256(D/p) for p in paths})
    (D/"PYTHON_COMPLETE.json").write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":
    from contextlib import redirect_stdout,redirect_stderr
    import traceback
    with (D/"VS_CODE.log").open("a",buffering=1) as log, redirect_stdout(log),redirect_stderr(log):
        print(datetime.now(timezone.utc),"starting")
        try: main();print("PASS")
        except BaseException: traceback.print_exc();raise

