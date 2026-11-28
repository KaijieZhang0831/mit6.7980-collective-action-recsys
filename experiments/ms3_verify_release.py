"""Verify the immutable MS3 handoff. Default checks need only Python stdlib.

--deep additionally needs numpy, per-user NPZ files and retained checkpoints.
No training, no writes to existing experiment results.
"""
import argparse,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results/ms3/full_v1"

def source_hash():
    paths=[ROOT/"experiments/ms3_suite.py",ROOT/"experiments/ms2_run.py"]
    paths+=sorted((ROOT/"src/carec").rglob("*.py"))
    h=hashlib.sha256()
    for p in paths:h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    for p in [ROOT/"results/ms2/kuairec/tuned.json",ROOT/"results/ms2/syn_niche/tuned.json"]:h.update(p.read_bytes())
    return h.hexdigest()

def verify(deep=False,require_models=False):
    manifest=json.loads((R/"manifest.json").read_text())
    tasks=manifest["tasks"];assert len(tasks)==615
    assert len({t["id"] for t in tasks})==615
    digest=source_hash();assert digest==manifest["source_hash"]
    counts=Counter();groups=defaultdict(set);records={}
    for t in tasks:
        p=R/"runs"/(t["id"]+".json")
        d=json.loads(p.read_text());assert d["task"]==t
        assert d["source_hash"]==digest
        assert d["training"]["config"]["seed"]==t["train_seed"]
        assert len(d["training"]["history"])==d["params"]["epochs"]
        assert d["training"]["steps"]>0
        for key in ["sw_all","norm_all","norm_picky","tgt_top10_picky"]:
            assert math.isfinite(d["primary"][key]),(t["id"],key)
        groups[(t["dataset"],t["model"],t["target_seed"],t["train_seed"])].add(d["training"]["steps"])
        counts[t["dataset"]+"/"+t["model"]]+=1;records[t["id"]]=d
        if t["condition"]!="honest":
            nmajority=1411-d["target_group_size"] if t["dataset"]=="kuairec" else 2000
            members=round(t["alpha"]*nmajority)
            per_member=3 if t["condition"].startswith("position_") else 6
            assert d["intervention"]["event_budget"]==members*per_member
            assert d["intervention"]["intervention_seed"]==t["target_seed"]
        if require_models:assert (R/"models"/(t["id"]+".pt")).stat().st_size>0
    assert all(len(x)==1 for x in groups.values()),"Unequal training budgets"
    for t in tasks:
        if t["condition"]=="honest":continue
        bid=f'{t["dataset"]}_{t["model"]}_t{t["target_seed"]}_s{t["train_seed"]}_a0_honest'
        d=records[t["id"]];b=records[bid]
        assert math.isclose(d["primary"]["sw_gain"],d["primary"]["sw_all"]-b["primary"]["sw_all"],abs_tol=1e-7)
        if deep:
            import numpy as np
            with np.load(R/"runs"/(t["id"]+".npz")) as z:
                u=z["utility"];members=z["members"];picky=z["picky_users"]
                assert np.isfinite(u).all()
                assert len(np.intersect1d(members,picky))==0
                assert len(members)==round(t["alpha"]*(1411-len(picky) if t["dataset"]=="kuairec" else 2000))
                assert np.all(z["top"]>=0)
            with np.load(R/"runs"/(bid+".npz")) as z:bu=z["utility"]
            assert np.isclose(u.sum(),d["primary"]["sw_all"],atol=1e-7)
            assert np.isclose(u.sum()-bu.sum(),d["primary"]["sw_gain"],atol=1e-7)
            assert int((u<bu-1e-9).sum())==d["primary"]["n_worse"]
            assert int((u>bu+1e-9).sum())==d["primary"]["n_better"]
    s=json.loads((R/"summary.json").read_text())
    assert s["complete"] and s["completed"]==615 and not s["missing"]
    assert len(s["summary"])==108 and all(c["n_seeds"]==5 for c in s["summary"])
    quality=ROOT/"results/ms3/quality_v1"
    for model in ["sasrec","mf","twotower","lightgcn"]:
        for seed in range(5):
            d=json.loads((quality/f"{model}_s{seed}.json").read_text())
            assert d["source_hash"]==digest and d["train_seed"]==seed
            assert all(math.isfinite(d["metrics"][k]) and 0<=d["metrics"][k]<=1
                       for k in ["recall@20","ndcg@20"])
    report=dict(passed=True,completed=615,quality_checks=20,counts=dict(counts),
                source_hash=digest,deep=deep,retained_models_checked=require_models)
    print(json.dumps(report,indent=2))
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--deep",action="store_true")
    p.add_argument("--require-models",action="store_true")
    a=p.parse_args();verify(a.deep,a.require_models)
