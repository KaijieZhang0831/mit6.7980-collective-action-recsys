"""Summarize complete paired MS3 runs. Missing fits remain explicit."""
import json,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
from ms3_suite import ROOT,OUT,manifest,atomic_json,world_and_params,target_sets
from functools import lru_cache

@lru_cache(maxsize=6)
def companion_groups(target_seed):
    w,_=world_and_params(dict(dataset="kuairec",model="sasrec",target_seed=target_seed))
    sets,_=target_sets(w)
    R=w.data.R
    thr=np.quantile(R,.99,axis=1)
    uidx=np.full(w.log.n_users,-1,int);uidx[w.eval_users]=np.arange(len(w.eval_users))
    iidx=np.full(w.log.n_items,-1,int);iidx[w.eval_items]=np.arange(len(w.eval_items))
    keep=(uidx[w.log.users]>=0)&(iidx[w.log.items]>=0)
    seen=np.zeros(R.shape,bool);seen[uidx[w.log.users[keep]],iidx[w.log.items[keep]]]=True
    return {name:(np.flatnonzero(((R[:,idx]>=thr[:,None])&(R[:,idx]>0)&~seen[:,idx]).any(1)),np.array(idx))
            for name,idx in sets.items() if name!="single"}

os.chdir(ROOT)
rows=[];missing=[]
for task in manifest():
    path=OUT/"runs"/(task["id"]+".json")
    if not path.exists():missing.append(task["id"]);continue
    rec=json.loads(path.read_text())
    if task["condition"]=="honest":continue
    btask=dict(task,alpha=0.0,condition="honest")
    from ms3_suite import base_id
    base=json.loads((OUT/"runs"/(base_id(task)+".json")).read_text())
    p,b=rec["primary"],base["primary"]
    row={**task,"target_exposure_gain":p["tgt_top10_picky"]-b["tgt_top10_picky"],
         "target_welfare_gain":p["norm_picky"]-b["norm_picky"],
         "total_welfare_gain":p["sw_gain"],"mean_welfare_gain":p["norm_all"]-b["norm_all"],
         "participant_welfare_gain":p.get("norm_collective",float("nan"))-p.get("h_norm_collective",float("nan")),
         "nonparticipant_welfare_gain":p.get("norm_majority_noncollective",float("nan"))-p.get("h_norm_majority_noncollective",float("nan")),
         "n_worse":p["n_worse"],"pareto":p["n_worse"]==0 and p["n_better"]>0}
    if task["dataset"]=="kuairec":
        with np.load(OUT/"runs"/(task["id"]+".npz")) as z:
            utility=z["utility"];top=z["top"]
        with np.load(OUT/"runs"/(base_id(task)+".npz")) as z:
            honest_utility=z["utility"];honest_top=z["top"]
        for name,(g,items) in companion_groups(task["target_seed"]).items():
            row[name+"_group_welfare_gain"]=float((utility[g]-honest_utility[g]).mean()) if len(g) else float("nan")
            current=np.isin(top[g],items).any(1)
            previous=np.isin(honest_top[g],items).any(1)
            row[name+"_set_exposure_gain"]=float(current.mean()-previous.mean()) if len(g) else float("nan")
    rows.append(row)
groups=defaultdict(list)
for r in rows:groups[(r["dataset"],r["model"],r["target_seed"],r["alpha"],r["condition"])].append(r)
metrics=["target_exposure_gain","target_welfare_gain","total_welfare_gain","mean_welfare_gain",
         "participant_welfare_gain","nonparticipant_welfare_gain",
         "related3_group_welfare_gain","related3_set_exposure_gain",
         "matched3_group_welfare_gain","matched3_set_exposure_gain"]
summary=[]
for key,rs in sorted(groups.items()):
    ds,model,target,alpha,cond=key
    s=dict(dataset=ds,model=model,target_seed=target,alpha=alpha,condition=cond,
           n_seeds=len(rs),pareto_successes=sum(x["pareto"] for x in rs))
    for metric in metrics:
        x=np.array([r.get(metric,float("nan")) for r in rs],float);x=x[np.isfinite(x)]
        mean=float(x.mean()) if len(x) else None
        hw=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
        s[metric]=dict(mean=mean,ci95=[mean-hw,mean+hw] if hw is not None else None)
    summary.append(s)
# Contrasts use the same five seeds, not independent between-condition intervals.
contrast_groups=defaultdict(dict)
for r in rows:contrast_groups[(r["dataset"],r["model"],r["target_seed"],r["train_seed"],r["alpha"])][r["condition"]]=r
contrasts=defaultdict(list)
for key,arms in contrast_groups.items():
    for left,right in [("position_end","position_random"),("position_start","position_random"),
                       ("multi_related3","multi_single"),("multi_matched3","multi_single"),
                       ("multi_related3","multi_matched3")]:
        if left in arms and right in arms:
            for metric in metrics:
                contrasts[(key[0],key[1],key[2],key[4],left+"-vs-"+right,metric)].append(
                    arms[left].get(metric,float("nan"))-arms[right].get(metric,float("nan")))
cs=[]
for key,values in sorted(contrasts.items()):
    x=np.array(values);x=x[np.isfinite(x)]
    mean=float(x.mean()) if len(x) else None
    hw=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
    cs.append(dict(dataset=key[0],model=key[1],target_seed=key[2],alpha=key[3],
                   contrast=key[4],metric=key[5],n_seeds=len(x),mean=mean,
                   ci95=[mean-hw,mean+hw] if hw is not None else None))
# Descriptive between-seed variation in honest fits; pairs are not independent samples.
noise=[]
from itertools import combinations
honest_groups=defaultdict(list)
for task in manifest():
    if task["condition"]=="honest" and (OUT/"runs"/(task["id"]+".npz")).exists():
        honest_groups[(task["dataset"],task["model"],task["target_seed"])].append(task)
for key,tasks in sorted(honest_groups.items()):
    pairs=[]
    for left,right in combinations(tasks,2):
        with np.load(OUT/"runs"/(left["id"]+".npz")) as z:
            lu=z["utility"];picky=z["picky_users"]
        with np.load(OUT/"runs"/(right["id"]+".npz")) as z:ru=z["utility"]
        pairs.append(dict(seed_left=left["train_seed"],seed_right=right["train_seed"],
                          mean_abs_individual_welfare=float(np.abs(lu-ru).mean()),
                          abs_total_welfare_difference=float(abs(lu.sum()-ru.sum())),
                          abs_target_group_mean_difference=float(abs(lu[picky].mean()-ru[picky].mean()))))
    noise.append(dict(dataset=key[0],model=key[1],target_seed=key[2],n_seeds=len(tasks),pairs=pairs,
                      note="Descriptive dependent seed pairs, not ten independent replicates."))
report=dict(honest_training_variation=noise,expected=len(manifest()),completed=len(manifest())-len(missing),missing=missing,
            complete=not missing,individual_rows=rows,summary=summary,paired_contrasts=cs,
            caution="Five training seeds per fixed target; target generalization is not established by these CIs.")
atomic_json(OUT/"summary.json",report)
lines=["# MS3 results",f"Completed {report['completed']}/{report['expected']} fits.",
       "Fixed honest candidate mask is primary. Paired 95% Student-t intervals use training seeds within each target.",
       "An incomplete sweep is not a final result.",""]
for s in summary:
    if s["n_seeds"]<5:continue
    lines.append(f"- {s['dataset']} {s['model']} target {s['target_seed']} alpha {s['alpha']} {s['condition']}: "
                 f"target exposure gain {s['target_exposure_gain']}; target welfare gain {s['target_welfare_gain']}; "
                 f"participant change {s['participant_welfare_gain']}; Pareto {s['pareto_successes']}/5.")
(OUT/"summary.md").write_text("\n".join(lines)+"\n")
print(json.dumps({"expected":report["expected"],"completed":report["completed"],"complete":report["complete"]}))
