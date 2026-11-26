"""Held-out quality checks using the exact fixed-budget MS3 model fitting path."""
import argparse, dataclasses, gc, json, os, time
from pathlib import Path
import numpy as np,torch
from carec.interactions import last_split
from carec.evaluation import recall_ndcg
from ms3_suite import world_and_params,fit_model,atomic_json,source_hash,ROOT
os.chdir(ROOT)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","2")))
assert torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(.8)
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);a=p.parse_args()
out=ROOT/"results/ms3/quality_v1";out.mkdir(parents=True,exist_ok=True)
for model in ["sasrec","mf","twotower","lightgcn"]:
    dest=out/f"{model}_s{a.seed}.json"
    if dest.exists():continue
    task=dict(dataset="kuairec",model=model,target_seed=0,train_seed=a.seed,
              id=f"quality_{model}_s{a.seed}",alpha=0.0,condition="honest")
    w,params=world_and_params(task)
    tr,te=last_split(w.log)
    tw=dataclasses.replace(w,log=tr)
    m,state,training=fit_model(tw,task,tr,params)
    metrics=recall_ndcg(np.asarray(m.scores()),tr.counts(),te,20)
    from ms2_run import PopModel
    pop=PopModel().fit(tr)
    reference=recall_ndcg(pop.scores(),tr.counts(),te,20)
    report=dict(model=model,train_seed=a.seed,params=params,metrics=metrics,
                popularity=reference,training=training,source_hash=source_hash(),
                gpu=torch.cuda.get_device_name(0),job_id=os.environ.get("SLURM_JOB_ID"),
                protocol="temporal leave-last-out, full-item ranking, seen excluded; MS3 fixed budget",
                completed_at=time.time())
    atomic_json(dest,report);print(json.dumps(report),flush=True)
    del m,state,tw;gc.collect();torch.cuda.empty_cache()
