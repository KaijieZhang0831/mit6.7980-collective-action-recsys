"""Short single-condition MS3 jobs with matched data/step budgets on A100 MIG."""
import argparse,fcntl,hashlib,json,os,time
from pathlib import Path
import numpy as np,torch,yaml
from ms2_run import get_world,make_train_config,eval_world,_json_default
from carec.intervention import select_collective
from carec.interactions import add_collective_events
from carec.recommenders.batched import BatchedTrainer,BatchedView,honest_budget
LABELS=("honest","start","random","end")
def atomic(path,data):
    t=path.with_suffix(path.suffix+".tmp")
    t.write_text(json.dumps(data,indent=2,default=_json_default));t.replace(path)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--position",choices=LABELS,required=True)
    ap.add_argument("--prepare-only",action="store_true")
    a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    cfg=yaml.safe_load(Path("configs/ms2_kuairec.yaml").read_text())
    params=json.loads(Path("results/ms2/kuairec/tuned.json").read_text())["sasrec"]
    params={k:v for k,v in params.items() if not k.startswith("_")}
    w=get_world("kuairec",cfg["datasets"]["kuairec"],0)
    members=select_collective(w.data,.05,"heavy",0)
    log=w.log if a.position=="honest" else add_collective_events(w.log,w.eval_users[members],w.target_item_log,3,0,a.position)
    assert log.n_events==w.log.n_events+(0 if a.position=="honest" else len(members)*3)
    assert np.array_equal(log.items[:w.log.n_events],w.log.items)
    tc=make_train_config(params,0);tc.extra["duty"]=.35
    budget=honest_budget("sasrec",w.log,tc.maxlen)
    meta=dict(position=a.position,target_seed=0,train_seed=0,target_log_id=w.target_item_log,
              alpha=.05,n_fake=3,composition="heavy",n_members=len(members),params=params,
              honest_budget=budget,batched_K=1,
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              note="Separate K=1 runs; do not mix these estimates with the K=4 pilot.")
    print(json.dumps(dict(stage="inputs_ready",**meta),default=_json_default),flush=True)
    if a.prepare_only:return
    assert torch.cuda.is_available(),"CUDA allocation required"
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.45,0)
    meta.update(job_id=os.getenv("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__,cuda=torch.version.cuda)
    out=Path("results/ms3/position_split_t0_s0");out.mkdir(parents=True,exist_ok=True)
    lock=(out/(a.position+".lock")).open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print("Already running",flush=True);return
    result_path=out/(a.position+".json")
    if result_path.exists():
        old=json.loads(result_path.read_text())
        assert old["meta"]["runner_sha256"]==meta["runner_sha256"]
        print("Already complete",flush=True);return
    trainer=BatchedTrainer("sasrec",tc,[log],budget)
    old_step=trainer._step_sasrec;counter=[0]
    def step():
        loss=old_step();counter[0]+=1
        if counter[0]==1 or counter[0]%500==0:
            print(json.dumps(dict(stage="optimizer_step_completed",step=counter[0],loss=loss.detach().cpu().tolist())),flush=True)
        return loss
    trainer._step_sasrec=step
    atomic(out/(a.position+"-started.json"),meta)
    print("TRAINING_START "+json.dumps(meta,default=_json_default),flush=True)
    trainer.fit()
    rep,util=eval_world(w,BatchedView(trainer,0),members if a.position!="honest" else np.array([],int),None,train_log=log)
    tmp=out/(a.position+".npz.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,utility=util,members=members,picky=w.data.picky_users,majority=w.data.maj_users)
    tmp.replace(out/(a.position+".npz"))
    atomic(result_path,dict(meta=meta,metrics=rep,history=trainer.history_,steps=trainer.steps_,
                            fit_seconds=trainer.fit_seconds_))
    print(json.dumps(dict(stage="complete",position=a.position,steps=trainer.steps_,fit_seconds=trainer.fit_seconds_,
                          target_top10=rep["tgt_top10_picky"],target_welfare=rep["norm_picky"])),flush=True)
    if all((out/(x+".json")).exists() for x in LABELS):
        baseline=np.load(out/"honest.npz")["utility"]
        rows=[]
        for label in LABELS:
            d=json.loads((out/(label+".json")).read_text())
            assert d["meta"]["runner_sha256"]==meta["runner_sha256"]
            z=np.load(out/(label+".npz"));u=z["utility"]
            non=np.setdiff1d(z["majority"],members)
            rows.append(dict(position=label,job_id=d["meta"]["job_id"],gpu=d["meta"]["gpu"],
                             target_top10=d["metrics"]["tgt_top10_picky"],
                             target_welfare=d["metrics"]["norm_picky"],sw_gain=float((u-baseline).sum()),
                             collective_welfare_change=float((u-baseline)[members].mean()),
                             noncollective_welfare_change=float((u-baseline)[non].mean())))
        atomic(out/"complete.json",dict(protocol="K=1 all conditions, same fixed update budget",results=rows))
        print("ALL_CONDITIONS_COMPLETE "+json.dumps(rows),flush=True)
if __name__=="__main__":main()
