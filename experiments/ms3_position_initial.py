"""First MS3 position comparison, reusing MS2 training/evaluation unchanged."""
from __future__ import annotations
import argparse, dataclasses, fcntl, hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np
import yaml
from ms2_run import get_world, eval_world, make_train_config, _json_default
from carec.interactions import add_collective_events
from carec.intervention import select_collective
from carec.recommenders.batched import BatchedTrainer, BatchedView, honest_budget

def atomic_json(path, value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,default=_json_default))
    temp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=76)
    p.add_argument("--target-seed",type=int,default=0)
    p.add_argument("--train-seed",type=int,default=0)
    p.add_argument("--alpha",type=float,default=.05)
    p.add_argument("--n-fake",type=int,default=3)
    p.add_argument("--composition",default="heavy")
    p.add_argument("--out",default="results/ms3/position_initial_t0_s0")
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    assert args.epochs>0 and 0<args.alpha<=1 and args.n_fake>0
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    config=yaml.safe_load((root/"configs/ms2_kuairec.yaml").read_text())
    params=json.loads((root/"results/ms2/kuairec/tuned.json").read_text())["sasrec"]
    params={k:v for k,v in params.items() if not k.startswith("_")}
    params.update(epochs=args.epochs)
    world=get_world("kuairec",config["datasets"]["kuairec"],args.target_seed)
    members=select_collective(world.data,args.alpha,args.composition,args.train_seed)
    labels=["honest","start","random","end"]
    logs=[world.log]+[add_collective_events(world.log,world.eval_users[members],
           world.target_item_log,args.n_fake,args.train_seed,pos) for pos in labels[1:]]
    for log in logs[1:]:
        assert log.n_events==world.log.n_events+len(members)*args.n_fake
        assert np.array_equal(log.items[:world.log.n_events],world.log.items)
    assert all((logs[1].counts()!=log.counts()).nnz==0 for log in logs[2:])
    cfg=make_train_config(params,args.train_seed)
    cfg.extra["duty"]=.35
    meta=dict(model="sasrec",dataset="kuairec",target_seed=args.target_seed,
              train_seed=args.train_seed,alpha=args.alpha,n_fake=args.n_fake,
              composition=args.composition,n_members=len(members),params=params,
              target=world.info["target"],target_group_size=len(world.data.picky_users),
              positions=labels,honest_training_budget=honest_budget("sasrec",world.log,cfg.maxlen),
              source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              group_note="Initial single-target, single-training-seed comparison; not final five-seed evidence.")
    print(json.dumps(dict(stage="inputs_ready",**meta),default=_json_default),flush=True)
    if args.prepare_only:return
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","2")))
    assert torch.cuda.is_available(),"CUDA required: refusing CPU training"
    torch.cuda.set_per_process_memory_fraction(.45,0)
    check=torch.randn(128,128,device="cuda")
    assert torch.isfinite(check@check.T).all()
    meta.update(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                job_id=os.environ.get("SLURM_JOB_ID"),partition=os.environ.get("SLURM_JOB_PARTITION"))
    out=root/args.out;out.mkdir(parents=True,exist_ok=True)
    run_lock=(out/".run.lock").open("a")
    try:
        fcntl.flock(run_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another allocation is already running this group; exiting without duplicate training.",flush=True)
        return
    done=out/"complete.json"
    if done.exists():
        old=json.loads(done.read_text())
        assert old["meta"]["runner_sha256"]==meta["runner_sha256"]
        assert old["meta"]["params"]==meta["params"]
        print("Already complete; requeue did not repeat training.",flush=True);return
    atomic_json(out/"started.json",dict(meta=meta,started_at=time.time()))
    trainer=BatchedTrainer("sasrec",cfg,logs,meta["honest_training_budget"])
    step=trainer._step_sasrec
    counter=[0]
    started=time.time()
    def progress_step():
        loss=step()
        counter[0]+=1
        if counter[0]==1 or counter[0]%100==0:
            print(json.dumps(dict(stage="optimizer_step_completed",step=counter[0],
                                 loss=loss.detach().cpu().tolist(),seconds=round(time.time()-started,2))),flush=True)
        return loss
    trainer._step_sasrec=progress_step
    print("TRAINING_START "+json.dumps(meta,default=_json_default),flush=True)
    trainer.fit()
    print("TRAINING_FINISHED",flush=True)
    baseline_rep,baseline_util=eval_world(world,BatchedView(trainer,0),np.array([],int),None,train_log=logs[0])
    results=[dict(position="honest",**baseline_rep)]
    for idx,pos in enumerate(labels[1:],1):
        rep,_=eval_world(world,BatchedView(trainer,idx),members,baseline_util,train_log=logs[idx])
        results.append(dict(position=pos,**rep))
    report=dict(meta=meta,results=results,history=trainer.history_,steps=trainer.steps_,
                fit_seconds=trainer.fit_seconds_,completed_at=time.time())
    checkpoint=out/"model_state.pt.tmp"
    torch.save(dict(state=trainer._state(),config=dataclasses.asdict(cfg),labels=labels,meta=meta),checkpoint)
    checkpoint.replace(out/"model_state.pt")
    atomic_json(done,report)
    for result in results:
        print(json.dumps(dict(stage="result",**result),default=_json_default),flush=True)

if __name__=="__main__":main()
