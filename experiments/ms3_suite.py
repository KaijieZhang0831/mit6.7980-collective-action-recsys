"""MS3 paired experiments: position and fixed-total-budget multi-item uprating.

Results use fixed honest candidate masks as primary welfare; inherited run-specific
seen masks are secondary. Each condition is K=1 with the same initialization and
training RNG seed, so config count/order cannot change the negative-sampling RNG.
"""
from __future__ import annotations
import argparse, dataclasses, fcntl, gc, hashlib, json, math, os, random, subprocess, time, traceback
from pathlib import Path
import numpy as np
import yaml
from ms2_run import get_world, make_train_config, eval_world, _json_default
from carec.interactions import add_collective_events
from carec.intervention import select_collective
from carec.recommenders.batched import BatchedTrainer, BatchedView, honest_budget, _Sampler

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ms3/full_v1"
VERSION="ms3-paired-v1"

def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=_json_default))
    tmp.replace(path)

def source_hash():
    paths=[Path(__file__),ROOT/"experiments/ms2_run.py"]
    paths+=sorted((ROOT/"src/carec").rglob("*.py"))
    h=hashlib.sha256()
    for p in paths:
        h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    for p in [ROOT/"results/ms2/kuairec/tuned.json",ROOT/"results/ms2/syn_niche/tuned.json"]:
        h.update(p.read_bytes())
    return h.hexdigest()

def manifest():
    tasks=[]
    for ds,models in [("kuairec",["sasrec","mf","twotower","lightgcn"]),("syn_niche",["sasrec"])]:
        for seed in range(5):
            for target in range(3):
                base=dict(dataset=ds,model=models[0],target_seed=target,train_seed=seed)
                for model in models:
                    b={**base,"model":model}
                    tasks.append({**b,"alpha":0.0,"condition":"honest"})
                    for alpha in [.01,.05]:
                        if model=="sasrec":
                            for pos in ["start","random","end"]:
                                tasks.append({**b,"alpha":alpha,"condition":"position_"+pos})
                        if ds=="kuairec":
                            for arm in ["single","related3","matched3"]:
                                tasks.append({**b,"alpha":alpha,"condition":"multi_"+arm})
    for t in tasks:
        t["id"]=f'{t["dataset"]}_{t["model"]}_t{t["target_seed"]}_s{t["train_seed"]}_a{t["alpha"]:g}_{t["condition"]}'
    # Fast first; final summary only accepts the full manifest.
    tasks.sort(key=lambda t:({"sasrec":0,"mf":1,"twotower":2,"lightgcn":3}[t["model"]],
                             t["dataset"]!="kuairec",t["train_seed"],t["target_seed"],
                             t["condition"]!="honest",t["alpha"],t["condition"]))
    return tasks

def base_id(t):
    b={**t,"alpha":0.0,"condition":"honest"}
    return f'{b["dataset"]}_{b["model"]}_t{b["target_seed"]}_s{b["train_seed"]}_a0_honest'

def world_and_params(t):
    cfgfile="ms2_kuairec.yaml" if t["dataset"]=="kuairec" else "ms2_synthetic.yaml"
    cfg=yaml.safe_load((ROOT/"configs"/cfgfile).read_text())["datasets"][t["dataset"]]
    w=get_world(t["dataset"],cfg,t["target_seed"])
    params=json.loads((ROOT/f'results/ms2/{t["dataset"]}/tuned.json').read_text())[t["model"]]
    return w,{k:v for k,v in params.items() if not k.startswith("_")}

def target_sets(w):
    """Category relatedness only; companions matched in honest training popularity.
    Selection does not consult held-out preferences. Includes the original target.
    """
    main=int(w.data.target_item)
    pop=np.bincount(w.log.items,minlength=w.log.n_items)[w.eval_items]
    feats=[set(w.item_feats[int(i)]) for i in w.eval_items]
    f=feats[main]
    sim=np.array([len(f&x)/max(1,len(f|x)) for x in feats])
    dist=np.abs(np.log1p(pop)-np.log1p(pop[main]))
    eligible=[i for i in range(len(feats)) if i!=main and sim[i]>0]
    related=sorted(eligible,key=lambda i:(-sim[i],dist[i],i))[:2]
    assert len(related)==2,"Not enough category-related candidate items"
    used={main,*related}
    matched=[]
    for rel in related:
        pool=[i for i in range(len(feats)) if i not in used and sim[i]==0]
        assert pool,"No category-disjoint popularity control"
        pick=min(pool,key=lambda i:(abs(np.log1p(pop[i])-np.log1p(pop[rel])),i))
        matched.append(pick);used.add(pick)
    return {"single":[main],"related3":[main,*related],"matched3":[main,*matched]},{
        "selection":"category Jaccard, honest training popularity; no held-out preferences",
        "main_eval_index":main,
        "items":[{"eval_index":int(i),"log_index":int(w.eval_items[i]),"pop":int(pop[i]),
                  "categories":sorted(feats[i]),"jaccard":float(sim[i])}
                 for i in [main,*related,*matched]]}

def make_condition(w,t):
    if t["condition"]=="honest":
        return w.log,np.array([],int),[int(w.data.target_item)],{"event_budget":0}
    intervention_seed=t["target_seed"]
    members=select_collective(w.data,t["alpha"],"heavy",intervention_seed)
    assert not np.intersect1d(members,w.data.picky_users).size
    if t["condition"].startswith("position_"):
        pos=t["condition"].split("_",1)[1]
        targets=[int(w.data.target_item)];peritem=3;total=3;extra={}
    else:
        sets,extra=target_sets(w)
        arm=t["condition"].split("_",1)[1]
        targets=sets[arm];peritem=6//len(targets);total=6;pos="random"
    lg=add_collective_events(w.log,w.eval_users[members],w.eval_items[targets],
                             peritem,intervention_seed,pos)
    n=w.log.n_events
    assert lg.n_events-n==len(members)*total
    assert np.array_equal(lg.users[:n],w.log.users)
    assert np.array_equal(lg.items[:n],w.log.items)
    assert np.array_equal(lg.times[:n],w.log.times)
    assert np.all(lg.is_fake[n:])
    assert np.all(np.bincount(lg.users[n:],minlength=lg.n_users)[w.eval_users[members]]==total)
    return lg,members,targets,dict(extra,intervention_seed=intervention_seed,position=pos,n_fake_per_item=peritem,
                     total_per_member=total,event_budget=lg.n_events-n,
                     target_eval_indices=targets,target_log_indices=w.eval_items[targets].tolist())

def exposure(w,S,lg,targets):
    """Exposure with the same honest seen mask used in primary welfare."""
    scores=S[np.ix_(w.eval_users,w.eval_items)].copy()
    us={int(u):j for j,u in enumerate(w.eval_users)}
    it={int(i):j for j,i in enumerate(w.eval_items)}
    sel=np.isin(lg.users,w.eval_users)&np.isin(lg.items,w.eval_items)
    ru=np.array([us[int(u)] for u in lg.users[sel]],int)
    ci=np.array([it[int(i)] for i in lg.items[sel]],int)
    scores[ru,ci]=-np.inf
    k=w.welfare_topk or 10
    import torch
    top=torch.topk(torch.as_tensor(scores),k,dim=1).indices.numpy()
    R=w.data.R
    thr=np.quantile(R,.99,axis=1)
    seen=np.zeros(R.shape,bool);seen[ru,ci]=True
    groups=[]
    report=[]
    for target in targets:
        g=np.flatnonzero((R[:,target]>=thr)&(R[:,target]>0)&~seen[:,target])
        groups.append(g)
        has=(top==target).any(1)
        report.append(dict(item=int(target),group_size=len(g),
                           group_exposure=float(has[g].mean()) if len(g) else None,
                           all_exposure=float(has.mean())))
    union=np.unique(np.concatenate(groups)) if groups else np.array([],int)
    anyhit=np.isin(top,targets).any(1)
    return dict(per_target=report,union_group_size=len(union),
                union_group_any_exposure=float(anyhit[union].mean()) if len(union) else None,
                macro_target_exposure=float(np.mean([x["group_exposure"] for x in report
                    if x["group_exposure"] is not None])) if len(union) else None),top

def fit_model(w,t,lg,params):
    import torch
    cfg=make_train_config(params,t["train_seed"]);cfg.extra["duty"]=.35
    if t["model"]!="twotower":
        tr=BatchedTrainer(t["model"],cfg,[lg],honest_budget(t["model"],w.log,cfg.maxlen))
        orig=getattr(tr,"_step_"+t["model"]);counter=[0]
        def step():
            loss=orig();counter[0]+=1
            if counter[0]==1 or counter[0]%1000==0:
                print(json.dumps({"stage":"step","id":t["id"],"step":counter[0],
                                  "loss":loss.cpu().tolist()}),flush=True)
            return loss
        setattr(tr,"_step_"+t["model"],step);tr.fit()
        return BatchedView(tr,0),tr._state(),dict(steps=tr.steps_,fit_seconds=tr.fit_seconds_,
                            history=tr.history_,config=dataclasses.asdict(cfg))
    from carec.recommenders.neural import TwoTower
    import torch.nn.functional as F
    class FixedBudgetTwoTower(TwoTower):
        def _epoch(self,rng):
            if not hasattr(self,"sampler"):
                self.sampler=_Sampler(self.log.n_events,cfg.batch_size,cfg.seed)
            losses=[]
            for _ in range(math.ceil(w.log.n_events/cfg.batch_size)):
                ts=time.time();idx=self.sampler.next()
                u=torch.as_tensor(self.log.users[idx],device=self.dev)
                i=torch.as_tensor(self.log.items[idx],device=self.dev)
                uv=self._user_vec(u,self._hist_sum(),exclude_items=i)
                iv=self._item_vec(i)
                logits=uv@iv.T/cfg.temperature
                if cfg.logq:logits=logits-self.logq[i].unsqueeze(0)
                same=(i[:,None]==i[None,:])&~torch.eye(len(i),dtype=torch.bool,device=self.dev)
                loss=F.cross_entropy(logits.masked_fill(same,-1e9),torch.arange(len(i),device=self.dev))
                self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step()
                torch.cuda.synchronize();time.sleep((time.time()-ts)*.35)
                losses.append(float(loss.detach()))
            print(json.dumps({"stage":"twotower_epoch","id":t["id"],"loss":np.mean(losses)}),flush=True)
            return np.mean(losses)
    tr=FixedBudgetTwoTower(cfg,w.item_feats,w.n_item_feats).fit(lg)
    return tr,tr.state_dict(),dict(steps=cfg.epochs*math.ceil(w.log.n_events/cfg.batch_size),
                                  fit_seconds=tr.fit_seconds_,history=tr.history_,
                                  config=dataclasses.asdict(cfg))

def run_task(t,epoch_override=None):
    import torch
    path=OUT/"runs"/(t["id"]+".json");cache=OUT/"runs"/(t["id"]+".npz")
    basepath=OUT/"runs"/(base_id(t)+".npz")
    w,params=world_and_params(t)
    if epoch_override:params["epochs"]=epoch_override
    lg,members,targets,intervention=make_condition(w,t)
    base_util=None
    if t["condition"]!="honest":
        with np.load(basepath) as z:base_util=z["utility"].copy()
    torch.manual_seed(t["train_seed"]);np.random.seed(t["train_seed"]);random.seed(t["train_seed"])
    print(json.dumps({"stage":"start","task":t,"intervention":intervention}),flush=True)
    model,state,training=fit_model(w,t,lg,params)
    # Primary candidates/IDCG are held fixed across all interventions.
    primary,util=eval_world(w,model,members,base_util,train_log=w.log)
    secondary,_=eval_world(w,model,members,base_util,train_log=lg)
    exp,top=exposure(w,model.scores(),w.log,targets)
    state={k:v.detach().cpu() for k,v in state.items()}
    ckpt=OUT/"models"/(t["id"]+".pt");ckpt.parent.mkdir(parents=True,exist_ok=True)
    temp=ckpt.with_suffix(".pt.tmp");torch.save(dict(state=state,training=training,task=t),temp);temp.replace(ckpt)
    cache.parent.mkdir(parents=True,exist_ok=True)
    tmp=cache.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,utility=util,top=top,members=members,targets=targets,
                           picky_users=w.data.picky_users)
    tmp.replace(cache)
    result=dict(task=t,protocol=VERSION,source_hash=source_hash(),intervention=intervention,
                params=params,primary=primary,secondary_run_seen_mask=secondary,exposure=exp,
                training=training,target_group_size=len(w.data.picky_users),
                gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                job_id=os.environ.get("SLURM_JOB_ID"),completed_at=time.time(),
                note="K=1 paired training; fixed honest candidate mask primary; heavy composition")
    atomic_json(path,result)
    print(json.dumps({"stage":"completed","id":t["id"],"primary":primary,
                      "exposure":exp},default=_json_default),flush=True)
    del state,model,w,lg;gc.collect();torch.cuda.empty_cache()
    return result

def validate():
    """Data-contract checks across every target, arm and alpha; compute node only."""
    count=0
    for ds in ["kuairec","syn_niche"]:
        for target in range(3):
            base=dict(dataset=ds,model="sasrec",target_seed=target,train_seed=0)
            w,_=world_and_params(base)
            for a in [.01,.05]:
                for condition in (["position_start","position_random","position_end"]+
                                  (["multi_single","multi_related3","multi_matched3"] if ds=="kuairec" else [])):
                    lg,mem,targets,extra=make_condition(w,dict(base,alpha=a,condition=condition))
                    assert extra["event_budget"]==len(mem)*extra["total_per_member"]
                    other,other_mem,_,_=make_condition(w,dict(base,train_seed=4,alpha=a,condition=condition))
                    assert np.array_equal(mem,other_mem)
                    assert np.array_equal(lg.users,other.users) and np.array_equal(lg.items,other.items)
                    assert np.array_equal(lg.times,other.times)
                    count+=1
    atomic_json(OUT/"validation.json",dict(passed=True,cases=count,source_hash=source_hash(),
                                         tasks=len(manifest()),time=time.time()))
    print("DATA_CONTRACT_VALIDATION_PASSED",count,flush=True)

def worker(args):
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","2")))
    assert torch.cuda.is_available(),"Training requires a Slurm GPU"
    torch.cuda.set_per_process_memory_fraction(.8)
    x=torch.ones(8,8,device="cuda");assert torch.isfinite(x@x).all()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"locks").mkdir(exist_ok=True)
    digest=source_hash()
    expected=OUT/"protocol.json"
    if expected.exists():assert json.loads(expected.read_text())["source_hash"]==digest,"Protocol changed during sweep"
    else:atomic_json(expected,dict(protocol=VERSION,source_hash=digest,tasks=manifest()))
    deadline=min(time.time()+args.seconds, float(os.environ.get("SLURM_JOB_END_TIME",time.time()+args.seconds))-60)
    done_this=0;failures=0
    while time.time()<deadline:
        available=0;progress=False
        for t in manifest():
            path=OUT/"runs"/(t["id"]+".json")
            if path.exists():
                assert json.loads(path.read_text())["source_hash"]==digest
                continue
            available+=1
            if t["condition"]!="honest" and not (OUT/"runs"/(base_id(t)+".json")).exists():continue
            lock=(OUT/"locks"/(t["id"]+".lock")).open("a")
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lock.close();continue
            try:
                if path.exists():continue
                # Reserve time for complete per-condition output. Slurm may still preempt;
                # interrupted conditions have no completion marker and will run again.
                if deadline-time.time()<180:return
                try:run_task(t,args.epochs)
                except Exception:
                    failures+=1
                    atomic_json(OUT/"errors"/(t["id"]+"_"+os.environ.get("SLURM_JOB_ID","local")+".json"),
                                dict(task=t,traceback=traceback.format_exc(),time=time.time()))
                    traceback.print_exc()
                    if failures>=2:raise
                else:done_this+=1
                progress=True
            finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
            if args.max_tasks and done_this>=args.max_tasks:return
            if time.time()>=deadline-180:return
        if available==0:
            print("ALL_CORE_TASKS_COMPLETE",flush=True);return
        if not progress:
            print("Remaining tasks are locked by other allocations; yielding",flush=True);return

def main():
    global OUT
    p=argparse.ArgumentParser()
    p.add_argument("--validate",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--write-manifest",action="store_true")
    p.add_argument("--seconds",type=int,default=6900)
    p.add_argument("--max-tasks",type=int,default=0)
    p.add_argument("--epochs",type=int,default=0)
    p.add_argument("--out",default=str(OUT))
    a=p.parse_args()
    OUT=Path(a.out)
    os.chdir(ROOT)
    if a.write_manifest:
        atomic_json(OUT/"manifest.json",dict(protocol=VERSION,source_hash=source_hash(),tasks=manifest()))
        print(json.dumps({"tasks":len(manifest()),"source_hash":source_hash()}));return
    if a.validate:validate();return
    if a.smoke:
        import torch
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","2")))
        assert torch.cuda.is_available()
        for model in ["sasrec","mf","twotower","lightgcn"]:
            candidates=[t for t in manifest() if t["dataset"]=="kuairec" and
                        t["model"]==model and t["target_seed"]==0 and t["train_seed"]==0 and
                        (t["condition"]=="honest" or (t["alpha"]==.05 and t["condition"]=="multi_related3"))]
            for task in sorted(candidates,key=lambda t:t["condition"]!="honest"):
                run_task(task,1)
        atomic_json(OUT/"smoke_complete.json",dict(passed=True,models=4,conditions=8,source_hash=source_hash()))
        return
    worker(a)
if __name__=="__main__":main()
