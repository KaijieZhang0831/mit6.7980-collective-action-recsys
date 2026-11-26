"""Validate the ported SASRec training application against the MS2 temporal baseline."""
import json,os,time
from pathlib import Path
import numpy as np,torch,yaml
from ms2_run import get_world,make_train_config,_json_default
from carec.interactions import last_split
from carec.recommenders.batched import BatchedTrainer,BatchedView
from carec.evaluation import recall_ndcg
root=Path(__file__).resolve().parents[1];os.chdir(root)
assert torch.cuda.is_available(),"Refusing CPU training"
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.45,0)
c=yaml.safe_load(Path("configs/ms2_kuairec.yaml").read_text())
p=json.loads(Path("results/ms2/kuairec/tuned.json").read_text())["sasrec"]
p={k:v for k,v in p.items() if not k.startswith("_")}
w=get_world("kuairec",c["datasets"]["kuairec"],0)
train,test=last_split(w.log)
cfg=make_train_config(p,0);cfg.extra["duty"]=.35
trainer=BatchedTrainer("sasrec",cfg,[train])
original_step=trainer._step_sasrec
counter=[0];started=time.time()
def step():
    loss=original_step();counter[0]+=1
    if counter[0]==1 or counter[0]%250==0:
        print(json.dumps(dict(step=counter[0],loss=loss.detach().cpu().tolist(),seconds=time.time()-started)),flush=True)
    return loss
trainer._step_sasrec=step
print(json.dumps(dict(stage="BASELINE_VALIDATION_TRAINING_START",epochs=p["epochs"],
                     gpu=torch.cuda.get_device_name(0),job_id=os.getenv("SLURM_JOB_ID"))),flush=True)
trainer.fit()
scores=np.asarray(BatchedView(trainer,0).scores())
metrics=recall_ndcg(scores,train.counts(),test,20)
report=dict(stage="complete",job_id=os.getenv("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(0),
            protocol="MS2 temporal leave-last-out, full item ranking, seen items excluded",
            params=p,metrics=metrics,history=trainer.history_,steps=trainer.steps_,
            fit_seconds=trainer.fit_seconds_,reasonable_quality=metrics["ndcg@20"]>=.1,
            purpose="Application validation on new FASRC environment, not the MS3 intervention result.")
out=Path("results/ms3/baseline_validation");out.mkdir(parents=True,exist_ok=True)
tmp=out/"temporal_s0.json.tmp";tmp.write_text(json.dumps(report,indent=2,default=_json_default));tmp.replace(out/"temporal_s0.json")
print(json.dumps(report,default=_json_default),flush=True)
