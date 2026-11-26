"""Bounded TIGER-style feasibility pilot (not an exact GRID reproduction).

E5 multilingual content embeddings -> three residual k-means codebooks -> unique
SID suffix -> small T5 next-SID model. Validation gates prefix intervention work.
"""
import argparse,copy,hashlib,json,math,os,time
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoTokenizer,AutoModel,T5Config,T5ForConditionalGeneration
from ms3_suite import ROOT,world_and_params,atomic_json
os.chdir(ROOT)
OUT=ROOT/"results/ms3/tiger_feasibility";OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","2")))
assert torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(.8)
torch.manual_seed(0);rng=np.random.default_rng(0)
MODEL=Path("/n/home11/ykzhang/6.7980/setup/e5-model-path.txt").read_text().strip()
w,_=world_and_params(dict(dataset="kuairec",model="sasrec",target_seed=0))
raw=np.load(ROOT/"data/kuairec/cache_pos2.0_cap2.0.npz",allow_pickle=True)
raw_ids=raw["log_items"]
texts=pd.read_csv(ROOT/"data/kuairec/prepared/items_text.csv").set_index("video_id").reindex(raw_ids)
valid=texts["text_available"].fillna(False).to_numpy(dtype=bool)
def embeddings():
    dest=OUT/"content_embeddings.npz"
    if dest.exists():
        with np.load(dest) as z:return z["embeddings"],z["valid"]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    encoder=AutoModel.from_pretrained(MODEL,local_files_only=True).eval().cuda()
    all_e=np.zeros((len(raw_ids),384),np.float32);idx=np.flatnonzero(valid)
    for start in range(0,len(idx),64):
        ts=time.time();items=idx[start:start+64]
        batch=tok(["query: "+str(x) for x in texts["text"].iloc[items]],max_length=128,
                  truncation=True,padding=True,return_tensors="pt").to("cuda")
        with torch.no_grad():
            h=encoder(**batch).last_hidden_state
            h=h.masked_fill(~batch["attention_mask"][...,None].bool(),0)
            e=h.sum(1)/batch["attention_mask"].sum(1)[:,None]
            e=torch.nn.functional.normalize(e,dim=1)
        all_e[items]=e.cpu().numpy()
        torch.cuda.synchronize();time.sleep((time.time()-ts)*.35)
        if start%1024==0:print(json.dumps({"stage":"text_embeddings","items":start}),flush=True)
    np.savez_compressed(dest,embeddings=all_e,valid=valid,raw_ids=raw_ids)
    del encoder;torch.cuda.empty_cache()
    return all_e,valid
E,valid=embeddings()
if (OUT/"semantic_ids.npz").exists():
    with np.load(OUT/"semantic_ids.npz") as z:
        sids=z["semantic_ids"];vocab=int(z["vocab_size"])
else:
    residual=E[valid].copy();codes=[];centroids=[]
    for level in range(3):
        k=MiniBatchKMeans(n_clusters=64,batch_size=1024,n_init=3,max_iter=100,random_state=level)
        lab=k.fit_predict(residual);centroids.append(k.cluster_centers_)
        residual-=k.cluster_centers_[lab];codes.append(lab+3+level*64)
    core=np.stack(codes,axis=1)
    counters=defaultdict(int);suffix=[]
    for row in core:
        key=tuple(row);suffix.append(counters[key]+195);counters[key]+=1
    sids=np.zeros((len(valid),4),np.int64)
    sids[valid]=np.column_stack([core,np.asarray(suffix)])
    vocab=int(sids.max()+1)
    assert len({tuple(x) for x in sids[valid]})==valid.sum()
    np.savez_compressed(OUT/"semantic_ids.npz",semantic_ids=sids,valid=valid,
                        vocab_size=vocab,centroids=np.stack(centroids),raw_ids=raw_ids)
    atomic_json(OUT/"semantic_id_meta.json",dict(embedding_model="intfloat/multilingual-e5-small",
                 embedding_revision=Path(MODEL).name,embedding_dim=384,codebooks=3,width=64,
                 unique_suffix=True,missing_text_excluded=int((~valid).sum()),vocab=vocab,
                 source="item text only; no preference labels",method="residual k-means"))
seqs=[s[valid[s]] for s in w.log.sequences()]
eligible=np.array([u for u,s in enumerate(seqs) if len(s)>=5],int)
train=[s[:-2] if len(s)>=5 else s for s in seqs]
val_label={u:int(seqs[u][-2]) for u in eligible}
test_label={u:int(seqs[u][-1]) for u in eligible}
eligible=np.array([u for u in eligible if val_label[u] not in train[u]],int)
eval_users=np.sort(rng.choice(eligible,min(500,len(eligible)),replace=False))
train_users=np.array([u for u,s in enumerate(train) if len(s)>=3],int)
logpop=np.bincount(np.concatenate(train),minlength=len(valid)).astype(float)
logpop[~valid]=-np.inf
def encode(contexts):
    x=np.zeros((len(contexts),120),np.int64)
    for j,s in enumerate(contexts):
        flat=sids[np.asarray(s[-30:],int)].reshape(-1)
        x[j,-len(flat):]=flat
    x=torch.as_tensor(x,device="cuda")
    return x,(x!=0).long()
def popularity(users,context,label):
    hits=[];ndcg=[]
    for u in users:
        p=logpop.copy();p[np.unique(context[u])]=-np.inf
        top=np.argsort(-p)[:20]
        at=np.flatnonzero(top==label[u]);hits.append(bool(len(at)))
        ndcg.append(float(1/np.log2(at[0]+2)) if len(at) else 0.)
    return dict(recall20=float(np.mean(hits)),ndcg20=float(np.mean(ndcg)),n_users=len(users))
prefixes=defaultdict(set);decode={}
for i in np.flatnonzero(valid):
    row=[1,*sids[i].tolist(),2];decode[tuple(row[1:5])]=int(i)
    for j in range(1,len(row)):prefixes[tuple(row[:j])].add(row[j])
prefixes={k:sorted(v) for k,v in prefixes.items()}
def allowed(batch_id,input_ids):return prefixes.get(tuple(input_ids.tolist()),[2])
config=T5Config(vocab_size=vocab,d_model=64,d_kv=32,d_ff=256,num_layers=2,
                num_decoder_layers=2,num_heads=2,dropout_rate=.1,pad_token_id=0,
                decoder_start_token_id=1,eos_token_id=2)
model=T5ForConditionalGeneration(config).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
@torch.no_grad()
def evaluate(users,contexts,labels,constrained=True):
    model.eval();hit=[];nd=[];valid_count=0;returned=0
    for start in range(0,len(users),16):
        us=users[start:start+16];x,att=encode([contexts[u] for u in us])
        kwargs=dict(num_beams=40,num_return_sequences=40,max_new_tokens=5,do_sample=False)
        if constrained:kwargs["prefix_allowed_tokens_fn"]=allowed
        out=model.generate(input_ids=x,attention_mask=att,**kwargs).cpu().numpy().reshape(len(us),40,-1)
        for u,rows in zip(us,out):
            ranked=[];seen=set(contexts[u].tolist())
            for row in rows:
                key=tuple(row[1:5]);returned+=1
                if key in decode:
                    valid_count+=1;i=decode[key]
                    if i not in seen and i not in ranked:ranked.append(i)
            ranked=ranked[:20]
            at=ranked.index(labels[u]) if labels[u] in ranked else None
            hit.append(at is not None);nd.append(1/math.log2(at+2) if at is not None else 0.)
    return dict(recall20=float(np.mean(hit)),ndcg20=float(np.mean(nd)),n_users=len(users),
                valid_sequence_rate=valid_count/max(returned,1),constrained=constrained,
                note="40 generated candidates, seen filtering, up to 20 unique recommendations")
reference=popularity(eval_users,train,val_label)
history=[];best=-1.;best_state=None;start=time.time()
for step in range(1,3001):
    ts=time.time();model.train()
    us=rng.choice(train_users,64)
    contexts=[];labels=[]
    for u in us:
        s=train[u];j=int(rng.integers(2,len(s)))
        contexts.append(s[max(0,j-30):j]);labels.append([*sids[s[j]],2])
    x,att=encode(contexts);y=torch.as_tensor(np.array(labels),device="cuda")
    loss=model(input_ids=x,attention_mask=att,labels=y).loss
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    torch.cuda.synchronize();time.sleep((time.time()-ts)*.35)
    if step%100==0:print(json.dumps(dict(stage="train",step=step,loss=float(loss),seconds=time.time()-start)),flush=True)
    if step in [500,1500,3000]:
        metrics=evaluate(eval_users,train,val_label)
        history.append(dict(step=step,metrics=metrics,popularity=reference))
        atomic_json(OUT/"validation_history.json",history)
        print(json.dumps(dict(stage="validation",**history[-1])),flush=True)
        if metrics["ndcg20"]>best:
            best=metrics["ndcg20"];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        torch.save(dict(state=model.state_dict(),step=step,config=config.to_dict()),OUT/"latest.pt")
model.load_state_dict(best_state)
torch.save(dict(state=best_state,config=config.to_dict()),OUT/"best.pt")
gate=best>=max(.10,1.05*reference["ndcg20"])
unconstrained=evaluate(eval_users[:50],train,val_label,False)
result=dict(stage="complete",gate_passed=gate,best_validation_ndcg20=best,
            required_ndcg20=max(.10,1.05*reference["ndcg20"]),popularity=reference,
            validation_history=history,unconstrained_validity=unconstrained,
            training_steps=3000,gpu=torch.cuda.get_device_name(0),job_id=os.environ.get("SLURM_JOB_ID"),
            protocol="Small T5 TIGER-style feasibility, E5+RQ-kmeans IDs; not exact GRID reproduction",
            decision="Proceed to repeated prefix-spillover design" if gate else
                     "Drop TIGER: held-out quality gate failed within bounded pilot; keep four core models",
            completed_at=time.time())
# Test data are untouched unless the validation quality gate passed.
if gate:
    test_contexts=[s[:-1] if len(s)>=5 else s for s in seqs]
    test_users=np.array([u for u in eval_users if test_label[u] not in test_contexts[u]],int)
    if len(test_users):
        result["test"]=evaluate(test_users,test_contexts,test_label)
        result["test_popularity"]=popularity(test_users,test_contexts,test_label)
atomic_json(OUT/"complete.json",result);print(json.dumps(result),flush=True)
