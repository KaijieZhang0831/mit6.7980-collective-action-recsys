"""Final: TIGER-style generative recommender on KuaiRec, collective uprating and semantic-ID prefix spillover.

Pipeline (runs on MIT Engaging):
  --prep   item text (caption, cover text, category path, topic tags) for every log video ->
           multilingual-e5-small embeddings -> 3-level residual k-means semantic IDs (64 codes per
           level) + a uniqueness suffix. IDs use item content only, so the collective cannot change them.
  --task k one fit: train a T5 encoder-decoder to generate the next video's semantic ID from the
           user's last 20 videos, under one condition (honest or a collective of size alpha, same
           MS3 `multi_single` intervention as the other models: heavy members, 6 events on the
           target video at random positions). Every condition gets the same number of optimizer steps.
           Then score every log video for every eval user exactly (sum of token log-probabilities;
           no beam search) and evaluate with the shared welfare code (fixed honest seen mask).
  --quality leave-last-out check of the honest model against popularity (exact catalog scoring).

Spillover: items whose semantic ID shares the first code (or first two codes) with the target.
Analysis is in experiments/final_tiger_analyze.py; every fit saves eval-user x eval-item scores.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms2_run import _json_default, eval_world  # noqa: E402
from ms3_suite import atomic_json, make_condition, world_and_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final_tiger"
DEV = "cuda"  # set to "cpu" by --smoke
CFG = dict(run_id="final_tiger_v1", targets=[0, 1, 2], train_seeds=[0, 1, 2], alphas=[0.0, 0.01, 0.05, 0.10, 0.20],
           ms3_condition="multi_single", embed_model="intfloat/multilingual-e5-small", levels=3, width=64,
           context=20, d_model=128, d_ff=512, layers=4, heads=4, dropout=0.1, batch=256, steps=30000,
           lr=1e-3, warmup=1000, weight_decay=1e-4, dump_k=20, heldout_k=20)
# Finer collective sizes between existing ones (e.g. TIGER_ALPHAS=0.12:0.14:0.16:0.18; ':' because sbatch
# --export splits on ','). Each (target, seed) group keeps its honest fit first, so --task k reuses the stored
# honest run and fits only the new sizes.
if os.environ.get("TIGER_ALPHAS"):
    CFG["alphas"] = [0.0] + [float(x) for x in os.environ["TIGER_ALPHAS"].replace(",", ":").split(":")]


# ---------------------------------------------------------------- semantic IDs
def prep():
    import pandas as pd
    import torch
    from sklearn.cluster import KMeans
    from transformers import AutoModel, AutoTokenizer

    raw = np.load(ROOT / "data/kuairec/cache_pos2.0_cap2.0.npz", allow_pickle=True)
    vids = raw["log_items"].astype(int)
    cap = pd.read_csv(ROOT / "data/kuairec/KuaiRec 2.0/data/kuairec_caption_category.csv", engine="python",
                      on_bad_lines="skip")
    cap["video_id"] = pd.to_numeric(cap["video_id"], errors="coerce")
    cap = cap.dropna(subset=["video_id"]).drop_duplicates("video_id").set_index("video_id")

    def clean(x):
        x = "" if pd.isna(x) else str(x)
        return "" if x in ("UNKNOWN", "[]", "nan") else x

    texts, missing = [], 0
    for v in vids:
        if v not in cap.index:
            texts.append("")
            missing += 1
            continue
        r = cap.loc[v]
        cats = " / ".join(c for c in (clean(r.first_level_category_name), clean(r.second_level_category_name),
                                      clean(r.third_level_category_name)) if c)
        parts = [clean(r.caption), clean(r.manual_cover_text), cats, clean(r.topic_tag)]
        texts.append(" | ".join(p for p in parts if p))
    tok = AutoTokenizer.from_pretrained(CFG["embed_model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # 10.7k short texts: CPU is fine
    enc = AutoModel.from_pretrained(CFG["embed_model"]).eval().to(dev)
    E = np.zeros((len(vids), enc.config.hidden_size), np.float32)
    with torch.no_grad():
        for s in range(0, len(vids), 256):
            b = tok(["query: " + (t or "无") for t in texts[s:s + 256]], max_length=128, truncation=True,
                    padding=True, return_tensors="pt").to(dev)
            h = enc(**b).last_hidden_state.masked_fill(~b["attention_mask"][..., None].bool(), 0)
            e = h.sum(1) / b["attention_mask"].sum(1)[:, None]
            E[s:s + 256] = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    resid, codes = E.astype(np.float64).copy(), []
    for lv in range(CFG["levels"]):
        km = KMeans(n_clusters=CFG["width"], n_init=4, random_state=lv).fit(resid)
        codes.append(km.labels_)
        resid -= km.cluster_centers_[km.labels_]
    core = np.stack(codes, 1)
    count, suffix = defaultdict(int), []
    for row in map(tuple, core):
        suffix.append(count[row])
        count[row] += 1
    suffix = np.asarray(suffix)
    # token ids: 0 pad, 1 decoder start, 2 eos; level l code c -> 3 + l*width + c; suffix after that
    W, L = CFG["width"], CFG["levels"]
    tokens = np.column_stack([3 + lv * W + core[:, lv] for lv in range(L)] + [3 + L * W + suffix])
    vocab = int(tokens.max() + 1)
    assert len({tuple(r) for r in tokens}) == len(tokens)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "semantic_ids.npz", tokens=tokens, core=core, suffix=suffix, embeddings=E,
                        video_ids=vids, vocab=vocab)
    atomic_json(OUT / "semantic_ids_meta.json", dict(
        embed_model=CFG["embed_model"], n_items=len(vids), missing_text=missing,
        empty_text=int(sum(not t for t in texts)), levels=L, width=W, max_suffix=int(suffix.max()),
        vocab=vocab, first_code_sizes=np.bincount(core[:, 0], minlength=W).tolist(),
        source="item content only (caption, cover text, category path, topic tags); no interactions"))
    print("PREP_DONE", len(vids), "items, vocab", vocab, "max suffix", int(suffix.max()), flush=True)


# ---------------------------------------------------------------- model
def build(vocab):
    from transformers import T5Config, T5ForConditionalGeneration

    c = T5Config(vocab_size=vocab, d_model=CFG["d_model"], d_kv=CFG["d_model"] // CFG["heads"], d_ff=CFG["d_ff"],
                 num_layers=CFG["layers"], num_decoder_layers=CFG["layers"], num_heads=CFG["heads"],
                 dropout_rate=CFG["dropout"], pad_token_id=0, decoder_start_token_id=1, eos_token_id=2,
                 feed_forward_proj="relu", tie_word_embeddings=True)
    return T5ForConditionalGeneration(c).to(DEV)


def encode(tokens, contexts, C):
    import torch

    L = tokens.shape[1]
    x = np.zeros((len(contexts), C * L), np.int64)
    for j, s in enumerate(contexts):
        if len(s):
            flat = tokens[np.asarray(s[-C:], int)].reshape(-1)
            x[j, -len(flat):] = flat
    x = torch.as_tensor(x, device=DEV)
    return x, (x != 0).long()


def train(lg, tokens, vocab, seed, steps, ckpt=None):
    """Next-item SID generation. Training examples = events with at least one earlier event of that user.
    ckpt: path for a resumable checkpoint (model, optimizer, scheduler, RNG states) saved every 2000 steps,
    so a preempted job resumes instead of restarting; it is deleted when training finishes."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 70_000)
    seqs = lg.sequences()
    ex_u = np.concatenate([np.full(max(len(s) - 1, 0), u) for u, s in enumerate(seqs)])
    ex_j = np.concatenate([np.arange(1, len(s)) for s in seqs if len(s) > 1])
    model = build(vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / CFG["warmup"]) *
                                              0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    C, hist, t0, start = CFG["context"], [], time.time(), 0
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)  # optimizer state moves to the params
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        if DEV == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"])
        start, hist = st["step"], st["hist"]
        t0 -= st["seconds"]
        print(json.dumps(dict(stage="resume", step=start)), flush=True)
    model.train()
    for step in range(start, steps):
        pick = rng.integers(0, len(ex_u), CFG["batch"])
        ctx = [seqs[u][max(0, j - C):j] for u, j in zip(ex_u[pick], ex_j[pick])]
        lab = np.column_stack([tokens[[seqs[u][j] for u, j in zip(ex_u[pick], ex_j[pick])]],
                               np.full(len(pick), 2)])
        x, att = encode(tokens, ctx, C)
        loss = model(input_ids=x, attention_mask=att, labels=torch.as_tensor(lab, device=DEV)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            hist.append(dict(step=step, loss=float(loss.detach()), seconds=time.time() - t0))
            print(json.dumps(dict(stage="train", **hist[-1])), flush=True)
        if ckpt is not None and (step + 1) % 2000 == 0 and step + 1 < steps:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if DEV == "cuda" else None,
                            step=step + 1, hist=hist, seconds=time.time() - t0), tmp)
            tmp.replace(ckpt)
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()
    model.eval()
    return model, dict(steps=steps, fit_seconds=time.time() - t0, history=hist, n_examples=int(len(ex_u)))


class Scores:
    """Exact catalog scores: log P(SID(i) | context) for eval users x all log items."""

    def __init__(self, model, tokens, seqs, users, n_users, chunk=4096):
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        n_items, L = tokens.shape
        lab = torch.as_tensor(np.column_stack([tokens, np.full(n_items, 2)]), device=DEV)      # items x (L+1)
        dec_in = torch.cat([torch.ones(n_items, 1, dtype=torch.long, device=DEV), lab[:, :-1]], 1)
        self.S = np.full((n_users, n_items), -1e9, np.float32)
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            for u in users:
                x, att = encode(tokens, [seqs[u]], CFG["context"])
                h = model.encoder(input_ids=x, attention_mask=att).last_hidden_state
                row = np.empty(n_items, np.float32)
                for s in range(0, n_items, chunk):
                    e = min(n_items, s + chunk)
                    out = model(encoder_outputs=BaseModelOutput(last_hidden_state=h.expand(e - s, -1, -1)),
                                attention_mask=att.expand(e - s, -1),
                                decoder_input_ids=dec_in[s:e])
                    lp = torch.log_softmax(out.logits.float(), -1).gather(-1, lab[s:e, :, None]).squeeze(-1)
                    row[s:e] = lp.sum(1).cpu().numpy()
                self.S[u] = row

    def scores(self):
        return self.S


# ---------------------------------------------------------------- tasks
def tasks():
    out = []
    for target in CFG["targets"]:
        for seed in CFG["train_seeds"]:
            for alpha in CFG["alphas"]:
                strat = "honest" if alpha == 0 else "act"
                out.append(dict(dataset="kuairec", model="tiger", target_seed=target, train_seed=seed, alpha=alpha,
                                strategy=strat, id=f"kuairec_tiger_t{target}_s{seed}_a{alpha:g}_{strat}"))
    return out


def run_task(t):
    import torch

    z = np.load(OUT / "semantic_ids.npz")
    tokens, vocab = z["tokens"], int(z["vocab"])
    w, _ = world_and_params(dict(t, model="mf"))
    cond = dict(t, condition="honest" if t["strategy"] == "honest" else CFG["ms3_condition"])
    lg, members, targets, intervention = make_condition(w, cond)
    random.seed(t["train_seed"])
    np.random.seed(t["train_seed"])
    ckpt = Path(os.environ.get("HOME", "/tmp")) / "orcd/scratch/mit6.7980/tiger_ckpt" / (t["id"] + ".pt")
    model, training = train(lg, tokens, vocab, t["train_seed"], CFG["steps"], ckpt=ckpt if DEV == "cuda" else None)
    seqs = lg.sequences()
    sc = Scores(model, tokens, seqs, w.eval_users, w.log.n_users)
    base_util = None
    if t["strategy"] != "honest":
        hid = f"kuairec_tiger_t{t['target_seed']}_s{t['train_seed']}_a0_honest"
        with np.load(OUT / "runs" / (hid + ".npz")) as zz:
            base_util = zz["utility"].copy()
    primary, util = eval_world(w, sc, members, base_util, train_log=w.log, dump_k=CFG["dump_k"])
    dump = primary.pop("_dump")
    from ms4_run import heldout_metrics

    heldout = heldout_metrics(w, sc, CFG["heldout_k"])
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / (t["id"] + ".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, utility=util.astype(np.float64), top=dump["top"],
                            tgt_rank_unseen=dump["tgt_rank_unseen"], members=np.asarray(members, int),
                            picky_users=w.data.picky_users,
                            scores_eval=np.maximum(sc.S[np.ix_(w.eval_users, w.eval_items)], -6e4).astype(np.float16))
    tmp.replace(runs / (t["id"] + ".npz"))
    atomic_json(runs / (t["id"] + ".json"), dict(
        task=t, run_id=CFG["run_id"], config=CFG, intervention=intervention, primary=primary, heldout=heldout,
        training=training, target_log=int(w.target_item_log), device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
        torch=torch.__version__, job_id=os.environ.get("SLURM_JOB_ID"), completed_at=time.time(),
        note="exact catalog scoring; primary welfare: fixed honest seen mask"))
    print(json.dumps(dict(stage="completed", id=t["id"], norm_picky=primary["norm_picky"], heldout=heldout,
                          fit_seconds=training["fit_seconds"]), default=_json_default), flush=True)


def quality(steps):
    """Leave-last-out: train honest on all but each user's last event, rank all items for 1,411 eval users."""
    import torch
    from carec.interactions import last_split

    z = np.load(OUT / "semantic_ids.npz")
    tokens, vocab = z["tokens"], int(z["vocab"])
    w, _ = world_and_params(dict(dataset="kuairec", model="mf", target_seed=0))
    tr, test = last_split(w.log)
    model, training = train(tr, tokens, vocab, 0, steps)
    seqs = tr.sequences()
    users = w.eval_users
    sc = Scores(model, tokens, seqs, users, w.log.n_users)
    seen = tr.counts().tocsr()
    pop = np.bincount(tr.items, minlength=tr.n_items).astype(float)
    res = {}
    for name, S in [("tiger", sc.S), ("popularity", np.tile(pop, (w.log.n_users, 1)))]:
        hit, nd = [], []
        for u in users:
            lab = test[u].indices
            if not len(lab):
                continue
            s = S[u].astype(np.float64).copy()
            s[seen[u].indices] = -np.inf
            top = np.argpartition(-s, 20)[:20]
            top = top[np.argsort(-s[top])]
            at = np.flatnonzero(np.isin(top, lab))
            hit.append(len(at) > 0)
            nd.append(1 / math.log2(at[0] + 2) if len(at) else 0.0)
        res[name] = dict(recall20=float(np.mean(hit)), ndcg20=float(np.mean(nd)), n_users=len(hit))
    atomic_json(OUT / f"quality_steps{steps}.json", dict(results=res, training=training, config=CFG,
                                                         protocol="temporal leave-last-out, full catalog, seen excluded"))
    print(json.dumps(res), flush=True)


def main():
    global DEV, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true")
    p.add_argument("--task", type=int, default=None, help="index into tasks(); honest fits come first per (target, seed)")
    p.add_argument("--quality", type=int, default=0, help="steps for the leave-last-out quality check")
    p.add_argument("--list", action="store_true")
    p.add_argument("--fit", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--smoke", action="store_true", help="CPU: 30 steps, 8 users scored, output to results/final_tiger/smoke")
    a = p.parse_args()
    os.chdir(ROOT)
    import torch

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    if a.list:
        for k, t in enumerate(tasks()):
            print(k, t["id"], (OUT / "runs" / (t["id"] + ".json")).exists())
        return
    if a.prep:
        return prep()
    if a.smoke:
        DEV, OUT = "cpu", OUT / "smoke"
        OUT.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(ROOT / "results/final_tiger/semantic_ids.npz", OUT / "semantic_ids.npz")
        CFG.update(steps=30, batch=32)
        orig = Scores.__init__

        def few(self, model, tokens, seqs, users, n_users, chunk=4096):
            orig(self, model, tokens, seqs, users[:8], n_users, chunk)
        Scores.__init__ = few
        for t in tasks()[:2]:
            run_task(t)
        print("TIGER_SMOKE_DONE", flush=True)
        return
    if a.quality:
        return quality(a.quality)
    if a.task is not None:
        # array index = (target, seed) pair; run its honest fit then each collective size
        # honest fit first, then the four collective sizes in parallel processes on the same GPU
        k0 = a.task * len(CFG["alphas"])
        group = tasks()[k0:k0 + len(CFG["alphas"])]
        if not (OUT / "runs" / (group[0]["id"] + ".json")).exists():
            run_task(group[0])
        import subprocess

        ps = [subprocess.Popen([sys.executable, "-u", __file__, "--fit", str(k0 + j)])
              for j, t in enumerate(group) if j > 0 and not (OUT / "runs" / (t["id"] + ".json")).exists()]
        rc = max([pr.wait() for pr in ps] + [0])
        print("GROUP_DONE", a.task, "rc", rc, flush=True)
        sys.exit(rc)
    if a.fit is not None:
        torch.set_num_threads(1)
        run_task(tasks()[a.fit])


if __name__ == "__main__":
    main()
