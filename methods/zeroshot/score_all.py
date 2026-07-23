#!/usr/bin/env python
"""Unified zero-shot scorer (Binoculars / Fast-DetectGPT / LastDE++ / DNA / ImBD).

Zero-shot scores are position-independent, so we score every UNIQUE text across all base
splits ONCE (both train and test, both human `original` and AI `rewritten`), cache
text->ai_score, then emit per-task train/test uniform score files for all tasks.

Reuses the FAITHFUL detector classes (verified equal to the upstream originals):
  - Binoculars  : baselines/binoculars/binoculars_detector.py (max_token=512, ppl/x_ppl)
  - Fast-DetectGPT: baselines/fast_detect_gpt (analytic discrepancy, no truncation)
  - LastDE++    : baselines/lastde (upstream fastMDE core, no truncation)

Usage: python score_all.py --method NAME --gpu G [--num-shards N --shard-index I]
"""
import os, sys, json, argparse, hashlib, time, glob
BENCH=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BL=f"{BENCH}/methods"
DATA=f"{BENCH}/data/splits"; TASKS=f"{BENCH}/tasks"; RAW=f"{BENCH}/results/raw_scores"

def load_detector(method):
    sys.path.insert(0, f"{BL}/{method}")
    if method=="binoculars":
        from binoculars_detector import Binoculars, DEFAULT_OBSERVER_MODEL, DEFAULT_PERFORMER_MODEL
        det=Binoculars(observer_name_or_path=DEFAULT_OBSERVER_MODEL, performer_name_or_path=DEFAULT_PERFORMER_MODEL,
                       max_token_observed=512)
        return lambda t: -float(det.compute_score(t))          # ratio: lower=AI -> negate
    if method=="fast_detect_gpt":
        from fast_detect_gpt_detector import FastDetectGPTDetector
        det=FastDetectGPTDetector(analytic=True, max_length=0)  # analytic (official default), no truncation
        return lambda t: float(det.compute_score(t)["ai_score"])
    if method=="lastde":
        from lastde_detector import LastDEDetector
        det=LastDEDetector(max_length=0)
        return lambda t: float(det.compute_score(t)["ai_score"])
    if method=="dna":
        # DNA-DetectLLM (NeurIPS 2025): observer/performer = falcon-7b / falcon-7b-instruct,
        # ppl-vs-ideal-repair over entropy (eval.py's compute_score). Higher = AI.
        os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
        from dna_detectllm.detector import DetectLLM
        det=DetectLLM(observer_name_or_path="tiiuae/falcon-7b",
                      performer_name_or_path="tiiuae/falcon-7b-instruct",
                      use_bfloat16=True, max_token_observed=512)
        return lambda t: -float(det.compute_score(t)[0])       # ppl/entropy ratio: lower=AI -> negate
    if method=="imbd":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from imbd_detector import ImBDDetector
        det=ImBDDetector()
        return lambda t: float(det.compute_score(t))            # upstream criterion: higher=AI
    raise ValueError(method)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    args=ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    m=args.method
    base_cache=f"{RAW}/{m}/_text_scores.jsonl"; os.makedirs(f"{RAW}/{m}",exist_ok=True)
    cache_path=(base_cache if args.num_shards==1 else f"{RAW}/{m}/_text_scores.shard{args.shard_index}.jsonl")
    # 1. gather unique texts across all base splits (train+test, original+rewritten)
    texts={}
    for split in sorted(os.listdir(DATA)):
        for name in ["train","test"]:
            p=f"{DATA}/{split}/{name}.jsonl"
            if not os.path.exists(p): continue
            for l in open(p):
                o=json.loads(l)
                for field in ("original","rewritten"):
                    t=o.get(field)
                    if t: texts[t]=None
    print(f"[{m}] {len(texts)} unique texts to score",flush=True)
    # resume from cache
    cache_files=[base_cache]+sorted(glob.glob(f"{RAW}/{m}/_text_scores.shard*.jsonl"))
    for existing_cache in cache_files:
        if not os.path.exists(existing_cache): continue
        for l in open(existing_cache):
            d=json.loads(l)
            if d["text"] in texts: texts[d["text"]]=d["score"]
    todo=[t for t,s in texts.items() if s is None]
    if args.num_shards > 1:
        if not 0 <= args.shard_index < args.num_shards: raise ValueError("invalid shard index")
        todo=[t for t in todo if int(hashlib.sha1(t.encode()).hexdigest(),16) % args.num_shards == args.shard_index]
    print(f"[{m}] {len(todo)} remaining (cache had {len(texts)-len(todo)})",flush=True)
    score=load_detector(m)
    t0=time.time()
    with open(cache_path,"a") as cf:
        for i,t in enumerate(todo):
            try: s=score(t)
            except Exception: s=float("nan")
            texts[t]=s
            cf.write(json.dumps({"text":t,"score":s},ensure_ascii=False)+"\n")
            if (i+1)%500==0:
                cf.flush(); print(f"[{m}] {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    if args.num_shards > 1:
        print(f"[ZS_SHARD_DONE {m} {args.shard_index}/{args.num_shards}]",flush=True)
        return
    # 2. emit per-task train/test scores
    ntask=0
    for cell in sorted(os.listdir(TASKS)):
        base=f"{BENCH}/tasks/{cell}"
        # composed cell jsonl lives in composed_release; but we can rebuild pairs from manifest+splits.
        # Here we read the composed jsonl produced by compose (train/test.jsonl under composed dir).
        comp=f"{BENCH}/data/composed/{cell}"
        if not os.path.exists(f"{comp}/test.jsonl"): continue
        od=f"{RAW}/{m}/{cell}"; os.makedirs(od,exist_ok=True)
        for name in ["train","test"]:
            rows=[]
            for l in open(f"{comp}/{name}.jsonl"):
                o=json.loads(l)
                h,a=o.get("original"),o.get("rewritten")
                if h in texts and texts[h] is not None: rows.append({"score":texts[h],"label":0})
                if a in texts and texts[a] is not None: rows.append({"score":texts[a],"label":1})
            with open(f"{od}/{name}_scores.jsonl","w") as f:
                for r in rows: f.write(json.dumps(r)+"\n")
        ntask+=1
    print(f"[{m}] emitted {ntask} tasks -> {RAW}/{m}/",flush=True)
    print(f"[ZS_DONE {m}]",flush=True)

if __name__=="__main__":
    main()
