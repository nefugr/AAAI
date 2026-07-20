#!/usr/bin/env python
"""L2R rewrite generator (Learning to Rewrite, ACL 2025).

The L2R-tuned rewriter edits human text MORE and AI text LESS; the edit magnitude between a
text and its rewrite is the detection signal (RAIDAR features -> MLP, see methods/l2r/run.py).

This step generates, for every unique text, ONE rewrite with base Meta-Llama-3-8B-Instruct +
the L2R LoRA adapter (greedy, 4-bit), and caches it. Rewrites are text-dependent (not
task-dependent), so we rewrite each unique text once and reuse it across all tasks/attacks.

Sharded for multi-GPU: pass --num-shards / --shard so several GPUs split the work, each writing
its own file; nothing races. Usage:
  python l2r_rewrite.py --gpu 0 --shard 0 --num-shards 6 --texts <file.jsonl>
"""
import os, sys, json, argparse, hashlib, time
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(os.path.dirname(HERE))
BASE="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
LORA="/ssd/guorui/AAAI/external_methods/Learning2Rewrite/models/models/llama-3-8b"
OUT=f"{BENCH}/results/raw_scores/l2r/_rewrites"

def h(t): return hashlib.md5(t.encode()).hexdigest()

def load_model():
    tok=AutoTokenizer.from_pretrained(BASE); tok.pad_token=tok.eos_token; tok.padding_side="left"
    bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                           bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    m=AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, low_cpu_mem_usage=True)
    m=PeftModel.from_pretrained(m, LORA); m.eval()
    return tok, m

def rewrite_batch(tok, m, texts, max_new, max_in=1024):
    prompts=[tok.apply_chat_template(
        [{"role":"system","content":"You are a helpful assistant. Give your output directly."},
         {"role":"user","content":f"Refine this for me please: {t}"}],
        add_generation_prompt=True, tokenize=False) for t in texts]
    enc=tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_in).to(m.device)
    with torch.no_grad():
        out=m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return [tok.decode(out[i][enc["input_ids"].shape[-1]:], skip_special_tokens=True) for i in range(len(texts))]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--texts", required=True, help="jsonl with one {\"text\":...} per line (the unique text pool)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=512, help="cost/faithfulness bound (L2R paper uses 1000)")
    ap.add_argument("--max-in", type=int, default=1024)
    args=ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    outp=f"{OUT}/shard_{args.shard}.jsonl"
    done=set()
    if os.path.exists(outp):
        for l in open(outp):
            try: done.add(json.loads(l)["h"])
            except: pass
    pool=[json.loads(l)["text"] for l in open(args.texts) if l.strip()]
    mine=[t for i,t in enumerate(pool) if i%args.num_shards==args.shard and h(t) not in done]
    print(f"[l2r-rewrite shard{args.shard}] {len(mine)} to rewrite ({len(done)} cached)", flush=True)
    if not mine: print("EMPTY_SHARD", flush=True); return
    tok, m = load_model()
    t0=time.time(); n=0
    with open(outp,"a") as f:
        for i in range(0, len(mine), args.batch):
            b=mine[i:i+args.batch]
            try: rw=rewrite_batch(tok, m, [t[:6000] for t in b], args.max_new, args.max_in)
            except Exception as e:
                print(f"  batch err {e}; falling back to per-text",flush=True)
                rw=[]
                for t in b:
                    try: rw.append(rewrite_batch(tok,m,[t[:6000]],args.max_new,args.max_in)[0])
                    except Exception: rw.append("")
            for t,r in zip(b,rw):
                f.write(json.dumps({"h":h(t),"rewrite":r},ensure_ascii=False)+"\n")
            f.flush(); n+=len(b)
            if i//args.batch % 5==0:
                print(f"  shard{args.shard} {n}/{len(mine)} ({time.time()-t0:.0f}s)",flush=True)
    print(f"[l2r-rewrite shard{args.shard}] done {n}",flush=True)

if __name__=="__main__":
    main()
