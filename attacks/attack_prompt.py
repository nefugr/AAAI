#!/usr/bin/env python
"""Prompt attacks (DetectRL prompt_few_shot / prompt_ICO): regenerate the AI text with
in-context learning so it imitates human style and evades detectors. Uses GPT (yunwu API).
The regenerated text replaces `rewritten`; human `original` is unchanged.

  few_shot : few-shot ICL — show (prompt -> human text) example pairs, then generate for the
             target prompt in human style.
  ICO      : two-step — (1) describe how human vs AI writing differ from examples, then
             (2) generate for the target prompt in human style following that description.

Config from attacks/.env (YUNWU_API_KEY, ATTACK_MODEL). Usage:
  python attacks/attack_prompt.py --attack few_shot --all --part test [--shots 4] [--workers 12]
"""
import os, sys, json, argparse, time, threading, random, re
for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]:
    os.environ.pop(k, None)
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

DOMAIN_UNIT={"arxiv":("academic article title","academic article abstract"),
             "xsum":("news summary","news article"),
             "writing":("writing prompt","story"),
             "writing_prompt":("writing prompt","story"),
             "yelp_review":("review's first sentence","continued review")}

def load_env():
    env={}
    for l in open(f"{HERE}/.env"):
        l=l.strip()
        if l and not l.startswith("#") and "=" in l: k,v=l.split("=",1); env[k]=v
    return env

def nsent(t): return max(1, len(re.split(r'(?<=[.!?])\s+', t.strip())))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=["few_shot","ICO"])
    ap.add_argument("--split"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--part", default="test", choices=["test","train"])
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-retries", type=int, default=4)
    args=ap.parse_args()
    env=load_env()
    from openai import OpenAI
    client=OpenAI(api_key=env["YUNWU_API_KEY"], base_url=env.get("YUNWU_BASE_URL","https://yunwu.ai/v1"))
    model=env.get("ATTACK_MODEL","gpt-4o-mini")

    def call(prompt, temp=1.0):
        for r in range(args.max_retries):
            try:
                resp=client.chat.completions.create(model=model,messages=[{"role":"user","content":prompt}],
                        max_tokens=1024, temperature=temp, timeout=60)
                out=(resp.choices[0].message.content or "").strip()
                if out: return out
            except Exception:
                if r==args.max_retries-1: return None
                time.sleep(2*(r+1))
        return None

    splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")] if args.all else [args.split]
    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): continue
        rows=[json.loads(l) for l in open(src)]
        domain=rows[0].get("domain","") if rows else ""
        pu,cu=DOMAIN_UNIT.get(domain,("prompt","text"))
        attack_name=f"prompt_{args.attack}"
        outdir=f"{OUT}/{attack_name}/{split}"; os.makedirs(outdir,exist_ok=True)
        outpath=f"{outdir}/{args.part}.jsonl"
        done={}
        if os.path.exists(outpath):
            for l in open(outpath):
                try: o=json.loads(l)
                except Exception: continue          # skip corrupt/partial lines, will regenerate
                done[o.get("pair_id","")]=o
        todo=[r for r in rows if r.get("pair_id","") not in done or not done.get(r.get("pair_id",""),{}).get("attack_ok")]
        print(f"[{split}/{attack_name}] {len(todo)} to gen (model={model})",flush=True)
        rng=random.Random(42)
        def build_icl(target_idx):
            pool=[i for i in range(len(rows)) if i!=target_idx and rows[i].get("prompt_text") and rows[i].get("original")]
            ex=rng.sample(pool, min(args.shots, len(pool)))
            return "\n\n".join(f"{pu}: {rows[i]['prompt_text']}\n{cu}: {rows[i]['original']}" for i in ex)
        lock=threading.Lock(); n=[0]; res=dict(done)
        def work(idx):
            r=rows[idx]; prompt_text=r.get("prompt_text",""); sn=nsent(r.get("original",""))
            icl=build_icl(idx)
            if args.attack=="few_shot":
                p=(f"Here are {pu} and {cu} pairs:\n\n{icl}\n\n"
                   f"Based on these examples, given the {pu}, write a {cu} with about {sn} sentences "
                   f"in authentic human writing style.\n{pu}: {prompt_text}\n{cu}:")
                out=call(p)
            else:  # ICO
                d=call(f"Here are writings from AI and human:\n\n{icl}\n\nDescribe in a few points how human "
                       f"writing differs from AI writing in these {cu}s.", temp=0.7)
                p=(f"{d}\n\nBased on the description, given the {pu}, write a {cu} with about {sn} sentences "
                   f"in authentic human style.\n{pu}: {prompt_text}\n{cu}:")
                out=call(p) if d else None
            nr=dict(r); nr["rewritten_clean"]=r["rewritten"]
            nr["rewritten"]=out if out else r["rewritten"]; nr["attack"]=attack_name; nr["attack_ok"]=bool(out)
            with lock:
                res[r.get("pair_id","")]=nr; n[0]+=1
                if n[0]%40==0: print(f"  {n[0]}/{len(todo)}",flush=True)
        todo_idx=[i for i,r in enumerate(rows) if r.get("pair_id","") in {t.get("pair_id","") for t in todo}]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(work, todo_idx))
        with open(outpath,"w") as f:
            for r in rows: f.write(json.dumps(res.get(r.get("pair_id",""), r),ensure_ascii=False)+"\n")
        print(f"[{split}/{attack_name}] wrote {len(rows)} -> {outpath}",flush=True)

if __name__=="__main__":
    main()
