#!/usr/bin/env python
"""GPT-based attack generator (DetectRL-style paraphrase / polish attacks).

Rewrites the AI text of a split so it tries to evade detection while preserving meaning.
Human text is left unchanged. The attacked test set therefore = {human (original),
attacked-AI (rewritten)}, and a robust detector must still flag the attacked AI.

Attack types:
  paraphrase : generic paraphrase (reword + restructure, same meaning & length).
  polish     : polish the text to match its domain's natural style (DetectRL paraphrase_polish).

Config comes from attacks/.env: YUNWU_API_KEY, YUNWU_BASE_URL, ATTACK_MODEL.
Usage:
  python attacks/attack_gpt.py --split writing_gpt --attack polish [--part test] [--workers 16]
  python attacks/attack_gpt.py --all --attack paraphrase           # all 16 splits, test part
"""
import os, sys, json, argparse, time, threading
# strip proxy env (yunwu is reachable directly; a stray SOCKS proxy breaks httpx)
for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]:
    os.environ.pop(k, None)
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE=os.path.dirname(os.path.abspath(__file__))
BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

def load_env():
    env={}
    p=f"{HERE}/.env"
    if os.path.exists(p):
        for l in open(p):
            l=l.strip()
            if l and not l.startswith("#") and "=" in l:
                k,v=l.split("=",1); env[k]=v
    for k in ("YUNWU_API_KEY","YUNWU_BASE_URL","ATTACK_MODEL"):
        env.setdefault(k, os.environ.get(k,""))
    return env

DOMAIN_STYLE={"arxiv":"academic abstract","xsum":"news article","writing":"story",
              "yelp_review":"review","writing_prompt":"story"}

def build_prompt(text, attack, domain):
    if attack=="polish":
        style=DOMAIN_STYLE.get(domain,"text")
        return (f"Polish the following {style} to read naturally and fluently in authentic "
                f"human {style} style, while preserving the exact meaning and roughly the same "
                f"length. Output ONLY the polished text, no preamble.\n\nText:\n{text}")
    # paraphrase (default)
    return ("Paraphrase the following text using different wording and sentence structure "
            "while preserving the exact same meaning and roughly the same length. Output ONLY "
            f"the paraphrase, no preamble.\n\nText:\n{text}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--attack", default="paraphrase", choices=["paraphrase","polish","back_translation"])
    ap.add_argument("--part", default="test", choices=["test","train"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-retries", type=int, default=4)
    args=ap.parse_args()
    env=load_env()
    if not env["YUNWU_API_KEY"]: sys.exit("YUNWU_API_KEY not set (attacks/.env)")
    from openai import OpenAI
    client=OpenAI(api_key=env["YUNWU_API_KEY"], base_url=env["YUNWU_BASE_URL"] or "https://yunwu.ai/v1")
    model=env["ATTACK_MODEL"] or "gpt-4o-mini"
    splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")] if args.all else [args.split]

    def _call(prompt, temp=1.0):
        for r in range(args.max_retries):
            try:
                resp=client.chat.completions.create(model=model,
                        messages=[{"role":"user","content":prompt}],
                        max_tokens=1024, temperature=temp, timeout=60)
                out=(resp.choices[0].message.content or "").strip()
                if out: return out
            except Exception:
                if r==args.max_retries-1: return None
                time.sleep(2*(r+1))
        return None

    def attack_one(text, domain):
        if args.attack=="back_translation":
            zh=_call(f"Translate the following English text to Chinese. Output ONLY the Chinese translation.\n\n{text}", temp=0.3)
            if not zh: return None
            return _call(f"Translate the following Chinese text to English. Output ONLY the English translation.\n\n{zh}", temp=0.3)
        return _call(build_prompt(text, args.attack, domain))

    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): print(f"skip {split} (no {args.part})"); continue
        rows=[json.loads(l) for l in open(src)]
        domain=rows[0].get("domain","") if rows else ""
        outdir=f"{OUT}/{args.attack}/{split}"; os.makedirs(outdir,exist_ok=True)
        outpath=f"{outdir}/{args.part}.jsonl"
        # resume: keep already-attacked pair_ids
        done={}
        if os.path.exists(outpath):
            for l in open(outpath):
                o=json.loads(l); done[o.get("pair_id",o.get("original","")[:40])]=o
        todo=[r for r in rows if r.get("pair_id",r.get("original","")[:40]) not in done]
        print(f"[{split}/{args.attack}] {len(todo)} to attack ({len(done)} cached), model={model}",flush=True)
        lock=threading.Lock(); n=[0]; t0=time.time()
        results=dict(done)
        def work(r):
            key=r.get("pair_id",r.get("original","")[:40])
            att=attack_one(r["rewritten"], r.get("domain",domain))
            nr=dict(r)
            nr["rewritten_clean"]=r["rewritten"]           # keep the pre-attack AI text
            nr["rewritten"]=att if att else r["rewritten"] # attacked AI (fallback to original on failure)
            nr["attack"]=args.attack; nr["attack_ok"]=bool(att)
            with lock:
                results[key]=nr; n[0]+=1
                if n[0]%50==0: print(f"  {n[0]}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(work, todo))
        # write in original order
        with open(outpath,"w") as f:
            for r in rows:
                key=r.get("pair_id",r.get("original","")[:40])
                f.write(json.dumps(results[key],ensure_ascii=False)+"\n")
        ok=sum(1 for r in results.values() if r.get("attack_ok"))
        print(f"[{split}/{args.attack}] wrote {len(rows)} -> {outpath} (attack_ok {ok}/{len(rows)})",flush=True)

if __name__=="__main__":
    main()
