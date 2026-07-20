#!/usr/bin/env python
"""Reconstruct a Chinese split following the benchmark's construction method.

Benchmark method: human text -> derive a domain prompt (title / first sentence) -> ask an LLM
to write a same-domain text of matching length from that prompt = the AI `rewritten`; the human
text is the `original`. We apply the identical recipe in Chinese: genuine human 百科 texts as
`original`, first sentence as `prompt_text`, and regenerate the AI side with the same yunwu
generator used by the English benchmark (so the AI is produced by OUR protocol, not reused).

Output: data/splits/baike_zh_<gen>/{train,test}.jsonl in the benchmark's pair format.
Usage: python analysis/build_chinese_data.py --n-train 200 --n-test 100 --gen gpt --workers 16
"""
import os, sys, json, re, time, argparse, threading, random
for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]:
    os.environ.pop(k, None)
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
HUMAN_SRC="/ssd/guorui/DetectRL/my/chinese"
ENV=f"{BENCH}/attacks/.env"

def load_env():
    e={}
    for l in open(ENV):
        l=l.strip()
        if l and not l.startswith("#") and "=" in l: k,v=l.split("=",1); e[k]=v
    return e

def first_sentence(t):
    t=" ".join(t.split())
    m=re.split(r'(?<=[。！？!?.])', t)
    return (m[0] if m and m[0].strip() else t)[:60]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=200); ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--gen", default="gpt"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-retries", type=int, default=4)
    args=ap.parse_args()
    env=load_env()
    from openai import OpenAI
    client=OpenAI(api_key=env["YUNWU_API_KEY"], base_url=env.get("YUNWU_BASE_URL","https://yunwu.ai/v1"))
    model=env.get("ATTACK_MODEL","gpt-4o-mini")

    # collect genuine human 百科 texts (dedup, reasonable length)
    hum=[]
    seen=set()
    for fn in ["train_data.json","test_data.json"]:
        for x in json.load(open(f"{HUMAN_SRC}/{fn}")):
            if x.get("label")!="human": continue
            t=" ".join(x["text"].split())
            n=len(t)
            if 120<=n<=800 and t not in seen:
                seen.add(t); hum.append(t)
    random.Random(42).shuffle(hum)
    need=args.n_train+args.n_test
    hum=hum[:need]
    print(f"[zh] {len(hum)} human 百科 texts (need {need})", flush=True)

    def gen(prompt, nchar):
        p=(f"请仿照中文网络百科/问答的自然风格，围绕下面的开头，写一段大约{nchar}字的中文正文，"
           f"内容连贯、像真人撰写。只输出正文，不要任何前言或解释。\n开头：{prompt}")
        for r in range(args.max_retries):
            try:
                resp=client.chat.completions.create(model=model,messages=[{"role":"user","content":p}],
                        max_tokens=1024, temperature=1.0, timeout=60)
                o=(resp.choices[0].message.content or "").strip()
                if o: return o
            except Exception:
                if r==args.max_retries-1: return None
                time.sleep(2*(r+1))
        return None

    rows=[None]*len(hum); lock=threading.Lock(); done=[0]
    def work(i):
        h=hum[i]; ps=first_sentence(h)
        ai=gen(ps, len(h))
        rec={"pair_id":f"baike_zh::{i}::{args.gen}","domain":"baike_zh","model_alias":args.gen,
             "source_id":str(i),"prompt_text":ps,"original":h,
             "rewritten":ai if ai else "","metadata":{"provider":"yunwuapi","model":model,"lang":"zh"}}
        with lock:
            rows[i]=rec; done[0]+=1
            if done[0]%50==0: print(f"  {done[0]}/{len(hum)}",flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, range(len(hum))))
    rows=[r for r in rows if r and r["rewritten"]]
    tr=rows  # cross-lingual direction is zh-train only
    od=f"{BENCH}/analysis/crosslingual"; os.makedirs(od, exist_ok=True)
    for name,part in [("zh_train",tr)]:
        with open(f"{od}/{name}.jsonl","w") as f:
            for r in part: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(f"[zh] wrote train={len(tr)} -> {od}", flush=True)

if __name__=="__main__":
    main()
