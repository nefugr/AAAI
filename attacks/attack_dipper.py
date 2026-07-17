#!/usr/bin/env python
"""DIPPER paraphrase attack (DetectRL faithful). Uses the official DIPPER paraphraser
(kalpeshk2011/dipper-paraphraser-xxl, an 11B T5-v1.1-xxl) with the exact DetectRL recipe:
lex_diversity=40, order_diversity=40, prefix=first sentence, sent_interval=3,
do_sample=False, max_length=2048. Paraphrases the AI text (`rewritten`); human text
unchanged. `rewritten_clean` keeps the pre-attack AI text.

Recipe mirrors DetectRL/Data_Generation/DIPPER.py (spilt_paragraph: sentence[0]=prefix,
rest=input_text; paraphrase of the rest is the attacked text).

Runs one process per GPU over an assigned set of splits (model loaded once). Usage:
  python attacks/attack_dipper.py --splits arxiv_gpt,xsum_gpt --gpu 0 --part test
"""
import os, sys, json, argparse, re, time
# weights are fully cached locally; force offline so from_pretrained never blocks on
# a flaky proxy HEAD request to huggingface.co
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
for k in ["ALL_PROXY","all_proxy","HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"]:
    os.environ.pop(k, None)
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

def sent_tokenize_safe(text):
    try:
        import nltk
        return nltk.sent_tokenize(text)
    except Exception:
        return [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]

def spilt_paragraph(paragraph):
    s=sent_tokenize_safe(paragraph)
    if not s: return "", paragraph
    return s[0], " ".join(s[1:])

class Dipper:
    def __init__(self, gpu):
        import torch
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        self.torch=torch
        self.tok=T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        self.model=T5ForConditionalGeneration.from_pretrained(
            "kalpeshk2011/dipper-paraphraser-xxl", torch_dtype=torch.float16)
        self.model=self.model.cuda(); self.model.eval()

    def paraphrase(self, input_text, lex_diversity=40, order_diversity=40, prefix="",
                   sent_interval=3, **kw):
        lex_code=int(100-lex_diversity); order_code=int(100-order_diversity)
        input_text=" ".join(input_text.split())
        sentences=sent_tokenize_safe(input_text)
        prefix=" ".join(prefix.replace("\n"," ").split())
        out=""
        for i in range(0, len(sentences), sent_interval):
            win=" ".join(sentences[i:i+sent_interval])
            fin=f"lexical = {lex_code}, order = {order_code}"
            if prefix: fin+=f" {prefix}"
            fin+=f" <sent> {win} </sent>"
            enc=self.tok([fin], return_tensors="pt")
            enc={k:v.cuda() for k,v in enc.items()}
            with self.torch.inference_mode():
                o=self.model.generate(**enc, **kw)
            dec=self.tok.batch_decode(o, skip_special_tokens=True)[0]
            prefix+=" "+dec; out+=" "+dec
        return out.strip()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--splits", help="comma list; default all")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--part", default="test", choices=["test","train"])
    args=ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")] \
        if (args.all or not args.splits) else args.splits.split(",")
    dp=Dipper(args.gpu)
    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): continue
        rows=[json.loads(l) for l in open(src)]
        outdir=f"{OUT}/dipper/{split}"; os.makedirs(outdir,exist_ok=True)
        outpath=f"{outdir}/{args.part}.jsonl"
        done={}
        if os.path.exists(outpath):
            for l in open(outpath):
                try: o=json.loads(l)
                except Exception: continue          # skip corrupt/partial lines, will regenerate
                done[o.get("pair_id","")]=o
        res=dict(done); n=0; t0=time.time()
        todo=[r for r in rows if not done.get(r.get("pair_id",""),{}).get("attack_ok")]
        print(f"[{split}/dipper gpu{args.gpu}] {len(todo)} to gen",flush=True)
        for r in rows:
            pid=r.get("pair_id","")
            if done.get(pid,{}).get("attack_ok"): continue
            try:
                prompt,inp=spilt_paragraph(r["rewritten"])
                out=dp.paraphrase(inp, lex_diversity=40, order_diversity=40, prefix=prompt,
                                  do_sample=False, max_length=2048)
                ok=len(out)>0
            except Exception as e:
                out=""; ok=False
            nr=dict(r); nr["rewritten_clean"]=r["rewritten"]
            nr["rewritten"]=out if ok else r["rewritten"]
            nr["attack"]="dipper"; nr["attack_ok"]=ok
            res[pid]=nr; n+=1
            if n%20==0:
                print(f"  [{split}] {n}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
                with open(outpath,"w") as f:
                    for rr in rows: f.write(json.dumps(res.get(rr.get("pair_id",""),rr),ensure_ascii=False)+"\n")
        with open(outpath,"w") as f:
            for rr in rows: f.write(json.dumps(res.get(rr.get("pair_id",""),rr),ensure_ascii=False)+"\n")
        okc=sum(1 for v in res.values() if v.get("attack_ok"))
        print(f"[{split}/dipper] wrote {len(rows)} -> {outpath} (ok {okc}/{len(rows)})",flush=True)

if __name__=="__main__":
    main()
