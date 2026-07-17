#!/usr/bin/env python
"""Perturbation / back-translation attacks using the official TextAttack augmenters.
(Closest available to DetectRL's DeepWordBug/TextFooler augmenters — the exact vendored
recipes need a TensorFlow+USE stack that this environment can't install; documented as a
substitute.) Runs in the base conda env which has `textattack` installed:

  /ssd/guorui/miniconda3/bin/python attacks/attack_textattack.py --attack character --all

Mapping:
  character        -> CharSwapAugmenter        (char-level perturbation, ~ DeepWordBug)
  word             -> WordNetAugmenter         (synonym substitution, ~ TextFooler)
  back_translation -> BackTranslationAugmenter (local MarianMT round-trip; Google is blocked here)

Writes data/attacks/<attack>/<split>/test.jsonl (same format; `rewritten_clean` keeps the
pre-attack AI text). Perturbs the AI text only; human text unchanged.
"""
import os, sys, json, argparse, signal
HERE=os.path.dirname(os.path.abspath(__file__)); BENCH=os.path.dirname(HERE)
DATA=f"{BENCH}/data/splits"; OUT=f"{BENCH}/data/attacks"

# per-document watchdog. Sized per attack, because the two failure modes are different:
#   word  : WordNet can pathologically stall (a 414-word doc ran >30min) -> needs a tight cap.
#   character / back_translation : slow but finite on long docs. CharSwap legitimately needs
#     ~100s on writing-domain texts (the released test split is attack_ok 140/140 on every
#     split), so a tight cap would silently drop real augmentations and keep the original text.
DEFAULT_DOC_TIMEOUT={"character":300, "word":90, "back_translation":300}
class _DocTimeout(Exception): pass
def _on_alarm(signum, frame): raise _DocTimeout()
signal.signal(signal.SIGALRM, _on_alarm)

def get_augmenter(attack):
    from textattack.augmentation import CharSwapAugmenter, WordNetAugmenter, BackTranslationAugmenter
    if attack=="character":        return CharSwapAugmenter()
    if attack=="word":             return WordNetAugmenter()
    if attack=="back_translation": return BackTranslationAugmenter()
    raise ValueError(attack)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=["character","word","back_translation"])
    ap.add_argument("--split"); ap.add_argument("--splits"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--part", default="test", choices=["test","train"])
    ap.add_argument("--limit", type=int, default=0, help="Only attack the first N pairs of the split (0 = all). Used for adversarial-training augmentation, where only a small fraction of the train split is needed.")
    ap.add_argument("--offset", type=int, default=0, help="Start at pair N (rows[offset:offset+limit]). With --out-name, lets several workers shard one split without racing on the same output file.")
    ap.add_argument("--out-name", default=None, help="Basename of the output jsonl (default = --part). Shard workers must each pass a distinct name; merge the shards afterwards.")
    ap.add_argument("--doc-timeout", type=int, default=0, help="Per-document augment cap in seconds (0 = per-attack default). On timeout the original text is kept and attack_ok=False.")
    args=ap.parse_args()
    doc_timeout = args.doc_timeout or DEFAULT_DOC_TIMEOUT[args.attack]
    print(f"[{args.attack}] per-doc timeout = {doc_timeout}s", flush=True)
    aug=get_augmenter(args.attack)
    if args.all:
        splits=[d for d in sorted(os.listdir(DATA)) if os.path.isdir(f"{DATA}/{d}")]
    elif args.splits:
        splits=[s for s in args.splits.split(",") if s]
    else:
        splits=[args.split]
    for split in splits:
        src=f"{DATA}/{split}/{args.part}.jsonl"
        if not os.path.exists(src): continue
        rows=[json.loads(l) for l in open(src)]
        # deterministic slice, so the mix is reproducible and shards partition cleanly
        rows=rows[args.offset:] if args.offset > 0 else rows
        if args.limit > 0: rows=rows[:args.limit]
        outdir=f"{OUT}/{args.attack}/{split}"; os.makedirs(outdir,exist_ok=True)
        outpath=f"{outdir}/{args.out_name or args.part}.jsonl"
        done={}
        if os.path.exists(outpath):
            for l in open(outpath):
                try: o=json.loads(l)
                except Exception: continue          # skip corrupt/partial lines, will regenerate
                done[o.get("pair_id",o.get("original","")[:40])]=o
        with open(outpath,"w") as f:
            for i,r in enumerate(rows):
                key=r.get("pair_id",r.get("original","")[:40])
                if key in done and done[key].get("attack_ok"): f.write(json.dumps(done[key],ensure_ascii=False)+"\n"); continue
                try:
                    signal.alarm(doc_timeout)
                    att=aug.augment(r["rewritten"])[0]; ok=True
                    signal.alarm(0)
                except Exception:
                    signal.alarm(0)
                    att=r["rewritten"]; ok=False
                nr=dict(r); nr["rewritten_clean"]=r["rewritten"]; nr["rewritten"]=att
                nr["attack"]=args.attack; nr["attack_ok"]=ok
                f.write(json.dumps(nr,ensure_ascii=False)+"\n")
                if (i+1)%40==0: print(f"[{split}/{args.attack}] {i+1}/{len(rows)}",flush=True)
        print(f"[{split}/{args.attack}] wrote {len(rows)} -> {outpath}",flush=True)

if __name__=="__main__":
    main()
