#!/usr/bin/env python
"""RIDR method wrapper (ours) — SELF-CONTAINED.

RIDR = rewrite-induced token-layer dynamics residual + SEDA discriminant head. This wrapper
uses only files inside the benchmark:
  - methods/ridr/structural_self_detector.py : the full RIDR pipeline, INCLUDING how the
    rewrite text is generated (class RewriteGenerator, faithful@1024 chat-template prompt)
    and how the 3D dynamics tensors are extracted.
  - data/caches/splits/<domain>_<model>/{train,test}.npz : frozen structural caches (the
    extracted tensors for the frozen rewrites in data/rewrites/). Per task, we RECOMPOSE the
    cell's cache from these 16 split caches by the task manifest (concatenation only), so we
    never store the 37 GB of per-cell caches.

3-seed ensemble; config = final release (cnn, d_model=96, response_dim=128, seda_dim=96,
batch=128, train_steps=120, lr=1e-4, wd=1e-3, lambda_fisher=0.1). Emits uniform train+test
per-sample scores (mean sigmoid prob over seeds; 0.5 = train-calibrated operating point).
"""
import os, sys, json, argparse, glob, subprocess, tempfile, shutil
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
BENCH=os.path.dirname(os.path.dirname(HERE))
METHOD=f"{HERE}/structural_self_detector.py"
SPLIT_CACHES=f"{BENCH}/data/caches/splits"
TASKS=f"{BENCH}/tasks"
PY=sys.executable
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
SEEDS=[42,123,456]

def recompose_cache(manifest_task, out_cache, test_cache_root=None, adv_ratio=0.0, adv_attack="character"):
    """Build the task's train/test structural caches by concatenating split caches
    (per the base task manifest). Test uses `test_cache_root` (default clean; for attack eval
    pass data/caches_attack/<attack>).

    Adversarial training (adv_ratio>0): the TRAIN side additionally mixes in a fraction of
    surface-perturbed pairs from data/caches_attack/<adv_attack>/<split>/train.npz, labels
    unchanged. `adv_ratio` is expressed as a fraction of the clean train samples per split."""
    man=json.load(open(f"{TASKS}/{manifest_task}/manifest.json"))
    os.makedirs(out_cache, exist_ok=True)
    test_root=test_cache_root or SPLIT_CACHES
    for name, doms, mods, root in [("train", man["train_domains"], man["train_models"], SPLIT_CACHES),
                                   ("test",  man["test_domains"],  man["test_models"],  test_root)]:
        parts=[]
        for d in doms:
            for mdl in mods:
                p=f"{root}/{d}_{mdl}/{name}.npz"
                if not os.path.exists(p):
                    raise SystemExit(f"missing split cache {p}")
                parts.append(np.load(p, allow_pickle=True))
                if name=="train" and adv_ratio>0:
                    ap=f"{BENCH}/data/caches_attack/{adv_attack}/{d}_{mdl}/train.npz"
                    if not os.path.exists(ap):
                        raise SystemExit(f"adversarial training needs {ap} — run "
                                         f"attacks/build_adv_train.sh first")
                    az=np.load(ap, allow_pickle=True)
                    take=min(int(round(adv_ratio*len(parts[-1]["labels"]))), len(az["labels"]))
                    if take>0:
                        parts.append({k: az[k][:take] for k in az.files})
        keys=list(parts[0].files)
        merged={k: np.concatenate([pt[k] for pt in parts], axis=0) for k in keys}
        np.savez_compressed(f"{out_cache}/{name}.npz", **merged)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--observer", default=L3)
    ap.add_argument("--manifest-task", default=None, help="base task for the manifest (default = task-dir name)")
    ap.add_argument("--test-cache-root", default=None, help="split cache root for TEST (attack eval: data/caches_attack/<attack>)")
    ap.add_argument("--adv-train-ratio", type=float, default=0.0, help="adversarial training: fraction of clean train samples added as surface-perturbed pairs (attack eval defaults to 0.10)")
    ap.add_argument("--adv-train-attack", default="character", help="which perturbation to augment train with")
    args=ap.parse_args()
    args.task_dir=os.path.abspath(args.task_dir); args.out_dir=os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    cell=os.path.basename(os.path.normpath(args.task_dir))
    mtask=args.manifest_task or cell
    # recompose this cell's structural cache into a scratch dir (adv-augmented train keyed
    # separately so it never collides with a clean-train cache for the same cell)
    suffix=f"_adv{int(args.adv_train_ratio*100)}{args.adv_train_attack}" if args.adv_train_ratio>0 else ""
    cache=os.path.join(tempfile.gettempdir(), f"ridr_cache_{cell}{suffix}")
    if not (os.path.exists(f"{cache}/train.npz") and os.path.exists(f"{cache}/test.npz")):
        recompose_cache(mtask, cache, test_cache_root=args.test_cache_root,
                        adv_ratio=args.adv_train_ratio, adv_attack=args.adv_train_attack)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    te_all, tr_all = [], []
    try:
        for sd in SEEDS:
            tsp=f"{args.out_dir}/test_s{sd}.npz"; trp=f"{args.out_dir}/train_s{sd}.npz"
            if not (os.path.exists(tsp) and os.path.exists(trp)):
                with open(f"{args.out_dir}/run_s{sd}.log","w") as f:
                    subprocess.run([PY, METHOD,
                        "--train_file", f"{args.task_dir}/train.jsonl", "--test_file", f"{args.task_dir}/test.jsonl",
                        "--rewrite_model", args.observer, "--observer_model", args.observer, "--cache_dir", cache,
                        "--model_name", f"bench_s{sd}.pt", "--seed", str(sd),
                        "--encoder_type","cnn","--d_model","96","--response_dim","128","--seda_dim","96",
                        "--batch_size","128","--max_samples","-1","--train_steps","120","--lr","1e-4",
                        "--weight_decay","1e-3","--lambda_fisher","0.1",
                        "--save_scores", tsp, "--save_train_scores", trp],
                        stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
                for p in glob.glob(f"{cache}/bench_s{sd}.pt"): os.remove(p)
            te_all.append(np.load(tsp)); tr_all.append(np.load(trp))
    finally:
        shutil.rmtree(cache, ignore_errors=True)  # free the recomposed cache
    def emit(loaded, name):
        labels=loaded[0]["labels"]; scores=np.mean([d["scores"] for d in loaded], axis=0)
        with open(f"{args.out_dir}/{name}_scores.jsonl","w") as f:
            for s,l in zip(scores, labels):
                f.write(json.dumps({"score":float(s),"label":int(l)})+"\n")
    emit(te_all, "test"); emit(tr_all, "train")
    print("[RIDR_DONE]", cell, flush=True)

if __name__=="__main__":
    main()
