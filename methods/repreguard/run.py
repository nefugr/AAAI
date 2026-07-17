#!/usr/bin/env python
"""RepreGuard method wrapper. Runs adapter/run_repreguard.py (+ repreguard_detector.py
+ adapter/RepreGuard_modified/repe). Config: ntrain=512, rep_token=0.1, max_length=0, shared
observer Meta-Llama-3-8B-Instruct. Converts the adapter's per-sample train+test predictions
(ai_score, label) to the benchmark's uniform score files.
"""
import os, sys, json, argparse, subprocess
HERE=os.path.dirname(os.path.abspath(__file__))
BENCH=os.path.dirname(os.path.dirname(HERE))
ADAPTER=f"{HERE}/adapter"
RUNNER=f"{ADAPTER}/run_repreguard.py"
PY=sys.executable
L3="/ssd/guorui/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--observer", default=L3)
    args=ap.parse_args()
    args.task_dir=os.path.abspath(args.task_dir); args.out_dir=os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    cell=os.path.basename(os.path.normpath(args.task_dir))
    workroot=f"{args.out_dir}/_adapter"
    test_pred=f"{workroot}/{cell}/repreguard_predictions.jsonl"
    train_pred=f"{workroot}/{cell}/repreguard_train_predictions.jsonl"
    if not (os.path.exists(test_pred) and os.path.exists(train_pred)):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(f"{args.out_dir}/run.log","w") as f:
            subprocess.run([PY, RUNNER,
                "--train-file", f"{args.task_dir}/train.jsonl",
                "--test-file",  f"{args.task_dir}/test.jsonl",
                "--composed-dir", os.path.dirname(os.path.normpath(args.task_dir)),
                "--output-root", workroot, "--experiment", cell,
                "--model-name-or-path", args.observer,
                "--ntrain","512","--max-length",os.environ.get("REPREGUARD_MAXLEN","0"),"--rep-token","0.1"],
                stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ADAPTER)
    for kind, src in [("test", test_pred), ("train", train_pred)]:
        rows=[]
        for l in open(src):
            o=json.loads(l); rows.append({"score":float(o["ai_score"]),"label":int(o["label"])})
        with open(f"{args.out_dir}/{kind}_scores.jsonl","w") as f:
            for r in rows: f.write(json.dumps(r)+"\n")
    print("[REPREGUARD_DONE]", cell, flush=True)

if __name__=="__main__":
    main()
