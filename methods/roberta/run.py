#!/usr/bin/env python
"""RoBERTa supervised baseline — wraps the VALIDATED established runner
(established/run_roberta.py: roberta-base, 5 epochs, lr=1e-6, max_length=512, val
split + load_best_model_at_end). Emits uniform train+test per-sample P(AI) scores.

(A from-scratch reimplementation was found to disagree with this runner by ~0.3 AUC on
OOD cells — always use the validated runner, not a re-write.)
"""
import os, sys, json, argparse, subprocess
HERE=os.path.dirname(os.path.abspath(__file__))
BENCH=os.path.dirname(os.path.dirname(HERE))
RUNNER=f"{HERE}/established/run_roberta.py"
PY=sys.executable

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", default="0")
    args=ap.parse_args()
    args.task_dir=os.path.abspath(args.task_dir); args.out_dir=os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    cell=os.path.basename(os.path.normpath(args.task_dir))
    workroot=f"{args.out_dir}/_established"
    pred_test=f"{workroot}/{cell}/roberta_predictions.jsonl"
    pred_train=f"{workroot}/{cell}/roberta_train_predictions.jsonl"
    if not (os.path.exists(pred_test) and os.path.exists(pred_train)):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(f"{args.out_dir}/run.log","w") as f:
            subprocess.run([PY, RUNNER,
                "--train-file", f"{args.task_dir}/train.jsonl",
                "--test-file",  f"{args.task_dir}/test.jsonl",
                # established/run_roberta.py gives --experiment precedence over
                # --train-file/--test-file (it resolves <composed-dir>/<experiment>), so this
                # must track the task-dir actually being run -- hardcoding data/composed made
                # every attack cell silently evaluate the CLEAN test set.
                "--composed-dir", os.path.dirname(os.path.normpath(args.task_dir)),
                "--output-root", workroot, "--experiment", cell,
                "--epochs","5","--learning-rate","1e-6"],
                stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    # convert established predictions -> uniform score files (score = ai_score = P(llm))
    for kind, src in [("test", pred_test), ("train", pred_train)]:
        rows=[]
        for l in open(src):
            o=json.loads(l); rows.append({"score":float(o["ai_score"]),"label":int(o["label"])})
        with open(f"{args.out_dir}/{kind}_scores.jsonl","w") as f:
            for r in rows: f.write(json.dumps(r)+"\n")
    # free the trained model dir (large) but keep predictions
    import shutil
    shutil.rmtree(f"{workroot}/{cell}/model", ignore_errors=True)
    shutil.rmtree(f"{workroot}/{cell}/trainer_checkpoints", ignore_errors=True)
    print("[ROBERTA_DONE]", cell, flush=True)

if __name__=="__main__":
    main()
