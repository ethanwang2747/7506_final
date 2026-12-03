"""Probe Qwen2-VL-2B hidden states at L15/L20 for the QP relation label.

For each QP example we capture the last-token hidden state at two layers and
fit a grouped-CV linear probe for the yes/no label. This tells which layer
carries the comparison signal that behaviour distillation could transfer.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_images, yes_no_ids

MODEL = "models/Qwen2-VL-2B-Instruct"
LAYERS = [15, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qpairs", default="data/derived/spatial_qpairs_test.jsonl")
    ap.add_argument("--max-pixels", type=int, default=384 * 384)
    ap.add_argument("--out", default="results/other_vlm/qwen_layer_probe.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / args.qpairs)]
    images = load_images(sorted({r["image_id"] for r in rows}))
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.image_processor.max_pixels = args.max_pixels
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes, no = yes_no_ids(proc)

    cap = {}
    handles = []
    for li in LAYERS:
        def make(i):
            def f(mod, a, k):
                x = k.get("hidden_states", a[0] if a else None)
                cap[i] = x[:, -1, :].detach().float().cpu()
            return f
        handles.append(model.model.language_model.layers[li].register_forward_pre_hook(
            make(li), with_kwargs=True))
    feats = {li: [] for li in LAYERS}
    margins = []
    try:
        for k, r in enumerate(rows):
            inp = proc(text=[build_prompt(proc, r["question"])],
                       images=[images[r["image_id"]]], return_tensors="pt")
            inp = {kk: v.to("cuda") for kk, v in inp.items()}
            with torch.no_grad():
                out = model(**inp, use_cache=False)
            for li in LAYERS:
                feats[li].append(cap[li][0].numpy())
            lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
            margins.append(float(torch.logsumexp(lp[:, yes], -1) -
                                 torch.logsumexp(lp[:, no], -1)))
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(rows)}")
    finally:
        for h in handles:
            h.remove()

    y = np.array([r["label"] for r in rows])
    groups = np.array([r["image_id"] for r in rows])
    out = {"n": len(y), "layers": {}}
    for li in LAYERS:
        X = np.array(feats[li])
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, groups):
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.decision_function(X[te])
        out["layers"][str(li)] = float(roc_auc_score(y, oof))
    out["margin_auc"] = float(roc_auc_score(y, margins))

    outp = ROOT / args.out
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Qwen layer probe (QP relation label)", "",
             f"n = {out['n']}", "",
             "| scorer | AUC |", "|---|---:|"]
    for li, v in out["layers"].items():
        lines.append(f"| L{li} probe | {v:.3f} |")
    lines.append(f"| final margin | {out['margin_auc']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
