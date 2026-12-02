"""Qwen2-VL on the same-image question pairs, with a blank-image control.

Checks whether the predicate-prior + left-push pattern is specific to SmolVLM2.

Usage:
    python experiments/qwen_qp_blank.py --model models/Qwen2-VL-2B-Instruct \
        --out results/other_vlm/qwen2vl_2b_qp.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_images, yes_no_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen2-VL-2B-Instruct")
    ap.add_argument("--qpairs", default="data/derived/spatial_qpairs_test.jsonl")
    ap.add_argument("--max-pixels", type=int, default=384 * 384)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="results/other_vlm/qwen2vl_2b_qp.json")
    args = ap.parse_args()

    proc = AutoProcessor.from_pretrained(args.model)
    proc.image_processor.max_pixels = args.max_pixels
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes, no = yes_no_ids(proc)

    rows = [json.loads(l) for l in open(ROOT / args.qpairs)]
    images = load_images(sorted({r["image_id"] for r in rows}))
    blank = Image.new("RGB", (384, 384), (128, 128, 128))

    def run(img_map):
        margins = []
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [build_prompt(proc, r["question"]) for r in batch]
            imgs = [img_map(r) for r in batch]
            inp = proc(text=prompts, images=imgs, return_tensors="pt", padding=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                logits = model(**inp, use_cache=False).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), -1)
            margins.extend((torch.logsumexp(lp[:, yes], -1) -
                            torch.logsumexp(lp[:, no], -1)).tolist())
        return np.array(margins)

    real = run(lambda r: images[r["image_id"]])
    blank_m = run(lambda r: blank)

    def metrics(m):
        by = {}
        for r, s in zip(rows, m):
            key = r["pair_id"].rsplit(":", 1)[0]
            by.setdefault(key, {"label": r["label"]})[r["pair_id"].rsplit(":", 1)[1]] = s
        pref, cons, corr = [], [], []
        for v in by.values():
            if "true" not in v:
                continue
            ty, oy = v["true"] > 0, v["opp"] > 0
            lab = v.get("label", 1)
            pref.append(1.0 if (v["true"] - v["opp"]) * (1 if lab == 1 else -1) > 0 else 0.0)
            cons.append(1.0 if ty != oy else 0.0)
            corr.append(1.0 if ((ty and not oy) if lab == 1 else (oy and not ty)) else 0.0)
        cons = np.array(cons)
        return {"pair_pref": float(np.mean(pref)),
                "consistency": float(cons.mean()),
                "direction": float(np.sum(corr) / max(cons.sum(), 1)),
                "n_pairs": int(len(pref))}

    out = {"model": args.model,
           "real": metrics(real),
           "blank": metrics(blank_m),
           "margins": [float(v) for v in real],
           "blank_margins": [float(v) for v in blank_m],
           "meta": rows}
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    lines = [f"# Qwen QP ({args.model})", "",
             "| condition | pair pref | consistency | direction |",
             "|---|---:|---:|---:|"]
    for k in ("real", "blank"):
        v = out[k]
        lines.append(f"| {k} | {v['pair_pref']:.3f} | {v['consistency']:.3f} | "
                     f"{v['direction']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
