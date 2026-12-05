"""Sanity check for the verbalisation experiment.

Hand the model the relation in words ("the A is to the left of the B") instead
of the two positions. If this follows (accuracy high) while the coordinate
version does not, the failure is the comparison operation, not the prompt
format or the harness.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import build_prompt, load_images, yes_no_ids  # noqa: E402

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/SmolVLM2-2.2B-Instruct")
    ap.add_argument("--tag", default="smol")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    rows = []
    for line in open(ROOT / "data/derived/spatial_pairs_test.jsonl"):
        r = json.loads(line)
        if r["group"] in set(GROUPS):
            rows.append(r)
    counts, sel = {}, []
    for r in rows:
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)

    images = load_images(sorted({r[f"{role}_image_id"] for r in sel
                                 for role in ("source", "target")}))
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes, no = yes_no_ids(proc)

    ex = []
    for r in sel:
        a, rel, b = r["group"].split("|")
        for role in ("source", "target"):
            iid = r[f"{role}_image_id"]
            gold = r[f"{role}_gold"]
            truth = "" if gold == "yes" else "not "
            ex.append({
                "image_id": iid, "label": 1 if gold == "yes" else 0,
                "question": r["question"],
                "prefix": f"The {a} is {truth}{rel} the {b}.\n",
            })
    gray = {k: Image.new("RGB", im.size, (128, 128, 128)) for k, im in images.items()}
    y = np.array([e["label"] for e in ex])

    out = {}
    for bg in ("real", "gray"):
        ms = []
        for s in range(0, len(ex), 8):
            batch = ex[s:s + 8]
            texts = [build_prompt(proc, x["prefix"] + x["question"]) for x in batch]
            imgs = [[images[x["image_id"]] if bg == "real" else gray[x["image_id"]]]
                    for x in batch]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                lo = model(**inp, use_cache=False).logits[:, -1, :]
            lp = torch.log_softmax(lo.float(), -1)
            ms.extend((torch.logsumexp(lp[:, yes], -1)
                       - torch.logsumexp(lp[:, no], -1)).tolist())
        m = np.array(ms)
        out[bg] = {"acc": float(((m > 0).astype(int) == y).mean()),
                   "auc": float(roc_auc_score(y, m))}
        print(bg, out[bg], flush=True)

    dst = ROOT / f"results/tokenbudget/explicit_{args.tag}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
