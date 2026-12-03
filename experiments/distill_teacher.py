"""Precompute Qwen2-VL-2B teacher margins for QP and natural training examples."""

import argparse
import json
import sys
from pathlib import Path

import io
import torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, yes_no_ids
from experiments.common import load_images as load_val_images

MODEL = "models/Qwen2-VL-2B-Instruct"


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qp", default="data/derived/qpairs_train.jsonl")
    ap.add_argument("--natural", default="data/derived/sft_examples.jsonl")
    ap.add_argument("--max-qp", type=int, default=1500)
    ap.add_argument("--max-natural", type=int, default=1500)
    ap.add_argument("--out", default="data/derived/teacher_margins.pt")
    args = ap.parse_args()

    qp = read_jsonl(ROOT / args.qp)[: args.max_qp]
    nat = [e for e in read_jsonl(ROOT / args.natural) if e["task"] == "relation"][: args.max_natural]
    ids = set({r["image_id"] for r in qp} | {e["image_id"] for e in nat})
    tbl = pq.read_table(ROOT / "data/derived/sft_images.parquet", columns=["id", "image"])
    images = {row["id"]: Image.open(io.BytesIO(row["image"])).convert("RGB")
              for row in tbl.to_pylist() if row["id"] in ids}
    missing = ids - set(images)
    if missing:
        images.update(load_val_images(sorted(missing)))

    proc = AutoProcessor.from_pretrained(MODEL)
    proc.image_processor.max_pixels = 384 * 384
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes, no = yes_no_ids(proc)

    def run(items):
        vals = []
        for s in range(0, len(items), 4):
            chunk = items[s:s + 4]
            prompts = [build_prompt(proc, q) for q, _ in chunk]
            imgs = [images[i] for _, i in chunk]
            inp = proc(text=prompts, images=imgs, return_tensors="pt", padding=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                logits = model(**inp, use_cache=False).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), -1)
            vals.extend((torch.logsumexp(lp[:, yes], -1) -
                         torch.logsumexp(lp[:, no], -1)).tolist())
            if (s + 4) % 400 == 0:
                print(f"  {s + 4}/{len(items)}")
        return vals

    qp_items = []
    for r in qp:
        qp_items.append((r["question_true"], r["image_id"]))
        qp_items.append((r["question_opp"], r["image_id"]))
    m = run(qp_items)
    qp_out = {}
    for i, r in enumerate(qp):
        qp_out[r["pair_id"]] = (m[2 * i], m[2 * i + 1])

    nat_items = [(e["question"], e["image_id"]) for e in nat]
    nm = run(nat_items)
    nat_out = {f"{e['image_id']}:{e['question']}": v for e, v in zip(nat, nm)}

    torch.save({"qp": qp_out, "natural": nat_out}, ROOT / args.out)
    print(f"saved {args.out}: {len(qp_out)} QP pairs, {len(nat_out)} natural")


if __name__ == "__main__":
    main()
