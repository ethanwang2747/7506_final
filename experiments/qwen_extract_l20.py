"""Extract Qwen2-VL-2B layer-20 last-token hidden states for QP training pairs."""

import argparse
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_images

MODEL = "models/Qwen2-VL-2B-Instruct"
LAYER = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qp", default="data/derived/distill_qp_matched.jsonl")
    ap.add_argument("--max-pairs", type=int, default=1200)
    ap.add_argument("--out", default="data/derived/qwen_l20.pt")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / args.qp)][: args.max_pairs]
    ids = {r["image_id"] for r in rows}
    tbl = pq.read_table(ROOT / "data/derived/sft_images.parquet", columns=["id", "image"])
    images = {row["id"]: Image.open(io.BytesIO(row["image"])).convert("RGB")
              for row in tbl.to_pylist() if row["id"] in ids}
    missing = ids - set(images)
    if missing:
        images.update(load_images(sorted(missing)))
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.image_processor.max_pixels = 384 * 384
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
    cap = {}

    def hook(mod, a, k):
        x = k.get("hidden_states", a[0] if a else None)
        cap["h"] = x[:, -1, :].detach().to("cpu", torch.float16)

    handle = model.model.language_model.layers[LAYER].register_forward_pre_hook(
        hook, with_kwargs=True)
    out = {}
    try:
        for k, r in enumerate(rows):
            for var in ("true", "opp"):
                q = r["question_true"] if var == "true" else r["question_opp"]
                img = images[r["image_id"]]
                inp = proc(text=[build_prompt(proc, q)],
                           images=[img], return_tensors="pt")
                inp = {kk: v.to("cuda") for kk, v in inp.items()}
                with torch.no_grad():
                    model(**inp, use_cache=False)
                out[(r["pair_id"], var)] = cap["h"][0]
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(rows)}")
    finally:
        handle.remove()
    torch.save(out, ROOT / args.out)
    print(f"saved {args.out}: {len(out)} vectors")


if __name__ == "__main__":
    main()
