"""Attention mass from the decision token to target/reference visual tokens.

Complements knockout: knockout asks whether the route is necessary; attention
mass asks where the model looks. Reported per layer, summed over heads, with a
random-token control.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, load_images, load_model, load_processor,
                                text_layers, yes_no_ids)
from experiments.e0_validate import prepare

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=5)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / args.pairs)]
    rows = [r for r in rows if r["group"] in GROUPS]
    counts, sel = {}, []
    for r in rows:
        n = counts.get(r["group"], 0)
        if n >= args.max_per_group:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)
    images = load_images(sorted({r["source_image_id"] for r in sel}))
    proc = load_processor(splitting=False)
    model = load_model(attn="eager")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    yes, no = yes_no_ids(proc)
    n_layers = len(text_layers(model))

    per_pair = []
    for k, r in enumerate(sel):
        img = images[r["source_image_id"]]
        inp = prepare(proc, r["question"], img)
        ids = inp["input_ids"][0]
        vpos = (ids == model.config.image_token_id).nonzero().flatten()
        with torch.no_grad():
            out = model(**inp, output_attentions=True, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        margin = float(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))
        tgt = [int(vpos[i]) for i in r["source_target"]["tokens_9"]]
        ref = [int(vpos[i]) for i in r["source_reference"]["tokens_9"]]
        rng = random.Random(f"{r['pair_id']}:attn")
        rand = [int(vpos[i]) for i in rng.sample(range(len(vpos)), len(tgt))]
        rec = {"pair_id": r["pair_id"], "margin": margin, "layers": []}
        for li in range(n_layers):
            a = out.attentions[li][0, :, -1, :].float()  # heads x seq
            tot = a[:, vpos].sum().clamp_min(1e-6)
            rec["layers"].append({
                "layer": li,
                "target": float(a[:, tgt].sum() / tot),
                "reference": float(a[:, ref].sum() / tot),
                "random": float(a[:, rand].sum() / tot),
            })
        per_pair.append(rec)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(sel)}")

    out = {"tag": args.tag, "adapter": args.adapter, "n_pairs": len(sel),
           "per_pair": per_pair}
    outp = ROOT / (args.out or f"results/stage3/attention_mass_{args.tag}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    lines = [f"# Attention mass ({args.tag})", "",
             f"n = {len(sel)} pairs", "",
             "| layer | target | reference | random |", "|---:|---:|---:|---:|"]
    for li in range(n_layers):
        t = np.mean([p["layers"][li]["target"] for p in per_pair])
        rf = np.mean([p["layers"][li]["reference"] for p in per_pair])
        rd = np.mean([p["layers"][li]["random"] for p in per_pair])
        lines.append(f"| {li} | {t:.3f} | {rf:.3f} | {rd:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
