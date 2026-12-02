"""DAS-lite: patch a low-dimensional subspace at layer 15.

For each pair, delta = h_clean - h_corrupted at the layer-15 o_proj input.
We take the top-k PCA directions of the delta matrix and patch only that
subspace from clean into corrupted:

    h_patched = h_corr + V_k V_k^T (h_clean - h_corr)

If k=1 recovers most of the full effect, the relation code is a single
direction; if only the full space works, it is distributed.
"""

import argparse
import json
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
    ap.add_argument("--max-per-group", type=int, default=10)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--ks", default="1,4,8,16,64,2048")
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
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    images = load_images(sorted({r["source_image_id"] for r in sel}))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    yes, no = yes_no_ids(proc)
    layer = text_layers(model)[args.layer].self_attn.o_proj

    def capture(inp):
        cap = {}

        def f(mod, a):
            cap["h"] = a[0][:, -1, :].detach().float().cpu()

        h = layer.register_forward_pre_hook(f)
        try:
            with torch.no_grad():
                out = model(**inp, use_cache=False)
        finally:
            h.remove()
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        m = float(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))
        return cap["h"][0], m

    def patched(inp, h_corr, h_clean, V):
        def f(mod, a):
            x = a[0].clone()
            delta = (h_clean - h_corr).to(x.device)
            if V is None:
                x[:, -1, :] = h_clean.to(x.device, x.dtype)
            else:
                Vd = V.to(x.device)
                proj = delta @ Vd @ Vd.T
                x[:, -1, :] = h_corr.to(x.device, x.dtype) + proj.to(x.dtype)
            return (x,) + tuple(a[1:])

        h = layer.register_forward_pre_hook(f)
        try:
            with torch.no_grad():
                out = model(**inp, use_cache=False)
        finally:
            h.remove()
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return float(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))

    pairs = []
    for r in sel:
        img = images[r["source_image_id"]]
        g = sg[r["source_image_id"]]
        W, H = g["width"], g["height"]
        x, y, w, h = r["source_reference"]["bbox"]
        crop = img.crop((int(x), int(y), int(x + w), int(y + h)))
        moved = img.copy()
        moved.paste(crop, (int(W - x - w), int(y)))
        hc, mc = capture(prepare(proc, r["question"], img))
        hm, mm = capture(prepare(proc, r["question"], moved))
        pairs.append({"hc": hc, "hm": hm, "mc": mc, "mm": mm,
                      "inp_c": prepare(proc, r["question"], img),
                      "inp_m": prepare(proc, r["question"], moved)})

    D = np.stack([(p["hc"] - p["hm"]).numpy() for p in pairs])
    # SVD of the delta matrix: rows are pairs, columns are dimensions
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    out = {"tag": args.tag, "adapter": args.adapter, "layer": args.layer,
           "n_pairs": len(pairs), "ks": {}, "full_recovery": None}
    ks = [int(k) for k in args.ks.split(",")]
    for k in ks:
        V = torch.tensor(Vt[:k].T, dtype=torch.float32) if k < D.shape[1] else None
        vals = []
        for p in pairs:
            mp = patched(p["inp_m"], p["hm"], p["hc"], V)
            denom = p["mc"] - p["mm"]
            if abs(denom) > 1e-6:
                vals.append((mp - p["mm"]) / denom)
        out["ks"][str(k)] = {"median_R": float(np.median(vals)),
                             "mean_R": float(np.mean(vals)), "n": len(vals)}
        print(k, out["ks"][str(k)])

    outp = ROOT / (args.out or f"results/stage3/subspace_patch_{args.tag}.json")
    json.dump(out, open(outp, "w"), indent=2)
    lines = [f"# Subspace patching ({args.tag}, L{args.layer})", "",
             "| k | median R | mean R |", "|---:|---:|---:|"]
    for k, v in out["ks"].items():
        lines.append(f"| {k} | {v['median_R']:.3f} | {v['mean_R']:.3f} |")
    outp.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
