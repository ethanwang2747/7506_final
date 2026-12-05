"""Does Qwen's answer depend on the reference object's image tokens?

Zero the image-token hidden states that fall inside the target box, the
reference box, or a random region of the same size, at the decoder input
(layer 0) or at a chosen decoder layer. The comparison metric is the
within-pair margin gap (source minus target): if zeroing the reference shrinks
the gap but zeroing the target or a random region does not, the comparison
actually reads the reference.

Outputs:
    results/tokenbudget/qwen_ablation.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import build_prompt, load_images, yes_no_ids  # noqa: E402

IMAGE_TOKEN_ID = 151655
GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(rows, max_per_group):
    counts, out, gs = {}, [], set(GROUPS)
    for r in rows:
        if r["group"] not in gs:
            continue
        n = counts.get(r["group"], 0)
        if n >= max_per_group:
            continue
        counts[r["group"]] = n + 1
        out.append(r)
    return out


def cells_of(bbox, W, H, gh, gw):
    x, y, w, h = bbox
    c0 = max(0, min(gw - 1, int(np.floor(x / W * gw))))
    c1 = max(c0, min(gw - 1, int(np.ceil((x + w) / W * gw)) - 1))
    r0 = max(0, min(gh - 1, int(np.floor(y / H * gh))))
    r1 = max(r0, min(gh - 1, int(np.ceil((y + h) / H * gh)) - 1))
    return [r * gw + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen2-VL-2B-Instruct")
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--max-pixels", type=int, default=384 * 384)
    ap.add_argument("--out", default="results/tokenbudget/qwen_ablation.json")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    images = load_images(sorted({r[f"{role}_image_id"] for r in rows
                                 for role in ("source", "target")}))

    proc = AutoProcessor.from_pretrained(args.model)
    proc.image_processor.max_pixels = args.max_pixels
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes, no = yes_no_ids(proc)
    emb_mod = model.get_input_embeddings()
    layer_mod = model.model.language_model.layers[args.layer - 1]

    rng = np.random.default_rng(0)
    ex = []
    for r in rows:
        for role in ("source", "target"):
            iid = r[f"{role}_image_id"]
            g = sg[iid]
            ex.append({"pair": r["pair_id"], "role": role, "image_id": iid,
                       "question": r["question"],
                       "bt": r[f"{role}_target"]["bbox"],
                       "br": r[f"{role}_reference"]["bbox"],
                       "W": g["width"], "H": g["height"],
                       "label": 1 if r[f"{role}_gold"] == "yes" else 0})

    def margin(img, question, zero_cells):
        inp = proc(text=[build_prompt(proc, question)], images=[img],
                   return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        ids = inp["input_ids"][0]
        ipos = (ids == IMAGE_TOKEN_ID).nonzero().flatten()
        first = int(ipos[0])
        t, h, w = [int(x) for x in inp["image_grid_thw"][0]]
        gh, gw = h // 2, w // 2
        handles = []
        if zero_cells is not None:
            pos = torch.tensor([first + c for c in zero_cells], dtype=torch.long, device="cuda")

            def zero_out(x):
                x = x.clone()
                x[0].index_fill_(0, pos, 0.0)
                return x

            if args.layer == 0:
                handles.append(emb_mod.register_forward_hook(
                    lambda m, i, o: zero_out(o)))
            else:
                def lh(m, i, o):
                    if isinstance(o, tuple):
                        return (zero_out(o[0]),) + o[1:]
                    return zero_out(o)
                handles.append(layer_mod.register_forward_hook(lh))
        try:
            with torch.no_grad():
                out = model(**inp, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return float(torch.logsumexp(lp[:, yes], -1)
                     - torch.logsumexp(lp[:, no], -1)), (gh, gw)

    res = {k: [] for k in ("base", "target", "reference", "random")}
    for i, e in enumerate(ex):
        img = images[e["image_id"]]
        m0, (gh, gw) = margin(img, e["question"], None)
        ct = cells_of(e["bt"], e["W"], e["H"], gh, gw)
        cr = cells_of(e["br"], e["W"], e["H"], gh, gw)
        k = len(ct)
        pool = [c for c in range(gh * gw) if c not in set(ct) | set(cr)]
        rnd = list(rng.choice(pool, size=min(k, len(pool)), replace=False))
        res["base"].append(m0)
        res["target"].append(margin(img, e["question"], ct)[0])
        res["reference"].append(margin(img, e["question"], cr)[0])
        res["random"].append(margin(img, e["question"], rnd)[0])
        if (i + 1) % 60 == 0:
            print(f"  {i + 1}/{len(ex)}", flush=True)

    pairs = {}
    for e, r in zip(ex, range(len(ex))):
        pairs.setdefault(e["pair"], {})[e["role"]] = r
    out = {"layer": args.layer, "n": len(ex),
           "conditions": {}, "pair_gap": {}}
    for k, v in res.items():
        m = np.array(v)
        out["conditions"][k] = {
            "mean_margin": float(m.mean()),
            "acc": float(((m > 0).astype(int)
                          == np.array([e["label"] for e in ex])).mean()),
        }
    for k in ("target", "reference", "random"):
        gaps_base, gaps_cond = [], []
        for p, idx in pairs.items():
            if "source" not in idx or "target" not in idx:
                continue
            s, t = idx["source"], idx["target"]
            gaps_base.append(res["base"][s] - res["base"][t])
            gaps_cond.append(res[k][s] - res[k][t])
        gb, gc = np.array(gaps_base), np.array(gaps_cond)
        out["pair_gap"][k] = {
            "n_pairs": len(gb),
            "gap_base": float(gb.mean()),
            "gap_zeroed": float(gc.mean()),
            "delta_gap": float((gc - gb).mean()),
            "pref_base": float((gb > 0).mean()),
            "pref_zeroed": float((gc > 0).mean()),
        }
        print(k, {kk: round(vv, 3) for kk, vv in out["pair_gap"][k].items()},
              flush=True)
    for k, v in out["conditions"].items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()}, flush=True)

    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
