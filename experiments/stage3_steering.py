"""Stage 3: L15 steering.

Direction d = mean(h_clean - h_corrupted) at the output of layer 15's o_proj on
the last prompt token, estimated on dev pairs. corrupted = the reference object
is mirrored to the other side. We then inject alpha * scale * d at the same
site and measure

  RC: how much of the clean-corrupted margin gap is restored
  QP: whether the true question gains over its opposite

Controls: random direction (same norm), sign-flipped direction, and a direction
orthogonalised against the reference-x axis.

Outputs:
    results/stage3/direction_L15.pt
    results/stage3/steering_rc.json
    results/stage3/steering_qp.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, load_images, load_model, load_processor,
                                text_layers, yes_no_ids)
from experiments.e0_validate import prepare

LAYER = 15
GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(rows, max_per_group):
    counts, out = {}, []
    for r in rows:
        if r["group"] not in set(GROUPS):
            continue
        n = counts.get(r["group"], 0)
        if n >= max_per_group:
            continue
        counts[r["group"]] = n + 1
        out.append(r)
    return out


def oproj(model):
    return text_layers(model)[LAYER].self_attn.o_proj


def capture(model, proc, items, yes, no):
    """Return L15 o_proj last-token outputs and yes/no margins."""
    hs, ms = [], []
    cap = {}

    def f(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        cap["h"] = x[:, -1, :].detach().float().cpu()

    h = oproj(model).register_forward_hook(f)
    try:
        with torch.no_grad():
            for it in items:
                inp = prepare(proc, it["question"], it["image"])
                logits = model(**inp, use_cache=False).logits[:, -1, :]
                lp = torch.log_softmax(logits.float(), -1)
                ms.append(float(torch.logsumexp(lp[:, yes], -1) -
                                torch.logsumexp(lp[:, no], -1)))
                hs.append(cap["h"][0])
    finally:
        h.remove()
    return torch.stack(hs), np.array(ms)


def steer_margins(model, proc, items, yes, no, d, alpha, scale):
    ms = []

    def f(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        x = x.clone()
        x[:, -1, :] = x[:, -1, :] + (alpha * scale) * d.to(device=x.device, dtype=x.dtype)
        return x if not isinstance(out, tuple) else (x,) + out[1:]

    h = oproj(model).register_forward_hook(f)
    try:
        with torch.no_grad():
            for it in items:
                inp = prepare(proc, it["question"], it["image"])
                logits = model(**inp, use_cache=False).logits[:, -1, :]
                lp = torch.log_softmax(logits.float(), -1)
                ms.append(float(torch.logsumexp(lp[:, yes], -1) -
                                torch.logsumexp(lp[:, no], -1)))
    finally:
        h.remove()
    return np.array(ms)


def rc_images(img, box, W, H):
    x, y, w, h = box
    crop = img.crop((int(x), int(y), int(x + w), int(y + h)))
    mh = img.copy()
    mh.paste(crop, (int(W - x - w), int(y)))
    return mh


def estimate_direction(model, proc, pairs, images, sg, yes, no):
    clean_items, corr_items, ref_cx = [], [], []
    for r in pairs:
        iid = r["source_image_id"]
        img = images[iid]
        g = sg[iid]
        W, H = g["width"], g["height"]
        b = r["source_reference"]["bbox"]
        clean_items.append({"question": r["question"], "image": img})
        corr_items.append({"question": r["question"], "image": rc_images(img, b, W, H)})
        ref_cx.append((b[0] + b[2] / 2) / W)
    hc, _ = capture(model, proc, clean_items, yes, no)
    hk, _ = capture(model, proc, corr_items, yes, no)
    delta = hc - hk
    d = delta.mean(0)
    d = d / d.norm().clamp_min(1e-6)
    scale = float(delta.norm(dim=1).median())
    # reference-x axis: ridge from clean activations to ref_cx
    X = hc.numpy().astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    y = np.array(ref_cx)
    A = Xs.T @ Xs + 1e3 * np.eye(Xs.shape[1])
    p = np.linalg.solve(A, Xs.T @ (y - y.mean()))
    p = p / (np.linalg.norm(p) + 1e-9)
    return d, scale, torch.tensor(p, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["rc", "qp"], required=True)
    ap.add_argument("--dev-pairs", default="data/derived/spatial_pairs_dev.jsonl")
    ap.add_argument("--test-pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--qpairs", default="data/derived/spatial_qpairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=20)
    ap.add_argument("--dev-per-group", type=int, default=10)
    ap.add_argument("--alphas", default="0,1,2,4")
    ap.add_argument("--directions", default="d,random,orthogonal,neg")
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global LAYER
    LAYER = args.layer
    dev = select(read_jsonl(ROOT / args.dev_pairs), args.dev_per_group)
    test = select(read_jsonl(ROOT / args.test_pairs), args.max_per_group)
    qp_rows = read_jsonl(ROOT / args.qpairs)
    ids = sorted({r[f"{role}_image_id"] for r in dev for role in ("source", "target")}
                 | {r[f"{role}_image_id"] for r in test for role in ("source", "target")}
                 | {r["image_id"] for r in qp_rows})
    images = load_images(ids)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    yes, no = yes_no_ids(proc)

    d, scale, p = estimate_direction(model, proc, dev, images, sg, yes, no)
    torch.save({"d": d, "scale": scale, "p": p, "layer": LAYER},
               ROOT / (f"results/stage3/direction_L{LAYER}"
                       + ("_full.pt" if args.adapter else ".pt")))
    rng = np.random.default_rng(0)
    rand = torch.tensor(rng.normal(size=d.shape), dtype=torch.float32)
    rand = rand / rand.norm()
    orth = d - float(d @ p) * p
    orth = orth / orth.norm().clamp_min(1e-6)
    all_dirs = {"d": d, "random": rand, "orthogonal": orth, "neg": -d}
    dirs = {k: all_dirs[k] for k in args.directions.split(",") if k in all_dirs}

    alphas = [float(a) for a in args.alphas.split(",")]
    out = {"layer": LAYER, "scale": scale, "n_test_pairs": len(test),
           "cos_d_refx": float(d @ p), "alphas": alphas, "directions": {}}

    if args.task == "rc":
        clean_items, corr_items, meta = [], [], []
        for r in test:
            for role in ("source", "target"):
                iid = r[f"{role}_image_id"]
                img = images[iid]
                g = sg[iid]
                W, H = g["width"], g["height"]
                b = r[f"{role}_reference"]["bbox"]
                clean_items.append({"question": r["question"], "image": img})
                corr_items.append({"question": r["question"],
                                   "image": rc_images(img, b, W, H)})
                meta.append({"pair_id": r["pair_id"], "role": role})
        m0 = steer_margins(model, proc, clean_items, yes, no, d, 0.0, scale)
        m0c = steer_margins(model, proc, corr_items, yes, no, d, 0.0, scale)
        gap = m0 - m0c
        out["base"] = {"clean_margin": float(m0.mean()),
                       "corr_margin": float(m0c.mean()),
                       "gap": float(gap.mean())}
        for name, vec in dirs.items():
            rec = {}
            for a in ([0.0, 1.0] if name != "d" else alphas):
                if a == 0.0:
                    mc = m0c
                else:
                    mc = steer_margins(model, proc, corr_items, yes, no, vec, a, scale)
                delta = mc - m0c
                rec[f"alpha_{a}"] = {
                    "clean_margin": float(m0.mean()),
                    "corr_margin_base": float(m0c.mean()),
                    "corr_margin_steered": float(mc.mean()),
                    "delta_corr": float(delta.mean()),
                    "recovered_frac": float(delta.mean() / gap.mean()) if abs(gap.mean()) > 1e-6 else None,
                    "pref_clean_gt_corr": float(np.mean(m0 > mc)),
                }
            out["directions"][name] = rec
        outp = ROOT / (args.out or "results/stage3/steering_rc.json")
    else:
        qp = qp_rows
        items = [{"question": r["question"], "image": images[r["image_id"]]} for r in qp]
        base = np.zeros(len(qp))
        for name, vec in dirs.items():
            rec = {}
            for a in ([0.0, 1.0] if name != "d" else alphas):
                m = steer_margins(model, proc, items, yes, no, vec, a, scale)
                by = {}
                for r, s in zip(qp, m):
                    key = r["pair_id"].rsplit(":", 1)[0]
                    by.setdefault(key, {})[r["pair_id"].rsplit(":", 1)[1]] = s
                vals = [1.0 if v["true"] > v["opp"] else 0.0
                        for v in by.values() if "true" in v and "opp" in v]
                rec[f"alpha_{a}"] = {"pair_pref": float(np.mean(vals)),
                                     "n_pairs": len(vals)}
            out["directions"][name] = rec
        outp = ROOT / (args.out or "results/stage3/steering_qp.json")

    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    lines = [f"# L15 steering: {args.task}", "",
             f"cos(d, ref-x axis) = {out['cos_d_refx']:.3f}, scale = {scale:.3f}", "",
             "| direction | alpha | " + ("pair pref" if args.task == "qp" else
                                          "delta corr margin | recovered frac | pref(clean>corr)"),
             "|---|---:|---:|"]
    for name, rec in out["directions"].items():
        for k, v in rec.items():
            if args.task == "qp":
                lines.append(f"| {name} | {k.split('_')[1]} | {v['pair_pref']:.3f} |")
            else:
                lines.append(f"| {name} | {k.split('_')[1]} | {v['delta_corr']:.3f} | "
                             f"{v['recovered_frac']} | {v['pref_clean_gt_corr']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
