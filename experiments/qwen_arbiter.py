"""Qwen2-VL arbitration: does a visual-token probe read position or content?

Mirrors experiments/probe_arbiter.py and experiments/crop_reencode.py for
Qwen2-VL, whose vision tower and language layers have a different interface.

Conditions: original, uniform gray, shuffled 16x16 patches, target box painted
gray. A probe on oracle-box pooled visual tokens predicts which half of the
image the object came from. If gray and shuffled stay high, the probe reads the
token's grid position, not object content. Crop re-encoding removes the grid
entirely and is the decisive control.

Outputs:
    results/tokenbudget/qwen_arbiter.json
    results/tokenbudget/qwen_arbiter_features.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import build_prompt, load_images  # noqa: E402

MODEL = "models/Qwen2-VL-2B-Instruct"
IMAGE_TOKEN_ID = 151655
LAYERS = [8, 12, 16, 20]
STAGES = ["V"] + [f"L{i}" for i in LAYERS]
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


def shuffle_patches(img, grid=16, seed=0):
    w, h = img.size
    pw, ph = w // grid, h // grid
    tiles = [img.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph))
             for r in range(grid) for c in range(grid)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tiles))
    out = Image.new("RGB", (pw * grid, ph * grid))
    for i, idx in enumerate(perm):
        out.paste(tiles[idx], ((i % grid) * pw, (i // grid) * ph))
    return out


def grid_of(inp, n_vis):
    t, h, w = [int(x) for x in inp["image_grid_thw"][0]]
    gh, gw = h // 2, w // 2
    if gh * gw * t != n_vis:
        raise ValueError(f"grid {gh}x{gw} does not match {n_vis} visual tokens")
    return gh, gw


def cells_of(bbox, W, H, gh, gw):
    x, y, w, h = bbox
    c0 = int(np.floor(x / W * gw))
    c1 = int(np.ceil((x + w) / W * gw)) - 1
    r0 = int(np.floor(y / H * gh))
    r1 = int(np.ceil((y + h) / H * gh)) - 1
    c0 = max(0, min(gw - 1, c0))
    r0 = max(0, min(gh - 1, r0))
    c1 = max(c0, min(gw - 1, c1))
    r1 = max(r0, min(gh - 1, r1))
    return [r * gw + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def capture(model, proc, img, question):
    inp = proc(text=[build_prompt(proc, question)], images=[img],
               return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    pos = (inp["input_ids"][0] == IMAGE_TOKEN_ID).nonzero().flatten().to("cuda")
    cap, handles = {}, []

    def vis_hook(m, i, o):
        v = o[0] if isinstance(o, (tuple, list)) else getattr(o, "last_hidden_state", o)
        if v.dim() == 3:
            v = v.reshape(-1, v.shape[-1])
        cap["V"] = v.detach().float().cpu()

    merger = getattr(model.model.visual, "merger", None)
    if merger is not None:
        handles.append(merger.register_forward_hook(vis_hook))
    else:
        handles.append(model.model.visual.register_forward_hook(vis_hook))

    for li in LAYERS:
        def make(i):
            def f(mod, a, k):
                x = k.get("hidden_states", a[0] if a else None)
                cap[f"L{i}"] = x[0].index_select(0, pos).detach().float().cpu()
            return f
        handles.append(model.model.language_model.layers[li]
                       .register_forward_pre_hook(make(li), with_kwargs=True))
    try:
        with torch.no_grad():
            model(**inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    gh, gw = grid_of(inp, cap["V"].shape[0])
    return cap, gh, gw


def crop_of(img, bbox, pad=0.10):
    W, H = img.size
    x, y, w, h = bbox
    box = (max(0, x - pad * w), max(0, y - pad * h),
           min(W, x + w + pad * w), min(H, y + h + pad * h))
    return img.crop(tuple(int(round(v)) for v in box))


def encode_crop(model, proc, img, question):
    cap, _, _ = capture(model, proc, img, question)
    return cap["V"].mean(0).numpy(), {k: v.mean(0).numpy() for k, v in cap.items()}


def probe(X, y, folds):
    sc = np.full(len(y), np.nan)
    for tr, te in folds:
        m = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000)
        clf.fit(m.transform(X[tr]), y[tr])
        sc[te] = clf.decision_function(m.transform(X[te]))
    return float(roc_auc_score(y, sc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--max-pixels", type=int, default=384 * 384)
    ap.add_argument("--out", default="results/tokenbudget/qwen_arbiter.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    if args.limit:
        rows = rows[: args.limit]
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    ids = sorted({r[f"{role}_image_id"] for r in rows
                  for role in ("source", "target")})
    images = load_images(ids)

    proc = AutoProcessor.from_pretrained(args.model)
    proc.image_processor.max_pixels = args.max_pixels
    proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}).eval()

    examples = []
    for r in rows:
        for role in ("source", "target"):
            iid = r[f"{role}_image_id"]
            g = sg[iid]
            W, H = g["width"], g["height"]
            bt = r[f"{role}_target"]["bbox"]
            br = r[f"{role}_reference"]["bbox"]
            ct = (bt[0] + bt[2] / 2) / W
            cx_r = (br[0] + br[2] / 2) / W
            examples.append({
                "pair_id": r["pair_id"], "role": role, "image_id": iid,
                "question": r["question"], "bt": bt, "br": br,
                "W": W, "H": H,
                "target_left": int(ct < 0.5),
                "ref_left": int(cx_r < 0.5),
                "relation": int(ct < cx_r),
                "target_cx": ct,
            })

    conds = ("original", "gray", "shuffled", "target_gray")
    feats = {c: {s: {"t": [], "r": []} for s in STAGES} for c in conds}
    crops = {"target": [], "reference": []}

    for i, e in enumerate(examples):
        img = images[e["image_id"]]
        W, H = e["W"], e["H"]
        tg = img.copy()
        ImageDraw.Draw(tg).rectangle(
            (e["bt"][0], e["bt"][1], e["bt"][0] + e["bt"][2],
             e["bt"][1] + e["bt"][3]), fill=(128, 128, 128))
        cond_imgs = {
            "original": img,
            "gray": Image.new("RGB", img.size, (128, 128, 128)),
            "shuffled": shuffle_patches(img),
            "target_gray": tg,
        }
        for cond, im in cond_imgs.items():
            cap, gh, gw = capture(model, proc, im, e["question"])
            ci_t = cells_of(e["bt"], W, H, gh, gw)
            ci_r = cells_of(e["br"], W, H, gh, gw)
            for s in STAGES:
                f = cap[s]
                feats[cond][s]["t"].append(f[ci_t].mean(0).numpy())
                feats[cond][s]["r"].append(f[ci_r].mean(0).numpy())

        for name, box in (("target", e["bt"]), ("reference", e["br"])):
            cf, _ = encode_crop(model, proc, crop_of(img, box), e["question"])
            crops[name].append(cf)

        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(examples)}", flush=True)

    y_t = np.array([e["target_left"] for e in examples])
    y_r = np.array([e["ref_left"] for e in examples])
    y_rel = np.array([e["relation"] for e in examples])
    groups = np.array([str(e["image_id"]) for e in examples])
    folds = list(GroupKFold(5).split(np.zeros(len(y_t)), groups=groups))

    out = {"n": len(examples), "max_pixels": args.max_pixels,
           "conditions": {}}
    for cond in conds:
        out["conditions"][cond] = {}
        for s in STAGES:
            out["conditions"][cond][s] = {
                "target_left": probe(np.stack(feats[cond][s]["t"]), y_t, folds),
                "reference_left": probe(np.stack(feats[cond][s]["r"]), y_r, folds),
            }
        print(cond, {s: round(out["conditions"][cond][s]["target_left"], 3)
                     for s in STAGES}, flush=True)

    Xt = np.stack(crops["target"])
    Xr = np.stack(crops["reference"])
    out["crop_reencode"] = {
        "abs_side_from_target_crop": probe(Xt, y_t, folds),
        "abs_side_from_reference_crop": probe(Xr, y_r, folds),
        "relation_from_target_ref_crop": probe(np.hstack([Xt, Xr]), y_rel, folds),
    }
    print("crop", {k: round(v, 3) for k, v in out["crop_reencode"].items()},
          flush=True)

    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    torch.save({"examples": examples, "feats": feats, "crops": crops},
               dst.with_suffix(".pt"))
    print("saved", dst)


if __name__ == "__main__":
    main()
