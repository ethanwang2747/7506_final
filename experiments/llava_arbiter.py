"""LLaVA-1.5 arbiter: does a visual-token probe read position or content?

Mirrors experiments/qwen_arbiter.py and experiments/smol_arbiter.py for
LLaVA-1.5-7B: CLIP ViT-L/14 at 336px with learned absolute position
embeddings, projector -> 24x24 = 576 visual tokens. This is the classic
additive-PE interface; the taxonomy predicts the gray-image probe stays high
or rises, and crop re-encoding puts it at chance.

Geometry: the CLIP processor resizes the shorter side to 336 and center-crops
to 336x336, so box->cell mapping must account for scale and crop offset.

Probe: StandardScaler + LogisticRegression(C=0.05), 5-fold GroupKFold by
image id, out-of-fold AUC, target/reference side of the oracle box.

Output: results/tokenbudget/llava_arbiter.json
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

from experiments.common import load_images

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]
SIZE = 336
GRID = 24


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


def geom(W, H):
    """CLIP resize (shortest side -> SIZE) + center crop to SIZExSIZE."""
    s = SIZE / min(W, H)
    if W <= H:  # crop top/bottom
        off_x, off_y = 0.0, (H * s - SIZE) / 2
    else:
        off_x, off_y = (W * s - SIZE) / 2, 0.0
    return s, off_x, off_y


def cells_of(bbox, W, H, g=GRID):
    s, off_x, off_y = geom(W, H)
    x0 = (bbox[0] * s - off_x) / SIZE
    y0 = (bbox[1] * s - off_y) / SIZE
    x1 = ((bbox[0] + bbox[2]) * s - off_x) / SIZE
    y1 = ((bbox[1] + bbox[3]) * s - off_y) / SIZE
    c0 = max(0, min(g - 1, int(np.floor(x0 * g))))
    c1 = max(0, min(g - 1, int(np.ceil(x1 * g)) - 1))
    r0 = max(0, min(g - 1, int(np.floor(y0 * g))))
    r1 = max(0, min(g - 1, int(np.ceil(y1 * g)) - 1))
    c1 = max(c0, c1)
    r1 = max(r0, r1)
    return [r * g + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def capture_proj(model, proc, img, question):
    text = (f"USER: <image>\n{question}\n"
            f"Answer with a single word, yes or no. ASSISTANT:")
    inp = proc(text=text, images=img, return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    vt_mod = getattr(model, "vision_tower", None) or model.model.vision_tower
    mm_proj = getattr(model, "multi_modal_projector", None) or model.model.multi_modal_projector
    with torch.no_grad():
        pv = inp["pixel_values"]
        if pv.dim() == 5:
            pv = pv[:, 0]
        vt = vt_mod(pv.to(vt_mod.dtype), output_hidden_states=False)
    feats = vt.last_hidden_state[:, 1:, :]  # drop CLS
    with torch.no_grad():
        proj = mm_proj(feats)
    return proj[0].detach().float().cpu()


def crop_of(img, bbox, pad=0.10):
    W, H = img.size
    x, y, w, h = bbox
    box = (max(0, x - pad * w), max(0, y - pad * h),
           min(W, x + w + pad * w), min(H, y + h + pad * h))
    return img.crop(tuple(int(round(v)) for v in box))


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
    ap.add_argument("--model", default="models/llava-1.5-7b-hf")
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="results/tokenbudget/llava_arbiter.json")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    ids = sorted({str(r[f"{role}_image_id"]) for r in rows
                  for role in ("source", "target")})
    images = load_images(ids)

    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}).eval()

    examples = []
    for r in rows:
        for role in ("source", "target"):
            iid = str(r[f"{role}_image_id"])
            g = sg[iid]
            W, H = g["width"], g["height"]
            bt = r[f"{role}_target"]["bbox"]
            br = r[f"{role}_reference"]["bbox"]
            ct = (bt[0] + bt[2] / 2) / W
            cx_r = (br[0] + br[2] / 2) / W
            examples.append({"image_id": iid, "question": r["question"],
                             "bt": bt, "br": br, "W": W, "H": H,
                             "target_left": int(ct < 0.5),
                             "ref_left": int(cx_r < 0.5)})

    conds = ("original", "gray", "shuffled", "target_gray")
    feats = {c: {"t": [], "r": []} for c in conds}
    crops = {"target": [], "reference": []}

    for i, e in enumerate(examples):
        img = images[e["image_id"]]
        tg = img.copy()
        ImageDraw.Draw(tg).rectangle(
            (e["bt"][0], e["bt"][1], e["bt"][0] + e["bt"][2],
             e["bt"][1] + e["bt"][3]), fill=(128, 128, 128))
        cond_imgs = {"original": img,
                     "gray": Image.new("RGB", img.size, (128, 128, 128)),
                     "shuffled": shuffle_patches(img),
                     "target_gray": tg}
        for cond, im in cond_imgs.items():
            x = capture_proj(model, proc, im, e["question"])
            if x.shape[0] != GRID * GRID:
                raise ValueError(f"unexpected token count {x.shape[0]}")
            feats[cond]["t"].append(x[cells_of(e["bt"], e["W"], e["H"])].mean(0).numpy())
            feats[cond]["r"].append(x[cells_of(e["br"], e["W"], e["H"])].mean(0).numpy())
        for name, box in (("target", e["bt"]), ("reference", e["br"])):
            x = capture_proj(model, proc, crop_of(img, box), e["question"])
            crops[name].append(x.mean(0).numpy())
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(examples)}", flush=True)

    y_t = np.array([e["target_left"] for e in examples])
    y_r = np.array([e["ref_left"] for e in examples])
    groups = np.array([str(e["image_id"]) for e in examples])
    folds = list(GroupKFold(5).split(np.zeros(len(y_t)), groups=groups))

    out = {"n": len(examples), "model": args.model, "conditions": {}}
    for cond in conds:
        out["conditions"][cond] = {
            "target_left": probe(np.stack(feats[cond]["t"]), y_t, folds),
            "reference_left": probe(np.stack(feats[cond]["r"]), y_r, folds)}
        print(cond, {k: round(v, 3) for k, v in out["conditions"][cond].items()},
              flush=True)
    out["crop_reencode"] = {
        "abs_side_from_target_crop": probe(np.stack(crops["target"]), y_t, folds),
        "abs_side_from_reference_crop": probe(np.stack(crops["reference"]), y_r, folds)}
    print("crop", {k: round(v, 3) for k, v in out["crop_reencode"].items()},
          flush=True)

    dst = ROOT / args.out
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
