"""SmolVLM2 arbiter selectivity control (Hewitt & Liang 2019).

Fresh capture of connector (S1) visual tokens for the original and gray
conditions, oracle-box mean pooling, identical probe protocol as
experiments/probe_arbiter.py (StandardScaler + LogisticRegression C=0.05,
5-fold GroupKFold by image id, out-of-fold AUC). Reports real-label AUC
against label-permutation AUC; also reproduces the stored 0.949/0.994.

Output: results/tokenbudget/selectivity_smol_arbiter.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import build_prompt, load_images, load_model, load_processor

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]
GRID = 9  # 384px, patch 14 -> 27x27 patches -> 3x3 pixel shuffle -> 9x9 tokens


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


def cells_of(bbox, W, H, g=GRID):
    x, y, w, h = bbox
    c0 = max(0, min(g - 1, int(np.floor(x / W * g))))
    c1 = max(0, min(g - 1, int(np.ceil((x + w) / W * g)) - 1))
    r0 = max(0, min(g - 1, int(np.floor(y / H * g))))
    r1 = max(0, min(g - 1, int(np.ceil((y + h) / H * g)) - 1))
    c1 = max(c0, c1)
    r1 = max(r0, r1)
    return [r * g + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def capture_s1(model, proc, img, question):
    inp = proc(text=[build_prompt(proc, question)], images=[img],
               return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    cap = {}
    h = model.model.connector.register_forward_hook(
        lambda m, i, o: cap.__setitem__("S1", o.detach().float().cpu()))
    try:
        with torch.no_grad():
            model(**inp, use_cache=False)
    finally:
        h.remove()
    return cap["S1"][0]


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
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--permutations", type=int, default=20)
    ap.add_argument("--out", default="results/tokenbudget/selectivity_smol_arbiter.json")
    args = ap.parse_args()

    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    ids = sorted({str(r[f"{role}_image_id"]) for r in rows
                  for role in ("source", "target")})
    images = load_images(ids)

    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")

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

    feats = {c: {"t": [], "r": []} for c in ("original", "gray")}
    for i, e in enumerate(examples):
        img = images[e["image_id"]]
        cond_imgs = {"original": img,
                     "gray": Image.new("RGB", img.size, (128, 128, 128))}
        for cond, im in cond_imgs.items():
            x = capture_s1(model, proc, im, e["question"])
            feats[cond]["t"].append(x[cells_of(e["bt"], e["W"], e["H"])].mean(0).numpy())
            feats[cond]["r"].append(x[cells_of(e["br"], e["W"], e["H"])].mean(0).numpy())
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(examples)}", flush=True)

    y_t = np.array([e["target_left"] for e in examples])
    y_r = np.array([e["ref_left"] for e in examples])
    groups = np.array([str(e["image_id"]) for e in examples])
    folds = list(GroupKFold(5).split(np.zeros(len(y_t)), groups=groups))
    rng = np.random.default_rng(0)

    out = {"n": len(examples), "permutations": args.permutations,
           "protocol": "S1 connector, oracle-box mean pooling; StandardScaler +"
                       " LogisticRegression(C=0.05, balanced), GroupKFold(5) by"
                       " image_id, out-of-fold AUC",
           "conditions": {}}
    for cond in feats:
        out["conditions"][cond] = {}
        for side, X, y in (("target_left", np.stack(feats[cond]["t"]), y_t),
                           ("reference_left", np.stack(feats[cond]["r"]), y_r)):
            real = probe(X, y, folds)
            perm = [probe(X, rng.permutation(y), folds)
                    for _ in range(args.permutations)]
            out["conditions"][cond][side] = {
                "real_auc": real,
                "permuted_auc_mean": float(np.mean(perm)),
                "permuted_auc_max": float(np.max(perm)),
                "selectivity": real - float(np.mean(perm)),
            }
            print(cond, side, "real", round(real, 3), "perm",
                  round(float(np.mean(perm)), 3), flush=True)

    dst = ROOT / args.out
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
