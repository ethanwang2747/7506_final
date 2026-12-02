"""Crop re-encode arbitration: does content-only encoding know where the object was?

If a probe on mean-pooled connector features of a *cropped object* still predicts
which half of the original image it came from, the probe is reading position, not
content. This is the decisive control that the gray-image test cannot give: the
crop has no coordinates, no patch index, and no surrounding layout.

Also probes the relation from concatenated target/reference content features.

Outputs:
    results/stage3/crop_reencode.json
    results/stage3/crop_reencode.md
    results/stage3/crop_reencode_features.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, load_images, load_model, load_processor
from experiments.e0_validate import prepare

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="results/stage3/crop_reencode.json")
    args = ap.parse_args()

    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    image_ids = sorted({r[f"{role}_image_id"] for r in rows for role in ("source", "target")})
    images = load_images(image_ids)
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")

    cap = {}
    h = model.model.connector.register_forward_hook(
        lambda m, i, o: cap.__setitem__("c", o.detach().float().mean(dim=1)))
    feats, meta = [], []
    try:
        with torch.no_grad():
            for r in rows:
                for role in ("source", "target"):
                    img = images[r[f"{role}_image_id"]]
                    for which in ("target", "reference"):
                        b = r[f"{role}_{which}"]["bbox"]
                        crop = img.crop((int(b[0]), int(b[1]),
                                         int(b[0] + b[2]), int(b[1] + b[3])))
                        inp = prepare(proc, "Is the object on the left half of the image?", crop)
                        model(**inp, use_cache=False)
                        feats.append(cap["c"][0].cpu())
                        meta.append({"pair_id": r["pair_id"], "role": role,
                                     "which": which, "image_id": r[f"{role}_image_id"]})
    finally:
        h.remove()

    X = torch.stack(feats).numpy()
    torch.save({"X": torch.tensor(X), "meta": meta},
               ROOT / "results/stage3/crop_reencode_features.pt")

    # geometry
    def cx_of(r, role, which):
        W = sg[r[f"{role}_image_id"]]["width"]
        b = r[f"{role}_{which}"]["bbox"]
        return (b[0] + b[2] / 2) / W

    idx = {(m["pair_id"], m["role"], m["which"]): i for i, m in enumerate(meta)}
    rows_by_id = {r["pair_id"]: r for r in rows}

    def probe_auc(Xp, y, groups):
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(Xp, y, groups):
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(Xp[tr], y[tr])
            oof[te] = clf.decision_function(Xp[te])
        return float(roc_auc_score(y, oof)), oof

    # 1) absolute side from the target crop alone
    Xt, yt, gt = [], [], []
    for r in rows:
        for role in ("source", "target"):
            i = idx[(r["pair_id"], role, "target")]
            Xt.append(X[i])
            yt.append(1.0 if cx_of(r, role, "target") < 0.5 else 0.0)
            gt.append(r[f"{role}_image_id"])
    Xt = np.array(Xt)
    auc_side, _ = probe_auc(Xt, np.array(yt), np.array(gt))

    # 2) relation from concatenated target/reference content features
    Xr, yr, gr = [], [], []
    for r in rows:
        for role in ("source", "target"):
            it = idx[(r["pair_id"], role, "target")]
            ir = idx[(r["pair_id"], role, "reference")]
            Xr.append(np.concatenate([X[it], X[ir]]))
            left = cx_of(r, role, "target") < cx_of(r, role, "reference")
            yr.append(1.0 if left else 0.0)
            gr.append(r[f"{role}_image_id"])
    Xr = np.array(Xr)
    auc_rel, _ = probe_auc(Xr, np.array(yr), np.array(gr))

    out = {"n_objects": len(meta), "n_pairs": len(rows),
           "abs_side_from_target_crop_auc": auc_side,
           "relation_from_target_ref_crop_auc": auc_rel,
           "note": "crop-only input has no coordinates and no patch index"}
    outp = ROOT / args.out
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Crop re-encode arbitration", "",
             "| probe | input | AUC |", "|---|---|---:|",
             f"| absolute side | target crop only | {auc_side:.3f} |",
             f"| left-of relation | target+reference crops | {auc_rel:.3f} |", "",
             "Chance level 0.5. No coordinates, no patch index, no surrounding layout."]
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
