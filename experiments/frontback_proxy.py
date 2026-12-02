"""2D proxy baselines for the front/back human annotations.

For each question we score "how front" the target is from 2D cues only:
    cy      lower in the image = closer
    area    larger box = closer
    bottom  lower bottom edge = closer
For a "behind" question the sign flips. A high proxy AUC means the human
front/back label is largely explained by 2D layout, i.e. another shortcut.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/frontback_qp_test.jsonl")]
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    feats, y, groups = [], [], []
    for r in rows:
        _, image_id, oid, other_id, _ = r["pair_id"].split(":")
        g = sg[image_id]
        W, H = g["width"], g["height"]
        o = g["objects"][oid]
        cx = (o["x"] + o["w"] / 2) / W
        cy = (o["y"] + o["h"] / 2) / H
        area = (o["w"] * o["h"]) / (W * H)
        bottom = (o["y"] + o["h"]) / H
        sign = 1.0 if "in front of" in r["question"] else -1.0
        feats.append([sign * (0.5 - cy), sign * area, sign * (0.5 - bottom)])
        y.append(r["label"])
        groups.append(image_id)
    X = np.array(feats)
    y = np.array(y)
    groups = np.array(groups)

    out = {"n_examples": len(y), "n_pairs": len(y) // 2}
    for i, name in enumerate(["cy", "area", "bottom"]):
        out[name] = float(roc_auc_score(y, X[:, i]))
    # combined 2D proxy, grouped CV
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.decision_function(X[te])
    out["combined"] = float(roc_auc_score(y, oof))
    # pair preference for the combined proxy
    by = {}
    for r, s in zip(rows, oof):
        base = r["pair_id"].rsplit(":", 1)[0]
        by.setdefault(base, {})[r["pair_id"].rsplit(":", 1)[1]] = s
    pref = [1.0 if v["true"] > v["opp"] else 0.0 for v in by.values() if "true" in v]
    out["combined_pair_pref"] = float(np.mean(pref))

    outp = ROOT / "results/stage3/frontback_proxy.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Front/back 2D proxy baselines", "",
             f"n = {out['n_examples']} examples ({out['n_pairs']} pairs)", "",
             "| proxy | AUC |", "|---|---:|",
             f"| target cy (lower = front) | {out['cy']:.3f} |",
             f"| target area (larger = front) | {out['area']:.3f} |",
             f"| target bottom edge | {out['bottom']:.3f} |",
             f"| combined (grouped CV) | {out['combined']:.3f} |", "",
             f"combined pair preference: {out['combined_pair_pref']:.3f}"]
    outp.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
