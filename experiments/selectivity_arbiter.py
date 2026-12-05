"""Selectivity control for the arbiter probe (Hewitt & Liang 2019).

Reuses the cached Qwen arbiter features (results/tokenbudget/qwen_arbiter.pt)
and the identical probe protocol (StandardScaler + LogisticRegression C=0.05,
5-fold GroupKFold by image id, out-of-fold AUC). Compares the real-label AUC
against the mean AUC under label permutation. Selectivity = real - permuted.

Output: results/tokenbudget/selectivity_arbiter.json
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

STAGES = ["V", "L8", "L12", "L16", "L20"]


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
    ap.add_argument("--features", default="results/tokenbudget/qwen_arbiter.pt")
    ap.add_argument("--permutations", type=int, default=20)
    ap.add_argument("--out", default="results/tokenbudget/selectivity_arbiter.json")
    args = ap.parse_args()

    p = torch.load(ROOT / args.features, map_location="cpu", weights_only=False)
    examples = p["examples"]
    feats = p["feats"]
    y = np.array([e["target_left"] for e in examples])
    groups = np.array([str(e["image_id"]) for e in examples])
    folds = list(GroupKFold(5).split(np.zeros(len(y)), groups=groups))

    rng = np.random.default_rng(0)
    out = {"n": len(examples), "permutations": args.permutations,
           "protocol": "StandardScaler + LogisticRegression(C=0.05, balanced),"
                       " GroupKFold(5) by image_id, out-of-fold AUC",
           "conditions": {}}
    for cond, stages in feats.items():
        out["conditions"][cond] = {}
        for s in STAGES:
            if s not in stages or not stages[s]["t"]:
                continue
            X = np.stack(stages[s]["t"])
            real = probe(X, y, folds)
            perm = [probe(X, rng.permutation(y), folds)
                    for _ in range(args.permutations)]
            out["conditions"][cond][s] = {
                "real_auc": real,
                "permuted_auc_mean": float(np.mean(perm)),
                "permuted_auc_max": float(np.max(perm)),
                "selectivity": real - float(np.mean(perm)),
            }
            print(cond, s, "real", round(real, 3), "perm",
                  round(float(np.mean(perm)), 3), flush=True)

    dst = ROOT / args.out
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
