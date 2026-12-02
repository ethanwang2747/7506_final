"""Per-group comparison of the single-box rule and the base model."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    counts, sel = {}, []
    for r in rows:
        if r["group"] not in GROUPS:
            continue
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)

    geo = {}
    for r in sel:
        for role in ("source", "target"):
            g = sg[r[f"{role}_image_id"]]
            t = r[f"{role}_target"]["bbox"]
            geo[(r["pair_id"], role)] = (t[0] + t[2] / 2) / g["width"]

    d = json.load(open(ROOT / "results/sft/eval_relation_base.json"))
    meta, margins = d["meta"], np.array(d["margins"])

    out = {}
    for gname in GROUPS:
        idx = [i for i, x in enumerate(meta) if x["group"] == gname]
        y = np.array([meta[i]["label"] for i in idx])
        cx = np.array([geo[(meta[i]["pair_id"], meta[i]["role"])] for i in idx])
        sign = -1.0 if "to the left of" in gname else 1.0
        rule = sign * (cx - 0.5)
        out[gname] = {
            "n": len(idx),
            "rule_auc": float(roc_auc_score(y, rule)),
            "model_auc": float(roc_auc_score(y, margins[idx])),
            "rule_acc": float(np.mean((rule > 0) == y)),
            "model_acc": float(np.mean((margins[idx] > 0) == y)),
        }
        print(f"{gname:32s} n={len(idx)} rule {out[gname]['rule_auc']:.3f} "
              f"| model {out[gname]['model_auc']:.3f}")

    json.dump(out, open(ROOT / "results/stage3/per_group_rule.json", "w"), indent=2)


if __name__ == "__main__":
    main()
