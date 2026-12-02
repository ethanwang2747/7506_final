"""Single-box rule: predict the relation from the target's absolute x only.

This is the shortcut baseline for the six spatial groups. It never looks at the
reference object, so any model score that does not beat it is not evidence of
comparison. Also reports same-half / diff-half breakdowns for the rule and for
existing adapter evaluations (margins are reused, no GPU needed).

Outputs:
    results/diagnostics/single_box_rule.json
    results/diagnostics/single_box_rule.md
"""

import argparse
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

EVALS = {
    "base": "results/sft/eval_relation_base.json",
    "side_only": "results/sft/eval_relation_side_only.json",
    "relation_only": "results/sft/eval_relation_relation_only.json",
    "full": "results/sft/eval_relation_full.json",
    "qp_pair": "results/sft/eval_relation_qp_pair.json",
    "qp_ce": "results/sft/eval_relation_qp_ce.json",
    "qp_combo": "results/sft/eval_relation_qp_combo.json",
    "qp_cal": "results/sft/eval_relation_qp_cal.json",
    "qp_both": "results/sft/eval_relation_qp_both.json",
}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(records, max_per_group):
    counts, out = {}, []
    for r in records:
        if r["group"] not in set(GROUPS):
            continue
        n = counts.get(r["group"], 0)
        if max_per_group and n >= max_per_group:
            continue
        counts[r["group"]] = n + 1
        out.append(r)
    return out


def geo_table(rows, scene_graphs):
    """pair_id/role -> (target_cx, ref_cx, same_half)."""
    out = {}
    for r in rows:
        g = scene_graphs[r["source_image_id"]]
        W, H = g["width"], g["height"]
        for role in ("source", "target"):
            img_id = r[f"{role}_image_id"]
            g2 = scene_graphs[img_id]
            W2, H2 = g2["width"], g2["height"]
            t = r[f"{role}_target"]["bbox"]
            f = r[f"{role}_reference"]["bbox"]
            cx_t = (t[0] + t[2] / 2) / W2
            cx_r = (f[0] + f[2] / 2) / W2
            out[(r["pair_id"], role)] = {
                "target_cx": cx_t,
                "ref_cx": cx_r,
                "same_half": float((cx_t < 0.5) == (cx_r < 0.5)),
                "image_id": img_id,
            }
    return out


def auc_ci(y, score, clusters, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    point = roc_auc_score(y, score)
    uniq = np.unique(clusters)
    idx_by = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[c] for c in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals.append(roc_auc_score(yy, score[idx]))
    return point, [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def acc_ci(y, pred, clusters, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    point = float((pred == y).mean())
    uniq = np.unique(clusters)
    idx_by = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[c] for c in pick])
        vals.append(float((pred[idx] == y[idx]).mean()))
    return point, [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(name, y, score, clusters):
    point, ci = auc_ci(y, score, clusters)
    pred = (score > 0).astype(int)
    acc, acc_ci_ = acc_ci(y, pred, clusters)
    return {"name": name, "n": int(len(y)), "auc": float(point),
            "auc_ci": ci, "acc": acc, "acc_ci": acc_ci_}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="results/diagnostics/single_box_rule.json")
    args = ap.parse_args()

    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    geo = geo_table(rows, sg)

    # examples in the same order as eval_relation.py
    examples = []
    for r in rows:
        for role in ("source", "target"):
            examples.append({"pair_id": r["pair_id"], "role": role,
                             "group": r["group"],
                             "label": 1 if r[f"{role}_gold"] == "yes" else 0})

    y = np.array([e["label"] for e in examples])
    clusters = np.array([geo[(e["pair_id"], e["role"])]["image_id"] for e in examples])
    tcx = np.array([geo[(e["pair_id"], e["role"])]["target_cx"] for e in examples])
    rcx = np.array([geo[(e["pair_id"], e["role"])]["ref_cx"] for e in examples])
    same = np.array([geo[(e["pair_id"], e["role"])]["same_half"] for e in examples],
                    dtype=bool)

    # rule score: sign depends on the predicate in the group name. For
    # "to the left of", target on the left half predicts yes; for
    # "to the right of", target on the right half predicts yes.
    direction = np.array([-1.0 if "to the left of" in e["group"] else 1.0
                          for e in examples])
    rule = direction * tcx - 0.5 * direction

    out = {"n_pairs": len(rows), "n_examples": len(examples), "rule": {}, "models": {}}
    out["rule"]["overall"] = summarize("single_box_rule", y, rule, clusters)
    out["rule"]["same_half"] = summarize("single_box_rule", y[same], rule[same],
                                         clusters[same])
    out["rule"]["diff_half"] = summarize("single_box_rule", y[~same], rule[~same],
                                         clusters[~same])
    out["rule"]["note"] = "score = 0.5 - target_cx; never uses the reference object"

    for tag, path in EVALS.items():
        p = ROOT / path
        if not p.exists():
            continue
        d = json.load(open(p))
        if len(d["margins"]) != len(examples):
            print(f"skip {tag}: length mismatch")
            continue
        m = np.array(d["margins"], dtype=float)
        out["models"][tag] = {
            "overall": summarize(tag, y, m, clusters),
            "same_half": summarize(tag, y[same], m[same], clusters[same]),
            "diff_half": summarize(tag, y[~same], m[~same], clusters[~same]),
        }

    # position-only baseline on the same examples: predict by target half only
    pos_pred = (tcx < 0.5).astype(int)
    out["position_only_acc"] = float((pos_pred == y).mean())
    out["same_half_frac"] = float(same.mean())

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# Single-box rule vs adapters", "",
             f"n = {len(examples)} examples ({len(rows)} pairs), same-half fraction "
             f"{same.mean():.3f}", "",
             "| scorer | overall AUC | same-half AUC | diff-half AUC | acc |",
             "|---|---:|---:|---:|---:|"]
    for name, block in [("single-box rule", out["rule"])] + [
            (k, v) for k, v in out["models"].items()]:
        o, s, dd = block["overall"], block["same_half"], block["diff_half"]
        lines.append(f"| {name} | {o['auc']:.3f} [{o['auc_ci'][0]:.3f}, {o['auc_ci'][1]:.3f}] "
                     f"| {s['auc']:.3f} | {dd['auc']:.3f} | {o['acc']:.3f} |")
    md = "\n".join(lines) + "\n"
    (outp.with_suffix(".md")).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
