"""Absolute vs relative: what does the decision-token representation encode?

For each layer we fit linear probes for
    target_cx, ref_cx, delta = target_cx - ref_cx,
    left_of (target physically left of reference),
    same_half (XOR of the two half-image indicators).
All CV is grouped by image_id. We then ask two identification questions:

1. Composite: is the relation label only as decodable as the difference of two
   absolute-coordinate probes? (w_t - w_r vs a directly trained probe)
2. Residual: after regressing out target_cx and ref_cx, does the relation label
   survive? same_half is an XOR and cannot be produced by a linear functional of
   the two coordinates, so it is the discriminating test.

Outputs:
    results/stage3/rel_decomp.json
    results/stage3/rel_decomp.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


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


def geometry(rows, sg):
    geo = {}
    for r in rows:
        for role in ("source", "target"):
            img = r[f"{role}_image_id"]
            g = sg[img]
            W = g["width"]
            t = r[f"{role}_target"]["bbox"]
            f = r[f"{role}_reference"]["bbox"]
            cx_t = (t[0] + t[2] / 2) / W
            cx_r = (f[0] + f[2] / 2) / W
            geo[(r["pair_id"], role)] = {
                "target_cx": cx_t, "ref_cx": cx_r,
                "delta": cx_t - cx_r,
                "left_of": 1.0 if cx_t < cx_r else 0.0,
                "same_half": 1.0 if (cx_t < 0.5) == (cx_r < 0.5) else 0.0,
            }
    return geo


def fit_predict(Xtr, ytr, Xte, alpha=1000.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    m = Ridge(alpha=alpha)
    m.fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd), m.coef_


def cv_scores(X, y, groups, kind, n_splits=5):
    """Out-of-fold predictions. kind: 'reg' or 'bin'."""
    oof = np.zeros(len(y))
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        pred, _ = fit_predict(X[tr], y[tr], X[te])
        oof[te] = pred
    if kind == "reg":
        return float(r2_score(y, oof)), oof
    return float(roc_auc_score(y, oof)), oof


def residualize(Xtr, Xte, coords_tr, coords_te, alpha=10.0):
    """Remove the component of X linearly predicted by the two coordinates."""
    mx, mc = Xtr.mean(0), coords_tr.mean(0)
    Xc, Cc = Xtr - mx, coords_tr - mc
    B = np.linalg.solve(Cc.T @ Cc + alpha * np.eye(coords_tr.shape[1]), Cc.T @ Xc)
    Rtr = Xc - Cc @ B
    Rte = (Xte - mx) - (coords_te - mc) @ B
    return Rtr, Rte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results/diagnostics/all_layers_test.pt")
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="results/stage3/rel_decomp.json")
    args = ap.parse_args()

    d = torch.load(ROOT / args.features, map_location="cpu", weights_only=False)
    H = d["H"].float().numpy().astype(np.float64)
    meta = d["meta"]
    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    geo = geometry(rows, sg)

    keys = [(m["pair_id"], m["role"]) for m in meta]
    y = {
        "target_cx": np.array([geo[k]["target_cx"] for k in keys]),
        "ref_cx": np.array([geo[k]["ref_cx"] for k in keys]),
        "delta": np.array([geo[k]["delta"] for k in keys]),
        "left_of": np.array([geo[k]["left_of"] for k in keys]),
        "same_half": np.array([geo[k]["same_half"] for k in keys]),
    }
    groups = np.array([m["image_id"] for m in meta])
    labels = np.array([m["label"] for m in meta])

    # sanity: task label should follow the predicate direction
    is_left_group = np.array(["to the left of" in m["group"] for m in meta])
    agree = np.where(is_left_group, labels == y["left_of"], labels == (1 - y["left_of"]))
    agree_left = float(agree[is_left_group].mean())
    agree_right = float(agree[~is_left_group].mean())
    print(f"label agreement: left groups {agree_left:.3f}, right groups {agree_right:.3f}")

    n_layers = H.shape[1]
    out = {"n": len(meta), "n_layers": int(n_layers),
           "label_agreement": {"left_groups": agree_left, "right_groups": agree_right},
           "layers": []}

    for li in range(n_layers):
        X = H[:, li, :]
        rec = {"layer": li}
        rec["r2"] = {}
        for name in ("target_cx", "ref_cx", "delta"):
            r2, _ = cv_scores(X, y[name], groups, "reg")
            rec["r2"][name] = r2
        rec["auc"] = {}
        for name in ("left_of", "same_half"):
            auc, oof = cv_scores(X, y[name], groups, "bin")
            rec["auc"][name] = auc
            if name == "left_of":
                rec["_oof_left"] = oof
                rec["_oof_same"] = None
            else:
                rec["_oof_same"] = oof
        out["layers"].append(rec)

    # Composite test at the layer with the best direct left_of AUC
    best = max(out["layers"], key=lambda r: r["auc"]["left_of"])
    li = best["layer"]
    X = H[:, li, :]
    gkf = GroupKFold(n_splits=5)
    comp_scores = np.zeros(len(X))
    resid_scores = {"left_of": np.zeros(len(X)), "same_half": np.zeros(len(X))}
    for tr, te in gkf.split(X, y["left_of"], groups):
        pred_t, _ = fit_predict(X[tr], y["target_cx"][tr], X[te])
        pred_r, _ = fit_predict(X[tr], y["ref_cx"][tr], X[te])
        comp_scores[te] = pred_r - pred_t
        coords = np.stack([y["target_cx"], y["ref_cx"]], axis=1)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Rtr, Rte = residualize((X[tr] - mu) / sd, (X[te] - mu) / sd,
                               coords[tr], coords[te])
        for name in ("left_of", "same_half"):
            pred, _ = fit_predict(Rtr, y[name][tr], Rte)
            resid_scores[name][te] = pred

    out["identification"] = {
        "best_layer": int(li),
        "direct_left_auc": float(best["auc"]["left_of"]),
        "composite_left_auc": float(roc_auc_score(y["left_of"], comp_scores)),
        "residual_left_auc": float(roc_auc_score(y["left_of"], resid_scores["left_of"])),
        "residual_same_half_auc": float(roc_auc_score(y["same_half"], resid_scores["same_half"])),
        "direct_same_half_auc": float(best["auc"]["same_half"]),
        "residual_delta_r2": None,
    }
    # residual delta R^2 on the same folds
    rd = np.zeros(len(X))
    for tr, te in gkf.split(X, y["delta"], groups):
        coords = np.stack([y["target_cx"], y["ref_cx"]], axis=1)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Rtr, Rte = residualize((X[tr] - mu) / sd, (X[te] - mu) / sd,
                               coords[tr], coords[te])
        pred, _ = fit_predict(Rtr, y["delta"][tr], Rte)
        rd[te] = pred
    out["identification"]["residual_delta_r2"] = float(r2_score(y["delta"], rd))

    # permutation control for the two binary labels at the best layer
    rng = np.random.default_rng(0)
    null_left, null_same = [], []
    for _ in range(20):
        yl = rng.permutation(y["left_of"])
        ys = rng.permutation(y["same_half"])
        null_left.append(cv_scores(X, yl, groups, "bin")[0])
        null_same.append(cv_scores(X, ys, groups, "bin")[0])
    out["permutation_null"] = {
        "left_of_95": float(np.percentile(null_left, 95)),
        "same_half_95": float(np.percentile(null_same, 95)),
        "n_perm": 20,
    }

    for rec in out["layers"]:
        rec.pop("_oof_left", None)
        rec.pop("_oof_same", None)

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# Absolute vs relative decomposition (decision token)", "",
             f"n = {len(meta)}, layers = {n_layers}, grouped CV by image_id", "",
             "| layer | R2 target_cx | R2 ref_cx | R2 delta | AUC left_of | AUC same_half |",
             "|---:|---:|---:|---:|---:|---:|"]
    for rec in out["layers"]:
        lines.append(f"| {rec['layer']} | {rec['r2']['target_cx']:.3f} | "
                     f"{rec['r2']['ref_cx']:.3f} | {rec['r2']['delta']:.3f} | "
                     f"{rec['auc']['left_of']:.3f} | {rec['auc']['same_half']:.3f} |")
    ident = out["identification"]
    lines += ["", "## Identification at the best layer", "",
              f"- best layer: {ident['best_layer']}",
              f"- direct left_of AUC: {ident['direct_left_auc']:.3f}",
              f"- composite (w_t - w_r) AUC: {ident['composite_left_auc']:.3f}",
              f"- residual left_of AUC: {ident['residual_left_auc']:.3f}",
              f"- direct same_half AUC: {ident['direct_same_half_auc']:.3f}",
              f"- residual same_half AUC: {ident['residual_same_half_auc']:.3f}",
              f"- residual delta R2: {ident['residual_delta_r2']:.3f}",
              f"- permutation null (95th): left {out['permutation_null']['left_of_95']:.3f}, "
              f"same_half {out['permutation_null']['same_half_95']:.3f}"]
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
