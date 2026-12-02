"""Cross-model probe transfer: is the relation direction shared by base and SFT?

For each layer and each grouped-CV fold we fit a linear relation probe on one
model's training images and evaluate it on the other model's held-out images.
High transfer means SFT preserves/rotates the same relation direction; chance
transfer means it builds a new code.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def geometry():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    rows = [r for r in rows if r["group"] in GROUPS]
    counts, sel = {}, []
    for r in rows:
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    geo = {}
    for r in sel:
        for role in ("source", "target"):
            W = sg[r[f"{role}_image_id"]]["width"]
            t = r[f"{role}_target"]["bbox"]
            f = r[f"{role}_reference"]["bbox"]
            cx_t = (t[0] + t[2] / 2) / W
            cx_r = (f[0] + f[2] / 2) / W
            geo[(r["pair_id"], role)] = 1.0 if cx_t < cx_r else 0.0
    return geo


def fit_eval(Xtr, ytr, Xte, yte, alpha=1000.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
    pred = m.predict((Xte - mu) / sd)
    return float(roc_auc_score(yte, pred))


def main():
    geo = geometry()
    base = torch.load(ROOT / "results/diagnostics/all_layers_test.pt",
                      map_location="cpu", weights_only=False)
    full = torch.load(ROOT / "results/diagnostics/all_layers_test_full.pt",
                      map_location="cpu", weights_only=False)
    Hb = base["H"].float().numpy().astype(np.float64)
    Hf = full["H"].float().numpy().astype(np.float64)
    meta = base["meta"]
    y = np.array([geo[(m["pair_id"], m["role"])] for m in meta])
    groups = np.array([m["image_id"] for m in meta])

    out = {"n": len(y), "layers": []}
    for li in range(Hb.shape[1]):
        Xb, Xf = Hb[:, li, :], Hf[:, li, :]
        scores = {"b2b": [], "b2f": [], "f2b": [], "f2f": []}
        for tr, te in GroupKFold(5).split(Xb, y, groups):
            scores["b2b"].append(fit_eval(Xb[tr], y[tr], Xb[te], y[te]))
            scores["b2f"].append(fit_eval(Xb[tr], y[tr], Xf[te], y[te]))
            scores["f2b"].append(fit_eval(Xf[tr], y[tr], Xb[te], y[te]))
            scores["f2f"].append(fit_eval(Xf[tr], y[tr], Xf[te], y[te]))
        rec = {"layer": li}
        rec.update({k: float(np.mean(v)) for k, v in scores.items()})
        out["layers"].append(rec)

    outp = ROOT / "results/stage3/probe_transfer.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Relation probe transfer: base vs SFT", "",
             "| layer | base->base | base->full | full->base | full->full |",
             "|---:|---:|---:|---:|---:|"]
    for r in out["layers"]:
        lines.append(f"| {r['layer']} | {r['b2b']:.3f} | {r['b2f']:.3f} | "
                     f"{r['f2b']:.3f} | {r['f2f']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
