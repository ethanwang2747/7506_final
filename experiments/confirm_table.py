"""Confirm-set table: natural AUC, QP preference, RC specificity gap.

Reads the confirm evals produced by eval_relation / eval_qpairs /
reference_counterfactual with the `confirm` tag.

Outputs:
    results/stage3/confirm_table.json
    results/stage3/confirm_table.md
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

TAGS = ["base", "full", "qp_combo"]


def boot(vals, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
    return float(vals.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    out = {}
    for tag in TAGS:
        rel = ROOT / f"results/sft/eval_relation_confirm_{tag}.json"
        qp = ROOT / f"results/sft/eval_qpairs_confirm_{tag}.json"
        rc = ROOT / f"results/diagnostics/reference_counterfactual_confirm_{tag}.json"
        if not (rel.exists() and qp.exists() and rc.exists()):
            print(f"skip {tag}: missing confirm eval")
            continue
        d = json.load(open(rel))
        q = json.load(open(qp))
        by = {}
        for m, mg in zip(q["meta"], q["margins"]):
            b, v = m["pair_id"].rsplit(":", 1)
            by.setdefault(b, {})[v] = mg
        pref = [1.0 if v["true"] > v["opp"] else 0.0 for v in by.values() if "true" in v]
        pref_m, pref_ci = boot(pref)
        r = json.load(open(rc))["per_pair"]
        ids = sorted(r)
        h = [1.0 if r[i]["original"] > r[i]["ref_hflip"] else 0.0 for i in ids]
        v = [1.0 if r[i]["original"] > r[i]["ref_vflip"] else 0.0 for i in ids]
        gap_m, gap_ci = boot(np.array(h) - np.array(v))
        out[tag] = {"natural_auc": float(d["auc"]), "natural_acc": float(d["acc"]),
                    "qp_pref": pref_m, "qp_ci": pref_ci,
                    "rc_h": float(np.mean(h)), "rc_v": float(np.mean(v)),
                    "gap": gap_m, "gap_ci": gap_ci, "n": len(ids)}

    outp = ROOT / "results/stage3/confirm_table.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Confirm set", "",
             "| adapter | natural AUC | QP pair pref | RC hflip | RC vflip | gap |",
             "|---|---:|---:|---:|---:|---:|"]
    for tag, v in out.items():
        lines.append(f"| {tag} | {v['natural_auc']:.3f} | "
                     f"{v['qp_pref']:.3f} [{v['qp_ci'][0]:.3f}, {v['qp_ci'][1]:.3f}] | "
                     f"{v['rc_h']:.3f} | {v['rc_v']:.3f} | "
                     f"{v['gap']:+.3f} [{v['gap_ci'][0]:+.3f}, {v['gap_ci'][1]:+.3f}] |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
