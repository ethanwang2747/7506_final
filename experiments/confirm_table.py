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

TAGS = ["base", "full", "qp_both"]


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
        if not (qp.exists()):
            print(f"skip {tag}: missing confirm QP")
            continue
        q = json.load(open(qp))
        by = {}
        for m, mg in zip(q["meta"], q["margins"]):
            b, v = m["pair_id"].rsplit(":", 1)
            by.setdefault(b, {"label": m["label"]})[v] = mg
        pref = [1.0 if (v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1) > 0 else 0.0
                for v in by.values() if "true" in v]
        pref_m, pref_ci = boot(pref)
        rec = {"qp_pref": pref_m, "qp_ci": pref_ci, "n": len(pref),
               "natural_auc": None, "rc_h": None, "rc_v": None,
               "gap": None, "gap_ci": None}
        if rel.exists():
            d = json.load(open(rel))
            rec["natural_auc"] = float(d["auc"])
            rec["natural_acc"] = float(d["acc"])
        if rc.exists():
            r = json.load(open(rc))["per_pair"]
            ids = sorted(r)
            h = [1.0 if r[i]["original"] > r[i]["ref_hflip"] else 0.0 for i in ids]
            v = [1.0 if r[i]["original"] > r[i]["ref_vflip"] else 0.0 for i in ids]
            gap_m, gap_ci = boot(np.array(h) - np.array(v))
            rec.update({"rc_h": float(np.mean(h)), "rc_v": float(np.mean(v)),
                        "gap": gap_m, "gap_ci": gap_ci, "n": len(ids)})
        out[tag] = rec

    outp = ROOT / "results/stage3/confirm_table.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Confirm set", "",
             "| adapter | natural AUC | QP pair pref |",
             "|---|---:|---:|"]
    for tag, v in out.items():
        auc = f"{v['natural_auc']:.3f}" if v["natural_auc"] is not None else "n/a"
        lines.append(f"| {tag} | {auc} | "
                     f"{v['qp_pref']:.3f} [{v['qp_ci'][0]:.3f}, {v['qp_ci'][1]:.3f}] |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
