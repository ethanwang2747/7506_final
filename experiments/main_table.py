"""Main table: every adapter on the position-controlled metrics.

Columns: QP pair preference (same image, swapped question), RC horizontal
preference, RC vertical control, specificity gap, and the natural-question AUC.
All intervals are paired bootstrap (2000 draws), clustered by image / pair.

Outputs:
    results/stage3/main_table.json
    results/stage3/main_table.md
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

ADAPTERS = {
    "base": {"qp": "results/sft/eval_qpairs_base.json",
             "rc": "results/diagnostics/reference_counterfactual_base.json",
             "rel": "results/sft/eval_relation_base.json"},
    "side_only": {"qp": "results/sft/eval_qpairs_sideonly_only.json",
                  "rc": "results/diagnostics/reference_counterfactual_sideonly_only.json",
                  "rel": "results/sft/eval_relation_side_only.json"},
    "relation_only": {"qp": "results/sft/eval_qpairs_relation_only.json",
                      "rc": "results/diagnostics/reference_counterfactual_relation_only.json",
                      "rel": "results/sft/eval_relation_relation_only.json"},
    "full": {"qp": "results/sft/eval_qpairs_full.json",
             "rc": "results/diagnostics/reference_counterfactual_full.json",
             "rel": "results/sft/eval_relation_full.json"},
    "qp_pair": {"qp": "results/sft/eval_qpairs_qp_pair.json",
                "rc": "results/diagnostics/reference_counterfactual_qp_pair.json",
                "rel": "results/sft/eval_relation_qp_pair.json"},
    "qp_ce": {"qp": "results/sft/eval_qpairs_qp_ce.json",
              "rc": "results/diagnostics/reference_counterfactual_qp_ce.json",
              "rel": "results/sft/eval_relation_qp_ce.json"},
    "qp_combo": {"qp": "results/sft/eval_qpairs_qp_combo.json",
                 "rc": "results/diagnostics/reference_counterfactual_qp_combo.json",
                 "rel": "results/sft/eval_relation_qp_combo.json"},
    "qp_cal": {"qp": "results/sft/eval_qpairs_qp_cal.json",
               "rc": "results/diagnostics/reference_counterfactual_qp_cal.json",
               "rel": "results/sft/eval_relation_qp_cal.json"},
    "qp_both": {"qp": "results/sft/eval_qpairs_qp_both.json",
                "rc": "results/diagnostics/reference_counterfactual_qp_both.json",
                "rel": "results/sft/eval_relation_qp_both.json"},
}


def boot_mean(vals, clusters, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    uniq = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        bs.append(vals[sel].mean())
    return float(vals.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def qp_pair_pref(path):
    d = json.load(open(ROOT / path))
    by = {}
    for m, mg in zip(d["meta"], d["margins"]):
        base = m["pair_id"].rsplit(":", 1)[0]
        by.setdefault(base, {"label": m["label"]})[m["pair_id"].rsplit(":", 1)[1]] = mg
    pairs = [(v["true"], v["opp"], v["label"]) for v in by.values()
             if "true" in v and "opp" in v]
    vals = np.array([1.0 if (t - o) * (1 if lab == 1 else -1) > 0 else 0.0
                     for t, o, lab in pairs])
    clusters = np.array([k for k, v in by.items() if "true" in v and "opp" in v])
    return boot_mean(vals, clusters)


def rc_prefs(path):
    d = json.load(open(ROOT / path))
    ids = sorted(d["per_pair"])
    h = np.array([1.0 if d["per_pair"][i]["original"] > d["per_pair"][i]["ref_hflip"] else 0.0
                  for i in ids])
    v = np.array([1.0 if d["per_pair"][i]["original"] > d["per_pair"][i]["ref_vflip"] else 0.0
                  for i in ids])
    clusters = np.array(ids)
    ph, ci_h = boot_mean(h, clusters)
    pv, ci_v = boot_mean(v, clusters)
    # gap with its own bootstrap (paired)
    rng = np.random.default_rng(1)
    gaps = []
    for _ in range(2000):
        pick = rng.choice(len(ids), len(ids), replace=True)
        gaps.append(h[pick].mean() - v[pick].mean())
    return ph, ci_h, pv, ci_v, float(h.mean() - v.mean()), [float(np.percentile(gaps, 2.5)),
                                                            float(np.percentile(gaps, 97.5))]


def main():
    out = {}
    for tag, paths in ADAPTERS.items():
        if not all((ROOT / v).exists() for v in paths.values()):
            print(f"skip {tag}: missing eval")
            continue
        rec = {}
        rec["qp_pref"], rec["qp_ci"] = qp_pair_pref(paths["qp"])
        (rec["rc_h"], rec["rc_h_ci"], rec["rc_v"], rec["rc_v_ci"],
         rec["rc_gap"], rec["rc_gap_ci"]) = rc_prefs(paths["rc"])
        d = json.load(open(ROOT / paths["rel"]))
        rec["natural_auc"] = float(d["auc"])
        rec["natural_acc"] = float(d["acc"])
        out[tag] = rec

    outp = ROOT / "results/stage3/main_table.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    def f(v, ci):
        return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

    lines = ["# Main table: position-controlled metrics", "",
             "| adapter | QP pair pref | RC hflip pref | RC vflip (control) | specificity gap | natural AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    for tag, r in out.items():
        lines.append(f"| {tag} | {f(r['qp_pref'], r['qp_ci'])} | "
                     f"{f(r['rc_h'], r['rc_h_ci'])} | {f(r['rc_v'], r['rc_v_ci'])} | "
                     f"{f(r['rc_gap'], r['rc_gap_ci'])} | {r['natural_auc']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
