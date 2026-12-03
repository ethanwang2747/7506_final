"""Does SFT move the model toward the single-box rule?

For each adapter evaluation we correlate the yes/no margin with the direction-
adjusted single-box score (0.5 - target_cx for "left of", cx - 0.5 for
"right of"). A jump in this correlation means the adapter learned the shortcut.

Also reports pair-level Spearman: the margin difference between the positive
and negative image of a pair vs the geometric difference. If the model compares
the two objects, this should be positive.

Outputs:
    results/stage3/shortcut_alignment.json
    results/stage3/shortcut_alignment.md
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

EVALS = {
    "base": "results/sft/eval_relation_base.json",
    "side_only": "results/sft/eval_relation_side_only.json",
    "relation_only": "results/sft/eval_relation_relation_only.json",
    "full": "results/sft/eval_relation_full.json",
    "full_s1": "results/sft/eval_relation_full_s1.json",
    "qp_pair": "results/sft/eval_relation_qp_pair.json",
    "qp_ce": "results/sft/eval_relation_qp_ce.json",
    "qp_combo": "results/sft/eval_relation_qp_combo.json",
    "qp_cal": "results/sft/eval_relation_qp_cal.json",
    "qp_both": "results/sft/eval_relation_qp_both.json",
    "distill": "results/sft/eval_relation_distill.json",
}


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    rec = {r["pair_id"]: r for r in rows}
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))

    out = {}
    for tag, path in EVALS.items():
        p = ROOT / path
        if not p.exists():
            continue
        d = json.load(open(p))
        margin = np.array(d["margins"], dtype=float)
        score, pair_s, pair_m = [], {}, {}
        for m, mg in zip(d["meta"], margin):
            r = rec[m["pair_id"]]
            role = m["role"]
            W = sg[r[f"{role}_image_id"]]["width"]
            t = r[f"{role}_target"]["bbox"]
            cx = (t[0] + t[2] / 2) / W
            direction = -1.0 if "to the left of" in r["group"] else 1.0
            s = direction * (cx - 0.5)
            score.append(s)
            pair_s.setdefault(m["pair_id"], {})[role] = s
            pair_m.setdefault(m["pair_id"], {})[role] = mg
        score = np.array(score)
        rho = float(spearmanr(margin, score).correlation)
        sign_agree = float(np.mean((margin > 0) == (score > 0)))
        ds = [v["source"] - v["target"] for v in pair_s.values()]
        dm = [v["source"] - v["target"] for v in pair_m.values()]
        pair_rho = float(spearmanr(dm, ds).correlation)
        out[tag] = {"n": len(margin), "spearman_margin_vs_rule": rho,
                    "sign_agreement": sign_agree,
                    "pair_level_spearman": pair_rho}

    outp = ROOT / "results/stage3/shortcut_alignment.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# Does SFT move the model toward the single-box rule?", "",
             "| adapter | Spearman(margin, rule) | sign agreement | pair-level Spearman |",
             "|---|---:|---:|---:|"]
    for tag, v in out.items():
        lines.append(f"| {tag} | {v['spearman_margin_vs_rule']:.3f} | "
                     f"{v['sign_agreement']:.3f} | {v['pair_level_spearman']:.3f} |")
    md = "\n".join(lines) + "\n"
    (outp.with_suffix(".md")).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
