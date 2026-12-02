"""QP response-pattern decomposition.

For each same-image pair we cross-tabulate the answers to the true and the
opposite question:
    correct   true=yes, opp=no
    wrong     true=no,  opp=yes
    both_yes  yes, yes
    both_no   no, no

Consistency = correct + wrong (the two answers differ). Direction accuracy =
correct / (correct + wrong). This separates "learned that the questions are
opposite" from "learned which one is true".

Outputs:
    results/stage3/qp_consistency.json
    results/stage3/qp_consistency.md
"""

import json
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

FILES = {
    "base": "results/sft/eval_qpairs_base.json",
    "side_only": "results/sft/eval_qpairs_sideonly_only.json",
    "relation_only": "results/sft/eval_qpairs_relation_only.json",
    "full": "results/sft/eval_qpairs_full.json",
    "qp_pair": "results/sft/eval_qpairs_qp_pair.json",
    "qp_ce": "results/sft/eval_qpairs_qp_ce.json",
    "qp_combo": "results/sft/eval_qpairs_qp_combo.json",
    "qp_cal": "results/sft/eval_qpairs_qp_cal.json",
    "qp_both": "results/sft/eval_qpairs_qp_both.json",
}


def main():
    out = {}
    for tag, path in FILES.items():
        if not (ROOT / path).exists():
            continue
        d = json.load(open(ROOT / path))
        by = {}
        for m, mg in zip(d["meta"], d["margins"]):
            base, variant = m["pair_id"].rsplit(":", 1)
            by.setdefault(base, {"group": m["group"], "label": m["label"]})[variant] = mg
        counts = {"correct": 0, "wrong": 0, "both_yes": 0, "both_no": 0}
        per_group = {}
        for v in by.values():
            if "true" not in v or "opp" not in v:
                continue
            ty, oy = v["true"] > 0, v["opp"] > 0
            if v.get("label", 1) == 1:
                is_correct, is_wrong = ty and not oy, (not ty) and oy
            else:
                is_correct, is_wrong = oy and not ty, ty and not oy
            key = ("correct" if is_correct else
                   "wrong" if is_wrong else
                   "both_yes" if ty and oy else "both_no")
            counts[key] += 1
            g = per_group.setdefault(v["group"], {"correct": 0, "wrong": 0,
                                                  "both_yes": 0, "both_no": 0, "n": 0})
            g[key] += 1
            g["n"] += 1
        n = sum(counts.values())
        cons = counts["correct"] + counts["wrong"]
        rows = []
        for v in by.values():
            if "true" not in v or "opp" not in v:
                continue
            ty, oy = v["true"] > 0, v["opp"] > 0
            lab = v.get("label", 1)
            ok = (ty and not oy) if lab == 1 else (oy and not ty)
            rows.append((ty != oy, ok, v.get("image_id")))
        rng = np.random.default_rng(0)
        bc, bd = [], []
        for _ in range(2000):
            pick = rng.integers(0, len(rows), len(rows))
            c = np.mean([rows[i][0] for i in pick])
            d = np.mean([rows[i][1] for i in pick])
            bc.append(c)
            bd.append(d / c if c > 0 else np.nan)
        out[tag] = {"n_pairs": n,
                    **{k: v / n for k, v in counts.items()},
                    "consistency": cons / n,
                    "consistency_ci": [float(np.nanpercentile(bc, 2.5)),
                                       float(np.nanpercentile(bc, 97.5))],
                    "direction_accuracy": counts["correct"] / cons if cons else None,
                    "direction_ci": [float(np.nanpercentile(bd, 2.5)),
                                     float(np.nanpercentile(bd, 97.5))],
                    "per_group": {g: {"correct": v["correct"] / v["n"],
                                      "wrong": v["wrong"] / v["n"],
                                      "both_yes": v["both_yes"] / v["n"],
                                      "both_no": v["both_no"] / v["n"],
                                      "n": v["n"]}
                                  for g, v in per_group.items()}}

    outp = ROOT / "results/stage3/qp_consistency.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# QP response patterns", "",
             "| adapter | both_yes | both_no | correct | wrong | consistency | direction acc |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for tag, r in out.items():
        lines.append(f"| {tag} | {r['both_yes']:.3f} | {r['both_no']:.3f} | "
                     f"{r['correct']:.3f} | {r['wrong']:.3f} | "
                     f"{r['consistency']:.3f} [{r['consistency_ci'][0]:.3f}, {r['consistency_ci'][1]:.3f}] | "
                     f"{r['direction_accuracy']:.3f} [{r['direction_ci'][0]:.3f}, {r['direction_ci'][1]:.3f}] |")
    lines += ["", "Consistency = correct + wrong; direction accuracy = correct / (correct + wrong)."]
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
