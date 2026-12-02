"""Decompose QP preference into a blank-image prior and a visual contribution.

real = blank prior + visual push, per group. If the visual push is a uniform
"left" bias, it should be positive for left-of groups and negative for
right-of groups, regardless of which group it is.

Outputs:
    results/stage3/visual_contribution.json
    results/stage3/visual_contribution.md
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

PAIRS = {
    "base": ("results/sft/eval_qpairs_base.json", "results/stage3/blank_qp_base.json"),
    "full": ("results/sft/eval_qpairs_full.json", "results/stage3/blank_qp_full.json"),
}


def per_group(path):
    d = json.load(open(ROOT / path))
    by = {}
    for m, mg in zip(d["meta"], d["margins"]):
        key = m["pair_id"].rsplit(":", 1)[0]
        by.setdefault(key, {"group": m["group"], "label": m["label"]})[m["pair_id"].rsplit(":", 1)[1]] = mg
    out = {}
    for v in by.values():
        if "true" in v:
            lab = v.get("label", 1)
            out.setdefault(v["group"], []).append(
                1.0 if (v["true"] - v["opp"]) * (1 if lab == 1 else -1) > 0 else 0.0)
    return {g: float(np.mean(v)) for g, v in out.items()}


def main():
    out = {}
    for tag, (real_path, blank_path) in PAIRS.items():
        real = per_group(real_path)
        blank = json.load(open(ROOT / blank_path))["per_group"]
        rows = {}
        for g in real:
            b = blank[g]["pref"]
            rows[g] = {"real": real[g], "blank": b, "visual": real[g] - b,
                       "is_left": "to the left of" in g}
        left = [v["visual"] for v in rows.values() if v["is_left"]]
        right = [v["visual"] for v in rows.values() if not v["is_left"]]
        out[tag] = {"groups": rows,
                    "mean_visual": float(np.mean([v["visual"] for v in rows.values()])),
                    "mean_visual_left": float(np.mean(left)),
                    "mean_visual_right": float(np.mean(right))}

    outp = ROOT / "results/stage3/visual_contribution.json"
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# Real minus blank QP preference", "",
             "| adapter | group | real | blank | visual push |",
             "|---|---|---:|---:|---:|"]
    for tag, rec in out.items():
        for g, v in rec["groups"].items():
            lines.append(f"| {tag} | {g} | {v['real']:.2f} | {v['blank']:.2f} | "
                         f"{v['visual']:+.2f} |")
    lines += ["", "| adapter | mean visual | left groups | right groups |",
              "|---|---:|---:|---:|"]
    for tag, rec in out.items():
        lines.append(f"| {tag} | {rec['mean_visual']:+.3f} | "
                     f"{rec['mean_visual_left']:+.3f} | {rec['mean_visual_right']:+.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
