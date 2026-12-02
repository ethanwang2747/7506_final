"""Figure 1: the three-step story (shortcut, measurement, SFT effect)."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    rule = json.load(open(ROOT / "results/diagnostics/single_box_rule.json"))
    main = json.load(open(ROOT / "results/stage3/main_table.json"))
    arb = json.load(open(ROOT / "results/diagnostics/probe_arbiter.json"))
    rel_full = json.load(open(ROOT / "results/stage3/rel_decomp_full.json"))
    rel_base = json.load(open(ROOT / "results/stage3/rel_decomp.json"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))

    # (a) shortcut
    ax = axes[0]
    names = ["single-box\nrule", "base", "side-\nonly", "relation-\nonly", "full"]
    vals = [rule["rule"]["overall"]["auc"], main["base"]["natural_auc"],
            main["side_only"]["natural_auc"], main["relation_only"]["natural_auc"],
            main["full"]["natural_auc"]]
    colors = ["#C44E52", "#888888", "#4C78A8", "#F58518", "#54A24B"]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)), names, fontsize=8)
    ax.set_ylim(0.5, 0.92)
    ax.set_ylabel("natural AUC")
    ax.set_title("(a) a single-box rule beats every adapter", fontsize=9)
    ax.axhline(vals[0], color="#C44E52", lw=0.8, ls=":")

    # (b) measurement
    ax = axes[1]
    conditions = ["original", "gray", "shuffled", "target\ngray", "crop"]
    # probe_arbiter stores S1 target-left per condition
    def val(key):
        try:
            return arb["results"][key]["S1"]["target_left"]
        except Exception:
            return np.nan
    vals = [val("original"), val("gray"), val("shuffled"), val("target_gray"),
            json.load(open(ROOT / "results/stage3/crop_reencode.json"))["abs_side_from_target_crop_auc"]]
    ax.bar(range(len(vals)), vals, color=["#888888", "#C44E52", "#E45756", "#F58518", "#54A24B"])
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(vals)), conditions, fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("side probe AUC")
    ax.set_title("(b) the 0.95 side code is token-index leakage", fontsize=9)

    # (c) SFT effect
    ax = axes[2]
    pairs = [
        ("QP preference", main["base"]["qp_pref"], main["full"]["qp_pref"]),
        ("relation probe", rel_base["identification"]["direct_left_auc"],
         rel_full["identification"]["direct_left_auc"]),
        ("coordinate R2", rel_base["layers"][20]["r2"]["target_cx"],
         rel_full["layers"][20]["r2"]["target_cx"]),
    ]
    for i, (name, b, f) in enumerate(pairs):
        ax.plot([b, f], [i, i], color="#999999", lw=2, zorder=1)
        ax.scatter([b], [i], color="#888888", s=60, zorder=2)
        ax.scatter([f], [i], color="#54A24B", s=60, zorder=2)
        ax.text(max(b, f) - 0.01, i + 0.14, f"+{f - b:.2f}", va="center",
                ha="right", fontsize=8)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs], fontsize=8)
    ax.set_xlim(0.0, 0.82)
    ax.set_xlabel("value")
    ax.set_title("(c) SFT improves comparison and readability", fontsize=9)

    fig.tight_layout()
    out = ROOT / "results/figures/story_figure.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
