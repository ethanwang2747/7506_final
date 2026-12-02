"""Comparison vs calibration trade-off across adapters.

x: QP pair preference (comparison)
y1: natural relation AUC (cross-image calibration)
y2: QP answer accuracy (absolute yes/no calibration)

A good adapter sits in the upper-right of both panels.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

TAGS = ["base", "side_only", "relation_only", "full", "qp_ce", "qp_pair", "qp_combo", "qp_cal", "qp_both", "qp_pair2"]
LABELS = {"base": "base", "side_only": "side-only", "relation_only": "relation-only",
          "full": "full (SFT)", "qp_ce": "CE on QP", "qp_pair": "pairwise",
          "qp_combo": "combo"}
COLORS = {"base": "#888888", "side_only": "#4C78A8", "relation_only": "#F58518",
          "full": "#54A24B", "qp_ce": "#B279A2", "qp_pair": "#E45756",
          "qp_combo": "#1F77B4"}


def main():
    rows = {}
    for t in TAGS:
        qp = ROOT / f"results/sft/eval_qpairs_{t}.json"
        rel = ROOT / f"results/sft/eval_relation_{t}.json"
        if not (qp.exists() and rel.exists()):
            continue
        q = json.load(open(qp))
        r = json.load(open(rel))
        rows[t] = {"pref": q["pair_pref_acc"], "qacc": q["acc"], "auc": r["auc"]}

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for ax, ykey, title in [(axes[0], "auc", "(a) 比较 vs 自然题校准"),
                            (axes[1], "qacc", "(b) 比较 vs 同图 yes/no 准确率")]:
        for t, v in rows.items():
            ax.scatter(v["pref"], v[ykey], s=90, color=COLORS.get(t, "#333"), zorder=3)
            ax.annotate(LABELS.get(t, t), (v["pref"], v[ykey]),
                        textcoords="offset points", xytext=(6, 5), fontsize=8)
        ax.set_xlabel("QP pair preference（比较能力）")
        ax.set_ylabel("自然题 AUC" if ykey == "auc" else "QP answer accuracy")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.axvline(0.5, color="k", lw=0.7, ls="--")
        ax.axhline(0.5, color="k", lw=0.7, ls="--")
        if ykey == "auc":
            ax.axhline(0.871, color="#C44E52", lw=1.0, ls=":")
            ax.text(0.505, 0.878, "single-box rule 0.871", fontsize=7,
                    color="#C44E52")
    fig.tight_layout()
    out = ROOT / "results/figures/qp_tradeoff.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"saved {out}")
    for t, v in rows.items():
        print(f"{t:14s} pref {v['pref']:.3f}  natural AUC {v['auc']:.3f}  QP acc {v['qacc']:.3f}")


if __name__ == "__main__":
    main()
