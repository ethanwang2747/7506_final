"""Four-panel summary of the Stage 3 results (Chinese labels)."""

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

main = json.load(open(ROOT / "results/stage3/main_table.json"))
qp = json.load(open(ROOT / "results/stage3/qp_consistency.json"))
short = json.load(open(ROOT / "results/stage3/shortcut_alignment.json"))
blank_b = json.load(open(ROOT / "results/stage3/blank_qp_base.json"))
blank_f = json.load(open(ROOT / "results/stage3/blank_qp_full.json"))

tags = [t for t in ["base", "side_only", "relation_only", "full", "qp_ce", "qp_pair"]
        if t in main]
labels = [t.replace("_", "-") for t in tags]
colors = ["#888888", "#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"][:len(tags)]

fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))

# (a) natural AUC vs QP preference
ax = axes[0, 0]
for i, t in enumerate(tags):
    ax.scatter(main[t]["natural_auc"], main[t]["qp_pref"], s=90, color=colors[i], zorder=3)
    ax.annotate(labels[i], (main[t]["natural_auc"], main[t]["qp_pref"]),
                textcoords="offset points", xytext=(6, 5), fontsize=8)
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_xlabel("自然题 AUC")
ax.set_ylabel("同图换问句 pair preference")
ax.set_title("(a) AUC 上升，关系偏好掉到随机", fontsize=10)
vals = [main[t]["qp_pref"] for t in tags]
ax.set_ylim(min(0.44, min(vals) - 0.03), max(0.68, max(vals) + 0.03))

# (b) consistency vs direction
ax = axes[0, 1]
x = np.arange(len(tags))
w = 0.36
cons = [qp.get(t, {}).get("consistency", 0) for t in tags]
cons_lo = [qp.get(t, {}).get("consistency_ci", [0, 0])[0] for t in tags]
cons_hi = [qp.get(t, {}).get("consistency_ci", [0, 0])[1] for t in tags]
dirs = [qp.get(t, {}).get("direction_accuracy", 0) for t in tags]
dir_lo = [qp.get(t, {}).get("direction_ci", [0, 0])[0] for t in tags]
dir_hi = [qp.get(t, {}).get("direction_ci", [0, 0])[1] for t in tags]
ax.bar(x - w / 2, cons, w, yerr=[np.array(cons) - np.array(cons_lo), np.array(cons_hi) - np.array(cons)],
       color="#4C78A8", label="一致性（两问答相反）", capsize=3)
ax.bar(x + w / 2, dirs, w, yerr=[np.array(dirs) - np.array(dir_lo), np.array(dir_hi) - np.array(dirs)],
       color="#E45756", label="方向准确率", capsize=3)
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_xticks(x, labels, fontsize=8)
ax.set_ylim(0, 0.85)
ax.legend(fontsize=7)
ax.set_title("(b) SFT 学会一致，但没学会方向", fontsize=10)

# (c) shortcut alignment
ax = axes[1, 0]
vals = [short.get(t, {}).get("spearman_margin_vs_rule", 0) for t in tags]
ax.bar(range(len(tags)), vals, color=colors)
ax.set_xticks(range(len(tags)), labels, fontsize=8)
ax.set_ylabel("Spearman(margin, 单框规则)")
ax.set_title("(c) SFT 向单框捷径靠拢", fontsize=10)

# (d) real vs blank
ax = axes[1, 1]
x = np.arange(2)
real = [main["base"]["qp_pref"], main["full"]["qp_pref"]]
blank = [blank_b["pair_pref"], blank_f["pair_pref"]]
ax.bar(x - 0.18, real, 0.36, color=["#888888", "#54A24B"], label="真实图")
ax.bar(x + 0.18, blank, 0.36, color=["#CCCCCC", "#A8D5A2"], label="空白图")
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.set_xticks(x, ["base", "full"], fontsize=9)
ax.set_ylim(0, 0.75)
ax.legend(fontsize=8)
ax.set_title("(d) full 的 QP 与空白图无法区分", fontsize=10)

fig.tight_layout()
out = ROOT / "results/figures/stage3_summary.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=180)
print(f"saved {out}")
