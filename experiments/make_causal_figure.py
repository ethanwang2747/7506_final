"""Figure 3: causal interventions (steering dose-response and knockout)."""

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
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # (a) steering dose-response
    ax = axes[0]
    for tag, path, color in [("base", "results/stage3/steering_rc.json", "#888888"),
                             ("SFT", "results/stage3/steering_rc_full.json", "#54A24B")]:
        d = json.load(open(ROOT / path))
        rec = d["directions"]["d"]
        alphas = sorted(float(k.split("_")[1]) for k in rec)
        vals = [rec[f"alpha_{a}"]["delta_corr"] for a in alphas]
        ax.plot(alphas, vals, "-o", color=color, label=tag, ms=4)
        r = d["directions"]["random"]["alpha_1.0"]["delta_corr"]
        ax.scatter([1], [r], marker="x", color=color, s=50)
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("alpha")
    ax.set_ylabel("delta corrupted margin")
    ax.set_title("(a) L15 steering: dose-response (x = random)", fontsize=9)
    ax.legend(fontsize=8)

    # (b) knockout preference
    ax = axes[1]
    groups = ["early", "mid", "late", "all"]
    width = 0.36
    x = np.arange(len(groups))
    for j, (tag, path, color) in enumerate([
            ("base", "results/diagnostics/stage1_attention_knockout_base.json", "#888888"),
            ("SFT", "results/diagnostics/stage1_attention_knockout_full.json", "#54A24B")]):
        d = json.load(open(ROOT / path))["per_pair"]
        t = [np.mean([p[f"{g}:target"]["clean"] > p[f"{g}:target"]["moved"] for p in d]) for g in groups]
        r = [np.mean([p[f"{g}:random"]["clean"] > p[f"{g}:random"]["moved"] for p in d]) for g in groups]
        ax.plot(x - 0.08 + j * 0.16, t, "-o", color=color, ms=4, label=f"{tag} target")
        ax.plot(x - 0.08 + j * 0.16, r, ":s", color=color, ms=3, alpha=0.6, label=f"{tag} random")
    ax.set_xticks(x, groups)
    ax.set_ylim(0.45, 0.8)
    ax.set_ylabel("P(clean > corrupted)")
    ax.set_title("(b) knockout: no target-specific effect", fontsize=9)
    ax.legend(fontsize=6, ncol=2)

    fig.tight_layout()
    out = ROOT / "results/figures/causal_figure.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
