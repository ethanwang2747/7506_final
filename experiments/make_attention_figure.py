"""Figure: attention mass from the decision token to visual tokens."""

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
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, tag, title in zip(axes, ["base", "full"], ["base", "SFT"]):
        d = json.load(open(ROOT / f"results/stage3/attention_mass_{tag}.json"))
        pp = d["per_pair"]
        layers = range(len(pp[0]["layers"]))
        for key, color, label in [("target", "#4C78A8", "target"),
                                  ("reference", "#F58518", "reference"),
                                  ("random", "#999999", "random")]:
            vals = [np.mean([p["layers"][li][key] for p in pp]) for li in layers]
            ax.plot(range(len(vals)), vals, "-o", ms=2.5, color=color, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("layer")
        ax.set_xticks(range(0, 24, 4))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("attention mass")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "results/figures/attention_mass.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
