"""Figure 2: layer-wise mechanism (relation probe, coordinate R2, CKA)."""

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
    base = json.load(open(ROOT / "results/stage3/rel_decomp.json"))
    full = json.load(open(ROOT / "results/stage3/rel_decomp_full.json"))
    cka = json.load(open(ROOT / "results/stage3/cka_base_full.json"))
    nb = base["permutation_null"]["left_of_95"]
    layers = [r["layer"] for r in base["layers"]]
    b_rel = [r["auc"]["left_of"] for r in base["layers"]]
    f_rel = [r["auc"]["left_of"] for r in full["layers"]]
    b_cx = [r["r2"]["target_cx"] for r in base["layers"]]
    f_cx = [r["r2"]["target_cx"] for r in full["layers"]]
    ck = [r["cka"] if r["cka"] is not None else np.nan for r in cka["layers"]]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.0, 1.6, 1.2]})
    ax = axes[0]
    ax.plot(layers, b_rel, "-o", ms=2.5, color="#888888", label="base")
    ax.plot(layers, f_rel, "-o", ms=2.5, color="#54A24B", label="SFT")
    ax.axhline(nb, color="k", lw=0.8, ls="--", label="random-label 95%")
    ax.set_ylabel("relation probe AUC")
    ax.set_ylim(0.4, 0.8)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("(a) SFT makes the relation linearly readable from L12", fontsize=9)
    ax.axvline(12, color="#54A24B", lw=0.7, ls=":")

    ax = axes[1]
    ax.plot(layers, b_cx, "-o", ms=2.5, color="#888888")
    ax.plot(layers, f_cx, "-o", ms=2.5, color="#54A24B")
    ax.set_ylabel("target cx $R^2$")
    ax.set_title("(b) SFT installs a coordinate code after L15", fontsize=9)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(15, color="#54A24B", lw=0.7, ls=":")

    ax = axes[2]
    ax.bar(layers, ck, color="#4C78A8")
    ax.set_ylabel("CKA(base, SFT)")
    ax.set_xlabel("layer")
    ax.set_ylim(0, 1)
    ax.set_title("(c) representational change concentrates in L19-23", fontsize=9)
    ax.set_xticks(range(0, 24, 2))

    fig.tight_layout()
    out = ROOT / "results/figures/mechanism_layers.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
