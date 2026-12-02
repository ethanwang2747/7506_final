"""Figure: same-image QP preference as a function of visual token budget."""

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


def main():
    def qp(path):
        return json.load(open(ROOT / path))["pair_pref_acc"]

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    # SmolVLM: 81 native, ~405 with splitting
    ax.plot([81, 405], [qp("results/sft/eval_qpairs_base.json"),
                        qp("results/sft/eval_qpairs_split_base.json")],
            "-o", color="#888888", label="SmolVLM base")
    ax.plot([81, 405], [qp("results/sft/eval_qpairs_full.json"),
                        qp("results/sft/eval_qpairs_split_full.json")],
            "-o", color="#54A24B", label="SmolVLM SFT")
    # Qwen: ~81 (252^2) and ~165 (384^2)
    q81 = json.load(open(ROOT / "results/other_vlm/qwen2vl_2b_qp_81tok.json"))["real"]["pair_pref"]
    q165 = json.load(open(ROOT / "results/other_vlm/qwen2vl_2b_qp.json"))["real"]["pair_pref"]
    ax.plot([81, 165], [q81, q165], "-o", color="#B279A2", label="Qwen2-VL-2B")
    ax.axhline(0.5, color="k", lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([81, 165, 405])
    ax.set_xticklabels(["81", "165", "405"])
    ax.minorticks_off()
    ax.set_xlabel("visual tokens (approx.)")
    ax.set_ylabel("QP pair preference")
    ax.set_title("Same-image comparison vs visual token budget", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = ROOT / "results/figures/token_budget.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
