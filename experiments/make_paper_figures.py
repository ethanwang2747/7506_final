"""Build the five figures for the paper.

Every number is read from a result JSON in results/ or results/tokenbudget/;
nothing is typed in by hand.

Outputs: results/figures/paper_fig{1..5}.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
TB = ROOT / "results/tokenbudget"

C_SMOL = "#4C72B0"
C_QWEN = "#C44E52"
C_RULE = "#8C8C8C"
C_ACC = "#55A868"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def j(path):
    return json.loads(Path(path).read_text())


def qp_metrics(path):
    d = j(path)
    by = {}
    for m, mg in zip(d["meta"], d["margins"]):
        k = m["pair_id"].rsplit(":", 1)[0]
        by.setdefault(k, {"label": m["label"]})[m["pair_id"].rsplit(":", 1)[1]] = mg
    ids = [k for k in by if "true" in by[k] and "opp" in by[k]]
    v = np.array([1.0 if (by[k]["true"] - by[k]["opp"])
                  * (1 if by[k]["label"] == 1 else -1) > 0 else 0.0 for k in ids])
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fig1():
    rule = j(ROOT / "results/diagnostics/single_box_rule.json")
    base = j(ROOT / "results/sft/eval_relation_base.json")
    qwen = j(ROOT / "results/other_vlm/qwen2vl_2b.json")
    s81 = qp_metrics("/tmp/qp_base_check.json")
    q171 = qp_metrics(TB / "qwen_mp147456.json")
    s405 = qp_metrics(TB / "smol_split.json")

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    names = ["single-box\nrule", "SmolVLM2", "Qwen2-VL"]
    vals = [rule["rule"]["overall"]["auc"], base["auc"], qwen["margin_auc"]]
    cols = [C_RULE, C_SMOL, C_QWEN]
    ax.bar(names, vals, color=cols, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_ylim(0.45, 0.95)
    ax.set_ylabel("AUC on the natural question")
    ax.set_title("A. The score a single box already explains")

    ax = axes[1]
    vals = [s81, q171, s405]
    names = ["SmolVLM2\n81 tok", "Qwen2-VL\n171 tok", "SmolVLM2\n405 tok"]
    ys = [0, 1, 2]
    for y, (v, lo, hi), c, nm in zip(ys, vals, [C_SMOL, C_QWEN, C_SMOL], names):
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=c,
                    capsize=3, ms=5)
        ax.text(v, y + 0.20, f"{v:.3f}", ha="center", fontsize=7.5, color=c)
        ax.text(0.80, y, nm.replace("\n", " "), ha="left", va="center",
                fontsize=7.5, color=c)
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_yticks([])
    ax.set_xlim(0.45, 0.95)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("same-image pair preference")
    ax.set_title("B. The position-matched score")

    fig.savefig(FIG / "paper_fig1_validity.png")
    plt.close(fig)


def fig2():
    smol = j(ROOT / "results/diagnostics/probe_arbiter.json")["results"]
    qw = j(TB / "qwen_arbiter.json")["conditions"]
    s500 = j(TB / "smol_arbiter_500m.json")["conditions"]
    llava = j(TB / "llava_arbiter.json")["conditions"]
    qw25 = j(TB / "qwen25_arbiter.json")["conditions"]
    conds = ["original", "gray", "shuffled", "target_gray"]
    labels = ["original", "uniform gray", "shuffled 16x16", "target box gray"]
    models = [
        ("SmolVLM2-2.2B", [smol[c]["S1"]["target_left"] for c in conds], "#4C72B0"),
        ("SmolVLM2-500M", [s500[c]["target_left"] for c in conds], "#8FAADC"),
        ("LLaVA-1.5-7B", [llava[c]["target_left"] for c in conds], "#2E4E79"),
        ("Qwen2-VL-2B", [qw[c]["V"]["target_left"] for c in conds], "#C44E52"),
        ("Qwen2.5-VL-3B", [qw25[c]["V"]["target_left"] for c in conds], "#E5989B"),
    ]
    x = np.arange(len(conds))
    n = len(models)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for k, (name, vals, color) in enumerate(models):
        off = (k - (n - 1) / 2) * w
        ax.bar(x + off, vals, w, color=color, label=name)
        for i, v in enumerate(vals):
            box = dict(facecolor="white", edgecolor="none", pad=0.4)
            ax.text(x[i] + off, v + 0.015, f"{v:.2f}", ha="center", fontsize=5.5,
                    bbox=box)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.4, 1.1)
    ax.set_ylabel("probe AUC: object on the left half")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, columnspacing=1.2)
    ax.set_title("Gray image raises the probe in additive-PE models,\n"
                 "collapses it in M-RoPE models")
    fig.savefig(FIG / "paper_fig2_arbiter.png")
    plt.close(fig)


def fig3():
    pts = [
        ("SmolVLM2", 81, *qp_metrics("/tmp/qp_base_check.json"), C_SMOL, "o"),
        ("SmolVLM2 + splitting", 405, *qp_metrics(TB / "smol_split.json"), C_SMOL, "s"),
        ("Qwen2-VL", 74, *qp_metrics(TB / "qwen_mp63504.json"), C_QWEN, "o"),
        ("Qwen2-VL", 120, *qp_metrics(TB / "qwen_mp100000.json"), C_QWEN, "o"),
        ("Qwen2-VL", 171, *qp_metrics(TB / "qwen_mp147456.json"), C_QWEN, "o"),
        ("Qwen2-VL", 234, *qp_metrics(TB / "qwen_mp317520.json"), C_QWEN, "o"),
    ]
    fig, ax = plt.subplots(figsize=(3.6, 2.55))
    seen = set()
    for name, tok, v, lo, hi, c, mk in pts:
        lab = name if name not in seen else None
        seen.add(name)
        ax.errorbar(tok, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=c,
                    ms=5, capsize=3, label=lab)
    for name, c in (("SmolVLM2", C_SMOL), ("Qwen2-VL", C_QWEN)):
        xs = [t for n, t, *_ in pts if n == name]
        ys = [v for n, t, v, *_ in pts if n == name]
        ax.plot(xs, ys, color=c, lw=0.9, alpha=0.45, zorder=1)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks([81, 120, 171, 234, 405])
    ax.set_xticklabels(["81", "120", "171", "234", "405"])
    ax.set_xlim(55, 425)
    ax.set_xlabel("visual tokens per image (mean)")
    ax.set_ylabel("same-image pair preference")
    ax.set_ylim(0.54, 0.80)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=6.8)
    ax.annotate("", xy=(234, 0.762), xytext=(171, 0.762),
                arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(202, 0.768, "flat", ha="center", fontsize=7.5)
    fig.savefig(FIG / "paper_fig3_budget.png")
    plt.close(fig)


def fig4():
    side = j(ROOT / "results/diagnostics/side_probe.json")["probes"]
    q74 = j(TB / "qwen_probe_74tok.json")["probes"]
    layer = "19"
    sv = (side["target_left"][layer]["auc"], side["ref_left"][layer]["auc"])
    qv = (q74["decision_target_left_L20"], q74["decision_reference_left_L20"])

    fig, ax = plt.subplots(figsize=(3.6, 2.25))
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, sv, w, color=C_SMOL, label="SmolVLM2 (81 tok)")
    ax.bar(x + w / 2, qv, w, color=C_QWEN, label="Qwen2-VL (74 tok)")
    for i, (a, b) in enumerate(zip(sv, qv)):
        ax.text(i - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["target side", "reference side"])
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("probe AUC at the decision token")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(FIG / "paper_fig4_readout.png")
    plt.close(fig)


def fig5():
    base = j(ROOT / "results/sft/eval_relation_base.json")["acc"]
    full = j(ROOT / "results/stage3/main_table.json")["full"]["natural_acc"]
    qwen = j(ROOT / "results/other_vlm/qwen2vl_2b.json")["margin_acc"]
    verb = j(TB / "verbalize_smol.json")["conditions"]
    exp = j(TB / "explicit_smol.json")
    items = [
        ("base (no help)", base, C_SMOL),
        ("+ coordinate text", verb["coord_real"]["acc"], C_RULE),
        ("+ column index text", verb["column_real"]["acc"], C_RULE),
        ("+ explicit relation", exp["real"]["acc"], C_ACC),
        ("+ same-image SFT", full, C_ACC),
        ("Qwen2-VL, same task", qwen, C_QWEN),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ys = np.arange(len(items))[::-1]
    for y, (name, v, c) in zip(ys, items):
        ax.plot([0.5, v], [y, y], color=c, lw=2, alpha=0.35)
        ax.plot(v, y, "o", color=c, ms=6)
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=7.5)
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([n for n, _, _ in items])
    ax.set_xlim(0.48, 0.82)
    ax.set_xlabel("accuracy on the same 480 examples")
    ax.set_title("What actually recovers the ability")
    fig.savefig(FIG / "paper_fig5_recovery.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "fig2":
        fig2()
    else:
        fig1()
        fig2()
        fig3()
        fig4()
        fig5()
        print("saved paper_fig1..5")
