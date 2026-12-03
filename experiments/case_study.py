"""Case-study flow figure: image -> L15 attention -> layer probe -> answer.

Rows are selected examples (base wrong / SFT right, both wrong, etc.).
Columns: image with boxes and question, base attention, SFT attention, margins.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, build_prompt, load_images, load_model,
                                load_processor, yes_no_ids)
from experiments.e0_validate import prepare

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def pair_deltas(path):
    d = json.load(open(ROOT / path))
    by = {}
    for m, mg in zip(d["meta"], d["margins"]):
        b, v = m["pair_id"].rsplit(":", 1)
        by.setdefault(b, {"label": m["label"]})[v] = mg
    out = {}
    for b, v in by.items():
        if "true" not in v:
            continue
        sign = 1 if v["label"] == 1 else -1
        out[b] = {"delta": sign * (v["true"] - v["opp"]), "label": v["label"]}
    return out


def attn_map(model, proc, question, image, layer=15):
    inp = prepare(proc, question, image)
    ids = inp["input_ids"][0]
    vpos = (ids == model.config.image_token_id).nonzero().flatten()
    with torch.no_grad():
        out = model(**inp, output_attentions=True, use_cache=False)
    a = out.attentions[layer][0, :, -1, :].float().mean(0)  # seq
    mass = a[vpos].reshape(9, 9).cpu().numpy()
    mass = (mass - mass.min()) / (mass.max() - mass.min() + 1e-6)
    return mass


def main():
    base = pair_deltas("results/sft/eval_qpairs_base.json")
    full = pair_deltas("results/sft/eval_qpairs_full.json")
    rows = {}
    for r in read_jsonl(ROOT / "data/derived/spatial_qpairs_test.jsonl"):
        pb, var = r["pair_id"].rsplit(":", 1)
        rows.setdefault(pb, {})[var] = r
    recs = {r["pair_id"]: r for r in read_jsonl(ROOT / "data/derived/spatial_pairs_test.jsonl")}

    cases = []
    for b in base:
        if b not in full or b not in rows:
            continue
        if base[b]["delta"] < 0 and full[b]["delta"] > 0:
            cases.append(("base wrong, SFT right", b))
    for b in base:
        if b not in full or b not in rows:
            continue
        if base[b]["delta"] < 0 and full[b]["delta"] < 0:
            cases.append(("both wrong", b))
    cases = cases[:2]
    if not cases:
        print("no cases found")
        return

    images = load_images(sorted({rows[b]["true"]["image_id"] for _, b in cases}))
    proc = load_processor(splitting=False)
    yes, no = yes_no_ids(proc)

    # base attention first, then free the model, then SFT
    base_maps = []
    model = load_model(attn="eager")
    for _, b in cases:
        r = rows[b]["true"]
        base_maps.append(attn_map(model, proc, r["question"], images[r["image_id"]]))
    del model
    torch.cuda.empty_cache()

    from peft import PeftModel
    full_model = PeftModel.from_pretrained(load_model(attn="eager"),
                                           str(ROOT / "results/sft/adapter_full"))
    full_maps = []
    for _, b in cases:
        r = rows[b]["true"]
        full_maps.append(attn_map(full_model, proc, r["question"], images[r["image_id"]]))
    del full_model
    torch.cuda.empty_cache()

    fig, axes = plt.subplots(len(cases), 4, figsize=(13.0, 3.4 * len(cases)),
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1.2]})
    if len(cases) == 1:
        axes = axes[None, :]
    cols = ["image + question", "base L15 attention", "SFT L15 attention", "yes/no margin"]
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=9)

    for i, (label, b) in enumerate(cases):
        base_pid, var = b.rsplit(":", 1)
        r = rows[b]["true"]
        rec = recs[base_pid]
        iid = r["image_id"]
        img = images[iid]
        ax = axes[i, 0]
        ax.imshow(img)
        for key, color in (("target", "#4C78A8"), ("reference", "#F58518")):
            bb = rec[f"{var}_{key}"]["bbox"]
            ax.add_patch(Rectangle((bb[0], bb[1]), bb[2], bb[3], fill=False,
                                   edgecolor=color, lw=1.8))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(r["question"], fontsize=7)
        ax.set_ylabel(label, fontsize=8)

        ax = axes[i, 1]
        ax.imshow(img)
        ax.imshow(np.ma.masked_less(base_maps[i], np.percentile(base_maps[i], 70)),
                  cmap="turbo", alpha=0.75, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[i, 2]
        ax.imshow(img)
        ax.imshow(np.ma.masked_less(full_maps[i], np.percentile(full_maps[i], 70)),
                  cmap="turbo", alpha=0.75, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[i, 3]
        vals = [base[b]["delta"], full[b]["delta"]]
        ax.barh([1, 0], vals, color=["#888888", "#54A24B"])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks([1, 0], ["base", "SFT"], fontsize=8)
        ax.set_xlabel("signed margin (true - opp)", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)

    # flow arrows
    for i in range(len(cases)):
        for j in range(3):
            axes[i, j].text(1.02, 0.5, "→", transform=axes[i, j].transAxes,
                            fontsize=15, va="center", ha="left")

    # footer: layer-wise relation probe
    base_l = json.load(open(ROOT / "results/stage3/rel_decomp.json"))
    full_l = json.load(open(ROOT / "results/stage3/rel_decomp_full.json"))
    axf = fig.add_axes([0.08, 0.03, 0.55, 0.13])
    layers = [r["layer"] for r in base_l["layers"]]
    axf.plot(layers, [r["auc"]["left_of"] for r in base_l["layers"]],
             "-o", ms=2, color="#888888", label="base")
    axf.plot(layers, [r["auc"]["left_of"] for r in full_l["layers"]],
             "-o", ms=2, color="#54A24B", label="SFT")
    axf.axvline(15, color="#54A24B", lw=0.7, ls=":")
    axf.set_xlabel("layer", fontsize=7)
    axf.set_ylabel("relation probe AUC", fontsize=7)
    axf.tick_params(labelsize=6)
    axf.legend(fontsize=6, loc="lower right")

    fig.suptitle("Case study: image → L15 attention → layer readout → answer", fontsize=11)
    fig.tight_layout(rect=[0, 0.18, 1, 0.96])
    out = ROOT / "results/figures/case_study.png"
    fig.savefig(out, dpi=180)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
