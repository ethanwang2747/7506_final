"""Case gallery: success, regression, both-wrong and front/back examples.

Columns: image+question, base L15 attention, SFT L15 attention, signed margins.
The gallery is saved in full; --select picks rows for the main figure.
"""

import argparse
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
        by.setdefault(b, {"label": m["label"], "group": m["group"]})[v] = mg
    out = {}
    for b, v in by.items():
        if "true" not in v or "opp" not in v:
            continue
        sign = 1 if v["label"] == 1 else -1
        out[b] = {"delta": sign * (v["true"] - v["opp"]),
                  "group": v["group"], "label": v["label"]}
    return out


def attn_map(model, proc, question, image, layer=15):
    inp = prepare(proc, question, image)
    ids = inp["input_ids"][0]
    vpos = (ids == model.config.image_token_id).nonzero().flatten()
    with torch.no_grad():
        out = model(**inp, output_attentions=True, use_cache=False)
    a = out.attentions[layer][0, :, -1, :].float().mean(0)
    mass = a[vpos].reshape(9, 9).cpu().numpy()
    return (mass - mass.min()) / (mass.max() - mass.min() + 1e-6)


def select_cases():
    base = pair_deltas("results/sft/eval_qpairs_base.json")
    full = pair_deltas("results/sft/eval_qpairs_full.json")
    rows = {}
    for r in read_jsonl(ROOT / "data/derived/spatial_qpairs_test.jsonl"):
        pb, var = r["pair_id"].rsplit(":", 1)
        rows.setdefault(pb, {})[var] = r
    recs = {r["pair_id"]: r for r in read_jsonl(ROOT / "data/derived/spatial_pairs_test.jsonl")}

    fb_base = pair_deltas("results/sft/eval_qpairs_fb_base.json")
    fb_full = pair_deltas("results/sft/eval_qpairs_fb_full.json")
    fb_q = pair_deltas("results/other_vlm/qwen2vl_2b_fb.json")
    fb_rows = {}
    for r in read_jsonl(ROOT / "data/derived/frontback_qp_subset.jsonl"):
        pb, var = r["pair_id"].rsplit(":", 1)
        fb_rows.setdefault(pb, {})[var] = r
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))

    def qp_case(kind, b):
        pb, role = b.rsplit(":", 1)
        r = rows[b]["true"]
        rec = recs[pb]
        boxes = []
        for key, color in (("target", "#4C78A8"), ("reference", "#F58518")):
            bb = rec[f"{role}_{key}"]["bbox"]
            boxes.append((bb, color))
        return {"kind": kind, "group": r["group"], "image_id": r["image_id"],
                "question": r["question"], "boxes": boxes,
                "margins": {"base": base[b]["delta"], "full": full[b]["delta"]}}

    def fb_case(kind, b):
        r = fb_rows[b]["true"]
        _, iid, oid, other = b.split(":")
        boxes = []
        for o, color in ((oid, "#4C78A8"), (other, "#F58518")):
            oo = sg[iid]["objects"][o]
            boxes.append(([oo["x"], oo["y"], oo["w"], oo["h"]], color))
        return {"kind": kind, "group": r["group"], "image_id": r["image_id"],
                "question": r["question"], "boxes": boxes,
                "margins": {"base": fb_base[b]["delta"], "full": fb_full[b]["delta"],
                            "qwen": fb_q[b]["delta"]}}

    success = [(b, base[b]["delta"], full[b]["delta"]) for b in base
               if b in full and base[b]["delta"] < -0.3 and full[b]["delta"] > 2]
    success.sort(key=lambda x: x[1])  # clearest base failures first
    reg = [(b, base[b]["delta"], full[b]["delta"]) for b in base
           if b in full and base[b]["delta"] > 0.3 and full[b]["delta"] < -1]
    reg.sort(key=lambda x: x[2])
    wrong = [(b, base[b]["delta"], full[b]["delta"]) for b in base
             if b in full and base[b]["delta"] < -0.5 and full[b]["delta"] < -0.5]
    wrong.sort(key=lambda x: x[1] + x[2])

    fb_success = [(b, fb_base[b]["delta"], fb_q[b]["delta"]) for b in fb_base
                  if b in fb_q and fb_base[b]["delta"] < -0.3 and fb_q[b]["delta"] > 1]
    fb_success.sort(key=lambda x: -(x[2] - x[1]))

    cases, seen = [], set()
    for kind, pool, n in (("success", success, 4), ("regression", reg, 2),
                          ("both wrong", wrong, 2)):
        for b, _, _ in pool:
            g = base[b]["group"]
            if g in seen:
                continue
            seen.add(g)
            cases.append(qp_case(kind, b))
            if sum(1 for c in cases if c["kind"] == kind) >= n:
                break
    for b, _, _ in fb_success[:2]:
        cases.append(fb_case("front/back", b))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", default="", help="comma-separated case indices")
    ap.add_argument("--out", default="results/figures/case_study_gallery.png")
    args = ap.parse_args()

    cases = select_cases()
    print("cases:")
    for i, c in enumerate(cases):
        print(i, c["kind"], c["group"], {k: round(v, 2) for k, v in c["margins"].items()})

    images = load_images(sorted({c["image_id"] for c in cases}))
    proc = load_processor(splitting=False)
    yes, no = yes_no_ids(proc)

    base_maps = []
    model = load_model(attn="eager")
    for c in cases:
        base_maps.append(attn_map(model, proc, c["question"], images[c["image_id"]]))
    del model
    torch.cuda.empty_cache()

    from peft import PeftModel
    full_model = PeftModel.from_pretrained(load_model(attn="eager"),
                                           str(ROOT / "results/sft/adapter_full"))
    full_maps = []
    for c in cases:
        full_maps.append(attn_map(full_model, proc, c["question"], images[c["image_id"]]))
    del full_model
    torch.cuda.empty_cache()

    if args.select:
        idx = [int(x) for x in args.select.split(",")]
        cases = [cases[i] for i in idx]
        base_maps = [base_maps[i] for i in idx]
        full_maps = [full_maps[i] for i in idx]

    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(13.0, 3.35 * n),
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1.25]})
    if n == 1:
        axes = axes[None, :]
    for j, title in enumerate(["image + question", "base L15 attention",
                               "SFT L15 attention", "signed margin"]):
        axes[0, j].set_title(title, fontsize=9)

    for i, c in enumerate(cases):
        img = images[c["image_id"]]
        ax = axes[i, 0]
        ax.imshow(img)
        for bb, color in c["boxes"]:
            ax.add_patch(Rectangle((bb[0], bb[1]), bb[2], bb[3], fill=False,
                                   edgecolor=color, lw=1.7))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(c["question"], fontsize=7)
        ax.set_ylabel(f"{c['kind']}\n{c['group']}", fontsize=7)

        ew, eh = img.size
        extent = (-0.5, ew - 0.5, eh - 0.5, -0.5)
        for j, am in ((1, base_maps[i]), (2, full_maps[i])):
            ax = axes[i, j]
            ax.imshow(img)
            ax.imshow(np.ma.masked_less(am, np.percentile(am, 70)),
                      cmap="turbo", alpha=0.65, vmin=0, vmax=1,
                      extent=extent, interpolation="nearest")
            for bb, color in c["boxes"]:
                ax.add_patch(Rectangle((bb[0], bb[1]), bb[2], bb[3], fill=False,
                                       edgecolor=color, lw=1.2, alpha=0.95))
            ax.set_xticks([]); ax.set_yticks([])

        ax = axes[i, 3]
        keys = [k for k in ("base", "full", "qwen") if k in c["margins"]]
        vals = [c["margins"][k] for k in keys]
        colors = {"base": "#888888", "full": "#54A24B", "qwen": "#B279A2"}
        ax.barh(range(len(keys))[::-1], vals, color=[colors[k] for k in keys])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(keys))[::-1], keys, fontsize=7)
        ax.set_xlabel("signed margin", fontsize=7)
        ax.tick_params(axis="x", labelsize=6)

    fig.suptitle("Case gallery: image → L15 attention → answer", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
