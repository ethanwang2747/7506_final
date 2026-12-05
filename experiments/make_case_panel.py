"""Cross-model case panel: same image, same question, different verdicts.

Cases are selected by a stated rule, not by margin size:
  SmolVLM2 answers the same-image pair wrongly and Qwen2-VL answers it rightly,
  the two objects are in the same half of the image (so absolute position cannot
  settle it), and the six groups are represented before any group repeats.

Output: results/figures/paper_fig6_cases.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common import load_images  # noqa: E402

FIG = ROOT / "results/figures"
GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def qp_map(path):
    d = json.loads(Path(path).read_text())
    out = {}
    for m, mg in zip(d["meta"], d["margins"]):
        base, var = m["pair_id"].rsplit(":", 1)
        out.setdefault(base, {"label": m["label"]})[var] = mg
    return out


def main():
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    counts, sel = {}, []
    for r in rows:
        if r["group"] not in set(GROUPS):
            continue
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)

    smol = qp_map("/tmp/qp_base_check.json")
    qwen = qp_map(ROOT / "results/tokenbudget/qwen_mp147456.json")

    cands = []
    for r in sel:
        for role in ("source", "target"):
            key = f"{r['pair_id']}:{role}"
            if key not in smol or key not in qwen:
                continue
            s, q = smol[key], qwen[key]
            if "true" not in s or "opp" not in s:
                continue
            sign = 1 if s["label"] == 1 else -1
            s_ok = (s["true"] - s["opp"]) * sign > 0
            q_ok = (q["true"] - q["opp"]) * sign > 0
            iid = r[f"{role}_image_id"]
            g = sg[iid]
            W, H = g["width"], g["height"]
            bt = r[f"{role}_target"]["bbox"]
            br = r[f"{role}_reference"]["bbox"]
            ct = (bt[0] + bt[2] / 2) / W
            cr = (br[0] + br[2] / 2) / W
            cands.append({
                "row": r, "role": role, "key": key,
                "image_id": iid, "W": W, "H": H,
                "bt": bt, "br": br,
                "same_half": (ct < 0.5) == (cr < 0.5),
                "s_ok": s_ok, "q_ok": q_ok,
                "s": s, "q": q,
                "group": r["group"],
            })

    def legible(c):
        at = c["bt"][2] * c["bt"][3] / (c["W"] * c["H"])
        ar = c["br"][2] * c["br"][3] / (c["W"] * c["H"])
        xu0 = min(c["bt"][0], c["br"][0])
        xu1 = max(c["bt"][0] + c["bt"][2], c["br"][0] + c["br"][2])
        yu0 = min(c["bt"][1], c["br"][1])
        yu1 = max(c["bt"][1] + c["bt"][3], c["br"][1] + c["br"][3])
        union = (xu1 - xu0) * (yu1 - yu0) / (c["W"] * c["H"])
        return min(at, ar) >= 0.015 and union <= 0.75

    good = [c for c in cands if legible(c)]

    def pick(pred, role, used):
        for c in sorted([x for x in good if pred(x) and x["role"] == role],
                        key=lambda x: -abs(x["q"]["true"] - x["q"]["opp"])):
            if c["group"] not in used:
                return c
        return None

    used, chosen = set(), []
    for role in ("source", "target"):
        c = pick(lambda x: (not x["s_ok"]) and x["q_ok"] and x["same_half"], role, used)
        if c:
            chosen.append(c); used.add(c["group"])
    c = pick(lambda x: x["s_ok"] and x["q_ok"], "source", used)
    if c:
        chosen.append(c); used.add(c["group"])
    c = pick(lambda x: (not x["s_ok"]) and (not x["q_ok"]), "target", used)
    if c:
        chosen.append(c); used.add(c["group"])

    images = load_images(sorted({c["image_id"] for c in chosen}))

    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(4, 3, width_ratios=[1.05, 1, 1], wspace=0.28,
                          hspace=0.42)
    C_T, C_R = "#2E6FBF", "#E08214"
    for i, c in enumerate(chosen):
        ax = fig.add_subplot(gs[i, 0])
        img = images[c["image_id"]]
        ax.imshow(img)
        for box, col in ((c["bt"], C_T), (c["br"], C_R)):
            ax.add_patch(Rectangle((box[0], box[1]), box[2], box[3],
                                   fill=False, ec=col, lw=1.4))
        ax.set_axis_off()
        ax.set_title(c["row"]["question"], fontsize=7.2, loc="left", pad=2)

        for j, (model, d, col) in enumerate(
                (("SmolVLM2", c["s"], "#4C72B0"), ("Qwen2-VL", c["q"], "#C44E52"))):
            ax2 = fig.add_subplot(gs[i, 1 + j])
            tv, ov = d["true"], d["opp"]
            ax2.barh([1], [tv], color=col, height=0.5)
            ax2.barh([0], [ov], color=col, height=0.5, alpha=0.45)
            ax2.axvline(0, color="k", lw=0.8)
            ax2.set_yticks([1, 0])
            ax2.set_yticklabels(["original", "flipped"], fontsize=7)
            lim = max(abs(tv), abs(ov), 1.0) * 1.25
            ax2.set_xlim(-lim, lim)
            ax2.tick_params(axis="x", labelsize=6.5)
            ax2.set_title(f"{model}   Δ={abs(tv - ov):.2f}", fontsize=7.5, pad=2)
            ok = (tv - ov) * (1 if d["label"] == 1 else -1) > 0
            ax2.text(0.98, 0.5, "correct" if ok else "wrong",
                     transform=ax2.transAxes, ha="right", va="center",
                     fontsize=7, color="#2E7D32" if ok else "#B00020",
                     weight="bold")
    fig.suptitle("Same image, same question pair: a small separation means the "
                 "answer barely depends on which question is asked",
                 fontsize=8.6, y=0.995)
    fig.savefig(FIG / "paper_fig6_cases.png")
    print("saved", FIG / "paper_fig6_cases.png")
    for c in chosen:
        print(c["group"], c["role"], "same_half", c["same_half"],
              "smol", {k: round(v, 2) for k, v in c["s"].items() if k != "label"},
              "qwen", {k: round(v, 2) for k, v in c["q"].items() if k != "label"})


if __name__ == "__main__":
    main()
