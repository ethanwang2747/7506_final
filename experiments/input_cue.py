"""Input-level cue experiment on the same-image question pairs.

Conditions
    original      unchanged image
    boxes         red rectangles around target and reference
    dual          target and reference crops pasted side by side (no absolute position)
    random_boxes  red rectangles around two random objects (control)

If boxes lift the QP pair preference, the bottleneck is localisation/binding.
If dual lifts it, the model can compare content when absolute position is gone.
If none lifts it, the bottleneck is after binding (comparison/readout).

Outputs:
    results/stage3/input_cue.json
    results/stage3/input_cue.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, batch_margins, load_images, load_model,
                                load_processor, yes_no_ids)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def dir_adjusted(group):
    return -1.0 if "to the left of" in group else 1.0


def box_of(rec, role, which):
    b = rec[f"{role}_{which}"]["bbox"]
    return (int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3]))


def draw_boxes(img, boxes, color=(255, 0, 0), width=4):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        d.rectangle(b, outline=color, width=width)
    return out


def dual_crop(img, tb, rb, size=224):
    t = img.crop(tb).resize((size, size), Image.BICUBIC)
    r = img.crop(rb).resize((size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size * 2, size), (128, 128, 128))
    canvas.paste(t, (0, 0))
    canvas.paste(r, (size, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qpairs", default="data/derived/spatial_qpairs_test.jsonl")
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    qp = read_jsonl(ROOT / args.qpairs)
    recs = {r["pair_id"]: r for r in read_jsonl(ROOT / args.pairs)}
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))

    # parse base pair id and role
    parsed = []
    for r in qp:
        base, role, variant = r["pair_id"].rsplit(":", 2)
        parsed.append({"q": r, "base": base, "role": role, "variant": variant,
                       "rec": recs[base]})

    image_ids = sorted({p["rec"][f"{p['role']}_image_id"] for p in parsed})
    images = load_images(image_ids)
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    yes, no = yes_no_ids(proc)

    items, meta = [], []
    for p in parsed:
        rec, role = p["rec"], p["role"]
        img = images[rec[f"{role}_image_id"]]
        tb = box_of(rec, role, "target")
        rb = box_of(rec, role, "reference")
        conds = {"original": img,
                 "boxes": draw_boxes(img, [tb, rb]),
                 "dual": dual_crop(img, tb, rb)}
        # two random object boxes from the same scene graph
        g = sg[rec[f"{role}_image_id"]]
        objs = [(o["x"], o["y"], o["w"], o["h"]) for o in g["objects"].values()
                if o["w"] > 20 and o["h"] > 20]
        if len(objs) >= 2:
            pool = [b for b in objs
                    if (int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3]))
                    not in (tb, rb)]
            pick = pool[:2] if len(pool) >= 2 else objs[:2]
            rboxes = [(int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3]))
                      for b in pick]
            conds["random_boxes"] = draw_boxes(img, rboxes, color=(0, 128, 255))
        for cond, im in conds.items():
            items.append({"question": p["q"]["question"], "image": im})
            meta.append({"base": p["base"] + ":" + p["role"], "variant": p["variant"],
                         "cond": cond, "group": p["q"]["group"]})
    margins = np.array(batch_margins(model, proc, items, yes, no, args.batch_size))

    out = {"adapter": args.adapter, "tag": args.tag, "n": len(parsed),
           "margins": [float(v) for v in margins], "meta": meta, "conditions": {}}
    for cond in ("original", "boxes", "dual", "random_boxes"):
        sub = [(m, mg) for m, mg in zip(meta, margins) if m["cond"] == cond]
        by = {}
        for m, mg in sub:
            by.setdefault(m["base"], {})[m["variant"]] = mg
        pairs = [(v["true"], v["opp"]) for v in by.values()
                 if "true" in v and "opp" in v]
        vals = np.array([1.0 if t > o else 0.0 for t, o in pairs])
        # cluster by base pair (each uses one image)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(vals), len(vals))
            bs.append(vals[pick].mean())
        acc = np.mean([1.0 if (mg > 0) == (m["variant"] == "true") else 0.0
                       for m, mg in sub])
        out["conditions"][cond] = {
            "n_pairs": int(len(vals)),
            "pair_pref": float(vals.mean()),
            "pair_pref_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "answer_acc": float(acc),
        }

    outp = ROOT / (args.out or f"results/stage3/input_cue_{args.tag}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = [f"# Input cue ({args.tag})", "",
             "| condition | QP pair preference | 95% CI | answer acc |",
             "|---|---:|---|---:|"]
    for cond, v in out["conditions"].items():
        lines.append(f"| {cond} | {v['pair_pref']:.3f} | "
                     f"[{v['pair_pref_ci'][0]:.3f}, {v['pair_pref_ci'][1]:.3f}] | "
                     f"{v['answer_acc']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
