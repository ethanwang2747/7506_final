"""Front/back visual input repair: depth map as a second image.

Canvas design avoids multi-image token-budget confounds: each prompt image is
a side-by-side canvas [RGB | second], where second is the Depth Anything V2
map (brighter = closer), a uniform gray image, or a patch-shuffled depth map.
All canvases have identical layout and token count, so any depth > gray gain
is attributable to the depth information itself.

Conditions:
  canvas_gray     RGB | gray      (layout/budget control, expect ~= base 0.649)
  canvas_depth    RGB | depth map (the input repair)
  canvas_shuffle  RGB | shuffled depth (spatial correspondence destroyed)

Metric: same-image pair preference on the paper's 168-pair front/back set,
identical to experiments/depth_cue_fb.py.

Output: results/tokenbudget/depth_image_fb.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import (ROOT, batch_margins, load_images, load_model,
                                load_processor, yes_no_ids)
from experiments.depth_cue_fb import (depth_map, load_depth_model, pair_pref)


def shuffle_patches(img, grid=16, seed=0):
    w, h = img.size
    pw, ph = w // grid, h // grid
    tiles = [img.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph))
             for r in range(grid) for c in range(grid)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tiles))
    out = Image.new("RGB", (pw * grid, ph * grid))
    for i, idx in enumerate(perm):
        out.paste(tiles[idx], ((i % grid) * pw, (i // grid) * ph))
    return out


def depth_to_img(dm):
    d = dm.astype(np.float32)
    d = (d - d.min()) / max(d.max() - d.min(), 1e-6)
    arr = (d * 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def canvas(a, b):
    w, h = a.size
    b = b.resize((w, h))
    out = Image.new("RGB", (2 * w, h))
    out.paste(a, (0, 0))
    out.paste(b, (w, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="results/sft/eval_qpairs_fb_base.json")
    ap.add_argument("--out", default="results/tokenbudget/depth_image_fb.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    rows = json.load(open(ROOT / args.meta))["meta"]
    ids = sorted({str(r["image_id"]) for r in rows})
    images = load_images(ids)

    dproc, dmodel = load_depth_model()
    variants = {}
    for iid in ids:
        img = images[iid]
        dm = depth_to_img(depth_map(dproc, dmodel, img))
        gray = Image.new("RGB", img.size, (128, 128, 128))
        variants[iid] = {
            "canvas_gray": canvas(img, gray),
            "canvas_depth": canvas(img, dm),
            "canvas_shuffle": canvas(img, shuffle_patches(dm)),
        }

    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    yes, no = yes_no_ids(proc)

    out = {"n": len(rows), "conditions": {}}
    for cond in ("canvas_gray", "canvas_depth", "canvas_shuffle"):
        items = [{"question": r["question"],
                  "image": variants[str(r["image_id"])][cond]} for r in rows]
        m = np.array(batch_margins(model, proc, items, yes, no,
                                   args.batch_size))
        pref, ci = pair_pref(m, rows)
        out["conditions"][cond] = {"pair_pref": pref, "ci": ci,
                                   "margins": [round(float(v), 4) for v in m]}
        print(cond, "pair_pref", round(pref, 3), ci, flush=True)

    dst = ROOT / args.out
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
