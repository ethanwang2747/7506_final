"""Diagnose why Depth Anything agrees with GQA front/back at only ~49%.

For the paper's 168-pair front/back set, compare several depth statistics per
oracle box and report agreement with the annotation for each:
  median          median depth in box (used in depth_cue_fb)
  p10             10th percentile (the object's closest pixels)
  center          median of the central 50% of the box
  nonoverlap      median over the part of the box not covered by the other box
Also writes an example panel with images, boxes and per-stat agreement.

Output: results/tokenbudget/depth_diag_fb.json
        results/figures/fb_depth_panel.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import load_images
from experiments.depth_cue_fb import (DEPTH_MODEL, box_median, depth_map,
                                      load_depth_model)


def stat_p10(dmap, box):
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(dmap.shape[1] - 1, x))
    y = max(0, min(dmap.shape[0] - 1, y))
    w = max(1, min(dmap.shape[1] - x, w))
    h = max(1, min(dmap.shape[0] - y, h))
    return float(np.percentile(dmap[y:y + h, x:x + w], 10))


def stat_center(dmap, box):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    half = [cx - w / 4, cy - h / 4, w / 2, h / 2]
    return box_median(dmap, half)


def clip(box, shape):
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(shape[1] - 1, x))
    y = max(0, min(shape[0] - 1, y))
    w = max(1, min(shape[1] - x, w))
    h = max(1, min(shape[0] - y, h))
    return x, y, w, h


def stat_nonoverlap(dmap, box, other):
    x, y, w, h = clip(box, dmap.shape)
    ox, oy, ow, oh = clip(other, dmap.shape)
    region = dmap[y:y + h, x:x + w].copy()
    ix0, iy0 = max(x, ox) - x, max(y, oy) - y
    ix1 = min(x + w, ox + ow) - x
    iy1 = min(y + h, oy + oh) - y
    mask = np.ones_like(region, dtype=bool)
    if ix1 > ix0 and iy1 > iy0:
        mask[iy0:iy1, ix0:ix1] = False
    vals = region[mask]
    if vals.size == 0:
        return box_median(dmap, box)
    return float(np.median(vals))


def overlap_frac(bt, br):
    ix0 = max(bt[0], br[0])
    iy0 = max(bt[1], br[1])
    ix1 = min(bt[0] + bt[2], br[0] + br[2])
    iy1 = min(bt[1] + bt[3], br[1] + br[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area = min(bt[2] * bt[3], br[2] * br[3])
    return inter / max(area, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="results/sft/eval_qpairs_fb_base.json")
    ap.add_argument("--out", default="results/tokenbudget/depth_diag_fb.json")
    ap.add_argument("--panel", default="results/figures/fb_depth_panel.png")
    args = ap.parse_args()

    rows = json.load(open(ROOT / args.meta))["meta"]
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    pairs = {}
    for r in rows:
        key = r["pair_id"].rsplit(":", 1)[0]
        if r["label"] != 1 or key in pairs:
            continue
        _, iid, oid_t, oid_r, _ = r["pair_id"].split(":")
        objs = sg[iid]["objects"]
        pairs[key] = {
            "image_id": iid, "group": r["group"],
            "bt": [objs[oid_t][k] for k in ("x", "y", "w", "h")],
            "br": [objs[oid_r][k] for k in ("x", "y", "w", "h")],
        }
    pairs = list(pairs.values())
    ids = sorted({str(p["image_id"]) for p in pairs})
    images = load_images(ids)

    dproc, dmodel = load_depth_model()
    for p in pairs:
        dm = depth_map(dproc, dmodel, images[str(p["image_id"])])
        p["stats"] = {
            "median": (box_median(dm, p["bt"]), box_median(dm, p["br"])),
            "p10": (stat_p10(dm, p["bt"]), stat_p10(dm, p["br"])),
            "center": (stat_center(dm, p["bt"]), stat_center(dm, p["br"])),
            "nonoverlap": (stat_nonoverlap(dm, p["bt"], p["br"]),
                           stat_nonoverlap(dm, p["br"], p["bt"])),
        }
        p["overlap"] = overlap_frac(p["bt"], p["br"])
        W, H = images[str(p["image_id"])].size
        # vertical position of box bottom (2D cue)
        p["bottom_t"] = (p["bt"][1] + p["bt"][3]) / H
        p["bottom_r"] = (p["br"][1] + p["br"][3]) / H

    out = {"n": len(pairs), "stats": {}}
    for stat in ("median", "p10", "center", "nonoverlap"):
        agree = [1.0 if p["stats"][stat][0] > p["stats"][stat][1] else 0.0
                 for p in pairs]
        out["stats"][stat] = float(np.mean(agree))
    # 2D cue for reference: target bottom edge lower means "in front"
    agree_2d = [1.0 if p["bottom_t"] > p["bottom_r"] else 0.0 for p in pairs]
    out["stats"]["bottom2d"] = float(np.mean(agree_2d))
    out["overlap_mean"] = float(np.mean([p["overlap"] for p in pairs]))
    out["overlap_frac_gt30"] = float(np.mean([p["overlap"] > 0.3 for p in pairs]))
    noov = [p for p in pairs if p["overlap"] <= 0.3]
    for stat in ("median", "p10", "center", "nonoverlap"):
        out["stats"][stat + "_no_overlap"] = float(np.mean(
            [1.0 if p["stats"][stat][0] > p["stats"][stat][1] else 0.0
             for p in noov])) if noov else None
    print(json.dumps(out["stats"], indent=1), flush=True)

    # panel: first 8 pairs
    tiles = []
    for p in pairs[:8]:
        img = images[str(p["image_id"])].copy().convert("RGB")
        img.thumbnail((360, 360))
        dr = ImageDraw.Draw(img)
        sx = img.size[0] / p["W"] if "W" in p else 1.0
        bt = p["bt"]
        br = p["br"]
        W0, H0 = img.size
        W, H = images[str(p["image_id"])].size
        scx, scy = W0 / W, H0 / H
        dr.rectangle([bt[0] * scx, bt[1] * scy, (bt[0] + bt[2]) * scx,
                      (bt[1] + bt[3]) * scy], outline=(66, 135, 245), width=3)
        dr.rectangle([br[0] * scx, br[1] * scy, (br[0] + br[2]) * scx,
                      (br[1] + br[3]) * scy], outline=(245, 150, 60), width=3)
        tiles.append((img, p))
    cols = 4
    rows_n = (len(tiles) + cols - 1) // cols
    tw = max(t.size[0] for t, _ in tiles)
    th = max(t.size[1] for t, _ in tiles) + 46
    panel = Image.new("RGB", (cols * tw, rows_n * th), (255, 255, 255))
    dr = ImageDraw.Draw(panel)
    for i, (img, p) in enumerate(tiles):
        x, y = (i % cols) * tw, (i // cols) * th
        panel.paste(img, (x, y))
        med = p["stats"]["median"]
        txt = (f"{p['group']}\nmed t={med[0]:.2f} r={med[1]:.2f} "
               f"ov={p['overlap']:.2f}")
        dr.text((x + 4, y + img.size[1] + 4), txt, fill=(0, 0, 0))
    panel.save(ROOT / args.panel)

    json.dump(out, open(ROOT / args.out, "w"), indent=1)
    print("saved", args.out, "and", args.panel)


if __name__ == "__main__":
    main()
