"""Front/back input repair: explicit depth cues from Depth Anything V2.

Tests whether the front/back boundary is an input boundary: prepend relative
depth information for the target/reference boxes and measure same-image pair
preference for SmolVLM2 on the paper's 168-pair front/back set.

Conditions:
  base        question only (reference: 0.661)
  nums        + relative closeness values for both boxes (larger = closer)
  order       + explicit depth order from the map (ceiling analog of the
              explicit-relation control)
  swap        the nums condition with the two values swapped (if the model
              uses the numbers, this should break it)
  placebo     nums with random values in the same range

The depth map's own agreement with the human annotation is reported as the
cue quality ceiling.

Output: results/tokenbudget/depth_cue_fb.json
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

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def load_depth_model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(
        DEPTH_MODEL, dtype=torch.float16, device_map={"": 0}).eval()
    return proc, model


def depth_map(proc, model, img):
    inp = proc(images=[img], return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    with torch.no_grad():
        out = model(**inp).predicted_depth[0].float()
    # resize to image size (W, H)
    W, H = img.size
    out = torch.nn.functional.interpolate(
        out[None, None], size=(H, W), mode="bilinear")[0, 0]
    return out.cpu().numpy()


def box_median(dmap, box):
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(dmap.shape[1] - 1, x))
    y = max(0, min(dmap.shape[0] - 1, y))
    w = max(1, min(dmap.shape[1] - x, w))
    h = max(1, min(dmap.shape[0] - y, h))
    return float(np.median(dmap[y:y + h, x:x + w]))


def pair_pref(margins, rows):
    by = {}
    for r, s in zip(rows, margins):
        key = r["pair_id"].rsplit(":", 1)[0]
        by.setdefault(key, {"label": r["label"]})[r["pair_id"].rsplit(":", 1)[1]] = s
    deltas = [(v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1)
              for v in by.values() if "true" in v and "opp" in v]
    pref_by_img = {}
    for r, s in zip(rows, margins):
        key = r["pair_id"].rsplit(":", 1)[0]
        pref_by_img.setdefault(r["image_id"], []).append(
            (key, s, r["pair_id"].rsplit(":", 1)[1], r["label"]))
    uniq = sorted(pref_by_img)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        pick = rng.choice(uniq, len(uniq), replace=True)
        vals = []
        for im in pick:
            d = {}
            for key, s, tag, lab in pref_by_img[im]:
                d.setdefault(key, {"label": lab})[tag] = s
            vals.extend([1.0 if (v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1) > 0
                         else 0.0 for v in d.values() if "true" in v and "opp" in v])
        if vals:
            boot.append(np.mean(vals))
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return float(np.mean([d > 0 for d in deltas])), ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="results/sft/eval_qpairs_fb_base.json")
    ap.add_argument("--out", default="results/tokenbudget/depth_cue_fb.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    rows = json.load(open(ROOT / args.meta))["meta"]
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    rng = np.random.default_rng(0)

    for r in rows:
        _, iid, oid_t, oid_r, _ = r["pair_id"].split(":")
        objs = sg[iid]["objects"]
        bt = objs[oid_t]
        br = objs[oid_r]
        r["bt"] = [bt["x"], bt["y"], bt["w"], bt["h"]]
        r["br"] = [br["x"], br["y"], br["w"], br["h"]]
        r["name_t"], _, r["name_r"] = r["group"].split("|")

    ids = sorted({str(r["image_id"]) for r in rows})
    images = load_images(ids)

    dproc, dmodel = load_depth_model()
    vals = {}
    for iid in ids:
        img = images[iid]
        dm = depth_map(dproc, dmodel, img)
        per = [r for r in rows if str(r["image_id"]) == iid]
        seen = {}
        for r in per:
            key = (tuple(r["bt"]), tuple(r["br"]))
            if key in seen:
                r["dt"], r["dr"] = seen[key]
                continue
            dt = box_median(dm, r["bt"])
            dr = box_median(dm, r["br"])
            seen[key] = (dt, dr)
            r["dt"], r["dr"] = dt, dr
    lo = min(min(r["dt"], r["dr"]) for r in rows)
    hi = max(max(r["dt"], r["dr"]) for r in rows)
    rng_state = np.random.default_rng(0)
    for r in rows:
        r["placebo_t"] = float(rng_state.uniform(lo, hi))
        r["placebo_r"] = float(rng_state.uniform(lo, hi))

    agree = []
    seen_pairs = set()
    for r in rows:
        key = r["pair_id"].rsplit(":", 1)[0]
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        rel = r["group"].split("|")[1]
        # label 1 with "in front of" (or label 0 with "behind") means target closer
        target_closer = (rel == "in front of") == (r["label"] == 1)
        if target_closer:
            agree.append(1.0 if r["dt"] > r["dr"] else 0.0)
        else:
            agree.append(1.0 if r["dt"] < r["dr"] else 0.0)
    cue_acc = float(np.mean(agree))
    print(f"depth map agrees with annotation on {cue_acc:.3f} of pairs", flush=True)

    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    yes, no = yes_no_ids(proc)

    conds = {
        "base": lambda r: r["question"],
        "nums": lambda r: (f"Relative closeness to the camera, larger is closer: "
                           f"{r['name_t']} {r['dt']:.2f}, {r['name_r']} {r['dr']:.2f}.\n"
                           f"{r['question']}"),
        "order": lambda r: (f"The {r['name_t'] if r['dt'] > r['dr'] else r['name_r']}"
                            f" is closer to the camera than "
                            f"the {r['name_r'] if r['dt'] > r['dr'] else r['name_t']}.\n"
                            f"{r['question']}"),
        "swap": lambda r: (f"Relative closeness to the camera, larger is closer: "
                           f"{r['name_t']} {r['dr']:.2f}, {r['name_r']} {r['dt']:.2f}.\n"
                           f"{r['question']}"),
        "placebo": lambda r: (f"Relative closeness to the camera, larger is closer: "
                              f"{r['name_t']} {r['placebo_t']:.2f}, "
                              f"{r['name_r']} {r['placebo_r']:.2f}.\n"
                              f"{r['question']}"),
    }

    out = {"n": len(rows), "n_pairs": len(seen_pairs), "cue_acc": cue_acc,
           "conditions": {}}
    for cond, make_q in conds.items():
        items = [{"question": make_q(r), "image": images[str(r["image_id"])]}
                 for r in rows]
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
