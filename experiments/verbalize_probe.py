"""Does verbalising position restore same-image comparison?

For each test pair we prepend the two objects' positions to the question in a
form the language side can compute with, then ask the original question.

Conditions:
  coord          decimal centres, e.g. "the chair is at (0.32, 0.55)"
  column         coarse 9-column index, e.g. "the chair is in column 3 of 9"
  coord_swapped  the two coordinate pairs exchanged (control)
  column_swapped the two column indices exchanged (control)

Each condition runs on the real image and on a uniform gray image. If gray and
real agree, the model is reading the text, not the picture; if the swapped
control collapses, it is using the numbers rather than the wording.

Outputs:
    results/tokenbudget/verbalize_<tag>.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import build_prompt, load_images, yes_no_ids  # noqa: E402

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(rows, max_per_group):
    counts, out, gs = {}, [], set(GROUPS)
    for r in rows:
        if r["group"] not in gs:
            continue
        n = counts.get(r["group"], 0)
        if n >= max_per_group:
            continue
        counts[r["group"]] = n + 1
        out.append(r)
    return out


def load(model_id, is_qwen):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    if is_qwen:
        proc.image_processor.max_pixels = 384 * 384
        proc.image_processor.min_pixels = 64 * 64
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0}).eval()
    return model, proc


def margins(model, proc, items, yes, no, batch_size=8):
    out = []
    for s in range(0, len(items), batch_size):
        batch = items[s:s + batch_size]
        texts = [build_prompt(proc, x["question"]) for x in batch]
        imgs = [[x["image"]] for x in batch]
        inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        with torch.no_grad():
            logits = model(**inp, use_cache=False).logits[:, -1, :]
        lp = torch.log_softmax(logits.float(), -1)
        out.extend((torch.logsumexp(lp[:, yes], -1)
                    - torch.logsumexp(lp[:, no], -1)).tolist())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/SmolVLM2-2.2B-Instruct")
    ap.add_argument("--is-qwen", action="store_true")
    ap.add_argument("--tag", default="smol")
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    args = ap.parse_args()

    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    rows = select(read_jsonl(ROOT / args.pairs), args.max_per_group)
    images = load_images(sorted({r[f"{role}_image_id"] for r in rows
                                 for role in ("source", "target")}))

    ex = []
    for r in rows:
        a, rel, b = r["group"].split("|")
        for role in ("source", "target"):
            iid = r[f"{role}_image_id"]
            g = sg[iid]
            W, H = g["width"], g["height"]
            bt = r[f"{role}_target"]["bbox"]
            br = r[f"{role}_reference"]["bbox"]
            ax, ay = (bt[0] + bt[2] / 2) / W, (bt[1] + bt[3] / 2) / H
            bx, by = (br[0] + br[2] / 2) / W, (br[1] + br[3] / 2) / H
            ex.append({
                "key": f"{r['pair_id']}:{role}",
                "pair": r["pair_id"], "role": role, "image_id": iid,
                "question": r["question"], "name_a": a, "name_b": b,
                "ax": ax, "ay": ay, "bx": bx, "by": by,
                "label": 1 if r[f"{role}_gold"] == "yes" else 0,
            })

    def coord(e, swap):
        pa, pb = (e["ax"], e["ay"]), (e["bx"], e["by"])
        if swap:
            pa, pb = pb, pa
        return (f"The {e['name_a']} is at ({pa[0]:.2f}, {pa[1]:.2f}). "
                f"The {e['name_b']} is at ({pb[0]:.2f}, {pb[1]:.2f}).\n")

    def col(e, swap):
        ca, cb = int(e["ax"] * 9) + 1, int(e["bx"] * 9) + 1
        if swap:
            ca, cb = cb, ca
        return (f"The {e['name_a']} is in column {ca} of 9. "
                f"The {e['name_b']} is in column {cb} of 9.\n")

    prefixes = {
        "coord": lambda e: coord(e, False),
        "coord_swapped": lambda e: coord(e, True),
        "column": lambda e: col(e, False),
        "column_swapped": lambda e: col(e, True),
    }

    model, proc = load(args.model, args.is_qwen)
    yes, no = yes_no_ids(proc)
    gray = {k: Image.new("RGB", im.size, (128, 128, 128)) for k, im in images.items()}

    y = np.array([e["label"] for e in ex])
    out = {"model": args.model, "n": len(ex), "conditions": {}}
    for name, fn in prefixes.items():
        for bg in ("real", "gray"):
            items = [{"question": fn(e) + e["question"],
                      "image": images[e["image_id"]] if bg == "real" else gray[e["image_id"]]}
                     for e in ex]
            m = margins(model, proc, items, yes, no)
            acc = float(((m > 0).astype(int) == y).mean())
            auc = float(roc_auc_score(y, m))
            out["conditions"][f"{name}_{bg}"] = {"acc": acc, "auc": auc}
            print(f"{name:15s} {bg:4s} acc {acc:.3f} auc {auc:.3f}", flush=True)

    dst = ROOT / f"results/tokenbudget/verbalize_{args.tag}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
