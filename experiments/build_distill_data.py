"""Build a balanced QP distillation set: left/right + above/below + front/back."""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

OPP = {"to the left of": "to the right of", "to the right of": "to the left of",
       "above": "below", "below": "above"}


def read_jsonl(p):
    return [json.loads(l) for l in open(ROOT / p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-left", type=int, default=1200)
    ap.add_argument("--max-vert", type=int, default=300)
    ap.add_argument("--max-front", type=int, default=800)
    ap.add_argument("--out", default="data/derived/distill_qp.jsonl")
    ap.add_argument("--vert-groups", default="building|above|pole,building|above|sign,building|above|tree,building|above|window,building|below|pole,building|below|sign")
    args = ap.parse_args()

    out = []
    # left/right from the train QP file
    left = read_jsonl("data/derived/qpairs_train.jsonl")[: args.max_left]
    for r in left:
        out.append({"pair_id": r["pair_id"], "group": r["group"],
                    "image_id": r["image_id"], "question_true": r["question_true"],
                    "question_opp": r["question_opp"], "label_true": r["label_true"],
                    "task": "lr"})

    # vertical from dev pairs
    dev = read_jsonl("data/derived/spatial_pairs_dev.jsonl")
    groups = [g for g in args.vert_groups.split(",") if g]
    picked = []
    for r in dev:
        if r["group"] not in groups:
            continue
        picked.append(r)
        if len(picked) >= args.max_vert:
            break
    for r in picked:
        _, rel, _ = r["group"].split("|")
        for role in ("source", "target"):
            lab = 1 if role == "source" else 0
            out.append({"pair_id": f"vert:{r['pair_id']}:{role}",
                        "group": r["group"], "image_id": r[f"{role}_image_id"],
                        "question_true": r["question"],
                        "question_opp": r["question"].replace(rel, OPP[rel]),
                        "label_true": lab, "task": "vert"})

    # front/back from the train split
    fb = read_jsonl("data/derived/frontback_train.jsonl")
    by = {}
    for r in fb:
        base = r["pair_id"].rsplit(":", 1)[0]
        by.setdefault(base, {"group": r["group"], "image_id": r["image_id"]})[
            r["pair_id"].rsplit(":", 1)[1]] = r
    for base, v in list(by.items())[: args.max_front]:
        if "true" not in v or "opp" not in v:
            continue
        out.append({"pair_id": base, "group": v["group"], "image_id": v["image_id"],
                    "question_true": v["true"]["question"],
                    "question_opp": v["opp"]["question"],
                    "label_true": v["true"]["label"], "task": "front"})

    random.Random(0).shuffle(out)
    with open(ROOT / args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(len(out), "pairs", collections.Counter(r["task"] for r in out))


if __name__ == "__main__":
    main()
