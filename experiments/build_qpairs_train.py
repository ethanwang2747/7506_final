"""Build same-image question pairs from the SFT relation corpus.

Each relation example gives one image and one question. The opposite question
swaps only the relation word, so the label flips by construction while the
image and the target's absolute position stay fixed.

Output: data/derived/qpairs_train.jsonl
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

OPP = {"to the left of": "to the right of", "to the right of": "to the left of"}


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/sft_examples.jsonl")]
    out = []
    for r in rows:
        if r["task"] != "relation":
            continue
        _, rel, _ = r["group"].split("|")
        if rel not in OPP:
            continue
        q = r["question"]
        if rel not in q:
            continue
        out.append({
            "pair_id": f"qp_train:{r['image_id']}:{len(out):05d}",
            "group": r["group"],
            "image_id": r["image_id"],
            "question_true": q,
            "question_opp": q.replace(rel, OPP[rel]),
            "label_true": 1 if r["answer"] == "yes" else 0,
        })
    outp = ROOT / "data/derived/qpairs_train.jsonl"
    with open(outp, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} pairs, {len({r['image_id'] for r in out})} images -> {outp}")


if __name__ == "__main__":
    main()
