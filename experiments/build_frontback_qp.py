"""Build same-image front/back question pairs from GQA human annotations.

For an annotated relation "a in front of b" we ask
    "Is the a in front of the b?"  (label 1)
    "Is the a behind the b?"       (label 0)
The image and the two boxes are identical; only the relation word changes.
Labels come from human scene-graph annotations, not from a box-coordinate rule.

Output: data/derived/frontback_qp_test.jsonl
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

OPP = {"in front of": "behind", "behind": "in front of"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-graphs", default="data/raw/gqa/val_sceneGraphs.json")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="data/derived/frontback_qp_test.jsonl")
    args = ap.parse_args()

    sg = json.load(open(ROOT / args.scene_graphs))
    by_group = collections.defaultdict(list)
    seen = set()
    for image_id, g in sg.items():
        objects = g["objects"]
        name_count = collections.Counter(o["name"] for o in objects.values())
        unique = {oid: o for oid, o in objects.items() if name_count[o["name"]] == 1}
        for oid, obj in unique.items():
            for rel in obj.get("relations", []):
                rel_name = rel["name"]
                if rel_name not in OPP:
                    continue
                other_id = rel["object"]
                if other_id not in unique:
                    continue
                other = unique[other_id]
                key = (image_id, oid, other_id, rel_name)
                if key in seen:
                    continue
                seen.add(key)
                a, b = obj["name"], other["name"]
                true_q = f"Is the {a} {rel_name} the {b}?"
                opp_q = f"Is the {a} {OPP[rel_name]} the {b}?"
                base = f"fb:{image_id}:{oid}:{other_id}"
                by_group[f"{a}|{rel_name}|{b}"].append({
                    "pair_id": base + ":true",
                    "group": f"{a}|{rel_name}|{b}",
                    "image_id": image_id,
                    "question": true_q,
                    "label": 1,
                })
                by_group[f"{a}|{rel_name}|{b}"].append({
                    "pair_id": base + ":opp",
                    "group": f"{a}|{rel_name}|{b}",
                    "image_id": image_id,
                    "question": opp_q,
                    "label": 0,
                })

    out = []
    for group, rows in by_group.items():
        # rows are true/opp interleaved; cap by pairs
        cap = args.max_per_group * 2
        out.extend(rows[:cap])
    outp = ROOT / args.out
    with open(outp, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    n_pairs = len(out) // 2
    print(f"{n_pairs} pairs, {len(out)} examples, {len(by_group)} groups -> {outp}")
    top = collections.Counter(r["group"] for r in out).most_common(10)
    for g, n in top:
        print(f"  {n // 2:3d} pairs  {g}")


if __name__ == "__main__":
    main()
