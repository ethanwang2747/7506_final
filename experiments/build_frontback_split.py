"""Split front/back QP into image-disjoint train/val files."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/derived/frontback_qp_test.jsonl")]
    imgs = sorted({r["image_id"] for r in rows})
    rng = random.Random(0)
    rng.shuffle(imgs)
    val = set(imgs[: max(1, len(imgs) // 5)])
    for name in ("train", "val"):
        data = [r for r in rows if (r["image_id"] in val) == (name == "val")]
        with open(ROOT / f"data/derived/frontback_{name}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
        print(name, len(data) // 2, "pairs", len({r["image_id"] for r in data}), "images")


if __name__ == "__main__":
    main()
