"""Recompute QP pair preference with the correct label sign.

The original question has label 1 for source-role pairs and label 0 for
target-role pairs. The first implementation ignored this, so every
eval_qpairs_*.json stores a stale `pair_pref_acc` / `mean_delta`. This script
recomputes both fields from the stored margins and metadata.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def fix(path):
    d = json.load(open(path))
    by = {}
    for m, mg in zip(d["meta"], d["margins"]):
        base, variant = m["pair_id"].rsplit(":", 1)
        by.setdefault(base, {"label": m["label"]})[variant] = float(mg)
    deltas = []
    for v in by.values():
        if "true" not in v or "opp" not in v:
            continue
        sign = 1 if v["label"] == 1 else -1
        deltas.append(sign * (v["true"] - v["opp"]))
    d["pair_pref_acc"] = float(np.mean([x > 0 for x in deltas]))
    d["mean_delta"] = float(np.mean(deltas))
    json.dump(d, open(path, "w"), indent=1)
    return len(deltas), d["pair_pref_acc"], d["mean_delta"]


def main():
    for path in sorted(glob.glob(str(ROOT / "results/sft/eval_qpairs_*.json"))):
        n, pref, delta = fix(path)
        print(f"{Path(path).name:40s} n={n} pref={pref:.3f} mean_delta={delta:+.3f}")


if __name__ == "__main__":
    main()
