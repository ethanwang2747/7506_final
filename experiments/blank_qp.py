"""Blank-image control for the QP pair preference.

Replace every image with uniform gray and rerun the same-image question pairs.
Any above-chance pair preference must come from the question wording, not from
the image. Reports overall and per-group preference.

Outputs:
    results/stage3/blank_qp.json
    results/stage3/blank_qp.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, batch_margins, load_images, load_model,
                                load_processor, yes_no_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qpairs", default="data/derived/spatial_qpairs_test.jsonl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="blank_base")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / args.qpairs)]
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
    yes, no = yes_no_ids(proc)

    # same gray canvas for everyone; no image content at all
    blank = Image.new("RGB", (384, 384), (128, 128, 128))
    items = [{"question": r["question"], "image": blank} for r in rows]
    m = np.array(batch_margins(model, proc, items, yes, no, 8))

    by = {}
    for r, s in zip(rows, m):
        key = r["pair_id"].rsplit(":", 1)[0]
        by.setdefault(key, {"group": r["group"], "label": r["label"]})[r["pair_id"].rsplit(":", 1)[1]] = s
    vals = [1.0 if (v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1) > 0 else 0.0
            for v in by.values() if "true" in v]
    per = {}
    for v in by.values():
        if "true" not in v:
            continue
        per.setdefault(v["group"], []).append(
            1.0 if (v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1) > 0 else 0.0)

    rng = np.random.default_rng(0)
    bs = [np.mean(rng.choice(vals, len(vals))) for _ in range(2000)]
    out = {"adapter": args.adapter, "n_pairs": len(vals),
           "margins": [float(v) for v in m], "meta": rows,
           "pair_pref": float(np.mean(vals)),
           "pair_pref_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "per_group": {g: {"pref": float(np.mean(v)), "n": len(v)}
                         for g, v in per.items()}}
    outp = ROOT / (args.out or f"results/stage3/{args.tag}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = [f"# Blank-image QP ({args.tag})", "",
             f"overall pair preference: {out['pair_pref']:.3f} "
             f"[{out['pair_pref_ci'][0]:.3f}, {out['pair_pref_ci'][1]:.3f}]", "",
             "| group | preference |", "|---|---:|"]
    for g, v in out["per_group"].items():
        lines.append(f"| {g} | {v['pref']:.2f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
