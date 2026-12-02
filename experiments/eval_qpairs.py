"""Evaluate same-image question pairs (position-controlled).

For each image we ask the true relation and its opposite. A model that reads the
relation should assign a higher yes/no margin to the true question; a model that
only reads the target's absolute position cannot separate them.

Output: results/sft/eval_qpairs_<tag>.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, batch_margins, load_images, load_model, load_processor, yes_no_ids

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/derived/spatial_qpairs_test.jsonl")
ap.add_argument("--adapter", default=None)
ap.add_argument("--tag", default="base")
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--image-dir", default=None)
ap.add_argument("--splitting", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

rows = [json.loads(l) for l in open(ROOT / args.pairs)]
image_ids = sorted({r["image_id"] for r in rows})
images = (load_images(image_ids, image_dir=ROOT / args.image_dir) if args.image_dir
          else load_images(image_ids))
proc = load_processor(splitting=args.splitting)
model = load_model(attn="sdpa")
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
yes, no = yes_no_ids(proc)
items = [{"question": r["question"], "image": images[r["image_id"]]} for r in rows]
m = np.array(batch_margins(model, proc, items, yes, no, args.batch_size))
y = np.array([r["label"] for r in rows])

# pair-level: true question should have a higher margin than its opposite
by = {}
for r, s in zip(rows, m):
    key = r["pair_id"].rsplit(":", 1)[0]
    by.setdefault(key, {"label": r["label"]})[r["pair_id"].rsplit(":", 1)[1]] = s
# The "true" tag is the original wording; it has label 1 for source-role pairs
# and label 0 for target-role pairs. A correct preference must follow the label.
deltas = [(v["true"] - v["opp"]) * (1 if v["label"] == 1 else -1)
          for v in by.values() if "true" in v and "opp" in v]
out = {"adapter": args.adapter, "n": len(y),
       "margins": [round(float(v), 4) for v in m],
       "meta": rows,
       "acc": float(((m > 0).astype(int) == y).mean()),
       "auc": float(roc_auc_score(y, m)),
       "pair_pref_acc": float(np.mean([d > 0 for d in deltas])),
       "mean_delta": float(np.mean(deltas)),
       "per_group": {}}
# image-cluster bootstrap for pair preference
imgs = [r["image_id"] for r in rows]
pref_by_img = {}
for r, s in zip(rows, m):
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
out["pair_pref_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None
for g in sorted({r["group"] for r in rows}):
    idx = [i for i, r in enumerate(rows) if r["group"] == g]
    out["per_group"][g] = {"n": len(idx),
                           "acc": float(((m[idx] > 0).astype(int) == y[idx]).mean()),
                           "auc": float(roc_auc_score(y[idx], m[idx]))}
dst = ROOT / (args.out or f"results/sft/eval_qpairs_{args.tag}.json")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("n", "acc", "auc", "pair_pref_acc", "mean_delta")}, indent=1))
for g, v in out["per_group"].items():
    print(f"  {g:32s} acc {v['acc']:.3f} auc {v['auc']:.3f}")
print(f"saved {dst}")
