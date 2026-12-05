"""SmolVLM counterpart of the Qwen token ablation, same metric.

Zero the 9x9 visual tokens that cover the target object, the reference object,
or a random region of the same size, at the connector output. Report the
within-pair margin gap (source minus target), so the number is directly
comparable to the Qwen run.

Outputs:
    results/tokenbudget/smol_ablation.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.common import (ROOT as R, load_images, load_model,  # noqa: E402
                                load_processor, yes_no_ids)
from experiments.e0_validate import prepare  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/derived/spatial_pairs_test.jsonl")
    ap.add_argument("--max-per-group", type=int, default=40)
    ap.add_argument("--out", default="results/tokenbudget/smol_ablation.json")
    args = ap.parse_args()

    rows = select(read_jsonl(R / args.pairs), args.max_per_group)
    images = load_images(sorted({r[f"{role}_image_id"] for r in rows
                                 for role in ("source", "target")}))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    yes, no = yes_no_ids(proc)
    conn = model.model.connector
    rng = np.random.default_rng(0)

    ex = []
    for r in rows:
        for role in ("source", "target"):
            ex.append({"pair": r["pair_id"], "role": role,
                       "image_id": r[f"{role}_image_id"],
                       "question": r["question"],
                       "ct": r[f"{role}_target"]["tokens_9"],
                       "cr": r[f"{role}_reference"]["tokens_9"],
                       "label": 1 if r[f"{role}_gold"] == "yes" else 0})

    def margin(img, question, cells):
        inp = prepare(proc, question, img)
        handles = []
        if cells is not None:
            pos = torch.tensor(cells, dtype=torch.long, device="cuda")
            def h(m, i, o):
                x = o.clone()
                x[0].index_fill_(0, pos, 0.0)
                return x
            handles.append(conn.register_forward_hook(h))
        try:
            with torch.no_grad():
                out = model(**inp, use_cache=False)
        finally:
            for hh in handles:
                hh.remove()
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return float(torch.logsumexp(lp[:, yes], -1)
                     - torch.logsumexp(lp[:, no], -1))

    res = {k: [] for k in ("base", "target", "reference", "random")}
    for i, e in enumerate(ex):
        img = images[e["image_id"]]
        ct, cr = list(e["ct"]), list(e["cr"])
        pool = [c for c in range(81) if c not in set(ct) | set(cr)]
        rnd = list(rng.choice(pool, size=min(len(ct), len(pool)), replace=False))
        res["base"].append(margin(img, e["question"], None))
        res["target"].append(margin(img, e["question"], ct))
        res["reference"].append(margin(img, e["question"], cr))
        res["random"].append(margin(img, e["question"], rnd))
        if (i + 1) % 60 == 0:
            print(f"  {i + 1}/{len(ex)}", flush=True)

    pairs = {}
    for i, e in enumerate(ex):
        pairs.setdefault(e["pair"], {})[e["role"]] = i
    out = {"n": len(ex), "conditions": {}, "pair_gap": {}}
    lab = np.array([e["label"] for e in ex])
    for k, v in res.items():
        m = np.array(v)
        out["conditions"][k] = {"mean_margin": float(m.mean()),
                                "acc": float(((m > 0).astype(int) == lab).mean())}
    for k in ("target", "reference", "random"):
        gb, gc = [], []
        for p, idx in pairs.items():
            if "source" not in idx or "target" not in idx:
                continue
            s, t = idx["source"], idx["target"]
            gb.append(res["base"][s] - res["base"][t])
            gc.append(res[k][s] - res[k][t])
        gb, gc = np.array(gb), np.array(gc)
        out["pair_gap"][k] = {"n_pairs": int(len(gb)),
                              "gap_base": float(gb.mean()),
                              "gap_zeroed": float(gc.mean()),
                              "delta_gap": float((gc - gb).mean()),
                              "pref_base": float((gb > 0).mean()),
                              "pref_zeroed": float((gc > 0).mean())}
        print(k, {kk: round(vv, 3) for kk, vv in out["pair_gap"][k].items()},
              flush=True)
    for k, v in out["conditions"].items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()}, flush=True)

    dst = R / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("saved", dst)


if __name__ == "__main__":
    main()
