"""Evaluate a PTA adapter (or the base model) on QP, vertical QP, front/back,
and the natural relation task.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_images, load_model, load_processor, yes_no_ids
from experiments.pta_train import PTA, ce_inputs  # reuse class

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pta", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--depth", default="data/derived/depth_9x9.pt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    yes, no = yes_no_ids(proc)

    depth = torch.load(ROOT / args.depth, map_location="cpu", weights_only=False)
    grid = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1)
    xy = (grid.float() + 0.5) / 9.0
    current = {"pos": None}

    if args.pta:
        state = torch.load(ROOT / args.pta, map_location="cpu", weights_only=False)
        pta = PTA(state["hidden"], coord_dim=state.get("coord_dim", 3)).to("cuda")
        pta.load_state_dict(state["pta"])
        pta.eval()

        def hook(mod, inp, out):
            if current["pos"] is None:
                return out
            return pta(out, current["pos"])

        model.model.connector.register_forward_hook(hook)

    coord_dim = 3 if args.pta is None else torch.load(
        ROOT / args.pta, map_location="cpu", weights_only=False).get("coord_dim", 3)

    def pos_for(iid):
        if coord_dim == 2:
            return xy.reshape(81, 2).unsqueeze(0).to("cuda")
        d = depth.get(iid, torch.full((9, 9), 0.5))
        return torch.cat([xy.reshape(81, 2), d.reshape(81, 1)], -1).unsqueeze(0).to("cuda")

    def margin(question, img, iid):
        current["pos"] = pos_for(iid) if args.pta else None
        inp = proc(text=build_prompt(proc, question), images=[[img]], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return float(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))

    def eval_qp(path):
        rows = read_jsonl(ROOT / path)
        ids = sorted({r["image_id"] for r in rows})
        images = load_images(ids)
        by = {}
        for r in rows:
            mg = margin(r["question"], images[r["image_id"]], r["image_id"])
            base, var = r["pair_id"].rsplit(":", 1)
            by.setdefault(base, {"label": r["label"]})[var] = mg
        pref, cons, corr = [], [], []
        for v in by.values():
            if "true" not in v:
                continue
            ty, oy = v["true"] > 0, v["opp"] > 0
            lab = v["label"]
            pref.append(1.0 if (v["true"] - v["opp"]) * (1 if lab == 1 else -1) > 0 else 0.0)
            cons.append(1.0 if ty != oy else 0.0)
            corr.append(1.0 if ((ty and not oy) if lab == 1 else (oy and not ty)) else 0.0)
        cons = np.array(cons)
        return {"n_pairs": len(pref), "pair_pref": float(np.mean(pref)),
                "consistency": float(cons.mean()),
                "direction": float(np.sum(corr) / max(cons.sum(), 1))}

    def eval_natural():
        rows = [r for r in read_jsonl(ROOT / "data/derived/spatial_pairs_test.jsonl")
                if r["group"] in GROUPS]
        counts, sel = {}, []
        for r in rows:
            n = counts.get(r["group"], 0)
            if n >= 40:
                continue
            counts[r["group"]] = n + 1
            sel.append(r)
        ids = sorted({r[f"{role}_image_id"] for r in sel for role in ("source", "target")})
        images = load_images(ids)
        y, m = [], []
        for r in sel:
            for role in ("source", "target"):
                iid = r[f"{role}_image_id"]
                m.append(margin(r["question"], images[iid], iid))
                y.append(1 if r[f"{role}_gold"] == "yes" else 0)
        return {"n": len(y), "acc": float(np.mean((np.array(m) > 0) == np.array(y))),
                "auc": float(roc_auc_score(y, m))}

    out = {"tag": args.tag, "pta": args.pta,
           "qp": eval_qp("data/derived/spatial_qpairs_test.jsonl"),
           "vertical": eval_qp("data/derived/spatial_qpairs_vertical_test.jsonl"),
           "frontback": eval_qp("data/derived/frontback_qp_subset.jsonl"),
           "natural": eval_natural()}
    outp = ROOT / (args.out or f"results/pta/eval_{args.tag}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    lines = [f"# PTA evaluation ({args.tag})", "",
             "| task | pair pref | consistency | direction |", "|---|---:|---:|---:|"]
    for k in ("qp", "vertical", "frontback"):
        v = out[k]
        lines.append(f"| {k} | {v['pair_pref']:.3f} | {v['consistency']:.3f} | {v['direction']:.3f} |")
    lines.append(f"| natural | acc {out['natural']['acc']:.3f} | AUC {out['natural']['auc']:.3f} | |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
