"""Shortcut alignment of a PTA adapter on the natural relation task."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_images, load_model, load_processor, yes_no_ids
from experiments.pta_train import PTA
from experiments.pta_v4_train import FiLM

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pta", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--film", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    rows = [r for r in rows if r["group"] in GROUPS]
    counts, sel = {}, []
    for r in rows:
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)
    iid2 = sorted({r[f"{role}_image_id"] for r in sel for role in ("source", "target")})
    images = load_images(iid2)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))

    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    yes, no = yes_no_ids(proc)
    depth = torch.load(ROOT / "data/derived/depth_9x9.pt", map_location="cpu", weights_only=False)
    grid = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1)
    xy = (grid.float() + 0.5) / 9.0
    current = {"pos": None}

    if args.pta:
        state = torch.load(ROOT / args.pta, map_location="cpu", weights_only=False)
        if args.film:
            pta = FiLM(state["hidden"]).to("cuda")
            pta.load_state_dict(state["film"])
            coord_dim = 3
        else:
            pta = PTA(state["hidden"], coord_dim=state.get("coord_dim", 3)).to("cuda")
            pta.load_state_dict(state["pta"])
            coord_dim = state.get("coord_dim", 3)
        pta.eval()

        def hook(mod, inp, out):
            if current["pos"] is None:
                return out
            return pta(out, current["pos"])

        model.model.connector.register_forward_hook(hook)

        def pos_for(iid):
            if coord_dim == 2:
                return xy.reshape(81, 2).unsqueeze(0).to("cuda")
            d = depth.get(iid, torch.full((9, 9), 0.5))
            return torch.cat([xy.reshape(81, 2), d.reshape(81, 1)], -1).unsqueeze(0).to("cuda")
    else:
        def pos_for(iid):
            return None

    margins, scores, pair_s, pair_m = [], [], {}, {}
    for r in sel:
        for role in ("source", "target"):
            iid = r[f"{role}_image_id"]
            current["pos"] = pos_for(iid)
            inp = proc(text=build_prompt(proc, r["question"]), images=[[images[iid]]],
                       return_tensors="pt")
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                out = model(**inp, use_cache=False)
            lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
            mg = float(torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1))
            W = sg[iid]["width"]
            t = r[f"{role}_target"]["bbox"]
            cx = (t[0] + t[2] / 2) / W
            sign = -1.0 if "to the left of" in r["group"] else 1.0
            s = sign * (cx - 0.5)
            margins.append(mg)
            scores.append(s)
            pair_s.setdefault(r["pair_id"], {})[role] = s
            pair_m.setdefault(r["pair_id"], {})[role] = mg
    margins, scores = np.array(margins), np.array(scores)
    ds = [v["source"] - v["target"] for v in pair_s.values()]
    dm = [v["source"] - v["target"] for v in pair_m.values()]
    out = {"tag": args.tag, "pta": args.pta,
           "spearman": float(spearmanr(margins, scores).correlation),
           "sign_agree": float(np.mean((margins > 0) == (scores > 0))),
           "pair_spearman": float(spearmanr(dm, ds).correlation)}
    outp = ROOT / f"results/pta/shortcut_{args.tag}.json"
    json.dump(out, open(outp, "w"), indent=2)
    print(out)


if __name__ == "__main__":
    main()
