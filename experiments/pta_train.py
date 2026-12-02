"""PTA: a zero-initialised positional token adapter for a frozen VLM.

For each visual token we add a small residual MLP of Fourier features
(x, y, depth). The base model is frozen; only the adapter and two small heads
are trained. Training mixes:

  - masked position regression (recover (x,y,d) from context),
  - relative position classification (left/right, above/below) on token pairs,
  - a small same-image QP pairwise loss,
  - a small natural-relation CE replay.

The adapter is zero-initialised, so at step 0 the model is exactly the base.
"""

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_model, load_processor, yes_no_ids

PROMPT_SUFFIX = 3


class PTA(nn.Module):
    def __init__(self, hidden, k=4, width=256, coord_dim=3):
        super().__init__()
        self.coord_dim = coord_dim
        self.register_buffer("freqs", (2 ** torch.arange(k).float()) * math.pi)
        in_dim = coord_dim * 2 * k
        self.mlp = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(),
                                 nn.Linear(width, hidden))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def fourier(self, pos):
        v = pos.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(-2)

    def forward(self, h, pos):
        add = self.mlp(self.fourier(pos).float()).to(h.dtype)
        return h + add


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_images(path):
    tbl = pq.read_table(ROOT / path, columns=["id", "image"])
    return {row["id"]: Image.open(io.BytesIO(row["image"])).convert("RGB")
            for row in tbl.to_pylist()}


def ce_inputs(proc, question, answer, image):
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=False)
    inp = proc(text=text, images=[[image]], return_tensors="pt")
    labels = inp["input_ids"].clone()
    labels[:, :-PROMPT_SUFFIX] = -100
    return ({k: v.to("cuda") for k, v in inp.items()}, labels.to("cuda"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qp", default="data/derived/qpairs_train.jsonl")
    ap.add_argument("--natural", default="data/derived/sft_examples.jsonl")
    ap.add_argument("--images", default="data/derived/sft_images.parquet")
    ap.add_argument("--depth", default="data/derived/depth_9x9.pt")
    ap.add_argument("--out", default="results/pta/pta_v1.pt")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--w-pos", type=float, default=1.0)
    ap.add_argument("--w-rel", type=float, default=1.0)
    ap.add_argument("--w-qp", type=float, default=0.2)
    ap.add_argument("--w-ce", type=float, default=0.1)
    ap.add_argument("--mask-frac", type=float, default=0.2)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    qp = read_jsonl(ROOT / args.qp)
    natural = [e for e in read_jsonl(ROOT / args.natural) if e["task"] == "relation"]
    random.shuffle(qp)
    random.shuffle(natural)
    images = load_images(args.images)
    depth = torch.load(ROOT / args.depth, map_location="cpu", weights_only=False)
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    yes, no = yes_no_ids(proc)

    # discover hidden size and token grid with a dry run
    dummy = next(iter(images.values()))
    inp = proc(text=build_prompt(proc, "Is the object on the left?"),
               images=[[dummy]], return_tensors="pt")
    with torch.no_grad():
        out = model(**inp.to("cuda"), use_cache=False)
    hidden = model.model.text_model.layers[0].self_attn.o_proj.in_features
    # connector output width is the text hidden size
    coord_dim = 2 if args.no_depth else 3
    pta = PTA(hidden, coord_dim=coord_dim).to("cuda")
    pos_head = nn.Linear(hidden, coord_dim).to("cuda")
    rel_head = nn.Linear(hidden, 2).to("cuda")
    params = list(pta.parameters()) + list(pos_head.parameters()) + list(rel_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, args.max_steps)))

    grid = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1)
    xy = (grid.float() + 0.5) / 9.0  # 9,9,2

    current = {"pos": None, "h": None}

    def hook(mod, inp, out):
        h = out
        current["h"] = h
        if current["pos"] is not None:
            h = pta(h, current["pos"])
        return h

    handle = model.model.connector.register_forward_hook(hook)

    def pos_for(iid):
        if args.no_depth:
            return xy.reshape(81, 2).unsqueeze(0).to("cuda")
        d = depth.get(iid, torch.full((9, 9), 0.5))
        return torch.cat([xy.reshape(81, 2), d.reshape(81, 1)], -1).unsqueeze(0).to("cuda")

    def margin(question, img, pos):
        current["pos"] = pos
        inp = proc(text=build_prompt(proc, question), images=[[img]], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = model(**inp, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / args.out.replace(".pt", "_log.jsonl"), "w")
    t0 = time.time()
    running = {"pos": 0.0, "rel": 0.0, "qp": 0.0, "ce": 0.0}
    seen = 0
    opt.zero_grad()
    for step in range(1, args.max_steps + 1):
        e = qp[(step - 1) % len(qp)]
        img = images[e["image_id"]]
        pos = pos_for(e["image_id"])

        # QP pairwise
        m_t = margin(e["question_true"], img, pos)
        m_o = margin(e["question_opp"], img, pos)
        sign = 1.0 if e["label_true"] == 1 else -1.0
        loss_qp = F.softplus(-sign * (m_t - m_o))

        # auxiliary forward with masked positions
        mask = torch.rand(81, device="cuda") < args.mask_frac
        pos_m = pos.clone()
        pos_m[0, mask] = 0.0
        current["pos"] = pos_m
        inp = proc(text=build_prompt(proc, e["question_true"]), images=[[img]],
                   return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        _ = model(**inp, use_cache=False)
        h = current["h"][0]  # 81 x hidden
        loss_pos = (F.mse_loss(pos_head(h[mask].float()), pos[0, mask])
                    if mask.any() else torch.tensor(0.0, device="cuda"))

        # relative position pairs, sampled from unmasked tokens
        valid_idx = (~mask).nonzero().flatten()
        i = valid_idx[torch.randint(0, len(valid_idx), (64,), device="cuda")]
        j = valid_idx[torch.randint(0, len(valid_idx), (64,), device="cuda")]
        dx = pos[0, i, 0] - pos[0, j, 0]
        dy = pos[0, i, 1] - pos[0, j, 1]
        valid_x = dx.abs() > (1 / 9)
        valid_y = dy.abs() > (1 / 9)
        logits = rel_head((h[i] - h[j]).float())
        lx = F.binary_cross_entropy_with_logits(logits[:, 0], (dx > 0).float(), reduction="none")
        ly = F.binary_cross_entropy_with_logits(logits[:, 1], (dy > 0).float(), reduction="none")
        n_valid = valid_x.sum() + valid_y.sum()
        loss_rel = ((lx * valid_x).sum() + (ly * valid_y).sum()) / n_valid.clamp_min(1)

        # natural CE replay
        ne = natural[(step - 1) % len(natural)]
        inp_ce, lab = ce_inputs(proc, ne["question"], ne["answer"], images[ne["image_id"]])
        current["pos"] = pos_for(ne["image_id"])
        loss_ce = model(**inp_ce, labels=lab).loss

        loss = (args.w_pos * loss_pos + args.w_rel * loss_rel
                + args.w_qp * loss_qp + args.w_ce * loss_ce)
        (loss / args.grad_accum).backward()
        running["pos"] += float(loss_pos)
        running["rel"] += float(loss_rel)
        running["qp"] += float(loss_qp)
        running["ce"] += float(loss_ce)
        seen += 1
        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if step % 25 == 0:
            rec = {"step": step, **{k: v / seen for k, v in running.items()},
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec)
            running = {k: 0.0 for k in running}
            seen = 0

    handle.remove()
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pta": pta.state_dict(), "pos_head": pos_head.state_dict(),
                "rel_head": rel_head.state_dict(), "hidden": hidden,
                "coord_dim": coord_dim}, dst)
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
