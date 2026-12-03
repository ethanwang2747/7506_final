"""PTA v4: FiLM (scale + shift) injection of position, with depth ranking.

For each visual token:
    h' = h * (1 + tanh(s)) + b
where s and b are predicted from Fourier(x, y, depth). The last layers are
zero-initialised, so the model starts as the base, but gradients flow through
h and the constant 1 (no deadlock).

Two-stage training:
  stage 1  natural CE replay + front/back depth ranking
  stage 2  add same-image QP pairwise
"""

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import (ROOT, build_prompt, load_model, load_processor,
                                text_layers, yes_no_ids)
from experiments.common import load_images as load_val_images

PROMPT_SUFFIX = 3


class FiLM(nn.Module):
    def __init__(self, hidden, k=4, width=256, coord_dim=3):
        super().__init__()
        self.register_buffer("freqs", (2 ** torch.arange(k).float()) * math.pi)
        in_dim = coord_dim * 2 * k
        self.scale = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(),
                                   nn.Linear(width, hidden))
        self.shift = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(),
                                   nn.Linear(width, hidden))
        for head in (self.scale, self.shift):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def fourier(self, pos):
        v = pos.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(-2)

    def forward(self, h, pos):
        z = self.fourier(pos).float()
        s = torch.tanh(self.scale(z)).to(h.dtype)
        b = self.shift(z).to(h.dtype)
        return h * (1 + s) + b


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
    ap.add_argument("--frontback", default="data/derived/frontback_train.jsonl")
    ap.add_argument("--images", default="data/derived/sft_images.parquet")
    ap.add_argument("--depth", default="data/derived/depth_9x9.pt")
    ap.add_argument("--out", default="results/pta/pta_v4.pt")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--stage1", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--w-qp", type=float, default=0.5)
    ap.add_argument("--w-ce", type=float, default=0.5)
    ap.add_argument("--w-depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    qp = read_jsonl(ROOT / args.qp)
    natural = [e for e in read_jsonl(ROOT / args.natural) if e["task"] == "relation"]
    fb = [r for r in read_jsonl(ROOT / args.frontback) if r["pair_id"].endswith(":true")]
    val_ids = set()
    for b in ds.dataset(str(ROOT / "data/raw/gqa/val_balanced_images"),
                        format="parquet").to_batches(columns=["id"]):
        val_ids.update(str(x) for x in b.column("id").to_pylist())
    fb = [r for r in fb if r["image_id"] in val_ids]
    random.shuffle(qp); random.shuffle(natural); random.shuffle(fb)
    images = load_images(args.images)
    images.update(load_val_images(sorted({r["image_id"] for r in fb})))
    depth = torch.load(ROOT / args.depth, map_location="cpu", weights_only=False)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    yes, no = yes_no_ids(proc)

    hidden = model.model.text_model.layers[0].self_attn.o_proj.in_features
    film = FiLM(hidden).to("cuda")
    depth_head = nn.Linear(hidden, 1).to("cuda")
    params = list(film.parameters()) + list(depth_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, args.max_steps)))

    grid = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1)
    xy = (grid.float() + 0.5) / 9.0
    current = {"pos": None, "hvis": None}

    def hook(mod, inp, out):
        current["hvis"] = out
        if current["pos"] is not None:
            return film(out, current["pos"])
        return out

    model.model.connector.register_forward_hook(hook)

    def pos_for(iid):
        d = depth.get(iid, torch.full((9, 9), 0.5))
        return torch.cat([xy.reshape(81, 2), d.reshape(81, 1)], -1).unsqueeze(0).to("cuda")

    def margin(question, img, iid):
        current["pos"] = pos_for(iid)
        inp = proc(text=build_prompt(proc, question), images=[[img]], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = model(**inp, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)

    def cell_of(r, oid):
        g = sg[r["image_id"]]
        W, H = g["width"], g["height"]
        b = g["objects"][oid]
        cx = (b["x"] + b["w"] / 2) / W
        cy = (b["y"] + b["h"] / 2) / H
        return min(8, max(0, int(cy * 9))) * 9 + min(8, max(0, int(cx * 9)))

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / args.out.replace(".pt", "_log.jsonl"), "w")
    t0 = time.time()
    running = {"qp": 0.0, "ce": 0.0, "depth": 0.0}
    seen = 0
    opt.zero_grad()
    for step in range(1, args.max_steps + 1):
        stage2 = step > args.stage1
        e = qp[(step - 1) % len(qp)]
        loss_qp = torch.tensor(0.0, device="cuda")
        if stage2:
            img = images[e["image_id"]]
            m_t = margin(e["question_true"], img, e["image_id"])
            m_o = margin(e["question_opp"], img, e["image_id"])
            sign = 1.0 if e["label_true"] == 1 else -1.0
            loss_qp = F.softplus(-sign * (m_t - m_o))

        ne = natural[(step - 1) % len(natural)]
        current["pos"] = pos_for(ne["image_id"])
        inp_ce, lab = ce_inputs(proc, ne["question"], ne["answer"], images[ne["image_id"]])
        loss_ce = model(**inp_ce, labels=lab).loss

        fe = fb[(step - 1) % len(fb)]
        _, iid, oid, other, _ = fe["pair_id"].split(":")
        current["pos"] = pos_for(iid)
        inp_fb = proc(text=build_prompt(proc, fe["question"]),
                      images=[[images[iid]]], return_tensors="pt")
        inp_fb = {k: v.to("cuda") for k, v in inp_fb.items()}
        _ = model(**inp_fb, use_cache=False)
        hv = current["hvis"][0]
        s_front = depth_head(hv[cell_of(fe, oid)].float())
        s_behind = depth_head(hv[cell_of(fe, other)].float())
        loss_depth = F.softplus(-(s_front - s_behind))

        loss = args.w_ce * loss_ce + args.w_depth * loss_depth + args.w_qp * loss_qp
        (loss / args.grad_accum).backward()
        running["qp"] += float(loss_qp); running["ce"] += float(loss_ce)
        running["depth"] += float(loss_depth)
        seen += 1
        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if step % 25 == 0:
            rec = {"step": step, "stage": 2 if stage2 else 1,
                   **{k: v / seen for k, v in running.items()},
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec)
            running = {k: 0.0 for k in running}; seen = 0

    dst = ROOT / args.out
    torch.save({"film": film.state_dict(), "depth_head": depth_head.state_dict(),
                "hidden": hidden}, dst)
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
