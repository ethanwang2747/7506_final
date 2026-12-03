"""PTA v3: coordinate tokens with cross-attention, plus a depth ranking head.

Instead of adding a residual to every visual token, we keep 81 coordinate
tokens (Fourier of x, y, depth) as a side memory and let the language tokens
attend to them at layers 12/15/18. Cross-attention output projections and gates
are zero-initialised, so the model starts identical to the base.

Training is two-stage:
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


class CoordMemory(nn.Module):
    def __init__(self, hidden, k=4, width=256, coord_dim=3):
        super().__init__()
        self.register_buffer("freqs", (2 ** torch.arange(k).float()) * math.pi)
        in_dim = coord_dim * 2 * k
        self.mlp = nn.Sequential(nn.Linear(in_dim, width), nn.GELU(),
                                 nn.Linear(width, hidden))

    def forward(self, pos):
        v = pos.unsqueeze(-1) * self.freqs
        x = torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(-2)
        return self.mlp(x.float())


class CrossAdapter(nn.Module):
    def __init__(self, hidden, heads=8):
        super().__init__()
        self.mha = nn.MultiheadAttention(hidden, heads, batch_first=True)
        nn.init.zeros_(self.mha.out_proj.weight)
        nn.init.zeros_(self.mha.out_proj.bias)
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, h, mem):
        dtype = h.dtype
        out, _ = self.mha(h.float(), mem.float(), mem.float(), need_weights=False)
        return h + (self.gate * out).to(dtype)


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
    ap.add_argument("--out", default="results/pta/pta_v3.pt")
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
    import pyarrow.dataset as ds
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
    layers = text_layers(model)

    hidden = model.model.text_model.layers[0].self_attn.o_proj.in_features
    mem = CoordMemory(hidden).to("cuda")
    adapters = {i: CrossAdapter(hidden).to("cuda") for i in (12, 15, 18)}
    depth_head = nn.Linear(hidden, 1).to("cuda")
    params = (list(mem.parameters()) + [p for a in adapters.values() for p in a.parameters()]
              + list(depth_head.parameters()))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, args.max_steps)))

    grid = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1)
    xy = (grid.float() + 0.5) / 9.0
    current = {"C": None, "hvis": None}

    def connector_hook(mod, inp, out):
        current["hvis"] = out
        return out

    model.model.connector.register_forward_hook(connector_hook)

    def layer_hook(idx):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if current["C"] is not None:
                h = adapters[idx](h, current["C"])
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return f

    for i in adapters:
        layers[i].register_forward_hook(layer_hook(i))

    def pos_for(iid):
        d = depth.get(iid, torch.full((9, 9), 0.5))
        return torch.cat([xy.reshape(81, 2), d.reshape(81, 1)], -1).unsqueeze(0).to("cuda")

    def set_mem(iid):
        current["C"] = mem(pos_for(iid)).to(model.dtype)

    def margin(question, img, iid):
        set_mem(iid)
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
        col = min(8, max(0, int(cx * 9)))
        row = min(8, max(0, int(cy * 9)))
        return row * 9 + col

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(ROOT / args.out.replace(".pt", "_log.jsonl"), "w")
    t0 = time.time()
    running = {"qp": 0.0, "ce": 0.0, "depth": 0.0}
    seen = 0
    opt.zero_grad()
    for step in range(1, args.max_steps + 1):
        stage2 = step > args.stage1
        e = qp[(step - 1) % len(qp)]
        img = images[e["image_id"]]
        loss_qp = torch.tensor(0.0, device="cuda")
        if stage2:
            m_t = margin(e["question_true"], img, e["image_id"])
            m_o = margin(e["question_opp"], img, e["image_id"])
            sign = 1.0 if e["label_true"] == 1 else -1.0
            loss_qp = F.softplus(-sign * (m_t - m_o))

        ne = natural[(step - 1) % len(natural)]
        set_mem(ne["image_id"])
        inp_ce, lab = ce_inputs(proc, ne["question"], ne["answer"], images[ne["image_id"]])
        loss_ce = model(**inp_ce, labels=lab).loss

        fe = fb[(step - 1) % len(fb)]
        _, iid, oid, other, _ = fe["pair_id"].split(":")
        set_mem(iid)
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
    torch.save({"mem": mem.state_dict(), "adapters": {i: a.state_dict() for i, a in adapters.items()},
                "depth_head": depth_head.state_dict(), "hidden": hidden,
                "layers": list(adapters)}, dst)
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
