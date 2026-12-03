"""L20 representation distillation: align SmolVLM's L20 last-token state to Qwen's.

A small residual adapter is added to layer 20's output (zero-init, non-deadlock),
and a projection maps SmolVLM's 2048-d state to Qwen's hidden size. The loss is
cosine alignment on the true/opposite questions plus natural CE replay.
"""

import argparse
import io
import json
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

LAYER = 20
PROMPT_SUFFIX = 3


class L20Adapter(nn.Module):
    def __init__(self, hidden, width=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden, width), nn.GELU(),
                                 nn.Linear(width, hidden))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h):
        return h + self.mlp(h.float()).to(h.dtype)


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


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
    ap.add_argument("--qp", default="data/derived/distill_qp_matched.jsonl")
    ap.add_argument("--qwen", default="data/derived/qwen_l20.pt")
    ap.add_argument("--natural", default="data/derived/sft_examples.jsonl")
    ap.add_argument("--images", default="data/derived/sft_images.parquet")
    ap.add_argument("--out", default="results/distill/l20_adapter.pt")
    ap.add_argument("--max-pairs", type=int, default=1200)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--w-align", type=float, default=1.0)
    ap.add_argument("--w-ce", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    qp = read_jsonl(ROOT / args.qp)[: args.max_pairs]
    teacher = torch.load(ROOT / args.qwen, map_location="cpu", weights_only=False)
    qp = [r for r in qp if (r["pair_id"], "true") in teacher]
    nat = [e for e in read_jsonl(ROOT / args.natural) if e["task"] == "relation"]
    images = load_images(args.images)
    missing = {r["image_id"] for r in qp} - set(images)
    if missing:
        images.update(load_val_images(sorted(missing)))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    yes, no = yes_no_ids(proc)
    layers = text_layers(model)
    hidden = model.model.text_model.layers[0].self_attn.o_proj.in_features
    qdim = teacher[(qp[0]["pair_id"], "true")].shape[-1]

    adapter = L20Adapter(hidden).to("cuda")
    proj = nn.Linear(hidden, qdim).to("cuda")
    params = list(adapter.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, args.max_steps)))
    current = {"h": None}

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, -1, :] = adapter(h[:, -1, :])
        current["h"] = h[:, -1, :]
        return (h,) + out[1:] if isinstance(out, tuple) else h

    layers[LAYER].register_forward_hook(hook)

    def run(question, image):
        inp = proc(text=build_prompt(proc, question), images=[[image]], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = model(**inp, use_cache=False)
        return current["h"][0].float(), out

    out_dir = ROOT / args.out
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    log = open(str(out_dir).replace(".pt", "_log.jsonl"), "w")
    t0 = time.time()
    running = {"align": 0.0, "ce": 0.0}
    seen = 0
    opt.zero_grad()
    for step in range(1, args.max_steps + 1):
        r = qp[(step - 1) % len(qp)]
        img = images[r["image_id"]]
        h_t, _ = run(r["question_true"], img)
        q_t = teacher[(r["pair_id"], "true")].float().to("cuda")
        loss_a = 1 - F.cosine_similarity(proj(h_t), q_t, dim=-1).mean()
        (args.w_align * loss_a / args.grad_accum).backward()
        running["align"] += float(loss_a.detach())
        del h_t, q_t, loss_a

        h_o, _ = run(r["question_opp"], img)
        q_o = teacher[(r["pair_id"], "opp")].float().to("cuda")
        loss_o = 1 - F.cosine_similarity(proj(h_o), q_o, dim=-1).mean()
        (args.w_align * loss_o / args.grad_accum).backward()
        running["align"] += float(loss_o.detach())
        del h_o, q_o, loss_o

        ne = nat[(step - 1) % len(nat)]
        inp_ce, lab = ce_inputs(proc, ne["question"], ne["answer"], images[ne["image_id"]])
        loss_ce = model(**inp_ce, labels=lab).loss
        (args.w_ce * loss_ce / args.grad_accum).backward()
        running["ce"] += float(loss_ce.detach())
        seen += 1
        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if step % 25 == 0:
            rec = {"step": step, "align": running["align"] / seen,
                   "ce": running["ce"] / seen,
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec)
            running = {k: 0.0 for k in running}; seen = 0

    torch.save({"adapter": adapter.state_dict(), "proj": proj.state_dict(),
                "hidden": hidden, "qdim": qdim, "layer": LAYER}, out_dir)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
