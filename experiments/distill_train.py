"""Distill Qwen margins into a LoRA student on SmolVLM.

Loss = MSE(student_margin, teacher_margin) on QP + natural CE replay.
The teacher margins are precomputed by distill_teacher.py.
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
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, build_prompt, load_model, load_processor, yes_no_ids
from experiments.common import load_images as load_val_images

PROMPT_SUFFIX = 3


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
    ap.add_argument("--qp", default="data/derived/qpairs_train.jsonl")
    ap.add_argument("--natural", default="data/derived/sft_examples.jsonl")
    ap.add_argument("--teacher", default="data/derived/teacher_margins.pt")
    ap.add_argument("--images", default="data/derived/sft_images.parquet")
    ap.add_argument("--out", default="results/distill/adapter_qwen")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--w-qp", type=float, default=1.0)
    ap.add_argument("--w-ce", type=float, default=0.5)
    ap.add_argument("--shuffle-teacher", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    qp = read_jsonl(ROOT / args.qp)
    nat = [e for e in read_jsonl(ROOT / args.natural) if e["task"] == "relation"]
    teacher = torch.load(ROOT / args.teacher, map_location="cpu", weights_only=False)
    qp = [r for r in qp if r["pair_id"] in teacher["qp"]]
    nat = [e for e in nat if f"{e['image_id']}:{e['question']}" in teacher["natural"]]
    random.shuffle(qp); random.shuffle(nat)
    if args.shuffle_teacher:
        vals = list(teacher["qp"].values())
        random.shuffle(vals)
        teacher["qp"] = {k: vals[i] for i, k in enumerate(teacher["qp"])}

    images = load_images(args.images)
    missing = {r["image_id"] for r in qp} - set(images)
    if missing:
        images.update(load_val_images(sorted(missing)))
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                     bias="none", target_modules=["q_proj", "v_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / max(1, args.max_steps)))
    yes, no = yes_no_ids(proc)

    def margin(question, img):
        inp = proc(text=build_prompt(proc, question), images=[[img]], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = model(**inp, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1)
        return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "train_log.jsonl", "w")
    t0 = time.time()
    running = {"qp": 0.0, "ce": 0.0}
    seen = 0
    opt.zero_grad()
    for step in range(1, args.max_steps + 1):
        e = qp[(step - 1) % len(qp)]
        img = images[e["image_id"]]
        t_true, t_opp = teacher["qp"][e["pair_id"]]
        m_true = margin(e["question_true"], img)
        loss_t = 0.5 * F.mse_loss(m_true, torch.tensor(t_true, device="cuda"))
        (args.w_qp * loss_t / args.grad_accum).backward()
        running["qp"] += float(loss_t.detach())
        del m_true, loss_t
        m_opp = margin(e["question_opp"], img)
        loss_o = 0.5 * F.mse_loss(m_opp, torch.tensor(t_opp, device="cuda"))
        (args.w_qp * loss_o / args.grad_accum).backward()
        running["qp"] += float(loss_o.detach())
        del m_opp, loss_o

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
            rec = {"step": step, "qp": running["qp"] / seen, "ce": running["ce"] / seen,
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec)
            running = {k: 0.0 for k in running}; seen = 0

    model.save_pretrained(out_dir)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
