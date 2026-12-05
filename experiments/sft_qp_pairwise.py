"""Train LoRA on same-image question pairs with a pairwise objective.

mode=ce        standard answer-token cross-entropy on both questions
mode=pairwise  Bradley-Terry loss on (margin_true - margin_opposite)
--blank-reg    add lambda * (margin_true_blank - margin_opposite_blank)^2

The two questions share the same image, so the only way to separate them is to
read the relation. This is the training-layer fix proposed in the report.

Usage:
    python experiments/sft_qp_pairwise.py --mode pairwise --blank-reg 1 \
        --max-steps 2000 --out results/sft/adapter_qp_pair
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

PROMPT_SUFFIX = 3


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


def margin(proc, model, question, image, yes, no):
    inp = proc(text=build_prompt(proc, question), images=[[image]], return_tensors="pt")
    inp = {k: v.to("cuda") for k, v in inp.items()}
    logits = model(**inp, use_cache=False).logits[:, -1, :]
    lp = torch.log_softmax(logits.float(), -1)
    return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/derived/qpairs_train.jsonl")
    ap.add_argument("--images", default="data/derived/sft_images.parquet")
    ap.add_argument("--out", default="results/sft/adapter_qp_pair")
    ap.add_argument("--mode", choices=["ce", "pairwise", "combo", "both"], default="pairwise")
    ap.add_argument("--natural-examples", default="data/derived/sft_examples.jsonl")
    ap.add_argument("--natural-weight", type=float, default=0.5)
    ap.add_argument("--ce-weight", type=float, default=0.5)
    ap.add_argument("--margin-reg", type=float, default=0.0)
    ap.add_argument("--blank-reg", type=int, default=1)
    ap.add_argument("--blank-lambda", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-pairs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = read_jsonl(ROOT / args.pairs)
    natural = []
    if args.mode == "both":
        natural = [e for e in read_jsonl(ROOT / args.natural_examples)
                   if e["task"] == "relation"]
    rng = random.Random(args.seed)
    rng.shuffle(natural)
    rng.shuffle(pairs)
    val_imgs = {p["image_id"] for p in pairs[: args.val_pairs]}
    train = [p for p in pairs if p["image_id"] not in val_imgs]
    val = [p for p in pairs if p["image_id"] in val_imgs]
    print(f"train {len(train)} val {len(val)} pairs")
    images = load_images(args.images)
    print(f"loaded {len(images)} images")
    proc = load_processor(splitting=False)
    model = load_model(attn="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
                     target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = min(args.max_steps, len(train))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / max(1, total)))
    yes, no = yes_no_ids(proc)
    blank = Image.new("RGB", (384, 384), (128, 128, 128))

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "train_log.jsonl", "w")
    t0 = time.time()
    running, seen = 0.0, 0
    opt.zero_grad()
    for step in range(1, total + 1):
        e = train[step - 1]
        img = images[e["image_id"]]
        if args.mode in ("pairwise", "combo", "both"):
            m_t = margin(proc, model, e["question_true"], img, yes, no)
            m_o = margin(proc, model, e["question_opp"], img, yes, no)
            sign = 1.0 if e["label_true"] == 1 else -1.0
            loss = F.softplus(-sign * (m_t - m_o))
            if args.margin_reg:
                loss = loss + args.margin_reg * (m_t ** 2 + m_o ** 2)
            (loss / args.grad_accum).backward()
            if args.blank_reg:
                m_tb = margin(proc, model, e["question_true"], blank, yes, no)
                m_ob = margin(proc, model, e["question_opp"], blank, yes, no)
                blank_loss = args.blank_lambda * (m_tb - m_ob) ** 2
                (blank_loss / args.grad_accum).backward()
                loss = loss + float(blank_loss.detach())
            if args.mode == "combo":
                ce_loss = 0.0
                for q, lab in ((e["question_true"], e["label_true"]),
                               (e["question_opp"], 1 - e["label_true"])):
                    inp, labels = ce_inputs(proc, q, "yes" if lab else "no", img)
                    l = model(**inp, labels=labels).loss / 2
                    (args.ce_weight * l / args.grad_accum).backward()
                    ce_loss = ce_loss + float(l.detach())
                loss = loss + args.ce_weight * ce_loss
            if args.mode == "both":
                ne = natural[(step - 1) % len(natural)]
                inp, labels = ce_inputs(proc, ne["question"], ne["answer"],
                                        images[ne["image_id"]])
                l = model(**inp, labels=labels).loss
                (args.natural_weight * l / args.grad_accum).backward()
                loss = loss + args.natural_weight * float(l.detach())
        else:
            loss = 0.0
            for q, lab in ((e["question_true"], e["label_true"]),
                           (e["question_opp"], 1 - e["label_true"])):
                inp, labels = ce_inputs(proc, q, "yes" if lab else "no", img)
                l = model(**inp, labels=labels).loss / 2
                (l / args.grad_accum).backward()
                loss = loss + float(l.detach())
        running += float(loss)
        seen += 1
        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if step % args.log_every == 0:
            rec = {"step": step, "loss": running / seen,
                   "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step}/{total} loss {rec['loss']:.4f} "
                  f"{rec['elapsed_s']}s peak {rec['peak_gb']}GB")
        if step % args.eval_every == 0 and val:
            model.eval()
            hits = 0
            with torch.no_grad():
                for v in val[: args.val_pairs]:
                    vi = images[v["image_id"]]
                    mt = margin(proc, model, v["question_true"], vi, yes, no)
                    mo = margin(proc, model, v["question_opp"], vi, yes, no)
                    sign = 1.0 if v["label_true"] == 1 else -1.0
                    hits += int(sign * (float(mt) - float(mo)) > 0)
            print(f"  val pair acc {hits / min(len(val), args.val_pairs):.3f}")
            log.write(json.dumps({"step": step, "val_pair_acc": hits / min(len(val), args.val_pairs)}) + "\n")
            log.flush()
            model.train()
    log.close()
    model.save_pretrained(out_dir)
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
