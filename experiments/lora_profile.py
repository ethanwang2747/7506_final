"""What did SFT change? Per-layer LoRA delta profile.

Reads adapter safetensors directly (CPU only). For every LoRA module we compute
    dW = (alpha / r) * B @ A
and report ||dW||_F per layer, separately for the text model and the vision
tower. Principal angles between adapters tell whether side-only and relation-only
took the same route.

Outputs:
    results/stage3/lora_profile.json
    results/stage3/lora_profile.md
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

ADAPTERS = {
    "side_only": "results/sft/adapter_sideonly",
    "side_only_s1": "results/sft/adapter_sideonly_s1",
    "relation_only": "results/sft/adapter_relation",
    "full": "results/sft/adapter_full",
}

KEY = re.compile(
    r"base_model\.model\.model\.(?P<tower>text_model|vision_model)\.(?:layers|encoder\.layers)\."
    r"(?P<layer>\d+)\.self_attn\.(?P<proj>q_proj|v_proj)\.lora_(?P<ab>[AB])\.weight"
)


def load_adapter(path):
    mods = {}
    with safe_open(str(ROOT / path / "adapter_model.safetensors"), framework="pt") as f:
        for k in f.keys():
            m = KEY.match(k)
            if not m:
                continue
            key = (m["tower"], int(m["layer"]), m["proj"])
            mods.setdefault(key, {})[m["ab"]] = f.get_tensor(k).float().numpy()
    return mods


def delta(mod, alpha_over_r):
    A, B = mod["A"], mod["B"]  # A: [r, d], B: [d, r]
    return alpha_over_r * (B @ A)


def main():
    cfg = json.load(open(ROOT / "results/sft/adapter_full/adapter_config.json"))
    alpha_over_r = cfg["lora_alpha"] / cfg["r"]

    profiles = {}
    for tag, path in ADAPTERS.items():
        if not (ROOT / path / "adapter_model.safetensors").exists():
            continue
        mods = load_adapter(path)
        rec = {"n_modules": len(mods), "text": {}, "vision": {}}
        for (tower, layer, proj), m in mods.items():
            dw = delta(m, alpha_over_r)
            norm = float(np.linalg.norm(dw))
            tower_key = "text" if tower == "text_model" else "vision"
            rec[tower_key].setdefault(layer, {})[proj] = norm
        profiles[tag] = rec

    # layer totals
    summary = {}
    for tag, rec in profiles.items():
        text = {i: sum(v.values()) for i, v in rec["text"].items()}
        vision = {i: sum(v.values()) for i, v in rec["vision"].items()}
        summary[tag] = {"text_layer_norms": text, "vision_layer_norms": vision,
                        "text_total": float(sum(text.values())),
                        "vision_total": float(sum(vision.values())),
                        "n_text_layers": len(text), "n_vision_layers": len(vision)}

    # principal angles between adapters, per tower, averaged over modules
    def angles(m1, m2, tower):
        vals = []
        keys = [k for k in m1 if k[0] == tower and k in m2]
        for key in keys:
            B1 = np.linalg.qr(m1[key]["B"])[0]  # [d, r], orthonormal
            B2 = np.linalg.qr(m2[key]["B"])[0]
            s = np.linalg.svd(B1.T @ B2, compute_uv=False)
            s = np.clip(s, -1, 1)
            vals.append(float(np.mean(s)))
        return float(np.mean(vals)) if vals else None

    raw = {tag: load_adapter(path) for tag, path in ADAPTERS.items()
           if (ROOT / path / "adapter_model.safetensors").exists()}
    pairs = [("side_only", "side_only_s1"), ("side_only", "relation_only"),
             ("relation_only", "full"), ("side_only", "full")]
    cos = {}
    for a, b in pairs:
        if a in raw and b in raw:
            cos[f"{a}__{b}"] = {"text": angles(raw[a], raw[b], "text_model"),
                                "vision": angles(raw[a], raw[b], "vision_model")}

    # random-subspace control: expected mean cosine ~ sqrt(r / d)
    rng = np.random.default_rng(0)
    rand = {}
    for tower, d in (("text", 2048), ("vision", 1152)):
        vals = []
        for _ in range(50):
            Q1 = np.linalg.qr(rng.normal(size=(d, 8)))[0]
            Q2 = np.linalg.qr(rng.normal(size=(d, 8)))[0]
            vals.append(float(np.mean(np.linalg.svd(Q1.T @ Q2, compute_uv=False))))
        rand[tower] = float(np.mean(vals))

    out = {"alpha_over_r": alpha_over_r, "summary": summary,
           "mean_principal_cos": cos, "random_subspace_cos": rand}

    outp = ROOT / "results/stage3/lora_profile.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# LoRA delta profile", "",
             f"alpha/r = {alpha_over_r}", "",
             "| adapter | text total | vision total | text layers | vision layers |",
             "|---|---:|---:|---:|---:|"]
    for tag, s in summary.items():
        lines.append(f"| {tag} | {s['text_total']:.1f} | {s['vision_total']:.1f} "
                     f"| {s['n_text_layers']} | {s['n_vision_layers']} |")
    lines += ["", "## Text layer profile (sum of q+v delta norms)", "",
              "| layer | " + " | ".join(summary.keys()) + " |",
              "|---:|" + "---:|" * len(summary)]
    n_text = max(s["n_text_layers"] for s in summary.values())
    for i in range(n_text):
        row = [f"{s['text_layer_norms'].get(i, 0):.1f}" for s in summary.values()]
        lines.append(f"| {i} | " + " | ".join(row) + " |")
    lines += ["", "## Vision layer profile", "",
              "| layer | " + " | ".join(summary.keys()) + " |",
              "|---:|" + "---:|" * len(summary)]
    n_vis = max(s["n_vision_layers"] for s in summary.values())
    for i in range(n_vis):
        row = [f"{s['vision_layer_norms'].get(i, 0):.1f}" for s in summary.values()]
        lines.append(f"| {i} | " + " | ".join(row) + " |")
    lines += ["", "## Mean principal cosine between adapters", "",
              "| pair | text | vision |", "|---|---:|---:|"]
    for k, v in cos.items():
        lines.append(f"| {k} | {v['text']:.3f} | {v['vision']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print("\n".join(lines[:12]))
    print(f"... full table in {outp.with_suffix('.md')}")


if __name__ == "__main__":
    main()
