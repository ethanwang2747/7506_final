"""Layer-wise logit attribution from the logit lens.

The logit lens applies the final norm and lm_head to each layer's last-token
hidden state. The increment between consecutive layers is a first-order
attribution of the yes/no margin to that layer (with the usual logit-lens
caveat: the final norm is applied at every layer).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def load(path):
    d = json.load(open(ROOT / path))
    lens = np.array([e["lens"] for e in d["per_example"]], dtype=float)
    return lens


def main():
    base = load("results/diagnostics/logit_lens_core.json")
    full = load("results/diagnostics/logit_lens_core_full.json")
    out = {"n_examples": int(base.shape[0]), "layers": []}
    for li in range(base.shape[1]):
        b = base[:, li]
        f = full[:, li]
        b_prev = base[:, li - 1] if li > 0 else np.zeros_like(b)
        f_prev = full[:, li - 1] if li > 0 else np.zeros_like(f)
        out["layers"].append({
            "layer": li,
            "base_margin": float(b.mean()),
            "full_margin": float(f.mean()),
            "base_delta": float((b - b_prev).mean()),
            "full_delta": float((f - f_prev).mean()),
        })
    outp = ROOT / "results/stage3/logit_attribution.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Layer-wise logit attribution", "",
             "| layer | base margin | full margin | base delta | full delta |",
             "|---:|---:|---:|---:|---:|"]
    for r in out["layers"]:
        lines.append(f"| {r['layer']} | {r['base_margin']:.2f} | {r['full_margin']:.2f} | "
                     f"{r['base_delta']:+.2f} | {r['full_delta']:+.2f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print("\n".join(lines[:4]))
    print("...")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
