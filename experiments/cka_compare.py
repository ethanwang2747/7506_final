"""Layer-wise linear CKA between base and SFT representations.

Both feature files contain the same 480 examples and 24 layers. CKA measures
how similar the two representation geometries are at each layer. Low CKA means
SFT changed that layer's geometry substantially.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else None


def main():
    base = torch.load(ROOT / "results/diagnostics/all_layers_test.pt",
                      map_location="cpu", weights_only=False)
    full = torch.load(ROOT / "results/diagnostics/all_layers_test_full.pt",
                      map_location="cpu", weights_only=False)
    Hb = base["H"].float().numpy().astype(np.float64)
    Hf = full["H"].float().numpy().astype(np.float64)
    n_layers = min(Hb.shape[1], Hf.shape[1])
    out = {"n": int(Hb.shape[0]), "layers": []}
    for i in range(n_layers):
        out["layers"].append({"layer": i, "cka": linear_cka(Hb[:, i, :], Hf[:, i, :])})

    outp = ROOT / "results/stage3/cka_base_full.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Linear CKA between base and SFT, per layer", "",
             "| layer | CKA |", "|---:|---:|"]
    for r in out["layers"]:
        val = "n/a" if r["cka"] is None else f"{r['cka']:.3f}"
        lines.append(f"| {r['layer']} | {val} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
