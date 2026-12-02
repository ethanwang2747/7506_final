"""24x24 CKA heatmap between base and SFT layers."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT


def cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else np.nan


def main():
    base = torch.load(ROOT / "results/diagnostics/all_layers_test.pt",
                      map_location="cpu", weights_only=False)
    full = torch.load(ROOT / "results/diagnostics/all_layers_test_full.pt",
                      map_location="cpu", weights_only=False)
    Hb = base["H"].float().numpy().astype(np.float64)
    Hf = full["H"].float().numpy().astype(np.float64)
    n = Hb.shape[1]
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = cka(Hb[:, i, :], Hf[:, j, :])

    out = {"n_layers": n, "cka": M.tolist()}
    json.dump(out, open(ROOT / "results/stage3/cka_heatmap.json", "w"), indent=2)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("SFT layer")
    ax.set_ylabel("base layer")
    ax.set_title("Linear CKA: base vs SFT")
    ax.set_xticks(range(0, n, 4))
    ax.set_yticks(range(0, n, 4))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    outp = ROOT / "results/figures/cka_heatmap.png"
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=180)
    print(f"saved {outp}")
    # diagonal summary
    diag = np.diag(M)
    print("diagonal CKA:", " ".join(f"{v:.2f}" for v in diag))
    print("late block mean (19-23):", float(M[19:, 19:].mean()))
    print("early block mean (1-12):", float(M[1:13, 1:13].mean()))


if __name__ == "__main__":
    main()
