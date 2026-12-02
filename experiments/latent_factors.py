"""Latent factors at the decision token: PCA + a toy sparse autoencoder.

For base and SFT at selected layers, we ask which latent directions carry the
relation label and which carry the target coordinate. PCA gives stable factors;
a small L1 autoencoder gives a sparse, overcomplete basis as a toy SAE.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

GROUPS = ["chair|to the left of|table", "man|to the left of|person",
          "man|to the right of|woman", "person|to the right of|man",
          "tree|to the left of|building", "woman|to the left of|man"]


def geometry(meta):
    rows = [json.loads(l) for l in open(ROOT / "data/derived/spatial_pairs_test.jsonl")]
    rows = [r for r in rows if r["group"] in GROUPS]
    counts, sel = {}, []
    for r in rows:
        n = counts.get(r["group"], 0)
        if n >= 40:
            continue
        counts[r["group"]] = n + 1
        sel.append(r)
    sg = json.load(open(ROOT / "data/raw/gqa/val_sceneGraphs.json"))
    geo = {}
    for r in sel:
        for role in ("source", "target"):
            W = sg[r[f"{role}_image_id"]]["width"]
            t = r[f"{role}_target"]["bbox"]
            f = r[f"{role}_reference"]["bbox"]
            geo[(r["pair_id"], role)] = {
                "cx": (t[0] + t[2] / 2) / W,
                "left": 1.0 if (t[0] + t[2] / 2) < (f[0] + f[2] / 2) else 0.0,
            }
    y = np.array([geo[(m["pair_id"], m["role"])]["left"] for m in meta])
    cx = np.array([geo[(m["pair_id"], m["role"])]["cx"] for m in meta])
    return y, cx


def pca_factors(X, y, cx, k=50):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    p = PCA(n_components=k, random_state=0).fit(Xs)
    Z = p.transform(Xs)
    out = []
    for i in range(k):
        z = Z[:, i]
        auc = roc_auc_score(y, z)
        auc = max(auc, 1 - auc)
        r2 = float(np.corrcoef(z, cx)[0, 1] ** 2)
        out.append({"pc": i, "relation_auc": float(auc), "cx_r2": float(r2),
                    "var": float(p.explained_variance_ratio_[i])})
    return out


def toy_sae(X, latent=256, epochs=300, l1=1e-3, seed=0):
    torch.manual_seed(seed)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Xt = torch.tensor(Xs, dtype=torch.float32)
    enc = torch.nn.Linear(Xt.shape[1], latent)
    dec = torch.nn.Linear(latent, Xt.shape[1])
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    for _ in range(epochs):
        h = torch.relu(enc(Xt))
        recon = dec(h)
        loss = ((recon - Xt) ** 2).mean() + l1 * h.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        H = torch.relu(enc(Xt)).numpy()
    return H


def main():
    base = torch.load(ROOT / "results/diagnostics/all_layers_test.pt",
                      map_location="cpu", weights_only=False)
    full = torch.load(ROOT / "results/diagnostics/all_layers_test_full.pt",
                      map_location="cpu", weights_only=False)
    y, cx = geometry(base["meta"])
    out = {}
    for tag, d in (("base", base), ("full", full)):
        H = d["H"].float().numpy().astype(np.float64)
        out[tag] = {}
        for layer in (15, 20):
            X = H[:, layer, :]
            pcs = pca_factors(X, y, cx)
            Hsa = toy_sae(X)
            sae = []
            for j in range(Hsa.shape[1]):
                z = Hsa[:, j]
                if z.std() < 1e-6:
                    continue
                auc = roc_auc_score(y, z)
                auc = max(auc, 1 - auc)
                r2 = float(np.corrcoef(z, cx)[0, 1] ** 2)
                if auc > 0.6 or r2 > 0.1:
                    sae.append({"unit": j, "relation_auc": float(auc),
                                "cx_r2": r2,
                                "active_frac": float((z > 0).mean())})
            sae.sort(key=lambda r: -r["relation_auc"])
            out[tag][f"L{layer}"] = {
                "pca_top_relation": sorted(pcs, key=lambda r: -r["relation_auc"])[:5],
                "pca_top_cx": sorted(pcs, key=lambda r: -abs(r["cx_r2"]))[:5],
                "sae_top": sae[:10],
            }
    outp = ROOT / "results/stage3/latent_factors.json"
    json.dump(out, open(outp, "w"), indent=2)
    lines = ["# Latent factors at the decision token", ""]
    for tag in ("base", "full"):
        for layer in ("L15", "L20"):
            rec = out[tag][layer]
            top = rec["pca_top_relation"][0]
            topc = rec["pca_top_cx"][0]
            lines.append(f"- **{tag} {layer}**: best PC for relation AUC "
                         f"{top['relation_auc']:.3f} (PC{top['pc']}); best PC for cx R2 "
                         f"{topc['cx_r2']:.3f} (PC{topc['pc']})")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
