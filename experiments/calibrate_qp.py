"""Blank-margin calibration: subtract the image-free margin from the image margin.

    m_calibrated = m_image - m_blank

The blank margin depends only on the question wording, so this removes the
predicate prior without training. Reports raw vs calibrated QP preference,
consistency, and direction accuracy, with pair-clustered bootstrap CIs.

Outputs:
    results/stage3/calibration.json
    results/stage3/calibration.md
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT

FILES = {
    "base": ("results/sft/eval_qpairs_base.json", "results/stage3/blank_qp_base.json"),
    "full": ("results/sft/eval_qpairs_full.json", "results/stage3/blank_qp_full.json"),
    "qp_pair": ("results/sft/eval_qpairs_qp_pair.json", "results/stage3/blank_qp_qp_pair.json"),
    "qp_ce": ("results/sft/eval_qpairs_qp_ce.json", "results/stage3/blank_qp_qp_ce.json"),
    "qp_combo": ("results/sft/eval_qpairs_qp_combo.json", "results/stage3/blank_qp_qp_combo.json"),
}


def load(path):
    d = json.load(open(ROOT / path))
    out = {}
    for m, mg in zip(d["meta"], d["margins"]):
        out[m["pair_id"]] = float(mg)
    return out, d["meta"]


def metrics(by):
    """by: pair_id -> (margin_true, margin_opp)."""
    rows = list(by.values())
    ty = np.array([r[0] > 0 for r in rows])
    oy = np.array([r[1] > 0 for r in rows])
    lab = np.array([r[2] == 1 for r in rows])
    correct = np.where(lab, ty & ~oy, oy & ~ty)
    wrong = np.where(lab, ~ty & oy, ty & ~oy)
    cons = correct | wrong
    vals = {
        "pair_pref": float(np.mean(
            [1.0 if (a - b) * (1 if lab == 1 else -1) > 0 else 0.0
             for a, b, lab in rows])),
        "consistency": float(cons.mean()),
        "direction": float(correct.sum() / max(cons.sum(), 1)),
        "both_yes": float((ty & oy).mean()),
        "both_no": float((~ty & ~oy).mean()),
    }
    return rows, vals


def boot(rows, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pref, cons, direc = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(rows), len(rows))
        r = [rows[i] for i in pick]
        ty = np.array([a > 0 for a, b, _ in r])
        oy = np.array([b > 0 for a, b, _ in r])
        lab = np.array([l == 1 for _, _, l in r])
        c = np.where(lab, ty & ~oy, oy & ~ty)
        w = np.where(lab, ~ty & oy, ty & ~oy)
        pref.append(np.mean([(a - b) * (1 if l == 1 else -1) > 0 for a, b, l in r]))
        cons.append(np.mean(c | w))
        if (c | w).sum() > 0:
            direc.append(c.sum() / (c | w).sum())
    return ([float(np.percentile(pref, 2.5)), float(np.percentile(pref, 97.5))],
            [float(np.percentile(cons, 2.5)), float(np.percentile(cons, 97.5))],
            [float(np.percentile(direc, 2.5)), float(np.percentile(direc, 97.5))])


def main():
    out = {}
    for tag, (real_path, blank_path) in FILES.items():
        if not (ROOT / real_path).exists() or not (ROOT / blank_path).exists():
            continue
        real, real_meta = load(real_path)
        blank, _ = load(blank_path)
        ids = [m["pair_id"] for m in real_meta]
        # group into pairs
        pairs = {}
        for pid in ids:
            base, variant = pid.rsplit(":", 1)
            pairs.setdefault(base, {})[variant] = pid
        raw, cal = {}, {}
        labels = {}
        for pid in ids:
            base, variant = pid.rsplit(":", 1)
            if variant != "true":
                continue
            labels[base] = next(m["label"] for m in real_meta if m["pair_id"] == pid)
        for base, v in pairs.items():
            if "true" not in v or "opp" not in v:
                continue
            t, o = v["true"], v["opp"]
            if t not in blank or o not in blank:
                continue
            raw[base] = (real[t], real[o], labels[base])
            cal[base] = (real[t] - blank[t], real[o] - blank[o], labels[base])
        for name, data in (("raw", raw), ("calibrated", cal)):
            rows, vals = metrics(data)
            ci = boot(rows, seed=0 if name == "raw" else 1)
            out[f"{tag}_{name}"] = {**vals,
                                    "pair_pref_ci": ci[0],
                                    "consistency_ci": ci[1],
                                    "direction_ci": ci[2],
                                    "n_pairs": len(rows)}

    outp = ROOT / "results/stage3/calibration.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# Blank-margin calibration", "",
             "| adapter | variant | pair pref | consistency | direction | both_yes | both_no |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for k, v in out.items():
        lines.append(f"| {k.split('_')[0]} | {k.split('_')[1]} | "
                     f"{v['pair_pref']:.3f} [{v['pair_pref_ci'][0]:.3f}, {v['pair_pref_ci'][1]:.3f}] | "
                     f"{v['consistency']:.3f} | {v['direction']:.3f} | "
                     f"{v['both_yes']:.3f} | {v['both_no']:.3f} |")
    md = "\n".join(lines) + "\n"
    outp.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
