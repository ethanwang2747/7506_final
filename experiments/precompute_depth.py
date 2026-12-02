"""Precompute 9x9 relative depth maps with Depth Anything V2 Small.

Saves a dict {image_id: tensor(9,9)} with per-image min-max normalisation.
"""

import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import ROOT, load_images

MODEL = ROOT / "models/depth-anything-v2-small"


def main():
    ids = set()
    for f in ["data/derived/qpairs_train.jsonl",
              "data/derived/spatial_qpairs_test.jsonl",
              "data/derived/spatial_qpairs_vertical_test.jsonl",
              "data/derived/frontback_qp_subset.jsonl"]:
        for line in open(ROOT / f):
            ids.add(json.loads(line)["image_id"])
    print(f"{len(ids)} unique images")

    images = {}
    tbl = pq.read_table(ROOT / "data/derived/sft_images.parquet", columns=["id", "image"])
    for row in tbl.to_pylist():
        if row["id"] in ids:
            images[row["id"]] = Image.open(io.BytesIO(row["image"])).convert("RGB")
    missing = ids - set(images)
    if missing:
        images.update(load_images(sorted(missing)))
    print(f"loaded {len(images)} images")

    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL, dtype=torch.float16).to("cuda").eval()
    out = {}
    for k, (iid, img) in enumerate(images.items()):
        inp = proc(images=img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            d = model(**inp).predicted_depth
        d = F.interpolate(d.unsqueeze(1), size=(9, 9), mode="bilinear",
                          align_corners=False)[0, 0].float().cpu()
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        out[iid] = d
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(images)}")
    dst = ROOT / "data/derived/depth_9x9.pt"
    torch.save(out, dst)
    print(f"saved {dst} ({len(out)} maps)")


if __name__ == "__main__":
    main()
