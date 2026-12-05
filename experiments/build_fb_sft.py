"""Prepare front/back SFT data: train pairs disjoint from the 168-pair test set.

Takes data/derived/frontback_qp_test.jsonl (2931 pairs), removes every row
whose image appears in the paper's front/back test set
(results/sft/eval_qpairs_fb_base.json meta), and writes:
  data/derived/frontback_qp_train.jsonl   train rows (qpairs format)
  data/derived/frontback_qp_test168.jsonl the paper's 168-pair test rows
  data/derived/fb_images_train.parquet    id + JPEG bytes for train images
"""

import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    rows = read_jsonl(ROOT / "data/derived/frontback_qp_test.jsonl")
    test_meta = json.load(open(ROOT / "results/sft/eval_qpairs_fb_base.json"))["meta"]
    test_imgs = {str(r["image_id"]) for r in test_meta}
    test_pairs = {r["pair_id"].rsplit(":", 1)[0] for r in test_meta}

    test_rows = [r for r in rows if r["pair_id"].rsplit(":", 1)[0] in test_pairs]
    train_rows = [r for r in rows if str(r["image_id"]) not in test_imgs]
    assert len(test_rows) == len(test_meta), (len(test_rows), len(test_meta))
    n_pairs = len({r["pair_id"].rsplit(":", 1)[0] for r in train_rows})
    print(f"train: {len(train_rows)} rows, {n_pairs} pairs, "
          f"{len({str(r['image_id']) for r in train_rows})} images")
    print(f"test: {len(test_rows)} rows (168 pairs), images disjoint: "
          f"{not (test_imgs & {str(r['image_id']) for r in train_rows})}")

    def write(path, data):
        with open(ROOT / path, "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")

    write("data/derived/frontback_qp_test168.jsonl", test_rows)

    by_pair = {}
    for r in train_rows:
        key, tag = r["pair_id"].rsplit(":", 1)
        by_pair.setdefault(key, {"pair_id": key, "group": r["group"],
                                 "image_id": r["image_id"]})[f"question_{tag}"] = r["question"]
    train_pairs = []
    for v in by_pair.values():
        if "question_true" not in v or "question_opp" not in v:
            continue
        v["label_true"] = 1
        train_pairs.append(v)
    write("data/derived/frontback_qp_train_pairs.jsonl", train_pairs)
    print(f"train pairs file: {len(train_pairs)} pairs")

    train_ids = sorted({str(r["image_id"]) for r in train_rows})
    dataset = ds.dataset(str(ROOT / "data/raw/gqa/val_balanced_images"),
                         format="parquet")
    tbl = dataset.to_table(
        filter=pc.is_in(ds.field("id"), value_set=pa.array(train_ids)),
        columns=["id", "image"])
    rows_out = []
    for row in tbl.to_pylist():
        from PIL import Image
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        rows_out.append({"id": row["id"], "image": buf.getvalue()})
    out = pa.Table.from_pylist(
        rows_out, schema=pa.schema([("id", pa.string()),
                                    ("image", pa.binary())]))
    pq.write_table(out, ROOT / "data/derived/fb_images_train.parquet")
    have = {r["id"] for r in rows_out}
    missing = set(train_ids) - have
    if missing:
        train_pairs = [p for p in train_pairs
                       if str(p["image_id"]) not in missing]
        write("data/derived/frontback_qp_train_pairs.jsonl", train_pairs)
        print(f"dropped pairs with missing images: {sorted(missing)}")
    print(f"images parquet: {len(rows_out)} images")


if __name__ == "__main__":
    main()
