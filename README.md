# Where Position Enters: What Spatial Yes/No Scores Measure in Two Small VLMs

Auditing spatial yes/no benchmarks, locating where position enters two small VLMs, and testing what recovers genuine comparison.

DASE7506 Advanced Machine Learning Methods final project, The University of Hong Kong (Yucheng Wang, Lihe Wang).

## Overview

The final paper audits what a spatial yes/no score measures on a GQA-derived benchmark, then follows the residual ability into two models of the same size (`HuggingFaceTB/SmolVLM2-2.2B-Instruct` and `Qwen/Qwen2-VL-2B-Instruct`) and back out into interventions. A single-box rule that reads only the target's absolute x reaches AUC 0.871, above every fine-tuned adapter; position-matched same-image pairs put genuine comparison at 0.619 (SmolVLM2) and 0.744 (Qwen2-VL). A blank-image probe inverts between the two models (0.994 vs 0.487), showing position enters as an additive grid index in one and as content-relative rotation in the other. Token budget does not close the gap at matched budgets, and of five interventions only supervision on same-image pairs recovers the ability (0.569 → 0.721).

This repository contains the full project history. The earlier phase (before 2026-12-02) was a single-model study of how SmolVLM2 turns visual evidence into yes/no decisions: stage-wise regional mean replacement and activation patching at five stages of the vision-to-language path, semantic relations, image splitting, question-context binding, coverage, and a same-image flip counterfactual.

- Progress and plan: [`docs/plan_v2.md`](docs/plan_v2.md)
- Final paper PDF: [`7506_final_report.pdf`](7506_final_report.pdf) (submission copy)
- Compiled paper: [`report/latex/main.pdf`](report/latex/main.pdf) (IEEE conference format, 7 pages, source in `report/latex/`)
- Report: [`report/report_v9_draft.md`](report/report_v9_draft.md)
- Combined result tables: [`results/summary.md`](results/summary.md); v9 tables and figure captions: [`results/tokenbudget/RESULTS_FOR_PAPER.md`](results/tokenbudget/RESULTS_FOR_PAPER.md)
- Experiment dashboard: [`results/dashboard.md`](results/dashboard.md)
- Readout-gap experiments: [`results/readout_summary.md`](results/readout_summary.md) and report section [`report/readout_gap_section.md`](report/readout_gap_section.md) (training-free flip-consistency readout: test AUC 0.600 → 0.690; strict test 0.633 → 0.813)
- Fine-grained extension: [`results/finegrained_summary.md`](results/finegrained_summary.md) (same-image existence / attribute / behavior pairs, with blank-image and flip controls)
- Description vs yes/no pilot: [`results/description_summary.md`](results/description_summary.md) (targeted spatial description; also lists established benchmarks to reuse)
- POPE external validation: [`results/pope_summary.md`](results/pope_summary.md) (300 questions; accuracy 0.783, AUC 0.890, conservative yes rate 0.33)
- TIFA/COCO description coverage: [`results/tifa_summary.md`](results/tifa_summary.md) (466 facts; cued recall 0.753, caption coverage 0.788, spatial coverage 0.538)
- TempCompass video pilot: [`results/tempcompass_summary.md`](results/tempcompass_summary.md) (30 videos; yes/no 0.605 vs black-video 0.377; direction weakest)
- Something-Something action pilot: [`results/ssv2_summary.md`](results/ssv2_summary.md) (30 videos; pair acc 0.667 vs black-video 0.600)
- External benchmark synthesis: [`results/external_benchmarks_summary.md`](results/external_benchmarks_summary.md)
- Diagnostic handbook: [`docs/diagnostic_handbook.md`](docs/diagnostic_handbook.md) (probing, latent maps, causal interventions, controls, decision tree)
- Attention audit: [`results/attention_summary.md`](results/attention_summary.md) (no ready-made relation heads)
- Attention causal test: [`results/attention_causal_summary.md`](results/attention_causal_summary.md) (head ablation/amplification has no effect)
- Latent steering test: [`results/latent_steering_summary.md`](results/latent_steering_summary.md) (linear source−target direction has no robust gain)
- Learnable region reader: [`results/region_reader_summary.md`](results/region_reader_summary.md) (token-mask supervision does not learn transferable localization)
- Full experiment commands: [`experiments/README.md`](experiments/README.md)

## Reproduce the paper

One CUDA GPU (48 GB), Python 3.12. Setup:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The pair files used by the paper are committed under `data/derived/`
(byte-identical to the paper's test set, sha256 `d8c7854c`), so the headline
results reproduce without downloading raw datasets. Model weights (not tracked,
too large for GitHub):

```bash
# Hugging Face, or ModelScope (faster in mainland China; same repos)
huggingface-cli download HuggingFaceTB/SmolVLM2-2.2B-Instruct --local-dir models/SmolVLM2-2.2B-Instruct
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir models/Qwen2-VL-2B-Instruct
# optional, for the family-replication and front/back rows:
# HuggingFaceTB/SmolVLM2-500M-Video-Instruct, Qwen/Qwen2.5-VL-3B-Instruct,
# llava-hf/llava-1.5-7b-hf, depth-anything/Depth-Anything-V2-Small-hf
```

The front/back LoRA adapter is committed (`results/sft/adapter_fb_qp/`, 10 MB).
The left/right SFT adapter is not; retrain it with
`python experiments/sft_qp_pairwise.py --mode pairwise --blank-reg 1 --max-steps 2000`
(~20 min on one 4090). GQA images are needed only for model runs: see
"Data not tracked in Git" below for the raw download layout, or rebuild the
derived files from scratch with `prepare_fixed_subsets.py`,
`build_relation_pairs.py`, `build_qpairs.py`.

Headline claims and the commands that produce them (results land in
`results/`; expected values in `results/tokenbudget/RESULTS_FOR_PAPER.md`):

| Claim (paper) | Command | Output |
|---|---|---|
| Single-box rule AUC 0.871 / acc 0.804 (no GPU) | `python experiments/single_box_rule.py` | `results/diagnostics/single_box_rule.json` |
| Base QP 0.619 [0.573, 0.662] | `python experiments/eval_qpairs.py --tag base` | `results/sft/` |
| Arbiter: gray raises SmolVLM probe 0.949→0.994, collapses Qwen 0.998→0.487 | `python experiments/smol_arbiter.py`; `python experiments/qwen_arbiter.py` | `results/tokenbudget/` |
| Probe selectivity (label permutation) | `python experiments/selectivity_smol_arbiter.py` | `results/tokenbudget/` |
| Budget sweep (Qwen flat above ~120 tokens) | `python experiments/qwen_qp_blank.py --max-pixels {63504,100000,147456,317520}` | `results/tokenbudget/` |
| Interventions (coords 0.540, columns 0.554, relation 0.740) | `python experiments/verbalize_probe.py` | `results/tokenbudget/` |
| Same-image SFT 0.569→0.721 | `python experiments/sft_qp_pairwise.py --mode pairwise --blank-reg 1 --max-steps 2000` | `results/sft/` |
| Family replication (SmolVLM2-500M, Qwen2.5-VL-3B, LLaVA-1.5-7B) | `SMOLVLM_MODEL=models/SmolVLM2-500M python experiments/smol_arbiter.py --out ...`; `python experiments/qwen_arbiter.py --model models/Qwen2.5-VL-3B-Instruct`; `python experiments/llava_arbiter.py` | `results/tokenbudget/` |
| Front/back: proxy, depth cue, SFT 0.940 with blank 0.774 | `python experiments/frontback_proxy.py`; `python experiments/depth_cue_fb.py`; `python experiments/depth_image_fb.py`; `python experiments/build_fb_sft.py` then SFT + `eval_qpairs.py` | `results/stage3/`, `results/tokenbudget/`, `results/sft/` |

Model weights: SmolVLM2-2.2B and Qwen2-VL-2B under `models/` (HF or ModelScope;
set `SMOLVLM_MODEL` / pass `--model`). Extra models (SmolVLM2-500M,
Qwen2.5-VL-3B, LLaVA-1.5-7B, Depth-Anything-V2-Small) download on first use.
The paper figures rebuild from the result JSONs with
`python experiments/make_paper_figures.py`.

## Key findings

**Important:** an earlier QP evaluation assumed the original question always has
label 1. For target-role pairs the label is 0, so all QP pair-preference numbers
before 2026-12-02 were wrong. The corrected numbers are below; see
`report/report_v9_draft.md`.

| Claim | Evidence | Script |
|---|---|---|
| Benchmark admits a strong absolute-position shortcut | single-box rule AUC 0.871 / acc 0.804 > full adapter 0.799 / 0.721; same-half 0.721 vs 0.701 | `single_box_rule.py` |
| The old "visual 0.95 side code" was token-index leakage | probe 0.949 real -> 0.994 gray -> 0.519 cropped | `probe_arbiter.py`, `crop_reencode.py` |
| SFT improves natural calibration and same-image comparison | natural 0.600 -> 0.799; QP 0.627 -> 0.725; consistency 0.237 -> 0.660; direction 0.623 -> 0.804 | `main_table.py`, `qp_consistency.py` |
| There is no predicate prior to remove | blank-image QP = 0.500 for base and full; calibration is unnecessary | `blank_qp.py`, `calibrate_qp.py` |
| Confirm set replicates the ordering | base 0.619 -> full 0.733 QP; natural 0.531 -> 0.802 | `run_confirm.sh` |
| Qwen is slightly stronger on both axes | natural 0.826, QP 0.742, direction 0.811, blank 0.500 | `qwen_qp_blank.py` |
| Same-image data matters more than the loss | CE on QP 0.704 / 0.768; label-aware pairwise 0.692 / 0.694 | `sft_qp_pairwise.py` |
| L15 carries a causal direction for the reference contrast | alpha=1 restores +0.51 corrupted margin; random -0.09; QP only +0.025 | `stage3_steering.py` |
| SFT makes the relation linearly readable | decision-token relation probe 0.594 -> 0.754; coordinate R^2 0.03 -> 0.31; XOR 0.544 -> 0.652 | `extract_all_layers.py --adapter`, `rel_decomp.py` |
| SFT changes late-layer geometry, not routing | CKA 0.74-0.93 for L1-17, 0.42-0.49 for L19-23; knockout still non-specific; L15 mediation 0.499 -> 0.336 | `cka_compare.py`, `stage1_attention_knockout.py --adapter`, `stage2_head_cma.py --adapter` |
| Front/back is a cleaner scene-understanding probe | 2D proxy combined AUC 0.692 (pair preference 0.652); base 0.661, full 0.792, Qwen 0.899 (168 pairs, human annotations) | `build_frontback_qp.py`, `frontback_proxy.py` |
| Token budget is a causal lever | SmolVLM split 0.627 -> 0.715; full split 0.715 (no gain on top of SFT); Qwen 165 -> 81 tokens: QP 0.742 -> 0.673, front/back 0.899 -> 0.875 | `eval_qpairs.py --splitting`, `qwen_qp_blank.py --max-pixels` |
| SFT amplifies an existing relation direction | base-trained probe transfers to full at L15 with AUC 0.705 (base itself 0.561); full-trained to base 0.582 | `probe_transfer.py` |
| The relation code is distributed | patching top-1 PCA direction at L15 recovers R 0.006 (base) / 0.122 (SFT); top-16 ~0.33; full space 0.499 / 0.336 | `subspace_patch.py` |
| Attention looks but is not necessary | target mass 0.44/0.48 vs random 0.22 at L15, yet knockout is no worse than random | `attention_mass.py` |
| A positional adapter amplifies the shortcut | PTA v1: natural AUC +0.074, QP +0.025, front/back -0.018; v2: QP 0.667, vertical 0.615, front/back 0.583; rule alignment 0.127 -> 0.258 | `pta_train.py`, `pta_eval.py` |
| Coordinate tokens + cross-attention collapse | v3 deadlock (gate=0, output=0); v3b QP 0.475, consistency 0.048, natural 0.537 | `pta_v3_train.py`, `pta_v3_eval.py` |
| Case-study gallery | image -> L15 attention -> margin, 8 cases (success / regression / both wrong / front-back) | `case_study_gallery.py` |
| LoRA changes both towers | 96 text tensors + 108 vision tensors; cross-task subspace cosine 0.19 vs random 0.05 | `lora_profile.py` |
| Input cues do not fix it | boxes 0.610 vs 0.615; dual crop 0.660 vs random-box 0.633 | `input_cue.py` |

Position-controlled main table: `results/stage3/main_table.md`.
The English draft `report/report_v9_draft.md` supersedes the earlier versions.

Run with the local checkpoint:

```bash
export SMOLVLM_MODEL=$PWD/models/SmolVLM2-2.2B-Instruct HF_HUB_OFFLINE=1
.venv/bin/python experiments/single_box_rule.py
.venv/bin/python experiments/main_table.py
.venv/bin/python experiments/qp_consistency.py
.venv/bin/python experiments/shortcut_alignment.py
.venv/bin/python experiments/rel_decomp.py
.venv/bin/python experiments/lora_profile.py
.venv/bin/python experiments/blank_qp.py --tag blank_base
.venv/bin/python experiments/crop_reencode.py
.venv/bin/python experiments/input_cue.py --tag base
.venv/bin/python experiments/sft_qp_pairwise.py --mode pairwise --blank-reg 1 --max-steps 1500 --out results/sft/adapter_qp_pair2
.venv/bin/python experiments/qwen_qp_blank.py --model models/Qwen2-VL-2B-Instruct
bash experiments/run_confirm.sh
.venv/bin/python experiments/extract_all_layers.py --pairs data/derived/spatial_pairs_test.jsonl --groups "chair|to the left of|table,man|to the left of|person,man|to the right of|woman,person|to the right of|man,tree|to the left of|building,woman|to the left of|man" --max-per-group 40 --adapter results/sft/adapter_full --out results/diagnostics/all_layers_test_full.pt
.venv/bin/python experiments/rel_decomp.py --features results/diagnostics/all_layers_test_full.pt --out results/stage3/rel_decomp_full.json
.venv/bin/python experiments/cka_compare.py
.venv/bin/python experiments/build_frontback_qp.py
.venv/bin/python experiments/frontback_proxy.py
.venv/bin/python experiments/probe_transfer.py
.venv/bin/python experiments/cka_heatmap.py
.venv/bin/python experiments/latent_factors.py
.venv/bin/python experiments/attention_mass.py --tag base
.venv/bin/python experiments/subspace_patch.py --tag base
.venv/bin/python experiments/eval_qpairs.py --pairs data/derived/spatial_qpairs_test.jsonl --splitting --batch-size 2 --tag split_base
.venv/bin/python experiments/qwen_qp_blank.py --model models/Qwen2-VL-2B-Instruct --max-pixels 63504 --out results/other_vlm/qwen2vl_2b_qp_81tok.json
.venv/bin/python experiments/precompute_depth.py
.venv/bin/python experiments/pta_train.py --max-steps 1000 --out results/pta/pta_v1.pt
.venv/bin/python experiments/pta_eval.py --pta results/pta/pta_v1.pt --tag pta_v1
```

## Case studies

![Paper case panel](results/figures/paper_fig6_cases.png)

Left/right question pairs: the same image is asked the original and the flipped
question, and a small separation Δ means the answer barely depends on which
question is asked. SmolVLM2 (blue) separates the pairs weakly; Qwen2-VL (red)
separates them decisively, except in the shared failure (bottom row).

![Case gallery](results/figures/case_study_selected.png)

image → L15 attention → signed margin, base versus SFT adapter. The bottom row
is a front/back case ("Is the trees behind the fence?", human-annotation set;
the annotation is a loose foreground label): base and SFT both fail while
Qwen2-VL answers correctly, illustrating that the front/back boundary is an
input boundary rather than an interface boundary.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | Pair construction, E0 validation, E1 behavior map, E2 ablation, E3 patching, E4 alternative mechanisms, readout probes, statistics, figures |
| `prepare_fixed_subsets.py` | Builds the fixed GQA / TextVQA / CV-Bench subset annotations and image files |
| `data/fixed/` | Fixed subset annotations (`*.jsonl`, `manifest.json`); extracted images are not tracked |
| `data/derived/` | Generated pairs and mean vectors; not tracked except `manifest.json` and `experiment_config.json` |
| `results/` | Experiment JSONs, summary tables, and figures |
| `logs/` | Stdout logs from experiment runs |
| `report/` | Report drafts and the IEEE LaTeX source (`report/latex/`) |
| `docs/` | Plans and design notes (`plan_v2.md`, `progress_and_plan.md`, `project_proposal_v*.md`, `research_direction_notes.md`), diagnostic handbook |

## Environment

Tested with Python 3.12 and one CUDA GPU.

```bash
python -m venv .venv
source .venv/bin/activate

# Install the PyTorch build matching your CUDA version first, then:
pip install torch==2.11.0 torchvision==0.26.0
pip install transformers==5.18.0 accelerate==1.15.0 datasets==5.1.0 \
    pyarrow==26.0.1 pandas==3.1.1 numpy==2.5.4 \
    pillow==10.2.0 scikit-learn==1.9.1 matplotlib==3.11.2
```

Model weights are downloaded from the Hugging Face Hub on first use. Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` only after the model is cached.

If the model is stored locally (for example a ModelScope download under `models/`), point the pipeline at it:

```bash
export SMOLVLM_MODEL=$PWD/models/SmolVLM2-2.2B-Instruct
```

`experiments/common.py` reads `SMOLVLM_MODEL`; `models/` is ignored by Git.

> `requirements.txt` is the pinned Python dependency file (install with
> `pip install -r requirements.txt`). The course project brief lives at
> `docs/course_brief.txt`.

## Data not tracked in Git

The raw downloads (about 3 GB), extracted images (about 390 MB), and generated intermediates are excluded. They are reproducible from these public sources:

| Dataset | Hugging Face repo | Revision |
|---|---|---|
| GQA | `lmms-lab-encoder/GQA` | `a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8` |
| TextVQA | `lmms-lab-encoder/textvqa` | `9c0699cd19768ac5ab97568f6b3cbac4c0062884` |
| CV-Bench 2D | `nyu-visionx/CV-Bench` | `bc284db50d036958861cb60cdd7b77612052ce0d` |

Place the downloaded files under `data/raw/` with the layout expected by `prepare_fixed_subsets.py`:

```text
data/raw/gqa/
  val_sceneGraphs.json
  train_sceneGraphs.json
  val_balanced_instructions/val-00000-of-00001.parquet
  val_balanced_images/val-0000{0,1,2}-of-00003.parquet
  testdev_balanced_instructions/testdev-00000-of-00001.parquet
  testdev_balanced_images/testdev-00000-of-00001.parquet
  testdev_all_instructions/testdev-00000-of-00001.parquet
data/raw/textvqa/data/validation-0000{0,1,2}-of-00003.parquet
data/raw/cvbench/test_2d.parquet
```

Then build the fixed subsets:

```bash
source .venv/bin/activate
python prepare_fixed_subsets.py
```

This writes `data/fixed/*.jsonl`, `data/fixed/manifest.json`, and `data/fixed/images/`. The image subsets are required by all model experiments.

## Reproducing the experiments

The full sequence is in [`experiments/README.md`](experiments/README.md). The main path is:

```bash
python experiments/build_val_pairs.py --pairs-per-group 40
python experiments/estimate_means.py
python experiments/e0_validate.py --task spatial --split dev --splitting 0
python experiments/e1_behavior_map.py --task spatial --split test --pairs-per-group 20 --splitting 0
python experiments/e2_ablation.py --task spatial --split test --pairs-per-group 20
python experiments/e3_patching.py --task spatial --split test --pairs-per-group 20
python experiments/report_tables.py
```

All scripts resolve paths relative to the repository root, so the checkout can live anywhere.
