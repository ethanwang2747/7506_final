# From Visual Evidence to Decisions

Stage-wise causal tracing of spatial relations in a vision-language model.

DASE7506 Advanced Machine Learning Methods final project, The University of Hong Kong.

## Overview

This project studies how `HuggingFaceTB/SmolVLM2-2.2B-Instruct` turns visual evidence into yes/no decisions about object relations. The pipeline builds canonical GQA-derived source/target pairs, measures clean behavior and input dependence, and applies stage-wise regional mean replacement and activation patching at five stages of the vision-to-language path. Supporting experiments cover semantic relations, image splitting, question-context binding, coverage, and a same-image flip counterfactual.

- Progress and plan: [`docs/plan_v2.md`](docs/plan_v2.md) (current stage-3 plan), [`docs/progress_and_plan.md`](docs/progress_and_plan.md) (earlier status)
- Report draft: [`report/report_v6_draft.md`](report/report_v6_draft.md) (English, with Stage 3 addendum), [`report/findings_cn_v2.md`](report/findings_cn_v2.md) (Chinese, current numbers)
- Combined result tables: [`results/summary.md`](results/summary.md)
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

## Current findings (2026-12-02)

The headline is a measurement correction, not a new module.

| Claim | Evidence | Script |
|---|---|---|
| Benchmark score is explained by the target's absolute side | single-box rule AUC 0.871 / acc 0.804 > full adapter 0.799 / 0.721 | `experiments/single_box_rule.py` |
| The old "visual 0.95 side code" was token-index leakage | probe 0.949 real -> 0.994 gray -> 0.519 cropped | `probe_arbiter.py`, `crop_reencode.py` |
| SFT raises natural AUC but not relation behaviour | AUC 0.600 -> 0.799; QP preference 0.615 -> 0.492; consistency 0.237 -> 0.660, direction 0.498 | `main_table.py`, `qp_consistency.py` |
| SFT moves the model toward the single-box rule | Spearman 0.125 -> 0.486 | `shortcut_alignment.py` |
| Text prior is "right", vision prior is "left" | blank QP 0.333 (left groups 0, right groups 1); side report 960/960 "left" | `blank_qp.py` |
| LoRA changes both towers | 96 text tensors, 108 vision tensors; cross-task subspace cosine 0.19 vs random 0.05 | `lora_profile.py` |
| L15 carries a causal direction | alpha=1 restores +0.51 corrupted margin; random -0.09, sign-flipped -0.47; cosine with position axis 0.06 | `stage3_steering.py` |
| Pairwise training learns comparison but breaks calibration | QP pair preference 1.000, natural AUC 0.527; CE on the same data is the mirror image (0.502 / 0.768) | `sft_qp_pairwise.py` |
| No single objective gets both | combo 1.000/0.524; margin reg 1.000/0.496; natural+QP 1.000/0.540 | `sft_qp_pairwise.py` |
| Blank-margin calibration helps base only | direction 0.570 -> 0.589 (base), 0.498 -> 0.513 (full) | `calibrate_qp.py` |
| Confirm set replicates the QP drop | base 0.550 [0.506, 0.594] -> full 0.463 [0.419, 0.506] | `run_confirm.sh` |
| Qwen is stronger but also fails QP | natural AUC 0.826, QP 0.496, blank 0.667 | `qwen_qp_blank.py` |
| Input cues do not fix it | boxes 0.610 vs 0.615; dual crop 0.660 vs random-box 0.633 | `input_cue.py` |

Position-controlled main table: `results/stage3/main_table.md`.
Decision-token decomposition: `results/stage3/rel_decomp.md`.
L15 steering: `results/stage3/steering_rc.md`.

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
.venv/bin/python experiments/calibrate_qp.py
.venv/bin/python experiments/sft_qp_pairwise.py --mode pairwise --blank-reg 1 --max-steps 2000 --out results/sft/adapter_qp_pair
.venv/bin/python experiments/qwen_qp_blank.py --model models/Qwen2-VL-2B-Instruct
bash experiments/run_confirm.sh
```

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | Pair construction, E0 validation, E1 behavior map, E2 ablation, E3 patching, E4 alternative mechanisms, readout probes, statistics, figures |
| `prepare_fixed_subsets.py` | Builds the fixed GQA / TextVQA / CV-Bench subset annotations and image files |
| `data/fixed/` | Fixed subset annotations (`*.jsonl`, `manifest.json`); extracted images are not tracked |
| `data/derived/` | Generated pairs and mean vectors; not tracked except `manifest.json` and `experiment_config.json` |
| `results/` | Experiment JSONs, summary tables, and figures |
| `logs/` | Stdout logs from experiment runs |
| `report/` | Report draft |
| `project_proposal_v*.md` | Proposal and design notes |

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

> `requirement.txt` is the course project brief, not a Python dependency file.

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
