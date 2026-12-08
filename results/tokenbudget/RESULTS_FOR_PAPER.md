# Results for the paper

All GPU numbers were produced on one RTX 4090 with the pinned environment
(Python 3.12, torch 2.11.0+cu130, transformers 5.18.0). The rebuilt
`spatial_pairs_test.jsonl` is byte-identical to the original (sha256
`d8c7854c…`), and `single_box_rule.py` reproduces 0.871 / 0.804 exactly.

## Table 1. Benchmark validity

| scorer | natural AUC | natural acc | same-image QP |
|---|---:|---:|---:|
| single-box rule (target x only) | 0.871 [0.843, 0.897] | 0.804 | n/a by construction |
| SmolVLM2-2.2B, 81 tok | 0.600 [0.544, 0.657] | 0.569 | 0.619 [0.573, 0.662] |
| SmolVLM2 + splitting, 405 tok | — | — | 0.715 [0.675, 0.754] |
| Qwen2-VL-2B, 171 tok | 0.826 | 0.746 | 0.744 [0.702, 0.781] |

The rule uses ground-truth boxes; the model does not. The input-cue control
(boxes drawn on the image: 0.610 vs 0.615) shows giving the model boxes does not
change its answer, so the comparison is not merely an oracle-localisation
artefact. On the same-half subset, where a comparison is required, the rule
reaches 0.721 and the full adapter 0.701
(`results/diagnostics_summary.md`, "single-box / same-half decomposition").

Front/back 2D proxy baselines (`results/stage3/frontback_proxy.md`, 2931 pairs):
target cy AUC 0.319, target area 0.543, target bottom edge 0.346, combined
(grouped CV) 0.692, combined pair preference 0.652. Front/back has no strong
single 2D shortcut; reported in Section V-C. Qwen front/back pair preference
0.899 [0.845, 0.946] — CI recomputed from stored margins in
`results/other_vlm/qwen2vl_2b_fb.json` (2000 bootstrap draws over pairs).

## Probe selectivity (Hewitt & Liang control task)

Same protocol as the arbiter probe, 20 label permutations
(`results/tokenbudget/selectivity_smol_arbiter.json`,
`selectivity_arbiter.json`):

| probe | real AUC | permuted mean | permuted max | selectivity |
|---|---:|---:|---:|---:|
| SmolVLM2 S1, original | 0.949 | 0.493 | 0.565 | 0.456 |
| SmolVLM2 S1, gray | 0.994 | 0.494 | 0.570 | 0.501 |
| Qwen2-VL merger, original | 0.998 | 0.488 | 0.547 | 0.510 |
| Qwen2-VL merger, gray | 0.487 | 0.492 | 0.559 | -0.005 |

Every real probe is far above its permutation ceiling, so the scores measure
the labelled concept rather than probe capacity. The SmolVLM2 numbers also
exactly reproduce the stored 0.949/0.994 from a fresh capture, confirming the
oracle-box to token-grid mapping.

## Family replication (`smol_arbiter_500m.json`, `qwen25_arbiter.json`)

SmolVLM2-500M (8x8 grid, same interface): original 0.952 / gray 0.990 /
shuffled 0.941 / target_gray 0.971 / crop 0.499 — same inversion as the 2.2B.

Qwen2.5-VL-3B: merger V original 0.866 / gray 0.488 / shuffled 0.819 /
target_gray 0.832 / crop 0.515 — same collapse as Qwen2-VL (0.998/0.487).
Decoder layers L8-L20 stay high on gray (0.96+), consistent with M-RoPE
carrying explicit coordinates. Reported in Section IV-A.

LLaVA-1.5-7B (`llava_arbiter.json`, CLIP tower + learned absolute PE, 24x24
grid, projector output): original 0.960 / gray 0.992 / shuffled 0.965 /
target_gray 0.947 / crop 0.449 — additive signature, third family. Note the
CLIP processor resizes shortest side to 336 and center-crops, so box->cell
mapping accounts for scale and crop offset (`llava_arbiter.py:geom`).

## Front/back depth cue (input repair attempt)

`results/tokenbudget/depth_cue_fb.json`, SmolVLM2 on the paper's 168-pair
front/back set, Depth Anything V2 Small as the cue source:

| condition | pair pref | 95% CI |
|---|---:|---|
| base | 0.649 | [0.576, 0.718] |
| nums (median depth per box) | 0.649 | [0.583, 0.714] |
| order (map's depth order in words) | 0.738 | [0.674, 0.798] |
| swap (values swapped) | 0.637 | [0.572, 0.699] |
| placebo (random values) | 0.649 | [0.578, 0.720] |

The depth map recovers the annotated depth order on 82.1% of pairs
(direction-aware: 'in front of' means target closer, 'behind' means target
farther), so an informative cue exists. The model ignores numeric depth (same
as left/right coordinate text) but follows the stated order — net +0.095,
fixing 48 wrong pairs while breaking 32 correct ones; the order condition sits
close to the cue's own accuracy (0.738 vs 0.821). Reported in Section V-C.
Note: an earlier run computed cue agreement without the relation direction and
got 49.4%; that was a bug in the analysis script, fixed in
`experiments/depth_cue_fb.py`.

Visual-channel version (`results/tokenbudget/depth_image_fb.json`, canvas
layout RGB|second, all conditions token-matched): canvas_gray 0.673 [0.594,
0.747], canvas_depth 0.679 [0.608, 0.747], canvas_shuffle 0.649 [0.577,
0.720]. Giving the depth map as an image does not help — the cue is consumable
only through the text pathway.

## Front/back SFT (data lever at the input boundary)

LoRA pairwise SFT on 2432 image-disjoint front/back pairs
(`results/sft/adapter_fb_qp`, same recipe as the left/right repair), evaluated
on the paper's 168-pair test set (`results/sft/eval_qpairs_fb_qp.json`,
blank controls `eval_blank_fb_qp.json` / `eval_blank_fb_base168.json`):

| | real pair pref | blank pair pref |
|---|---:|---:|
| base | 0.649 [0.576, 0.718] | 0.560 [0.488, 0.637] |
| fb SFT | 0.940 [0.899, 0.976] | 0.774 [0.708, 0.833] |

Most of the +0.29 gain is a wording prior (+0.21 blank); the vision-dependent
gain is only +0.08. Unlike left/right, where SFT's blank control stayed at
0.500, supervision at the input boundary largely learns a group-direction
shortcut (train and test share the six relation groups). Val pair acc during
training: 0.859 at step 2000.

## Table 2. Where position lives (oracle-box pooled probe, target on left half)

| condition | SmolVLM2 (connector) | Qwen2-VL (merger) |
|---|---:|---:|
| original | 0.949 | 0.998 |
| uniform gray | **0.994** | **0.487** |
| shuffled 16x16 patches | 0.983 | 0.991 |
| target box painted gray | 0.976 | 0.996 |
| crop, re-encoded alone | 0.519 | 0.541 |

Same probe, same pooling, same 480 examples. The blank image *raises* the
SmolVLM probe and collapses the Qwen one.

## Table 3. Visual budget (same-image pair preference, 480 pairs)

| model | tokens (mean) | QP preference | 95% CI |
|---|---:|---:|---|
| SmolVLM2 | 81 | 0.619 | [0.573, 0.662] |
| SmolVLM2 + splitting | 405 | 0.715 | [0.675, 0.754] |
| Qwen2-VL | 74 | 0.681 | [0.640, 0.723] |
| Qwen2-VL | 120 | 0.731 | [0.690, 0.771] |
| Qwen2-VL | 171 | 0.744 | [0.702, 0.781] |
| Qwen2-VL | 234 | 0.738 | [0.700, 0.777] |

Blank-image control: 0.500 at every Qwen budget. Matched at ~74-81 tokens the
intervals do not overlap (Qwen +0.062). SmolVLM at 405 does **not** exceed Qwen
at 120 (intervals overlap); the honest wording is "no advantage", not "worse".
Qwen is flat from 171 to 234.

## Table 4. Decision-token side probes (last prompt token)

| | target side | reference side |
|---|---:|---:|
| SmolVLM2 L19, 81 tok | 0.652 | 0.547 |
| Qwen2-VL L20, 74 tok | 0.780 | 0.745 |
| Qwen2-VL L20, 171 tok | 0.838 | 0.801 |

The SmolVLM numbers reproduce the original repository (0.653 / 0.544).

## Table 5. What recovers the ability (natural-question accuracy, 480 examples)

| intervention | accuracy |
|---|---:|
| base | 0.569 |
| + coordinate text | 0.540 |
| + column index text | 0.554 |
| + explicit relation (the answer in words) | 0.740 |
| + same-image SFT (repo) | 0.721 |
| Qwen2-VL (repo) | 0.746 |

The two Milestone numbers (SFT 0.721, Qwen 0.746) come from the original
repository; the SFT adapter was not retrained here. Every other row is measured
on this machine.

## What is supported, and what is not

Supported:
- The natural score is largely explained by the target's absolute position.
- The visual-token probe reads a grid index, and the two models encode position
  differently (additive vs relative), shown by the blank-image inversion.
- Token budget does not close the cross-model gap at matched budget.
- At the decision token, SmolVLM's reference side is at chance at matched budget.
- Prompt-level coordinates do not recover the ability; supervision does.

Not supported (do not claim):
- "Content ablation removes the reference for SmolVLM but not for Qwen." The
  reference-specific effect is ~0.06 for SmolVLM and ~-0.02 for Qwen, but the
  random-region control moves by ~0.18 in SmolVLM, so the intervention is not
  specific. Report it as a consistency check, not as causal evidence.
- "Architecture causes the gap." Two checkpoints; the ablation is not specific.
- "SmolVLM at 405 is worse than Qwen at 120." Intervals overlap.

## Figure captions

**Fig 1.** (A) On the natural question a rule that reads only the target box's
absolute x reaches AUC 0.871, above the best fine-tuned adapter (0.799) and far
above base. (B) On same-image question pairs, where absolute position cannot
help, the gap between the two models narrows. Error bars are 95% bootstrap
intervals over pairs (2000 draws).

**Fig 2.** A linear probe on oracle-box pooled visual tokens predicts whether
the object lies in the left half. Replacing the image with uniform gray leaves
the SmolVLM2 connector probe at 0.994 but collapses the Qwen2-VL merger probe
to 0.487: the first carries an additive position code, the second carries
position only relative to content. Crop re-encoding puts both at chance.

**Fig 3.** Same-image pair preference against the number of visual tokens.
Qwen2-VL is flat above ~120 tokens; SmolVLM2 needs five times the tokens to
approach it and does not exceed it. Error bars are 95% bootstrap intervals.

**Fig 4.** At the decision token, with visual budgets matched (81 vs 74 tokens),
Qwen2-VL carries both the target and the reference side; SmolVLM2 carries the
target weakly and the reference at chance (dashed line).

**Fig 5.** Natural-question accuracy under five interventions on the same 480
examples. Verbalising coordinates or column indices does not help; stating the
relation explicitly does, and so does supervision on same-image pairs.

**Fig 6.** Four cases chosen by rule (legible boxes, distinct groups, one source
and one target role, one easy success and one shared failure). For each case the
same image is asked the original and the flipped question. A small separation
(Δ) means the answer barely depends on which question is asked. Blue box:
target; orange box: reference.
