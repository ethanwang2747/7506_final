> **Superseded**: the QP numbers in this draft assume the original question always
> has label 1. For target-role pairs it is 0. The corrected report is
> `report/report_v8_draft.md`. This file is kept as a record of the correction.

# Seeing Is Not Answering: Predicate Priors, Absolute Position, and What SFT Learns in a Small VLM

*Draft v7 — 2026-12-02. All numbers are from local SmolVLM2-2.2B-Instruct runs;
raw JSONs are in `results/`, commands in Section 11.*

## Abstract

Small vision-language models can describe an image yet fail simple spatial
questions. We ask a sharper question than whether the relation is decodable: is
what is decoded the relation, or the two absolute positions? Using GQA scene
graphs we build controlled same-image question pairs and reference
counterfactuals, and audit every measurement against position-only and
blank-image baselines.

Three results. (1) **Benchmark validity**: a rule that uses only the target
box's absolute x, never the reference, reaches AUC 0.871 / accuracy 0.804,
above the best LoRA adapter (0.799 / 0.721); on the same-half subset it reaches
0.721. (2) **Measurement validity**: a probe on oracle-box visual tokens reaches
0.949 on real images, 0.994 on gray images, and 0.519 on cropped objects
re-encoded without coordinates; content features carry neither position nor
relation. At the decision token, coordinate R^2 is about 0.03 and the same-half
(XOR) label is at chance. (3) **Training validity**: LoRA raises natural AUC
from 0.600 to 0.799 but moves same-image question preference to chance
(0.615 to 0.492), raises answer consistency from 0.237 to 0.660 while direction
accuracy stays at 0.498, and aligns the margin with the single-box rule
(Spearman 0.125 to 0.486). A blank-image control shows a predicate prior
("right") in text and a "left" bias in vision; after SFT the question-pair
preference is indistinguishable from the blank-image prior (0.492 vs 0.500).

We conclude that the benchmark score is explained by predicate prior, visual
left bias, and absolute position, not by comparison. We recommend an evaluation
triad (single-box baseline, same-image questions, blank image) and a training
objective that combines a contrastive same-image term (for comparison), a
standard answer-token CE term (for yes/no calibration), and a blank-image
regulariser (for the predicate prior).

## 1. Introduction

A model that answers "Is the chair to the left of the table?" above chance is
usually taken to have some spatial ability. That inference is only valid if the
score cannot be produced by cheaper cues: the target's absolute position in the
frame, the wording of the question, or a constant visual bias. We show that in a
small VLM all three cues are strong enough to explain the benchmark score, and
that standard supervised fine-tuning strengthens the cues rather than the
relation.

The paper makes three moves.

1. **Measure the benchmark.** A single-box rule that ignores the reference
   object beats every adapter we trained. A same-image question pair (QP) and a
   blank-image control separate what the image contributes from what the wording
   contributes.
2. **Measure the representation.** Gray-image and crop re-encode arbiters decide
   whether a probe reads content or token index. A decomposition of the decision
   token asks whether absolute coordinates, the relation label, and the XOR
   (same-half) label are linearly available.
3. **Measure the training.** We compare four adapters (base, side-only,
   relation-only, full mixed) on position-controlled metrics, decompose QP
   answers into consistency and direction, correlate margins with the single-box
   rule, and inspect where LoRA writes.

The result is a negative but actionable finding: the model does not compare the
two objects, and SFT mainly teaches it to be consistent about not comparing.
Section 8 reports the interventions we tried, including a layer-15 steering
direction that restores the reference counterfactual but not the same-image
relation, and Section 9 gives the evaluation and training protocol that follows.

## 2. Controlled data and the evaluation triad

GQA's balanced yes/no questions do not provide relation counterfactuals: a "no"
`relVerifyCo` question removes the reference object, so a model can answer "no"
without comparing anything. We rebuild questions from scene graphs.

For a relation `(a, rel, b)` we keep images where `a` and `b` are unique by name
and large enough, and label the relation from the two boxes with a 2% margin. A
pair consists of two different images with the same question: one where the
relation holds (source, label 1) and one where it does not (target, label 0).
Image-level splits are by `sha1(image_id) % 5`.

| split | pairs | images | groups |
|---|---:|---:|---:|
| dev | 1,206 | 494 | 734 |
| test core | 240 | 480 examples | 6 |
| test strict | 5,348 | — | 1,656 |
| confirmation (train-derived) | 240 | 480 examples | 6 |

The six core groups are chair/table, man/person, man/woman, person/man,
tree/building, and woman/man, all left/right. The confirmation set is built from
71,302 GQA train images that appear in no pair file and no SFT batch. The QP
training corpus uses 2,954 GQA train images; its intersection with the 305 test
images and the 444 confirmation images is empty.

Three controls define the evaluation triad.

- **Single-box rule.** Score the query with `0.5 - target_cx` (sign flipped for
  "to the right of"). It never uses the reference.
- **Same-image question pair (QP).** Ask both the true relation and its opposite
  on the same image. The label is opposite by construction and the target's
  absolute position is identical, so a position-only rule is at chance.
- **Blank image.** Ask the same questions on a uniform gray image. Any
  above-chance preference is a property of the wording, not of the image.

A fourth control, the **reference counterfactual (RC)**, keeps the target fixed
and mirrors only the reference horizontally; a vertical mirror is the control.

## 3. Benchmark validity

The single-box rule reaches AUC 0.871 [0.843, 0.897] and accuracy 0.804 on the
480 test examples. The best adapter (full) reaches 0.799 / 0.721. The rule also
wins on the subset where a comparison is actually required: same-half AUC 0.721
for the rule vs 0.701 for the adapter. When the two objects are in different
halves the rule is perfect (1.000) and the adapter is 0.866.

The effect is not driven by one group. Per group, the rule ranges from 0.766 to
0.937 and the model from 0.523 to 0.723; the rule wins in all six groups.

| scorer | overall AUC | same-half | diff-half | acc |
|---|---:|---:|---:|---:|
| single-box rule | 0.871 [0.843, 0.897] | 0.721 | 1.000 | 0.804 |
| base | 0.600 [0.544, 0.657] | 0.590 | 0.611 | 0.571 |
| side-only | 0.717 [0.661, 0.771] | 0.616 | 0.794 | 0.615 |
| relation-only | 0.777 [0.722, 0.825] | 0.707 | 0.831 | 0.696 |
| full | 0.799 [0.747, 0.848] | 0.701 | 0.866 | 0.721 |

The same-half subset is 44.4% of the examples (n=213). On this subset the
adapter's gain over base is real (0.590 to 0.701) but only reaches the level of
"read the target's absolute x".

## 4. Measurement validity

### 4.1 Gray and shuffled arbiters

A linear probe on oracle-box visual tokens predicts the object's half-image at
0.949 on the original images. Replacing the image with uniform gray makes it
*stronger*, not weaker:

| input | S1 | S6 | S12 |
|---|---:|---:|---:|
| original | 0.949 | 0.943 | 0.948 |
| gray | 0.994 | 0.995 | 0.996 |
| shuffled 16x16 patches | 0.983 | 0.986 | 0.982 |
| target box painted gray | 0.976 | 0.980 | 0.972 |

The probe reads the location of the pooled tokens, not object content. This is
the failure mode warned about by *Decodable Is Not Grounded*.

### 4.2 Crop re-encode

The decisive control removes coordinates and patch index entirely: crop the
target (and reference), resize, and encode the crop alone. A probe on the mean
connector feature then has no way to know where the crop came from.

| probe | input | AUC |
|---|---|---:|
| absolute side | target crop only | 0.519 |
| left-of relation | target + reference crops | 0.514 |

Both are at chance. Position exists only as token index; content features carry
neither position nor relation. This also explains why red boxes and dual crops
do not help (Section 8).

### 4.3 Decision-token decomposition

On the 480 test examples we extract the last prompt token at every layer and
fit grouped-CV linear probes (groups are images, features standardised, ridge
alpha 1000).

- Absolute coordinates: R^2 is at or below zero for most layers; the best layers
  (19-20) reach only 0.034-0.039.
- Relation label (`target_cx < ref_cx`): best AUC 0.594 at layer 20; the 95th
  percentile of a random-label null is 0.548.
- Same-half (XOR of the two half-image indicators): 0.544, against a null of
  0.545. A linear functional of the two coordinates cannot produce this label,
  so chance here is expected if only coordinates are present.
- The difference of two coordinate probes reaches 0.616, slightly above the
  direct relation probe; after regressing out the two coordinates, the relation
  AUC falls to 0.408.

At the decision token there is neither a strong coordinate code nor a relation
code beyond the coordinates. The comparison, if it happens, is not a linear
readout at this position.

### 4.4 Content, routing, and mediation

- **Token ablation** (base, 120 RC pairs): replacing target tokens lowers RC
  preference from 0.708 to 0.567; reference tokens to 0.667 at S1 and 0.608 at
  S6; background and random controls stay at 0.625-0.700. Content matters, and
  the effect is specific.
- **Attention knockout** (60 pairs): blocking text-to-object attention at early,
  mid, or late layers barely moves preference; only blocking all layers lowers
  it to 0.633/0.650 against a random-token control of 0.700. Routing is not the
  main carrier.
- **Head-level causal mediation**: patching all heads at layer 15 recovers a
  median R of 0.499 [0.401, 0.526]; layer 17 gives 0.212, layer 16 0.134, and
  every single head at layer 15 is near zero. The effect is distributed within
  the layer, not a single relation head.
- **Tuned lens**: readability moves earlier (L15 0.599, L16 0.612) but the
  ceiling is 0.61; the full adapter peaks at layer 23 (0.860). "Earlier
  readability" is partly a logit-lens artefact; "weak overall" is not.

## 5. What the behaviour is made of

Behaviour is task-specific: existence 0.865, attributes 0.765, behaviour 0.865,
spatial relations 0.600; external checks agree (POPE F1 0.739; TIFA spatial
coverage 0.538 vs cued 0.692; TempCompass direction 0.400/0.200 while action is
0.833/0.944).

Two components explain the spatial number.

**Text prior.** On blank images, QP pair preference is 0.333 [0.290, 0.375] and
is perfectly predicate-determined: all four left-of groups score 0.00, both
right-of groups score 1.00. Without an image, the model prefers "to the right
of".

**Visual push.** The difference between real and blank preference is +0.80 on
left groups and -0.76 on right groups for base: the image pushes the answer
leftward, regardless of the true relation. For full the push is +0.29 / -0.60.

So `preference = blank prior + leftward visual push`. Neither term requires
comparing the two objects. The same picture appears in side reporting:
horizontal answers are a constant "left" (960/960), and vertical answers follow
a "top" prior below the truth majority baseline.

## 6. Training validity

We compare four adapters on the position-controlled metrics.

| adapter | QP pair pref | RC hflip | RC vflip | specificity gap | natural AUC |
|---|---:|---:|---:|---:|---:|
| base | 0.615 [0.567, 0.656] | 0.658 [0.596, 0.713] | 0.529 [0.471, 0.592] | 0.129 [0.050, 0.208] | 0.600 |
| side-only | 0.504 [0.458, 0.550] | 0.650 [0.592, 0.708] | 0.537 [0.471, 0.604] | 0.113 [0.033, 0.192] | 0.717 |
| relation-only | 0.510 [0.465, 0.556] | 0.625 [0.562, 0.688] | 0.579 [0.521, 0.646] | 0.046 [-0.042, 0.129] | 0.777 |
| full | 0.492 [0.448, 0.537] | 0.625 [0.567, 0.688] | 0.583 [0.521, 0.646] | 0.042 [-0.042, 0.133] | 0.799 |

Natural AUC rises monotonically; QP preference falls to chance. Base's QP
interval excludes 0.5; full's includes it. The difference between full and base
specificity gaps is -0.087 [-0.196, 0.021], so we do not claim that SFT reduces
specificity; we claim only that full's gap is no longer significant.

**Consistency versus direction.** Cross-tabulating the two answers per pair:

| adapter | both_yes | both_no | correct | wrong | consistency | direction |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.223 | 0.540 | 0.135 | 0.102 | 0.237 | 0.570 |
| side-only | 0.529 | 0.102 | 0.206 | 0.163 | 0.369 | 0.559 |
| relation-only | 0.300 | 0.096 | 0.300 | 0.304 | 0.604 | 0.497 |
| full | 0.283 | 0.056 | 0.329 | 0.331 | 0.660 | 0.498 |

Consistency (the two answers differ) rises to 0.660; direction (the true
question is the one answered yes) stays at 0.498. SFT learns that the questions
are opposite, not which one is true.

**Shortcut alignment.** Spearman correlation between the margin and the
single-box score rises from 0.125 (base) to 0.366 (side-only), 0.376
(relation-only), and 0.486 (full); pair-level correlation rises from 0.022 to
0.200. The AUC gain is aligned with the shortcut.

**Where LoRA writes.** The adapters contain 96 text tensors (24 layers) and 108
vision-tower tensors (27 layers). Mean principal cosine between subspaces:
same-task different seeds 0.468 (text) / 0.256 (vision); side-only vs
relation-only 0.194 / 0.192; random subspaces 0.053 / 0.069; full vs side-only
0.651 / 0.308. SFT is not a language-only readout fix, and different objectives
take partially different routes.
## 7. Causal intervention at layer 15

Causal mediation points to layer 15 as the strongest mediator. We estimate a
direction `d = mean(h_clean - h_corrupted)` at the output of layer 15's `o_proj`
on the last prompt token, using 60 dev pairs; `corrupted` mirrors the reference
to the other side. The direction is unit norm and the injection scale is the
median per-pair norm (10.4). We inject `alpha * scale * d` into the corrupted
run, where `alpha` is pre-registered at 1.

| direction | alpha | delta corrupted margin | recovered fraction | P(clean > corrupted) |
|---|---:|---:|---:|---:|
| d | 0 | 0.000 | 0.00 | 0.658 |
| d | 1 | +0.510 | 1.91 | 0.192 |
| d | 2 | +1.059 | 3.96 | 0.096 |
| d | 4 | +2.109 | 7.89 | 0.037 |
| random | 1 | -0.088 | -0.33 | 0.817 |
| orthogonal | 1 | +0.509 | 1.90 | 0.196 |
| -d | 1 | -0.472 | -1.77 | 0.954 |

The effect is monotone in alpha, sign-specific, and absent for a random
direction. The recovered fraction above 1 is overshoot, not error: alpha=1
injects the mean difference, which is too large for many pairs. The direction is
nearly orthogonal to the reference-x axis (cosine 0.062), so this is not an
absolute-position push.

The same direction barely moves QP preference: 0.621 at alpha=0, 0.627 at 1,
0.646 at 2, against 0.623 for a random direction. Layer 17, run through the same
procedure, gives +0.247 (recovery 0.92, flip rate 0.346), weaker than layer 15
and consistent with the mediation ranking (0.499 vs 0.212). Layer 15 therefore
carries a direction that controls the reference contrast, but not one that
resolves left versus right on a single image; the relation readout is not a
single linear gate.

## 8. Input cues and inference-time calibration

**Input cues.** On the same QP set, red boxes around the two objects change
preference from 0.615 to 0.610; dual crops (target and reference side by side,
no absolute position) give 0.660 against a 0.633 random-box control. The
specific effect of presentational help is about +0.03. Localisation is not the
bottleneck.

**Blank-margin calibration.** A training-free debiasing subtracts the
image-free margin for the same question: `m' = m_image - m_blank`.

| adapter | variant | QP pref | consistency | direction |
|---|---|---:|---:|---:|
| base | raw | 0.615 [0.567, 0.656] | 0.237 | 0.570 [0.481, 0.658] |
| base | calibrated | 0.625 [0.581, 0.669] | 0.375 | 0.589 [0.518, 0.661] |
| full | raw | 0.492 [0.448, 0.537] | 0.660 | 0.498 [0.442, 0.551] |
| full | calibrated | 0.508 [0.463, 0.554] | 0.727 | 0.513 [0.459, 0.566] |

For base, removing the predicate prior reveals a weak visual direction: 0.570
to 0.589, with the interval excluding 0.5. For full, the direction stays at
chance. Calibration is a cheap partial fix for the prior, not a substitute for
training-layer repair.

## 9. Can training fix it?

The diagnosis implies a specific loss: the two questions on the same image
should be compared directly, and the blank image should carry no preference.
We train LoRA adapters on 3,600 same-image pairs built from the GQA train
relation corpus (2,954 images), with

- a Bradley-Terry pairwise loss on `margin_true - margin_opposite`, and
- a blank regulariser `lambda * (margin_true_blank - margin_opposite_blank)^2`.

A standard answer-token cross-entropy adapter on the same pairs is the control.
Both are evaluated once on the 480-example test set.

**Validation.** On 64 held-out pairs (unseen images), the pairwise adapter
reaches 0.578 at step 250, 0.750 at 500, and 1.000 at 750; the CE adapter on the
same data stays between 0.484 and 0.547 throughout. The loss, not the data
format, decides whether the comparison is learned.

**Test.** On the 480-example test set:

| adapter | QP pair pref | QP acc | QP AUC | natural AUC | RC specificity gap |
|---|---:|---:|---:|---:|---:|
| qp_pair (pairwise) | 1.000 | 0.503 | 0.508 | 0.527 | -0.033 |
| qp_ce (CE) | 0.502 | 0.690 | 0.754 | 0.768 | 0.067 |

The pairwise adapter ranks the true question above its opposite on all 480
pairs, but its mean margin difference is 14.3 log-odds: both questions are
pushed far above zero, so the absolute yes/no threshold is meaningless. QP
accuracy is 0.503 and natural AUC falls to 0.527, uniformly across halves
(same-half 0.553, diff-half 0.508). The RC horizontal and vertical mirrors both
lower the margin (-0.98 / -0.97), and the flip rate is zero because the margins
are saturated. The CE adapter is the mirror image: calibration is
preserved (QP accuracy 0.690, natural AUC 0.768) but the same-image ranking is at
chance (0.502).

The two objectives therefore optimise different things: comparison and absolute
yes/no calibration. The original SFT optimised the latter at the expense of the
former.

Adding a CE term does not fix the calibration by itself. A combo adapter
(pairwise + 0.5*CE + blank regulariser) keeps QP preference at 1.000 but still
has QP accuracy 0.511 and natural AUC 0.524, with a mean margin difference of
14.0 log-odds. CE has no upper bound for the correct class: when the label is
"yes", a larger margin always lowers the loss, so it constrains the sign but not
the scale.

An explicit margin regulariser `beta * (m_true^2 + m_opp^2)` (beta=0.05) bounds
the difference: mean delta falls from 14.0 to 2.28, and QP preference stays at
1.000. But QP accuracy is still 0.500 and natural AUC 0.496.

The reason is that the two metrics require different data, not only different
losses. QP compares two questions on one image; the natural task compares two
images for one question. Pairwise training on QP teaches the first comparison
and cannot teach the second. A `both` adapter therefore mixes natural
source/target examples (CE) with same-image pairs (pairwise + blank). It still
fails to transfer: QP preference is 1.000 but natural AUC is 0.540, and the mean
margin difference stays at 11.9 log-odds.

| adapter | QP pair pref | natural AUC | failure mode |
|---|---:|---:|---|
| pairwise | 1.000 | 0.527 | unbounded margin, calibration lost |
| CE on QP | 0.502 | 0.768 | no comparison |
| combo (+CE) | 1.000 | 0.524 | CE has no upper bound on the correct class |
| qp_cal (+margin reg) | 1.000 | 0.496 | difference bounded, absolute level still off |
| qp_both (+natural data) | 1.000 | 0.540 | pairwise term dominates, image signal suppressed |

The training result is negative but informative: comparison and cross-image
calibration compete in one adapter. Balancing the two weights, or training two
separate readouts, is the next design step; a single loss swap is not enough.


## 10. Related work

Spatial failure in VLMs is well documented. *What's "up" with VLMs?* (2023)
shows language priors dominate; BLINK (2024) frames "can see but not perceive";
SpatialEval (2024) shows text can override vision; CV-Bench and 3DSRBench
provide controlled 2D/3D splits. Our benchmark-validity result is a replication
with a sharper control: a single-box rule beats the model in every group.

Mechanistic work is closer. *Why Is Spatial Reasoning Hard?* (2025) aligns
attention to object positions; *Grounding Isn't Knowing* (2026) stages grounding
and reasoning and reports sparse mediating heads; *Dual Mechanisms* (2026)
argues the visual encoder is the main source and the LM represents relations on
object tokens. Our layer-15 result differs in form: the mediation is distributed
within the layer, and a linear direction at that layer restores the reference
contrast but not the same-image relation.

The methodological warning is *Decodable Is Not Grounded* (2026): probes and
steering can overestimate grounding, and gray-image arbitration is necessary. We
show that token-level probes can pass the gray test *more* strongly than the
real image, and add crop re-encoding as the decisive control. *Learning to
Localize* (2024) and *EmbSpatial-Bench* (2024) show that auxiliary localisation
supervision improves spatial reasoning; our result is a caution that the gain
can be absolute-position readout rather than comparison.

## 11. Limitations

- One model family for the training experiments. A same-size Qwen2-VL-2B check
  reaches 0.746/0.826 on the natural task, but its same-image QP preference is
  0.496 (blank image 0.667): the stronger model also fails the comparison. The
  natural-task advantage is therefore cross-image calibration, not comparison.
  Token budgets (81 vs 165) are not matched, and only one Qwen checkpoint was
  tested.
- The core test set has been used for several model comparisons. On the
  image-disjoint confirmation set the QP drop replicates (base 0.550
  [0.506, 0.594], full 0.463 [0.419, 0.506]), and the pairwise adapter's
  comparison transfers perfectly (1.000); natural AUC on the confirmation set is
  0.531 for base and 0.802 for full. RC cannot be run on the confirmation file
  because it stores no bounding boxes.
- Layer-15 steering is diagnostic: it needs clean/corrupted pairs to estimate
  the direction and is not deployable.
- The contrastive training experiment is small (3,600 pairs, one seed); it tests
  the direction of the fix, not a final recipe.
- The single-box rule uses ground-truth boxes, while the model must localise.
  The gap between them therefore mixes localisation and comparison; the
  input-cue experiment is the control for that mix.

## 12. Reproducibility

- Pairs: `data/derived/{spatial,semantic,finegrained}_pairs_*.jsonl`;
  confirmation pairs from `experiments/build_confirm_pairs.py`.
- QP: `experiments/build_qpairs.py` (test/dev/confirm);
  `experiments/build_qpairs_train.py` (training pairs).
- Probes and diagnostics: `probe_arbiter.py`, `crop_reencode.py`,
  `rel_decomp.py`, `tuned_lens.py`, `stage2_head_cma.py`.
- Behaviour and training tables: `single_box_rule.py`, `main_table.py`,
  `qp_consistency.py`, `shortcut_alignment.py`, `calibrate_qp.py`,
  `visual_contribution.py`, `per_group_rule.py`, `lora_profile.py`.
- Training and intervention: `sft_qp_pairwise.py`, `stage3_steering.py`.
- External checks: `pope_experiment.py`, `tifa_experiment.py`,
  `tempcompass_experiment.py`, `ssv2_experiment.py`.
- Summaries: `report/findings_cn_v2.md` (Chinese, current numbers),
  `results/stage3/*.md`.

## 13. Conclusion

The benchmark score is explained by a predicate prior, a leftward visual bias,
and absolute position, not by comparing the two objects. Standard SFT raises the
natural score while removing the relation-word preference, teaching consistency
without direction, and aligning the margin with a single-box shortcut. A
layer-15 direction restores the reference counterfactual but not the same-image
relation. The practical consequence is an evaluation triad (single-box,
same-image questions, blank image) and a training objective that compares the
two questions directly under a blank-image constraint.
