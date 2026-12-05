# Seeing Is Not Answering: What Spatial Yes/No Benchmarks Measure in a Small Vision-Language Model

*Superseded by report_v9_draft.md (2026-12-05); the numbers below were re-measured and the claim set was narrowed.*

*Draft v8 — 2026-12-02, after fixing a QP label bug. Supersedes v7.*

## Abstract

Small vision-language models can describe an image yet fail simple spatial
questions. We ask what a spatial yes/no score actually measures. Using GQA scene
graphs we build controlled same-image question pairs (QP) and reference
counterfactuals, and audit every measurement against a single-box rule and a
blank image.

Three results. (1) **Benchmark validity**: a rule that uses only the target
box's absolute x, never the reference, reaches AUC 0.871 / accuracy 0.804,
above the best LoRA adapter (0.799 / 0.721); on the same-half subset it reaches
0.721 against the adapter's 0.701. (2) **Measurement validity**: a probe on
oracle-box visual tokens reaches 0.949 on real images, 0.994 on gray images, and
0.519 on cropped objects re-encoded without coordinates; content features carry
neither position nor relation. At the decision token, coordinate R^2 is about
0.03 and the same-half XOR label is at chance. (3) **Behaviour**: the model does
compare, and SFT improves it -- same-image preference rises from 0.627 to 0.725,
natural AUC from 0.600 to 0.799, answer consistency from 0.237 to 0.660, and
direction accuracy from 0.623 to 0.804. A blank image gives 0.500: there is no
predicate prior to remove. Qwen2-VL-2B is slightly stronger on both axes (0.742
QP, 0.826 natural), so the ordering is consistent across models.

The correct reading is therefore not "the model cannot compare" but "the
benchmark admits a strong absolute-position shortcut, and the model's genuine
comparison is weaker than that shortcut". We recommend reporting a single-box
baseline, same-image question pairs (preference, consistency, direction), and a
blank-image control alongside any spatial score.

## 1. Introduction

A model that answers "Is the chair to the left of the table?" above chance is
usually taken to have spatial ability. That inference is only valid if the score
cannot be produced by cheaper cues. We audit three: the target's absolute
position, the wording of the question, and a constant visual bias.

The paper makes three moves.

1. **Measure the benchmark.** A single-box rule that ignores the reference beats
   every adapter on the natural task. Same-image question pairs and a blank image
   separate what the image contributes from what the wording contributes.
2. **Measure the representation.** Gray-image and crop re-encode arbiters decide
   whether a probe reads content or token index. A decision-token decomposition
   asks whether coordinates and the relation are linearly available.
3. **Measure the training.** Four adapters are compared on position-controlled
   metrics; QP answers are decomposed into consistency and direction; LoRA deltas
   and a layer-15 steering direction are inspected.

The result is a measurement correction: the benchmark is confounded, but the
model is not purely shortcut-driven. The contribution is the audit and the
protocol, not a new mechanism.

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
tree/building, and woman/man, all left/right. The corpus for QP training uses
2,954 GQA train images; its intersection with the 305 test images and the 444
confirmation images is empty.

Three controls define the evaluation triad.

- **Single-box rule.** Score the query with `0.5 - target_cx` (sign flipped for
  "to the right of"). It never uses the reference.
- **Same-image question pair (QP).** Ask both the original relation and its
  opposite on the same image. A position-only rule is at chance by construction.
  The original question has label 1 for source-role pairs and label 0 for
  target-role pairs; preference, consistency and direction must use that label.
- **Blank image.** Ask the same questions on a uniform gray image.

A fourth control, the **reference counterfactual (RC)**, keeps the target fixed
and mirrors only the reference horizontally; a vertical mirror is the control.

## 3. Benchmark validity

The single-box rule reaches AUC 0.871 [0.843, 0.897] and accuracy 0.804 on the
480 test examples. The best adapter (full) reaches 0.799 / 0.721. The rule also
wins on the subset where a comparison is required: same-half AUC 0.721 for the
rule against 0.701 for the adapter. When the two objects are in different halves
the rule is perfect (1.000) and the adapter is 0.866.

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
adapter's gain over base is real (0.590 to 0.701), but only reaches the level of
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

The probe reads the location of the pooled tokens, not object content.

### 4.2 Crop re-encode

Cropping the target (and reference), resizing, and encoding the crop alone
removes coordinates and patch index entirely.

| probe | input | AUC |
|---|---|---:|
| absolute side | target crop only | 0.519 |
| left-of relation | target + reference crops | 0.514 |

Both are at chance. Position exists only as token index; content features carry
neither position nor relation.

### 4.3 Decision-token decomposition

On the 480 test examples we extract the last prompt token at every layer and
fit grouped-CV linear probes (groups are images, features standardised, ridge
alpha 1000).

- Absolute coordinates: R^2 is at or below zero for most layers; the best layers
  (19-20) reach only 0.034-0.039.
- Relation label (`target_cx < ref_cx`): best AUC 0.594 at layer 20; the 95th
  percentile of a random-label null is 0.548.
- Same-half (XOR): 0.544, against a null of 0.545. A linear functional of the
  two coordinates cannot produce this label, so chance here is expected if only
  coordinates are present.
- The difference of two coordinate probes reaches 0.616; after regressing out
  the two coordinates, the relation AUC falls to 0.408.

At the decision token there is neither a strong coordinate code nor a relation
code beyond the coordinates.

### 4.4 Content, routing, and mediation

- **Token ablation** (base, 120 RC pairs): replacing target tokens lowers RC
  preference from 0.708 to 0.567; reference tokens to 0.667 at S1 and 0.608 at
  S6; background and random controls stay at 0.625-0.700.
- **Attention knockout** (60 pairs): blocking text-to-object attention at early,
  mid, or late layers barely moves preference; only blocking all layers lowers
  it to 0.633/0.650 against a random-token control of 0.700.
- **Head-level causal mediation**: patching all heads at layer 15 recovers a
  median R of 0.499 [0.401, 0.526]; layer 17 gives 0.212, layer 16 0.134, and
  every single head at layer 15 is near zero.
- **Tuned lens**: readability moves earlier (L15 0.599, L16 0.612) but the
  ceiling is 0.61; the full adapter peaks at layer 23 (0.860).

## 5. Behaviour: the model compares, and SFT improves it

| adapter | QP pair pref | natural AUC | consistency | direction |
|---|---:|---:|---:|---:|
| base | 0.627 [0.583, 0.671] | 0.600 | 0.237 | 0.623 |
| side-only | 0.675 [0.633, 0.717] | 0.717 | 0.369 | 0.757 |
| relation-only | 0.685 [0.644, 0.727] | 0.777 | 0.604 | 0.783 |
| full | 0.725 [0.685, 0.765] | 0.799 | 0.660 | 0.804 |

SFT improves natural AUC, same-image preference, consistency and direction
together. The earlier claim that SFT "learns consistency without direction" was
an artefact of the label bug.

Two controls sharpen the picture.

- **Blank image**: QP preference is 0.500 for base and for full. There is no
  predicate prior to remove. Blank-margin calibration is therefore unnecessary
  and slightly harmful (base 0.627 to 0.588; full 0.725 to 0.717).
- **Visual contribution** (real minus blank, per group): base +0.125 on left
  groups and +0.131 on right groups; full +0.225 and +0.225. The image helps
  equally on both sides; it is not a "leftward push".

On the image-disjoint confirmation set the ordering replicates: base 0.619
[0.573, 0.662], full 0.733 [0.694, 0.771].

### 5.1 What SFT changes mechanistically

We extracted the same 24-layer last-token features for the full adapter and
repeated the probes, knockout and mediation analyses.

| layer | base relation AUC | full relation AUC | base R^2 (target cx) | full R^2 |
|---:|---:|---:|---:|---:|
| 12 | 0.468 | 0.666 | -0.08 | 0.18 |
| 15 | 0.555 | 0.750 | -0.03 | 0.31 |
| 19 | 0.591 | 0.754 | 0.04 | 0.31 |
| 20 | 0.594 | 0.754 | 0.03 | 0.31 |

- SFT makes the relation linearly readable from layer 12 onward (0.468 to
  0.666) and installs a coordinate code (target-cx R^2 from about 0.03 to 0.31).
  The same-half XOR label rises from 0.544 to 0.652; after residualising out the
  two coordinates, the relation AUC rises from 0.408 to 0.511.
- Linear CKA between base and full is 0.74-0.93 for layers 1-17 and drops to
  0.42-0.49 for layers 19-23: the representational change is concentrated in the
  last few layers.
- Tuned lens confirms the readability shift: base reaches 0.599 at L15 and 0.612
  at L16 (ceiling 0.61); SFT reaches 0.783 at L15, 0.795 at L16 and 0.799 at
  L18 (ceiling 0.80). The earlier readability is not a raw-lens artefact.
- Attention knockout after SFT is still non-specific: blocking all layers'
  text-to-target attention gives preference 0.567 against a random-token control
  of 0.617.
- Causal mediation weakens: patching all heads at layer 15 gives median R 0.336
  (base 0.499); layer 17 gives 0.197 (base 0.212). Steering at layer 15 still
  works but is weaker: alpha=1 restores +0.383 corrupted margin (base +0.510),
  against -0.128 for a random direction.
- Attention mass from the decision token is object-specific at L15/L18 (base
  0.439 target / 0.301 reference / 0.215 random; SFT 0.479 / 0.196 / 0.223), yet
  knockout at those layers is no more harmful than random. The model looks at
  the objects, but the route is redundant: attention is descriptive here, not a
  causal bottleneck.
- Subspace patching at layer 15 shows the relation code is not one-dimensional.
  Patching the top-1 PCA direction of the clean-minus-corrupted delta recovers
  median R 0.006 (base) / 0.122 (SFT); top-4 to top-16 recover about 0.33 (base)
  and 0.25-0.30 (SFT); the full space recovers 0.499 (base) and 0.336 (SFT).
  A single steering direction is therefore only a partial handle, and the
  mediation weakens after SFT.

The improvement is therefore representational and readout-side, not a stronger
attention route or a single mediating layer.

### 5.2 Front/back: a cleaner scene-understanding probe

GQA val contains 2,596 "in front of" and 2,614 "behind" human annotations. We
build same-image QP from them: for an annotated "a in front of b", ask
"Is the a in front of the b?" (label 1) and "Is the a behind the b?" (label 0).
The labels come from human scene graphs, not from a box-coordinate rule.

A 2D proxy (target cy, area, bottom edge, logistic combination) reaches pair
preference 0.667 / AUC 0.737 on the evaluation subset (168 pairs).

| scorer | pair preference | AUC |
|---|---:|---:|
| 2D proxy | 0.667 | 0.737 |
| base | 0.661 | 0.576 |
| full | 0.792 | 0.675 |
| Qwen2-VL-2B | 0.899 | — |

Base sits at the 2D-proxy level; SFT and Qwen exceed it. Qwen's direction
accuracy is 0.953 and its blank-image preference is 0.506, so this is not a
language prior. Front/back therefore separates models more sharply than
left/right (0.661 to 0.899 vs 0.627 to 0.742) and is less explained by simple
layout. The caveat is scale: 168 pairs, and GQA's "in front of" is sometimes a
loose foreground label rather than strict 3D depth.

### 5.3 A first positional adapter mostly amplifies the shortcut

We trained a zero-initialised positional token adapter (PTA) on the frozen base:
each visual token gets a residual MLP of Fourier (x, y, depth) features, trained
with masked position regression, relative-position classification, a small QP
term and natural-question replay.

| task | base | PTA v1 | delta |
|---|---:|---:|---:|
| left/right QP | 0.629 | 0.654 | +0.025 |
| above/below QP | 0.579 | 0.583 | +0.004 |
| front/back QP | 0.649 | 0.631 | -0.018 |
| natural AUC | 0.600 | 0.674 | +0.074 |

The gain concentrates on the natural task, where absolute position is a strong
legal cue, and nearly vanishes on QP, where position is held fixed. A 2D-only
variant with a stronger QP weight reaches QP 0.667 and vertical 0.615 (base
0.629 / 0.579), but front/back falls to 0.583 (base 0.649). Its correlation with
the single-box rule rises from 0.127 to 0.258, while the pair-level correlation
stays negative (-0.047). The adapter therefore amplifies the absolute-position
shortcut rather than the comparison. This is a useful warning for plug-in
modules: a position-aware adapter must be evaluated on position-controlled
pairs, not only on the natural score. A general fix likely needs coordinate
tokens with explicit attention, separate depth supervision, and a regression
battery as a gate.

We tested that redesign: 81 coordinate tokens as a side memory, cross-attention
at layers 12/15/18, a separate depth-ranking head, and two-stage training. The
first run was a no-op because gate and output projection were both zero
(deadlock); with gate=1 the adapter collapsed the model (QP 0.475, consistency
0.048, natural AUC 0.537).

A FiLM variant (`h * (1 + tanh(s)) + b`, zero-initialised but non-deadlocking)
is the best plug-in so far: QP 0.629 to 0.677, direction 0.633 to 0.758,
consistency 0.227 to 0.508, natural AUC 0.600 to 0.708. But its correlation with
the single-box rule rises from 0.127 to 0.295, so the natural gain is again
mostly the absolute-position shortcut, and front/back falls from 0.694 to 0.671.
The depth-ranking head never learns (loss about 1.08), suggesting GQA's
"in front of" annotations do not match monocular depth order.

Lightweight plug-in modules are therefore not a free lunch: additive residuals
amplify the shortcut, cross-attention destabilises the model, and FiLM improves
2D comparison but not front/back or general calibration. A robust general
position enhancement needs a better injection scheme, supervision that matches
the depth annotation, and a regression gate, not a 1%-parameter bolt-on.

**Cross-model behaviour distillation.** We used Qwen2-VL-2B margins as a teacher
on 1,500 QP pairs and 1,500 natural examples, and trained a LoRA student with
MSE plus natural CE replay. The student reaches QP 0.694 (base 0.629), front/back
0.717 (base 0.694) and natural AUC 0.759 (base 0.600), but vertical falls to
0.565 (base 0.579) because the teacher set contained only left/right. Its
correlation with the single-box rule rises to 0.404, so much of the natural gain
is still the shortcut. Behaviour distillation is therefore the first cross-model
signal that transfers, but it is not a clean general win and does not beat our
own full SFT (QP 0.725, natural 0.799).

Balancing the teacher set (1,200 left/right, 600 above/below, 800 front/back)
does not fix vertical: the student reaches 0.546 (base 0.579), while Qwen itself
scores 0.671 on vertical QP. Matching the vertical groups to the evaluation
distribution (building above/below pole/sign/tree/window) raises front/back to
0.743 but leaves vertical at 0.558, still below base. The vertical signal is
therefore hard to transfer through behaviour distillation even with a matched
teacher; different teacher mixes also trade off QP against front/back, so no
single configuration is best on all axes.

A layer probe on Qwen shows where the signal lives: L15 AUC 0.678, L20 0.755,
final margin 0.811. The comparison signal strengthens with depth, so L20 is a
better representation-distillation target than L15.

The regression gate (POPE/TIFA) was not run because the balanced student's
vertical score fell below base; this follows the pre-registered gate.

**L20 representation distillation.** We added a zero-initialised residual
adapter at SmolVLM's L20 and a linear projection to Qwen's 1536-d L20 state,
trained with cosine alignment plus 0.3x natural CE. Alignment converged (cosine
about 0.85), but CE stayed near 1.5 and behaviour did not improve: QP 0.610
(base 0.629), vertical 0.535 (0.579), front/back 0.694 (0.694), natural 0.584
(0.600). Matching the teacher's representation is not sufficient; the readout
must be preserved.

Across all distillation variants, behaviour distillation is the only one that
transfers (QP 0.694, front/back 0.743 with a matched teacher), while vertical
never beats base and L20 alignment gives no behavioural gain.

![Case study](../results/figures/case_study_selected.png)

Four of the eight cases in `results/figures/case_study_gallery.png`, laid out as
image+question, base L15 attention, SFT L15 attention, and signed margin (blue
box: target; orange box: reference). The first two rows are base-wrong /
SFT-right: base attention is diffuse and the margin is negative (-1.63, -1.13),
while SFT concentrates on the two objects and flips the margin to +4.24 / +2.34.
The third row is a regression: base is accidentally right (+0.50) but SFT drives
the margin to -3.00, so the supervision also pushes a positional shortcut. The
last row is front/back: base -1.49, SFT -0.12, Qwen +3.84; 2D supervision does
not recover depth order. Attention is L15, last prompt token, head-averaged 9x9
patches - illustrative, not causal.

## 6. Training: the data format matters more than the loss

Two adapters are trained on 3,600 same-image pairs (6 groups x 600, 2,954
images) and evaluated once on the test set.

| adapter | QP pair pref | QP acc | QP AUC | natural AUC | mean margin delta |
|---|---:|---:|---:|---:|---:|
| CE on QP | 0.704 | 0.690 | 0.754 | 0.768 | 1.93 |
| label-aware pairwise | 0.692 | 0.619 | 0.676 | 0.694 | 0.89 |
| full (natural CE) | 0.725 | 0.701 | 0.771 | 0.799 | — |

Both objectives learn the comparison; neither beats the natural-data adapter.
The pairwise objective gives smaller, better-calibrated margins (0.89 vs 1.93)
but a slightly lower preference. The data format -- same-image pairs with opposite
questions -- is what matters.

**A cautionary note.** Our first pairwise implementation omitted the label sign:
it always pushed the original wording above the flipped wording. On source-role
pairs (label 1) that is correct, on target-role pairs (label 0) it is wrong.
The adapter learned the wording order, and an evaluation that also ignored the
target-role label reported a perfect 1.000. Fixing both the loss and the metric
turned the result into 0.692. Label handling in paired evaluations is easy to
get wrong and should be checked explicitly.

## 7. Causal intervention at layer 15

Causal mediation points to layer 15. We estimate a direction
`d = mean(h_clean - h_corrupted)` at the output of layer 15's `o_proj` on the
last prompt token, using 60 dev pairs; `corrupted` mirrors the reference to the
other side. The direction is unit norm and the injection scale is the median
per-pair norm (10.4).

| direction | alpha | delta corrupted margin | recovered fraction | P(clean > corrupted) |
|---|---:|---:|---:|---:|
| d | 0 | 0.000 | 0.00 | 0.658 |
| d | 1 | +0.510 | 1.91 | 0.192 |
| d | 2 | +1.059 | 3.96 | 0.096 |
| d | 4 | +2.109 | 7.89 | 0.037 |
| random | 1 | -0.088 | -0.33 | 0.817 |
| -d | 1 | -0.472 | -1.77 | 0.954 |

The effect is monotone in alpha, sign-specific, and absent for a random
direction. The direction is nearly orthogonal to the reference-x axis
(cosine 0.062). The same direction barely moves QP preference: 0.621 at
alpha=0, 0.627 at 1, 0.646 at 2, against 0.623 for a random direction. Layer 17
gives +0.247 (recovery 0.92), weaker than layer 15 and consistent with the
mediation ranking. Layer 15 carries a direction that controls the reference
contrast, but not one that resolves left versus right.

## 8. Cross-model

| model | natural AUC | QP pair pref | direction | blank QP |
|---|---:|---:|---:|---:|
| SmolVLM2-2.2B full | 0.799 | 0.725 | 0.804 | 0.500 |
| Qwen2-VL-2B | 0.826 | 0.742 | 0.811 | 0.500 |

Qwen is slightly stronger on both axes and has no blank prior. The ordering is
consistent: better natural calibration goes with better same-image comparison.
Token budgets (81 vs 165) are not matched, and only one Qwen checkpoint was
tested.

## 8.5 Root cause: interface, signal, data

The evidence points to three layers, in order of strength.

![Token budget](../results/figures/token_budget.png)

**Interface.** Position exists only as token index: crop re-encoding is at
chance (0.519) while the gray-image probe is 0.994. The base decision token has
almost no coordinate code (target-cx R^2 about 0.03). Changing the token budget
changes the behaviour directly: SmolVLM with image splitting rises from 0.627 to
0.715, while SFT rises to 0.725 and adding splitting on top gives no further
gain. Qwen at ~165 tokens scores 0.742; reduced to ~81 tokens it drops to 0.673.
The interface is the main bottleneck for left/right comparison.

**Training signal.** SFT installs a coordinate code (R^2 0.03 to 0.31) and a
relation code (probe 0.594 to 0.754). A relation probe trained on base transfers
to SFT at layer 15 with AUC 0.705, higher than base's own 0.561: SFT amplifies a
weak existing direction rather than inventing a new one. Because SFT and
splitting are substitutable, they relieve the same bottleneck: the amount of
position information that reaches the decision token.

**Data and evaluation.** The single-box rule still beats the model (0.871 vs
0.799), and base sits at the 2D-proxy level on front/back (0.661 vs 0.667).
The left/right benchmark contains a large absolute-position component; the
front/back benchmark is cleaner but depends more on scene understanding.

For Qwen, the explanation is not single-factor. On left/right, token budget
accounts for part of the advantage (0.742 to 0.673 at 81 tokens) and pretraining
for the rest (still above base's 0.627). On front/back, reducing tokens costs
little (0.899 to 0.875), so its advantage there is pretraining, architecture or
scene understanding, not token count. Its blank-image preference is 0.500, so it
is not a language prior.

In one sentence: the language model can reason, but the vision-language
interface does not deliver precise enough position information to the decision
token; SFT and more visual tokens each relieve part of this and saturate around
0.72; Qwen's edge is partly token budget (left/right) and partly pretraining
(front/back).

## 9. Related work

Spatial failure in VLMs is well documented. *What's "up" with VLMs?* (2023)
shows language priors dominate; BLINK (2024) frames "can see but not perceive";
SpatialEval (2024) shows text can override vision; CV-Bench and 3DSRBench
provide controlled 2D/3D splits. Our benchmark-validity result adds a precise
shortcut baseline: a single-box rule beats the model in every group.

Mechanistic work is closer. *Why Is Spatial Reasoning Hard?* (2025) aligns
attention to object positions; *Grounding Isn't Knowing* (2026) stages grounding
and reasoning and reports sparse mediating heads; *Dual Mechanisms* (2026)
argues the visual encoder is the main source. Our layer-15 result differs in
form: the mediation is distributed within the layer, and a linear direction at
that layer restores the reference contrast but not the same-image relation.

The methodological warning is *Decodable Is Not Grounded* (2026): probes and
steering can overestimate grounding. We show that token-level probes can pass a
gray-image test *more* strongly than the real image, and add crop re-encoding as
the decisive control.

## 10. Limitations

- One model family for the training experiments; Qwen is a single-checkpoint
  comparison with unmatched token budgets.
- The core test set has been used for several model comparisons. The QP ordering
  replicates on an image-disjoint confirmation set, but RC cannot be run there
  because the confirmation file stores no bounding boxes.
- Layer-15 steering is diagnostic: it needs clean/corrupted pairs to estimate
  the direction and is not deployable.
- The training adapters are small (3,600 pairs, one seed). The conclusion is
  about the direction of the effect, not a final recipe.
- The single-box rule uses ground-truth boxes, while the model must localise;
  the input-cue experiment (boxes 0.610 vs 0.615; dual crop 0.660 vs random-box
  0.633) is the control for that mix.
- Path patching and a full QK/OV circuit decomposition are not performed.
  Head-level causal mediation, subspace patching and attention mass triangulate
  the same question; a full circuit analysis is left as future work.
- The token-budget manipulation is coarse: image splitting multiplies tokens by
  about five, and the Qwen reduction uses 252^2 pixels (about 81 tokens). Exact
  token counts vary with aspect ratio.

## 11. Reproducibility

- Pairs: `data/derived/{spatial,semantic,finegrained}_pairs_*.jsonl`;
  confirmation from `experiments/build_confirm_pairs.py`.
- QP: `build_qpairs.py` (test/dev/confirm); `build_qpairs_train.py` (training).
- Probes and diagnostics: `probe_arbiter.py`, `crop_reencode.py`,
  `rel_decomp.py`, `tuned_lens.py`, `stage2_head_cma.py`.
- Behaviour and training tables: `single_box_rule.py`, `main_table.py`,
  `qp_consistency.py`, `shortcut_alignment.py`, `calibrate_qp.py`,
  `visual_contribution.py`, `per_group_rule.py`, `lora_profile.py`.
- Training and intervention: `sft_qp_pairwise.py`, `stage3_steering.py`.
- External checks: `pope_experiment.py`, `tifa_experiment.py`,
  `tempcompass_experiment.py`, `ssv2_experiment.py`.
- Chinese report with the same numbers: `report/findings_cn_v3.md`.

## 12. Conclusion

The benchmark score is a mixture: an absolute-position shortcut that a
single-box rule captures better than the model (0.871 vs 0.799), plus a real but
weaker comparison ability (QP 0.627 for base, 0.725 after SFT). The visual side
probe that once looked like a 0.95 representation is token-index leakage; when
coordinates are removed, content is at chance. SFT improves both natural
calibration and same-image comparison, and there is no predicate prior to
remove. Layer 15 mediates the reference contrast but not the left/right
decision. The practical consequence is an evaluation triad -- single-box
baseline, same-image questions, blank image -- and explicit label handling in
paired metrics.
