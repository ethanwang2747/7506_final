# Where Position Enters: What Spatial Yes/No Scores Measure in Two Small VLMs

*Draft v9 — 2026-12-05. Supersedes v8. All GPU numbers were re-measured on one
RTX 4090 with the pinned environment.*

## Abstract

Small vision-language models answer spatial yes/no questions well above chance,
but the score mixes comparison with cheaper cues. We audit the score with four
controls on a GQA-derived benchmark, then ask where the remaining ability comes
from and what recovers it. A rule that reads only the target box's absolute x reaches AUC
0.871, above every fine-tuned adapter (best 0.799). Position-matched same-image
question pairs put genuine comparison at 0.619 for SmolVLM2-2.2B and 0.744 for
Qwen2-VL-2B. The difference is not visual bandwidth: at matched budgets Qwen
leads by 0.062 with non-overlapping intervals, and SmolVLM2 at five times the
tokens shows no advantage. A linear probe on oracle-box visual tokens scores
0.949 on real images and 0.994 on a uniform gray image for SmolVLM2, but 0.998
and 0.487 for Qwen2-VL: the first carries an additive position code, the second
carries position only relative to content. At the decision token, with budgets
matched, Qwen keeps both the target and the reference side (0.78 / 0.75);
SmolVLM2 keeps the target and loses the reference (0.65 / 0.55). Consequently
the repairs differ. Verbalised coordinates and vision-side position modules
both fail; supervision on same-image pairs raises SmolVLM2 to 0.721. We
recommend three cheap controls for any spatial score, and argue that the
blank-image probe predicts which repair can work.

## 1. Introduction

A model that answers "Is the chair to the left of the table?" above chance is
usually taken to have spatial ability. The inference is valid only if the score
cannot be produced by a cheaper cue. Spatial yes/no data offers at least three:
the target's absolute position in the frame, the wording of the question, and a
constant visual bias.

This paper measures all three on a controlled benchmark, then follows the
residual ability into the model and back out into interventions. The result is
a three-part statement.

**The score overstates the ability.** A rule that reads only the target box's
absolute x, never the reference, reaches AUC 0.871 and accuracy 0.804, above
the best fine-tuned adapter (0.799 / 0.721). Same-image question pairs, which
are position-matched by construction, put genuine comparison at 0.619
(SmolVLM2-2.2B) and 0.744 (Qwen2-VL-2B).

**The cross-model gap is not bandwidth.** Qwen leads by 0.062 at matched token
budgets, with non-overlapping intervals. Qwen is flat above 120 tokens.
SmolVLM2 bought five times the tokens and did not exceed it.

**The gap is where position enters.** On a blank gray image the visual-token
probe *rises* to 0.994 for SmolVLM2 and *collapses* to 0.487 for Qwen2-VL.
Cropping the object, which removes the grid, puts both at chance. The two
models encode the same variable in different forms: an additive index in one,
a content-relative rotation in the other. At the decision token, with budgets
matched, Qwen keeps both operands and SmolVLM2 loses the reference.

The practical consequence is a repair rule. Vision-side position modules and
verbalised coordinates do not recover the ability (0.540, 0.554 against a base
of 0.569); supervision on same-image pairs does (0.721). For a small VLM of
this class, the lever is data, not the interface and not the prompt.

We do not claim that architecture causes the difference. We claim that the
form in which position enters predicts what a probe can tell you and which
intervention can work, and we demonstrate the prediction on one pair of models.

## 2. Controlled data and four controls

GQA's balanced yes/no questions do not provide relation counterfactuals: a "no"
question often removes the reference object, so a model can answer "no" without
comparing anything. We rebuild questions from scene graphs.

For a relation `(a, rel, b)` we keep images where `a` and `b` are unique by
name and large enough, and label the relation from the two boxes with a 2%
margin. A pair consists of two images with the same question: one where the
relation holds (source, label 1) and one where it does not (target, label 0).
Image-level splits use `sha1(image_id) % 5`. The test core is 240 pairs (480
examples) in six left/right groups; 44.4% of examples have both objects in the
same half of the image, where absolute position cannot settle the answer.

Four controls define the measurement.

- **Single-box rule.** Score the query with `0.5 - target_cx`, sign flipped for
  "to the right of". It never uses the reference.
- **Same-image question pair (QP).** Ask the original relation and its opposite
  on the same image. A position-only rule is at chance by construction.
- **Blank image.** Ask the same questions on a uniform gray image.
- **Grid arbitration.** Re-encode the image as uniform gray, as shuffled 16x16
  patches, with the target box painted gray, or as the cropped object alone.

All intervals are 95% bootstrap over pairs or images (2000 draws).

**Reproduction.** The rebuilt `spatial_pairs_test.jsonl` is byte-identical to
the original (sha256 `d8c7854c…`, 33,168 pairs), and `single_box_rule.py`
reproduces 0.871 [0.843, 0.897] / 0.804 exactly. GPU numbers differ from the
originals by at most 0.008 on pair preference, which we attribute to
floating-point ordering; every table below is measured on one machine.

## 3. What the score measures

Figure 1A. The rule reaches 0.871, base SmolVLM2 reaches 0.600, and Qwen2-VL
reaches 0.826. The rule wins in all six groups (0.766 to 0.937 against 0.523 to
0.723). On the same-half subset, where a comparison is required, the rule still
reaches 0.721 against 0.701 for the best adapter.

Two objections do not survive. The rule uses ground-truth boxes and the model
does not, so one might attribute the gap to localisation; but drawing the boxes
on the image changes the model's answer from 0.615 to 0.610, so localisation is
not the binding constraint. And the rule could be an artefact of one group; it
is not, as the per-group range shows.

Figure 1B. On same-image pairs the ordering changes shape: base SmolVLM2 0.619
[0.573, 0.662], Qwen2-VL 0.744 [0.702, 0.781], SmolVLM2 with image splitting
0.715 [0.675, 0.754]. The blank-image control is 0.500 for both models, so the
pair preference is not a wording prior.

The failure is not a general visual failure. On the same images, same-image
existence, attribute and behaviour pairs score 0.865, 0.765 and 0.865, against
0.600 for the spatial relation. The models can see the objects; what they
cannot do is use their arrangement.

The correct reading is not that the models cannot compare, but that the natural
score mixes a strong absolute-position component with a weaker comparison. The
mixture is not a property of these models alone; it is a property of benchmarks
that sample positive and negative images independently. Position matching, not
a different model, is what removes it.

![Figure 1](../results/figures/paper_fig1_validity.png)

## 4. Where position lives

### 4.1 The blank image separates two codes

A linear probe on oracle-box pooled visual tokens predicts whether the object
lies in the left half. On real images it reaches 0.949 for SmolVLM2's connector
and 0.998 for Qwen2-VL's merger (Figure 2).

Replacing the image with uniform gray changes the two in opposite directions.
SmolVLM2 *rises* to 0.994: with no content left, the probe can only be reading
the token's place in the grid. Qwen2-VL *collapses* to 0.487: with no content
left there is nothing to read, because its position lives in the rotation
applied inside attention, not in the token vector.

Shuffling 16x16 patches leaves both high (0.983, 0.991), and painting only the
target box gray leaves both high (0.976, 0.996). Cropping the object and
re-encoding it alone, which removes the grid entirely, puts both at chance
(0.519, 0.541). Content alone carries no position in either model.

The two models differ only in how position is attached, and that difference is
large enough to invert the sign of a standard control.

![Figure 2](../results/figures/paper_fig2_arbiter.png)

### 4.2 What the two interfaces do

The configs explain the pattern. SmolVLM2 uses a SigLIP-style tower at 384
pixels with patch 14, which yields 27x27 = 729 patches; a 3x3 pixel shuffle
compresses them to 81 tokens, and the language model sees only a flat sequence
with one-dimensional RoPE. Position is added to the patch embedding before the
tower, so it survives a blank image and is linearly decodable, but it reaches
the decoder only as a sequence index.

Qwen2-VL uses a 32-layer tower with no absolute position embedding and 2D RoPE
inside attention, a 2x2 merger that concatenates four patches into a 1536-d
token, and M-RoPE in the decoder with `mrope_section [16, 24, 24]`: 16 rotary
dimensions for time and 24 each for height and width, out of 64. The decoder
therefore has explicit two-dimensional coordinates to compute with, but the
tower's output carries position only relative to content.

We treat this as an interpretation, not a proof: two checkpoints cannot
separate architecture from pretraining data.

### 4.3 Budget is not the lever

Figure 3 plots same-image pair preference against visual tokens. Qwen2-VL rises
from 0.681 at 74 tokens to 0.731 at 120 and is flat afterwards (0.744 at 171,
0.738 at 234). SmolVLM2 rises from 0.619 at 81 to 0.715 at 405, five times the
tokens, and does not exceed Qwen at 120; the intervals overlap, so the honest
statement is "no advantage", not "worse".

Two consequences. First, the matched-budget comparison is the one that matters:
at 74 to 81 tokens the intervals do not overlap, so 0.062 of the gap
survives when the budget is held fixed. Second, the marginal return per token is very different: Qwen
saturates below a third of SmolVLM2's maximum budget.

![Figure 3](../results/figures/paper_fig3_budget.png)

### 4.4 What reaches the decision token

Probing the last prompt token, with visual budgets matched at 81 and 74 tokens
respectively, separates the models more sharply than their behaviour does
(Figure 4). Qwen2-VL encodes the target side at 0.780 and the reference side at
0.745. SmolVLM2 encodes the target at 0.652 and the reference at 0.547, which is
chance.

A comparison needs two operands. At the readout, SmolVLM2 has one. This is
consistent with its blank-image behaviour: the position code exists, but the
reference does not survive to the point where the answer is formed.

![Figure 4](../results/figures/paper_fig4_readout.png)

### 4.5 A content ablation that does not isolate the reference

We zeroed the image-token hidden states covering the target, the reference, or
a random region of the same size, and measured the within-pair margin gap. In
both models the target ablation moves the gap more than the reference ablation
(SmolVLM2 −0.389 against −0.236; Qwen2-VL at layer 8 −0.139 against +0.034), but
the random-region control also moves it (−0.179 for SmolVLM2), so the
reference-specific effect is small (about 0.06 and −0.02).

We report this as a consistency check rather than causal evidence: if position
is not carried by the token content, removing content cannot remove the
reference's position. A clean causal test would have to ablate the position,
not the content, and we leave it open.

## 5. What recovers the ability

### 5.1 Three repairs, only one works

Figure 5 ranks five interventions on the same 480 natural-question examples.
Base accuracy is 0.569. Prepending the two objects' coordinates as decimals
gives 0.540; prepending coarse column indices gives 0.554; swapping either
control leaves the score at chance, so the model is not using the numbers at
all. Prepending the relation in words — effectively giving the answer — gives
0.740, which shows the text pathway can carry spatial content. Supervision on
same-image pairs gives 0.721.

The ordering is the result. A model that can follow a stated relation but
cannot compare two stated positions lacks the operation, not the format.
Vision-side modules fail for the same reason from the other direction: a
positional residual adapter improves the natural score but raises its
correlation with the single-box rule from 0.127 to 0.295 and does not improve
same-image pairs (Appendix C).

![Figure 5](../results/figures/paper_fig5_recovery.png)

### 5.2 What a failure looks like

Figure 6 shows four cases chosen by rule: legible boxes, distinct groups, one
source and one target role, one easy success and one shared failure. For each
case the same image is asked the original and the flipped question. A small
separation Δ means the answer barely depends on which question is asked.

In the first two rows SmolVLM2 separates the pair by 0.24 and 0.50 while
Qwen2-VL separates it by 2.58 and 4.50. The third row is the easy case, where
both are right but Qwen is four times more decisive. The fourth row is a shared
failure. The qualitative signature matches the probes: a model that does not
compare produces a small separation, not a confident wrong answer.

![Figure 6](../results/figures/paper_fig6_cases.png)

### 5.3 The boundary is task-specific

On front/back pairs built from human scene-graph annotations (168 pairs), the
same two models score 0.661 [0.589, 0.732] and 0.899. Qwen's advantage is 0.244, twice its
left/right advantage, and token budget does not explain it: reducing Qwen from
165 to 81 tokens costs 0.024 on front/back but 0.069 on left/right. The
left/right boundary is an interface boundary; the front/back boundary is not.

## 6. A four-layer reading

The results fit a simple division of labour. A failure can sit in the input
(the variable is absent), the representation (present but unusable), the
readout (present and usable but not mapped to the output), or the operation
(present, readable, but the model cannot compute with it). Each layer has a
cheap discriminating test and a different repair.

| layer | discriminating test | repair | what does not work |
|---|---|---|---|
| input / modality | probe at chance everywhere; no readout recovers it | add the modality, raise resolution | loss changes, decoder changes |
| representation / interface | blank-image and crop arbitration; same intervention differs across models | change how it enters (coordinates, geometry tokens) | position adapters on the vision side |
| readout / mapping | decision-token probe already high; small SFT lifts it | supervision, distillation, task head | changing the encoder |
| operation | giving the value explicitly does not help | external tool, larger model, explicit reasoning | prompt engineering |

SmolVLM2 on left/right sits at the second and fourth layers; Qwen2-VL has
cleared both. On front/back both are limited by the first.

The practical form of the rule is: before spending on an intervention, run the
test that identifies the layer. In our case the tests cost two GPU-hours; the
interventions they ruled out had already cost two weeks.

## 7. Related work

Spatial failure in VLMs is well documented. *What's "up" with VLMs?* shows
language priors dominate; BLINK frames "can see but not perceive"; SpatialEval
shows text can override vision; CV-Bench and 3DSRBench provide controlled 2D/3D
splits. Our benchmark-validity result adds a precise shortcut baseline: a rule
that never looks at the reference beats every adapter in every group.

The closest work is *Why Far Looks Up*, which probes final-token hidden states
with swapped-object pairs, defines axis coherence and vertical-distance
entanglement, and introduces a synthetic tunnel benchmark. It asks how spatial
axes are organised in the representation; we ask where position enters and what
that implies for repair. The two are complementary: their entanglement index
and our blank-image inversion are both signatures of a shortcut, at different
sites.

Mechanistic work on VLMs is closer to our method. *Grounding Isn't Knowing*
stages grounding and reasoning; *Dual Mechanisms* argues the visual encoder is
the main source; *Decodable Is Not Grounded* warns that probes and steering can
overestimate grounding. We show that token-level probes can pass a gray-image
test *more* strongly than the real image, and add crop re-encoding as the
decisive control.

## 8. Limitations

- Two model families, one checkpoint each. The mechanism is consistent with the
  configs but not proven by them.
- The content ablation is not specific enough to serve as causal evidence; we
  report it as a consistency check.
- The core test set is 240 pairs in six groups and has been used for several
  comparisons. Intervals are reported, but per-group claims are underpowered.
- The single-box rule uses ground-truth boxes; the input-cue control addresses
  this but does not eliminate it.
- The SFT and Qwen natural accuracies in Figure 5 are taken from the original
  repository; the adapter was not retrained here. The QP numbers for both were
  re-measured.
- Front/back has 168 pairs and GQA's annotation is sometimes a loose foreground
  label rather than strict depth order.

## 9. Conclusion

A spatial yes/no score is a mixture. On this benchmark the mixture is dominated
by the target's absolute position, which a single-box rule captures better than
any adapter. What remains is genuine comparison, and it differs between two
models of the same size by 0.12. The difference is not how many visual tokens
they spend but where position enters: as an additive index that a probe reads
easily and the decoder cannot use, or as a rotation the decoder can compute
with. The repair follows the diagnosis: not a position module, not a
coordinate prompt, but supervision on same-image pairs.

## Appendix A. Attention and steering

On 60 dev pairs, attention from the decision token to the target region is
0.44 against 0.22 for a random region at layer 15, and the same asymmetry holds
after SFT (0.48 against 0.22). Blocking that attention at early, mid, or late
layers barely moves pair preference; blocking all layers gives 0.633 against a
random-token control of 0.700. The model looks at the objects, but attention is
descriptive here, not a causal bottleneck. A linear source-minus-target
direction injected at layer 15 restores 0.383 of the corrupted margin (base
0.510) while a random direction gives −0.128, but the same direction moves
same-image preference by at most 0.025. The direction controls the reference
contrast without resolving the relation, which is why we treat it as a
diagnostic rather than a repair.

## Appendix B. Subspace patching and tuned lens

Patching the top-1 PCA direction of the clean-minus-corrupted delta at layer 15
recovers median R 0.006 for base and 0.122 after SFT; top-16 recovers about
0.33; the full space recovers 0.499 and 0.336. The relation code is not
one-dimensional. The tuned lens reaches 0.599 at layer 15 for base (ceiling
0.612) and 0.783 for the SFT adapter (ceiling 0.80), so the readability shift
after SFT is not a raw-lens artefact.

## Appendix C. Interface patches

| intervention | natural AUC | same-image pairs | shortcut correlation |
|---|---:|---:|---:|
| base | 0.600 | 0.629 | 0.127 |
| positional adapter v1 | 0.674 | 0.654 | — |
| FiLM adapter | 0.708 | 0.677 | 0.295 |
| behaviour distillation | 0.759 | 0.694 | 0.404 |
| representation distillation (L20) | 0.584 | 0.610 | — |
| same-image SFT | 0.799 | 0.725 | — |

The base pair preference in this table is the original repository's 0.629, so
that every delta is computed against the same reference; our re-measurement on
this machine gives 0.619. Every vision-side patch improves the natural score,
and every one of them does so partly by amplifying the shortcut: the correlation with the single-box rule
rises with the gain. None reaches the same-image level of plain SFT on the
natural question. The cross-attention variant collapsed (QP 0.475), and the L20
alignment converged (cosine 0.85) without moving behaviour.

## Appendix D. External benchmarks

POPE 300 questions: accuracy 0.783, AUC 0.890, yes-rate 0.33. TIFA/COCO: cued
recall 0.753, caption coverage 0.788. TempCompass: 30 videos, yes/no 0.605
against 0.377 for a black video. Something-Something V2: 30 videos, pair
accuracy 0.667 against 0.600. These are small samples and we do not use them to
support the main claim.
