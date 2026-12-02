# 方案 v2：关系不是编码，而是一次没有发生的减法

> 2026-11-19。基于五份独立方案（文献定位、表征诊断、因果干预、跨模型/权重、审稿人视角）合并。
> 目标：**可解释性结果 + 略带新颖**，在 2026-12-10 前形成一条自洽的「测量 → 表征 → 干预 → 自检」链。
>
> **2026-12-02 完成（含一次重要修正）**：P0–P4 全部跑完。
>
> **QP 标签 bug**：早先脚本假设原问句标签恒为 1；target-role 的原问句标签是 0。
> 修正后：base QP 0.627、side-only 0.675、relation-only 0.685、full **0.725**、
> Qwen2-VL-2B **0.742**；空白图 QP = 0.500（无谓词先验）。旧版“full 掉到 0.492”
> 与“Qwen 也不过 QP”都是 bug 的产物。
>
> **最终图景**：单框规则 0.871 > full 0.799，基准有强绝对位置捷径；但模型确实会比较
> （0.627 → 0.725），SFT 同时提升自然 AUC、QP、一致性和方向。训练上，同图数据格式是
> 关键，CE 已足够（0.704）；label-aware pairwise 0.692、margin 更校准。
>
> **机制**：视觉侧别是 token index 泄漏（灰图 0.994、裁剪 0.519）；决策 token 坐标
> R²≈0.03；L15 steering 恢复 RC（+0.51）但 QP 只 +0.025。
>
> 报告：`report/findings_cn_v3.md`（中文）、`report/report_v8_draft.md`（英文）。

---

## 0. 一句话

在 SmolVLM2 中，空间 yes/no 的线性可读信号可以由**两个绝对位置码**完全解释；关系标签本身是这两个码的线性函数，所以"能解码关系"不构成"存在关系编码"的证据。真正需要非线性组合的标签（同半区，XOR）在线性读出下不可解码。SFT 提升的是绝对位置读出，不是关系编码。

---

## 1. 三条主张与各自的 falsifier

| # | 主张 | 支持证据（已有/待做） | 什么结果会推翻它 |
|---|---|---|---|
| A | 自然题分数主要由目标绝对位置解释 | 单框规则 0.871 > full 0.799；same-half 0.721 vs 0.701 | 模型 + 真值框高亮后仍显著低于单框规则 → 说明差距在定位，不在比较 |
| B | 关系不是线性编码，而是两个绝对码之差 | 分解 probe + 残差化 + XOR 检验 + 裁剪重编码 | 残差化后关系 AUC 仍 >0.6，或 same_half 线性可解码 >0.6 → 存在独立关系码 |
| C | SFT 改的是绝对读出，不是关系 | QP/RC 主表；LoRA ΔW 剖面（文本+视觉塔） | QP 上 full 显著优于 base，且 ΔW 命中诊断层 → SFT 确实修了关系 |

**不再主张**（已撤回或证据不足）：
- "视觉 0.95 / 决策 0.65"——灰图仲裁证伪。
- "SFT 降低了水平特异性"——gap 差 −0.087 [−0.196, 0.021]，跨 0。
- "model-specific"——降级为 family/training-specific。
- "没有关系 head"——只能说"60 对下单 head 无可检测效应，层 vs head 解离"。

---

## 2. 关键识别问题：为什么"能解码关系"不等于"有关系编码"

设目标、参照的绝对横坐标为 $x_t, x_r$。

- 关系标签 $y = \mathbb{1}[x_t < x_r] = \mathbb{1}[\Delta < 0]$，其中 $\Delta = x_t - x_r$ 是 $(x_t, x_r)$ 的**线性函数**。
- 因此，任何线性编码了 $x_t$ 和 $x_r$ 的表征，都**自动**线性编码了 $y$。用 $y$ 做 probe，AUC 高不能证明存在关系码。
- 同半区标签 $s = \mathbb{1}[(x_t<0.5) \Leftrightarrow (x_r<0.5)]$ 是 $(x_t,x_r)$ 的 **XOR**，不是线性函数；线性读出上限约 0.50。

所以识别策略是两条互补的检验：

1. **必要性检验**：把 $x_t, x_r$ 的线性子空间从特征中回归掉，再看 $y$ 是否还 >0.5。存活 → 存在超出两个绝对码的信息。
2. **充分性检验**：$s$（XOR）是否能线性解码。能 → 存在非线性关系组合；不能 → 与"只有两个绝对码"一致。

只有两条都过，才能说"模型内部有关系编码"。这是本方案的方法学核心，也是对 Dual Mechanisms (2026) / Decodable Is Not Grounded (2026) 的可检验补充。

---

## 3. 实验清单

### P0 — 测量与基线（第 1–3 天）

| ID | 实验 | 做法 | 输出 | 成本 |
|---|---|---|---|---|
| P0.1 | 主表固化 | base / side-only / relation-only / full × {QP pref, RC hflip, RC vflip, gap, 自然 AUC}；配对 bootstrap 2000 + Holm | `results/stage3/main_table.json` | 4×1h |
| P0.2 | 单框规则独立脚本 | 从 `spatial_pairs_test.jsonl` + `val_sceneGraphs.json` 复算总体/same-half/diff-half | `results/diagnostics/single_box_rule.json` | 零 GPU |
| P0.3 | 输入线索 | 原图 / 红框标目标+参照 / 双 crop 拼板 / 目标贴空白画布已知位；对照：随机框、打乱面板 | `results/stage3/input_cue.json` | ~3.4k 前向，15 min |
| P0.4 | Qwen 灵敏性对照 | Qwen2-VL-2B 跑 QP + RC（复用 `probe_other_vlm.py` 的加载与 margin 逻辑） | `results/other_vlm/qwen2vl_2b_qpairs.json`、`..._rc.json` | 1 天 |
| P0.5 | cross-group 去污 | 重训 side-only，排除 chair/table/tree/building 相关物体；或删除"generalizes"措辞 | `results/sft/eval_relation_crossgroup_clean.json` | 14 min |

**P0 的判据**：
- P0.3 高亮后 QP 仍 ≈0.5 → 瓶颈不在定位，在比较/读出；高亮后 QP 显著上升 → 定位是主因。
- P0.4 Qwen 的 QP 也 ≈0.5 → 问题在基准本身，不在 SmolVLM；Qwen QP 明显高 → 模型差异真实存在。

### P1 — 表征分解（第 4–6 天，大部分零 GPU）

| ID | 实验 | 做法 | 输出 | 成本 |
|---|---|---|---|---|
| P1.1 | 四目标分解 | 在 `all_layers_*.pt`（last token，24 层）与 `side_features_*_core.pt`（S1/S6/S12）上分别解码 $x_t$、$x_r$、$\Delta$、$s$；4×4 交叉预测矩阵；image-grouped CV；20 次随机标签对照 | `results/stage3/rel_decomp.json` | 零 GPU |
| P1.2 | 位置残差化 | 回归掉 $x_t,x_r$ 的线性子空间后重测 $y$ 与 $s$；按 $x_t$ 十分位分层 | `results/stage3/residual_probe.json` | 零 GPU |
| P1.3 | 裁剪重编码仲裁 | 把目标/参照框裁出、缩放到固定尺寸重新编码（无坐标、无 patch index）；重跑侧别 probe | `results/stage3/crop_reencode.json` | ~2 GPU·h |
| P1.4 | 行为对齐 | $\hat\Delta$ 与 margin 的相关；risk-coverage；错题上 $\hat\Delta$ 是否仍正确 | `results/stage3/behavior_align.json` | 零 GPU |
| P1.5 | 匹配正控制 | 同一特征、同一 CV：单物体绝对侧 AUC（应 0.8+）vs 双物体关系 AUC（预期 ~0.5） | 并入 P1.1 | 零 GPU |

**注意**：
- 视觉池化特征必须加 **cell index 协变量**，否则重演灰图 0.99 的索引泄漏；last-token 特征无此问题，作为决策侧主张的主特征。
- 现有 `results/e4/stage_probe.json` 里"S1 残差化后仍 0.725"需要复核，可能是索引泄漏，暂不作为证据。

### P2 — 干预（第 7–9 天）

| ID | 实验 | 做法 | 输出 | 成本 |
|---|---|---|---|---|
| P2.1 | L15 steering | 注入点 `layers[15].self_attn.o_proj` 输出，仅 last prompt token；$d$ = dev 60 对 mean($h_{clean}-h_{corr}$)，L2 归一，尺度 = median‖Δh‖；α ∈ {0.5,1,2,4}，α=1 预注册为主 | `results/stage3/steering_rc.json`、`steering_qp.json` | ~9k 前向，2 h |
| P2.2 | 对照 | 随机方向（同范数，3 seed）、正交化方向（去掉参照绝对 x 轴）、反号、L17 同法 | 同上 | 含在 P2.1 |
| P2.3 | 备选/补充 | P0.3 的高亮条件作为可部署干预，在 RC 上再评一次 | `results/stage3/input_cue_rc.json` | 15 min |

**决策矩阵**：

| 结果 | 结论 | 措辞 |
|---|---|---|
| ΔRC ≥ +0.08，ΔQP ≈ 0，对照 ≈ 0 | L15 是参照敏感度的充分载体，但不是关系读出瓶颈 | "补 L15 方向恢复反事实效应，同图 QP 不动：瓶颈在 L15 之后的绑定/读出" |
| ΔRC ≥ +0.08 且 ΔQP ≥ +0.05 | 关系信息在 L15 可读 | "0.61 是读出限制，不是表征限制" |
| ΔRC CI 含 0，对照也 0 | 必要性成立、充分性不成立 | "L15 参照信息是分布式、pair-specific、非单一线性方向" |
| 正交方向有效而原始方向无效，或 cos(d, 位置轴) > 0.95 | 方向主要是绝对位置 | "L15 编码参照坐标，不是左右关系" |
| 随机方向 ≈ 原始方向 | 指标对任意扰动敏感，不稳健 | 先修指标再解释 |

### P3 — 权重与训练（第 10–12 天）

| ID | 实验 | 做法 | 输出 | 成本 |
|---|---|---|---|---|
| P3.1 | LoRA ΔW 剖面 | 逐模块 $\|\Delta W\|_F$、相对更新量、有效秩；文本 24 层 + **视觉塔 27 层**分段画；side-only / relation-only / full 叠画；与 CMA R 曲线 Spearman（±2 层容差）；side-only vs 另一种子作"同路"上限 | `results/stage3/lora_profile.json` + 图 | 零 GPU，1 天 |
| P3.2 | QP 训练 → RC 迁移 | 在位置受控的 QP 上训 LoRA，在 held-out RC 上评；same-half 必报 | `results/stage3/qp_adapter_eval.json` | 2–3 h |
| P3.3 | 跨家族层 probe（可选） | Qwen2-VL-2B 的层级别关系增益 + same-half/diff-half 分解 | `results/other_vlm/qwen2vl_2b_layers.json` | 半天 |

**P3 的定位**：P3.1 是**自检**，不是头条。如果 ΔW 主要落在视觉塔与浅层，"SFT 在 L15 修读出"就不成立——这正是报告需要的诚实性。P3.2 回答"比较能不能被教"，是本方案唯一的新训练线。

### P4 — 确认与写作（第 13–18 天）

- 新确认集（`spatial_pairs_confirm.jsonl`，图像级隔离）只跑一次：base / full / 最佳干预。
- 三份文稿统一数字：`report/findings_cn_v2.md`、`report/report_v6_draft.md`、`results/*_summary.md`。
- 主表按"成分 × 必要性/充分性/特异性 + 效应量/CI + 可部署性"排版。
- README 修 `PYTHONPATH` 与依赖说明。

---

## 4. 与文献的差异（新颖性定位）

| 文献 | 他们做了什么 | 我们做什么不同 |
|---|---|---|
| Decodable Is Not Grounded (2026) | 灰图仲裁行为与池化表征；结论"水平 grounded" | 我们证明 **token 级 probe 的灰图仲裁本身会失效**（灰图 0.994 > 原图 0.949），并给出裁剪重编码作为修正 |
| Dual Mechanisms (2026) | object token 上读出关系 | 我们给出识别论证：关系标签是绝对坐标的线性函数，**读出关系 ≠ 有关系码**；XOR 检验是判别性的 |
| Grounding Isn't Knowing (2026) | 分阶段 + 稀疏 head | 我们在 SmolVLM2 上得到 **layer-vs-head 解离**（L15 中介、单 head 无效），并明确报告功效限制 |
| Learning to Localize / EmbSpatial | 辅助定位监督提升空间推理 | 我们区分"绝对读出提升"与"关系编码提升"，并给出位置受控指标 |
| LoRA 机制分析（2026） | 层稀疏性、权重统计选层 | 我们把**因果诊断层**与 **ΔW 落点**对齐，并发现 LoRA 同时改视觉塔 |

**一句话差异**：别人问"关系能不能被读出"，我们问"读出的到底是关系，还是两个绝对坐标"。

---

## 5. 时间表（2026-11-19 → 12-10）

| 日期 | 任务 |
|---|---|
| 11-19 ~ 11-21 | P0：主表、单框脚本、输入线索、Qwen QP/RC、cross-group 去污 |
| 11-22 ~ 11-24 | P1：分解 probe、残差化、裁剪重编码、行为对齐 |
| 11-25 ~ 11-27 | P2：L15 steering + 对照 + 决策矩阵 |
| 11-28 ~ 11-30 | P3：LoRA 剖面、QP 迁移（可选）、Qwen 层 probe（可选） |
| 12-01 ~ 12-04 | P4：确认集、三稿统一、主表排版 |
| 12-05 ~ 12-09 | 缓冲：补 CI、修图、写 limitation |
| 12-10 | 提交 |

---

## 6. 风险与止损

| 风险 | 概率 | 止损 |
|---|---|---|
| P1 残差化后关系仍强 | 中 | 这是好消息：改写成"存在独立关系码，但未被路由"，P2 更重要 |
| P2 steering 全无效 | 中 | 并列报告 necessity 与 sufficiency，用 cos 诊断"分布式/非线性"；P0.3 作为正向对照 |
| 8GB OOM | 低 | batch=1、条件间 `empty_cache()`、Qwen 用 4bit |
| QP 训练不收敛 | 中 | 只报"未收敛/无迁移"，不硬调 |
| 时间不够 | 中 | P3.2/P3.3 可砍；P0+P1+P2 已构成完整故事 |

---

## 7. 报告结构

1. **Introduction**：从"看得见却答不对"到"读出的可能不是关系"。
2. **Benchmark validity**：单框规则、same-half/diff-half、输入线索。
3. **Identification**：为什么关系标签不能证明关系码；XOR 与残差化。
4. **Representation**：分解 probe、裁剪重编码、层与 token 位置。
5. **Causality**：token ablation、knockout、L15 CMA、steering。
6. **What SFT learned**：QP/RC 主表、LoRA ΔW 剖面。
7. **Boundaries**：跨模型、功效限制、不能说明什么。
8. **Conclusion**：关系不是编码，而是一次没有发生的减法；可操作结论是位置受控评测 + 诊断引导干预。

---

## 8. 立刻要做的三件事

1. `experiments/main_table.py`：把 base/side/relation/full 四行补齐（P0.1）。
2. `experiments/single_box_rule.py`：让 0.871 可复现（P0.2）。
3. 修 `report/findings_cn_v2.md` 的 gap 措辞：改为"full 的特异性不再显著，且与 base 的差异不显著"。
