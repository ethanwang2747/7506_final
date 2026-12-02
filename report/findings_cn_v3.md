# 修正版 v3：标签 bug 修复后的最终结论

> 2026-12-02。本文取代 `findings_cn_v2.md`。v2 中所有 QP 相关结论因一个标签 bug 作废，详见 §0。

---

## 0. 修正说明：QP 的 target-role 标签

QP 的构造是：同一张图，问原问句（tag=`true`）和反问句（tag=`opp`）。但 **target-role 的原问句标签是 0**，不是 1。旧脚本假设 `true` 恒为 1，导致：

- target-role 的一半 pair 被判反；
- 所有 adapter 的 QP pair preference 都错；
- “full 把 QP 压到随机”“pairwise 拿到 1.000”“Qwen 也不过 QP”都是这个 bug 的产物。

修正后（只改标签处理，不重训模型）：

| adapter | 旧 QP pref | **修正 QP pref** | 自然 AUC |
|---|---:|---:|---:|
| base | 0.615 | **0.627 [0.583, 0.671]** | 0.600 |
| side-only | 0.504 | **0.675 [0.633, 0.717]** | 0.717 |
| relation-only | 0.510 | **0.685 [0.644, 0.727]** | 0.777 |
| full | 0.492 | **0.725 [0.685, 0.765]** | 0.799 |
| Qwen2-VL-2B | 0.496 | **0.742** | 0.826 |

结论方向反了：**SFT 提升同图比较，而不是破坏它。** 下面所有数字都是修正后的。

---

## 1. 基准效度：单框捷径仍然更强

| scorer | 总体 AUC | same-half | diff-half | acc |
|---|---:|---:|---:|---:|
| 单框规则（只看目标绝对 x） | **0.871 [0.843, 0.897]** | 0.721 | 1.000 | 0.804 |
| base | 0.600 | 0.590 | 0.611 | 0.571 |
| full（LoRA） | 0.799 | 0.701 | 0.866 | 0.721 |

- 单框规则在 6 个组全部高于模型（规则 0.766–0.937，模型 0.523–0.723）。
- 但模型并非纯捷径：同图 QP 上 full 0.725，显著高于随机。
- 所以正确的表述是：**基准里有一个很强的绝对位置捷径，模型也学到了一些真实比较，但比较能力仍弱于捷径。**

## 2. 测量效度：位置只在 token index 里

- 灰图仲裁：oracle-box 侧别 probe 原图 0.949 → **纯灰图 0.994** → 打乱 patch 0.983 → 遮目标 0.976。
- 裁剪重编码：去掉坐标和 patch index 后，侧别 **0.519**、关系 **0.514**。
- 结论：内容表征里既没有位置也没有关系；之前所有 >0.9 的“视觉方位”读的都是 token 索引。

决策 token（24 层，分组 CV）：

- 绝对坐标 R² 最好的 L19–20 只有 0.034–0.039；
- 关系标签 `left_of` 最高 0.594（L20），随机标签 95 分位 0.548；
- 同半区 XOR 0.544，随机 95 分位 0.545；
- 两个坐标 probe 的差作为复合分数 0.616；残差化后 0.408。

## 3. 行为：SFT 同时提升自然题与同图比较

| adapter | QP pair pref | 自然 AUC | 一致性 | 方向准确率 |
|---|---:|---:|---:|---:|
| base | 0.627 | 0.600 | 0.237 | 0.623 |
| side-only | 0.675 | 0.717 | 0.369 | 0.757 |
| relation-only | 0.685 | 0.777 | 0.604 | 0.783 |
| full | **0.725** | **0.799** | **0.660** | **0.804** |

- **一致性与方向一起上升**：旧版“只学会一致、没学会方向”是 bug 的产物。
- **空白图 QP = 0.500**（base 和 full 都是）：没有谓词先验。旧版 0.333 也是 bug。
- **视觉贡献均匀**：真实图减空白图，base 左组 +0.125、右组 +0.131；full 左 +0.225、右 +0.225。图像对所有组等量有帮助，不是“向左推”。
- **空白边际校准无效**：base 0.627→0.588，full 0.725→0.717。因为没有先验可减。

confirm 集（图像级隔离）复现同样的方向：base 0.619 → full 0.733。

## 4. 表征与因果（不受 QP 标签影响）

- **Token ablation**：消融目标 token，RC 偏好 0.708→0.567；参照 0.667（S1）/0.608（S6）；背景/随机对照 0.625–0.700。
- **Attention knockout**：early/mid/late 阻断基本不掉；只有全层阻断到 0.633/0.650（随机 0.700）。路由不是主要载体。
- **Head-level CMA**：L15 全 head 替换 median R=0.499 [0.401,0.526]；L17 0.212；L16 0.134；L15 单 head 全部≈0。层内分布式。
- **Tuned lens**：可读性提前到 L15–16（0.599/0.612），天花板 0.61；full 峰值 L23 0.860。
- **L15 steering**：α=1 把 corrupted margin 恢复 +0.510，翻转率 0.658→0.192；随机 −0.088；反号 −0.472；cos(d, 位置轴)=0.062。L17 同法 +0.247。**方向因果充分，但只管“参照物移动”，不管左右**：QP steering α=2 只 +0.025。
- **LoRA**：96 个文本张量（24 层）+ 108 个视觉塔张量（27 层）；同任务异种子子空间 0.468/0.256，跨任务 0.194/0.192，随机 0.053/0.069。

## 5. 训练：数据格式比损失更重要

修正标签后，重新训练一个 label-aware 的 pairwise adapter（`qp_pair2`，1500 步）：

| adapter | QP pair pref | QP acc | QP AUC | 自然 AUC | margin 差 |
|---|---:|---:|---:|---:|---:|
| CE on QP（`qp_ce`） | 0.704 | 0.690 | 0.754 | 0.768 | 0.13 |
| pairwise（修正后 `qp_pair2`） | 0.692 | 0.619 | 0.676 | 0.694 | 0.89 |
| full（自然数据 CE） | 0.725 | 0.701 | 0.771 | 0.799 | — |

- 修正后的 pairwise 同时拿到了比较（0.692）和校准（margin 0.889），但没有超过 CE 或 full。
- **旧 pairwise 的 “1.000” 是词序捷径**：损失没有乘标签符号，模型学会“偏爱原问句”，在 source-role 上全对、target-role 上全错，按错误指标算就是 1.000。这是一个值得写进报告的方法学教训。
- 结论：**同图数据格式是关键，损失不是**；CE 已经足够学到比较。旧 combo / margin reg / both 都基于错误损失，作废，不再报告。

## 6. 跨模型：Qwen 更强，排序一致

| 模型 | 自然 AUC | QP pair pref | 方向 |
|---|---:|---:|---:|
| SmolVLM2-2.2B full | 0.799 | 0.725 | 0.804 |
| Qwen2-VL-2B | **0.826** | **0.742** | 0.811 |

Qwen 在两项上都略强，且空白图 0.500（无先验）。这与“自然题和 QP 测的是相关但不同的能力”一致；没有“更强模型也不过 QP”这回事。

## 7. 结论

1. **基准效度**：单框规则 0.871 高于 full 0.799；same-half 0.721 vs 0.701。绝对位置捷径解释了相当大的一部分分数，必须报告。
2. **测量效度**：视觉侧别是 token index 泄漏（灰图 0.994，裁剪 0.519）；内容里没有位置。
3. **SFT 有效**：自然 0.600→0.799，QP 0.627→0.725，一致性 0.237→0.660，方向 0.623→0.804。没有谓词先验可去（空白 0.500）。
4. **训练**：同图数据格式是关键；CE 已足够（0.704）；label-aware pairwise 0.692，校准更好但比较略低。
5. **机制**：决策 token 上坐标与关系都只有弱线性信号；L15 有因果方向但只对 RC 有效，对 QP 几乎无效。

**建议的评测三件套**仍然成立：单框 baseline + 同图 QP（报 pair preference、consistency、direction）+ 空白图。只是结论从“模型不会比较”改为“模型会比较，但弱于捷径”。

## 8. 文件

- 修正后的主表：`results/stage3/main_table.md`
- 一致性：`results/stage3/qp_consistency.md`
- 空白图：`results/stage3/blank_qp_base.md` / `_full.md`
- 视觉贡献：`results/stage3/visual_contribution.md`
- confirm：`results/stage3/confirm_table.md`
- 训练：`results/sft/eval_qpairs_qp_ce.json`、`eval_qpairs_qp_pair2.json`
- Qwen：`results/other_vlm/qwen2vl_2b_qp.md`
- 单框：`results/diagnostics/single_box_rule.md`
- 仲裁：`results/diagnostics/probe_arbiter.json`、`results/stage3/crop_reencode.md`
- steering：`results/stage3/steering_rc.md`、`steering_qp.md`、`steering_rc_L17.md`
- LoRA：`results/stage3/lora_profile.md`
