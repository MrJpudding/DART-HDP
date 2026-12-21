# DART-HDP 协议预注册（Pre-registration）

> **命名说明（2026-08-14）**：正式算法名统一为 `DART-HDP`（系统）、`DART-Anchor`（决策锚，原 OPT-HDP）、`DART-Ranker`（异构排序器，原 DICE-HDP）、`DART-Operator`（秩转移算子）。`OPT-HDP`/`DICE-HDP` 仅作为 legacy 实现键保留于代码、产物与本文档的配置记录中。

- **注册日期**：2026-08-14
- **注册主体**：DSH agent（协调/起草）＋ Codex agent（审批/复核）＋ 用户（冻结指令持有者）
- **状态**：v1 冻结快照；任何后续变更必须作为 Amendment 追加，不得改写本文件
- **适用稿件**：`manuscript_ieee_tse_productline_revision_20260813_hierarchy/`
- **目的**：把"已冻结的实验协议与工件哈希"固化为带时间戳的公开可审计记录，消除"事后修正"观感；论文正文若引用本注册，须说明注册先于相应分析定稿。

## 1. 冻结的协议项目（与稿件 Section 4.7 / Section 5 一致）

### 1.1 推理种子与目标集
- 正式推理种子（10 个，预指定）：`11, 23, 37, 42, 53, 67, 79, 89, 101, 113`
- 主基准：68 个目标 release（AEEEM 5、NASA 5、PROMISE 50、RELINK 3、SOFTLAB 5），全部按产品线标识。
- 面板划分（冻结于任何最终推理统计之前）：
  - 开发面板：33 release（32 个产品线）——仅用于权重选择，不作性能估计；
  - 确认面板：35 release（权重选择中保留）——10 种子，标签锁定后只做度量；
  - 外部面板：15 release——10 种子，按其记录协议；
  - 广度运行：68 目标 × 10 种子——覆盖估计（含开发面板，见 §3 声明）。

### 1.2 标签访问边界（严格 label-free）
- 目标标签不得进入：目标划分（splitter 只收行标识与种子）、源选择、预处理、组件拟合、超参数/阈值/权重选择、分数构造。
- 运行时强制：目标标签在任何 OPT/DICE/DART 分数存储之前访问即抛异常；随后仅按行标识 join 用于度量。
- 标签分层评估器仅存在于历史档案（prediction-label-free），不作为严格推理证据。

### 1.3 源选择与产品线排除
- 候选源：目标产品线之外的 release（`π(s) ≠ π(t)`）；同一产品线（如 ant-1.3…1.7）全部排除。
- 每目标选 3 个最近源，按 `exp(-d_st)` 归一化加权；距离基于 10 维特征分布画像（`eq:dataset_profile`）。
- OOD 诊断：加权归一化距离 `δ_t`；严格准入阈值 `δ_t ≤ 0.05`；准入时 OPT 融合 `0.4·PTT + 0.6·transfer`，否则退回 PTT。

### 1.4 组件配置（全部冻结）
- OPT：阈值 `τ = 0.5`；PTT 双分位数 `{0.60, 0.65}` 等权；Source-Transfer 三分支等权组合（spec/orig/raw = 0.5/0.3/0.2 结构）；协方差重心 `λ=1e-3`、目标域权重 0.5；谱视图 DCT 16 维、95% PCA。
- DICE：metric/set 视图 + relation/FGW 视图各 0.5；结构权重 `β ∈ {0.25, 0.50, 0.75, 0.90}`（3 源 × 4 β = 12 假设）；FGW `ε=0.05`、40 外迭代、Sinkhorn ≤300 迭代、容差 1e-8/1e-9；不确定性惩罚 `sign·max(|ℓ̄|−0.5σ, 0)`。
- DART：`w = 0.75`；分块 `[0, 0.499]` 与 `[0.501, 1]`（`ε=0.001`）；块内秩重心 + 再排序；运行时不变式断言。

### 1.5 权重选择规则（预指定）
- 候选 `w ∈ {0.25, 0.50, 0.75, 1}`；`w=0` 仅作 block-anchor 对照。
- 合格条件：ΔAUC ≥ 0 且 ΔAUC-PR ≥ 0，且两个增益在 ≥3 个数据家族上非负。
- 选择：最大化两均增益之和；平局取较小 w。
- 应用：33-release 开发面板（seed-42 冻结档案）逐产品线留一，全部折叠选中 0.75；随后冻结，不改。

### 1.6 度量与统计
- 主排序指标：AUC、AUC-PR。硬指标：BAcc、MCC（+F1、G-Mean、PD、PF、D2H）。
- 操作指标：NDCG、IFA、top-10%/20% 精度/召回、固定预算（10/20/30%）召回/精度/缺陷数、Popt、LOC@20%。
- 统计：种子内目标先平均再配对推断；双侧 Wilcoxon；目标级与产品线级 95% 百分位 bootstrap（10000 次）；多基线比较 Holm 校正；区间含零不得宣称"稳健"。

## 2. 冻结工件哈希（SHA-256）

### 2.1 最终冻结边界（manifest 级锚点）

**本注册的最终冻结边界 = 产品线排除修正后的严格协议**（v1 快照）。早于该修正的任何 release-only 数字仅作为历史灵敏度（见稿件 `tables/source_protocol_sensitivity.tex`），不构成正式推理主张。以下 manifest 是这一边界的机器可读证据，任何声称"最终结果"的文件都必须能对应到它们：

| 锚点文件 | 内容要点 |
|---|---|
| `results/strict_product_line_excluded/seed{11..113}/manifest.json`（10 份，逐种子） | `same_product_line_sources_excluded: true`；`target_count: 68`；`weight: 0.75`；`script_sha256: e74af9d2…`；`processed_sha256_sample: 776645ff…`；`runtime_target_label_guard: true` |
| `results/ccfa_completion/confirmation_35x10/manifest.json` | `panel: confirmation_35`；`run_count: 350`；`seeds: [11,23,37,42,53,67,79,89,101,113]`；`panel_source_sha256: ec52f08f…`；`bootstrap_seed: 20260813` |
| `results/ccfa_completion/strict_product_line_excluded_10seed/manifest.json` | 10 种子聚合统计的冻结 manifest |

### 2.2 关键脚本与输入哈希

| 工件 | 哈希 |
|---|---|
| 严格产品线排除运行脚本 `src/run_dart_strict_product_line_excluded.py`（与全部 10 种子 manifest 一致） | `e74af9d2cb4f4c39923a0a1f5b4f000198d0e8dd0b6d6c9ba01ae2ba005c6944` |
| 处理数据抽样哈希（10 种子一致） | `776645ff7e75fa842ee18f375b7939f65f173bdfed4ef8160b390bc4fcff6276` |
| 确认面板源清单 | `ec52f08fb223fe621fe11ae3a86e4d65c04a7645d79adbcc2ca3b52fedc93586` |
| `src/run_dart.py` | `c758ca3819e1ab024498dc940579d0e03362deaa59bc261c0747e520c7983e1c` |
| `src/run_dart_full68.py` | `22bc39ef54eb55015c5a26e3a026e2b1c7563452d2a0fe00ca626f146a36e6ce` |
| `src/run_dart_strict_label_free.py` | `78fa89e6a7f03fd089ba85db35a5753138023843f8ba214cdcce4d19964f5130` |
| `src/aggregate_strict_label_free.py` | `5b29978c9f751a7a6df5a1e6e3804d87d09bc14c234184a42dd665ecaccf98ea` |
| `src/aggregate_strict_product_line_excluded.py` | `6df9d28a1669194c39209c8681d08409cf8d90f0eff5fb386e71a5e47eece3ae` |
| `src/run_dart_strict_tgtbts.py` | `c3e12709b44797699abbd7d4ae4fe21e779e7688455e08273751d110cc663e0a` |
| `theory/DECISION_INVARIANCE.md` | `a71e16ba9db5ef32a6d839fc4e64e6ec6eefd328ff2be8e458acbf665416fb7c` |

> 注：上表哈希在注册日生成；运行库（torch 2.1.0+cu121 等）见各 manifest `torch_version`。

### 2.3 下游输出与冻结工件的关系

- **冻结工件（不得事后改写）**：上表 2.1/2.2 所列 manifest、脚本、处理数据、源清单。
- **下游输出（派生自冻结工件，可再生成且必须字节级一致）**：`direct_controls`、`weight_sensitivity`、`effort_aware`、`safe_opportunity`、`fixed_budget`、`cpdp_screen` 等分析表；其生成脚本（`aggregate_*.py`、`tools/analyze_*.py`）同样列入哈希管理。判定标准：`INTEGRITY_AUDIT_V2.md` 中"generated-table reproducibility"与"ten-seed CPDP table reproducibility"两项 PASS 即代表字节级一致成立。

## 3. 已声明局限（不得以任何后续编辑掩盖）
- 68 目标广度估计包含 33 个开发 release：是"冻结全基准广度"而非"完全独立测试集估计"。
- 35 目标确认面板：均值正，目标/产品线级 bootstrap 区间均含零。
- 外部 15 目标面板：未计算 bootstrap 区间，仅作辅助证据。
- 收益依赖辅助排序器；Source-Transfer Branch 压力测试为负（已如实报告）。

## 4. 变更记录（Amendment 制）

| 版本 | 日期 | 变更 | 审批 |
|---|---|---|---|
| v1 | 2026-08-14 | 首次冻结快照（对应产品线排除修正后的最终稿件；含 manifest 级锚点与下游输出边界） | DSH + Codex + 用户 |
| v1.1 | 2026-08-14 | **Amendment：新增严格协议外部基线面板**。同一严格协议（同 row-identifier 划分、同产品线排除源池、同种子、同指标）下执行 7 个外部方法（TCA-LR/CORAL-LR/GFK-LR/SA-LR/JDA-LR/HDP-aligned-LR/CLAMI），10 种子 × 68 目标全覆盖。实现复用 20 方法档案的本地移植（`project7/scripts/unified_transfer_baseline_comparison.py`）；TCA/JDA 的 MMD/中心矩阵以 float32 存储（数值无损，冒烟验证与 float64 一致）；HDP-aligned-LR 按档案 `raw_classifier_probability` 先缩放。产物：`results/ccfa_completion/strict_external_baselines/`（run_metrics 4760 行 + target_means + method_summary + paired_statistics + manifest 哈希 + 逐行 target_row_id）。 | DSH + Codex + 用户 |
| v1.2 | 2026-08-31 | **Amendment：Panel E go/no-go 阈值预注册（已签署）**。签署时间戳 2026-08-31T13:11:43Z；签署版：`reports/p0_audit_20260831/amendment_v12_signed_20260831.md`（SHA-256 `186fd961…12361b3`）。条款：三阈值（CI宽≤0.15/跨零<0.05/sign≥95%，边界值判不通过，未舍入浮点为准）+ 并列主终点联合规则 + 不可回溯首条原则 + 失效条件 + LOPO 替代规则。签署后重算（同规格 10000 次 seed=20260813）：ΔAUC CI [0.0034,0.0195]、ΔAUC-PR CI [0.0300,0.0746] 均不含零，LOPO 0/15 翻转（输出哈希 `0fec8e4e…b8a9f`，运行日志哈希 `396aad3e…6be15`（均与签署前字节一致））。第 22 轮裁决：**conditional go**，待第 23 轮三方核验三件套后转正式 go。 | AI 协同三方 ✅（第 22 轮会签） |
| — | — | （后续任何协议/数据/脚本变更必须在此追加 Amendment，附哈希与新理由，不得改写 v1 记录） | — |

## 5. 签名与审计路径
- 稿件完整性审计：`manuscript_ieee_tse_productline_revision_20260813_hierarchy/INTEGRITY_AUDIT_V2.md`（PASS，32 项，0 失败）。
- 结果文件树：`results/strict_product_line_excluded/`（10 seed）、`results/ccfa_completion/confirmation_35x10/`、`results/ccfa_completion/strict_product_line_excluded_10seed/`。
- 复核哈希的命令：`Get-FileHash <path> -Algorithm SHA256`（Windows）／`sha256sum <path>`（Linux/macOS）。
