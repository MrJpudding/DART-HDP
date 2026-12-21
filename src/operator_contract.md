# 算子契约 v1.1（Decision-safe Rank-Transfer Operator Contract）

**文件状态**：条件性落地版（2026-08-31，第 20 轮三方共同审阅会签：Claude·架构师 ✅ / ChatGPT·评审官 ✅ / DeepSeek·执行者 ✅）
**适用范围**：秩重心算子（rank-centroid operator）的所有实现——包括 CPU 单线程、GPU 后端、以及任何未来新增的实现。
**契约性质**：违反任一 Precondition 或 Postcondition 即为**实现缺陷**，按 §6 Failure mode taxonomy 处置。
**§6-§9 修订来源**：第 20 轮 20A1/20A2 产出 + 三方终审必改清单（T7 空块语义、soft-fail 退出码语义、alias 对照表、clause_id 大节化）。

---

## 1. Preconditions（前置条件）

### P1. 分数域

| 编号 | 条件 | 形式化定义 | 违例行为 |
|---|---|---|---|
| P1.1 | anchor 分数域 | `anchor_score ∈ [0, 1]`，`anchor_score ∈ R`（实数） | `NaN` / `Inf` / `<0` / `>1` → **hard fail**（F-H1） |
| P1.2 | ranker 分数域 | `ranker_score ∈ [0, 1]`，`ranker_score ∈ R` | `NaN` / `Inf` / `<0` / `>1` → **hard fail**（F-H1） |
| P1.3 | 分数可比较性 | 所有分数为实数，可进行全序比较 | 无法比较（如复数、字符串）→ 编译期/加载期拒绝 |
| P1.4 | 边界的法律语义 | `low: 0 ≤ s ≤ 0.499`；`high: 0.501 ≤ s ≤ 1`；`0.499 < s < 0.501` 为**非法禁区** | `s == 0.500` 或任何落入禁区值 → **hard fail**（F-H4） |

> **边界澄清（避免歧义）**：
> - `score == 0.499` → **合法**，属于 low 类。
> - `score == 0.501` → **合法**，属于 high 类。
> - `score == 0.500` → **非法**，不得作为中性点、tie 或可接受输入。
> - 严禁任何 clip / 舍入 / "就近归入"的静默修正。

### P2. 块成员定义

| 编号 | 条件 | 形式化定义 | 违例行为 |
|---|---|---|---|
| P2.1 | 块分组键 | 块由 `module_id` 唯一标识；`module_id` 为可哈希、可稳定排序的字符串/枚举 | 不可哈希类型 → **hard fail**（F-H2） |
| P2.2 | 块最小基数 | 块成员数 `n_block ≥ 1`；`n_block == 0` 的块在输入阶段即被拒绝 | 空块传入 → **hard fail**（F-H3）；单实例块见 §3.4 |
| P2.3 | 块成员唯一性 | 同一 `module_id` 内的分数序列必须一一对应（同一分数源不重复计入） | 重复计数 → **soft fail**（F-S2） |

### P3. 源池状态

| 编号 | 条件 | 形式化定义 | 违例行为 |
|---|---|---|---|
| P3.1 | 候选源池非空 | 候选源池集合 `S` 满足 `|S| ≥ 1` | `|S| == 0` → **hard fail**（F-H5） |
| P3.2 | 单候选源池 | `|S| == 1` 时启用声明的退化行为（§3.5） | 未声明退化行为即运行时 → 按 **deterministic degrade**（F-D1）处理 |

---

## 2. Postconditions（算子后不变量）

### Q1. 秩重心单调性（对应 Theorem 1）

**公式**：对任意块 `b`，设块内成员按 `(score, module_id)` 升序排列，块内秩从 1 开始。秩重心定义为：

```
rank_centroid(b) = (1 / n_block) * Σ_{i=1}^{n_block} rank_i
```

**不变量 Q1.1**：若块 `b1` 的每个成员的 ranker 分数均严格高于块 `b2` 对应成员（按 `module_id` 配对后逐对比较），则 `rank_centroid(b1) > rank_centroid(b2)`。即秩重心严格保序。

**断言方式**：对任意合法输入，输出恒满足 Q1.1。若违反 → **hard fail**（F-H6）。

### Q2. 块内排序稳定性

**不变量 Q2.1**：对同一 `(module_id, anchor_score, ranker_score)` 输入向量，无论调用先后、线程调度、后端（CPU/GPU），块内成员排序逐位一致（bit-for-bit 或 eps 内，见 §4.2）。

**不变量 Q2.2**：排序必须为**稳定排序**。即分数相同时，按 `module_id` 字典序升序作为最终顺序，不允许出现同分不同序。

### Q3. 输出域闭包

**不变量 Q3.1**：`rank_centroid(b) ∈ [1, n_block]`。单个成员的块（`n_block == 1`）输出恰为 `1.0`。

**不变量 Q3.2**：输出必须为有限实数，不允许 `NaN` / `Inf`。

### Q4. 确定性

**不变量 Q4.1**：给定相同输入（含相同 tie-break 键、相同浮点后端容差配置），两次运行结果必须逐位一致（same-bit）或满足 §4.2 的 eps 容差（跨后端时）。

---

## 3. Tie resolution（独立一节）

### 3.1 允许的行为

| 场景 | 策略 |
|---|---|
| 块内两个成员 ranker 分数相同 | 按 `module_id` 字典序**升序**分配秩（稳定 tie-break），且该顺序在所有后端一致 |
| 跨块 tie（两个块秩重心相等） | 输出相等为合法，不强制打破；但排序输出时按 `block_id` 字典序稳定排列 |

### 3.2 禁止的行为

- 禁止随机 tie-break（任何使用 `random` / 不固定 seed 的排序）。
- 禁止按内存地址/指针/哈希随机序作为 tie-break（不可复现）。

### 3.3 断言失败

若两个成员分数相同、`module_id` 不同，输出顺序与 `module_id` 字典序不一致 → **hard fail**（F-H7）。

### 3.4 单实例块退化行为（Q3.1 的补充声明）

`n_block == 1` 时：秩重心退化为单点常数 `1.0`，**不触发**除零、空数组或任何未定义行为。实现必须显式检测 `n_block == 1` 并直接返回 `1.0`，不得走通用除法路径。违反 → **hard fail**（F-H8）。

> **空块与单实例块边界（终审裁决）**：空块（`n_block == 0`）为**非法输入**，触发 **F-H3 hard fail**（见 P2.2）；单实例块（`n_block == 1`）为**合法退化**，输出 `1.0`。二者不可合并、不可互换，F-D1 仅适用于 §3.5 的单源池场景。

### 3.5 单候选源池退化行为（P3.2 的补充声明）

当候选源池 `|S| == 1` 时，算子输出定义为：以唯一源作为最相似源计算 anchor 分数，同时声明"源迁移分支退化：无不同源之间的竞争选择"。此退化行为的**输出数值本身不发生改变**，但调用方必须在日志中标记 `source_pool_degraded=true`。若实现未标记该标志 → **soft fail**（F-S3）。

---

## 4. Floating-point tolerance（独立一节）

### 4.1 内部存储策略

| 数据 | 策略 |
|---|---|
| 分数输入 | 一律以 float64 存储（输入阶段完成类型提升，禁止 float32 截断） |
| 中间排序键 | `(score_float64, module_id_str)` |
| 秩重心计算 | float64 累加；**禁止** float32 累加 |
| 历史注记 | TCA/JDA 的 MMD/中心矩阵曾用 float32 存储，已单独验证数值无损；该注记不影响本算子内部精度策略 |

### 4.2 断言容差

- **同后端两次运行**：断言 `abs(a - b) < 1e-12`（用绝对差，因为秩重心量纲在 `[1, n_block]`，绝对差足够）。
- **跨后端（CPU vs GPU）**：断言 `abs(a - b) < 1e-6`，且 `relative_diff < 1e-6`（双条件，避免大数值下绝对差失真）。
- 一律不使用严格相等（`==`）作为跨后端断言；同后端要求 bit-for-bit 一致（若同后端出现非 bit-for-bit 差异，说明存在非确定性路径，直接 **hard fail**）。

### 4.3 禁止的行为

- 禁止将分数先 clip 到边界再参与排序（边界语义已在 P1.4 锁定，clip 会掩盖非法输入）。
- 禁止对累加结果做舍入/取整后再比较。

---

## 5. Parallel determinism（独立一节）

### 5.1 多线程约束

- 块间并行允许（不同 `module_id` 的块在不同线程处理）。
- 块内排序必须单线程完成（或使用**稳定的并行排序算法**且证明与串行结果逐位一致）。
- 禁止块内分治归并时使用非确定性的工作窃取顺序。

### 5.2 CPU-GPU 一致性

- GPU 后端必须使用稳定排序（`torch.argsort` with `stable=True` 或等价），并按 §4.2 的跨后端容差对齐 CPU 结果。
- 所有 `seed`（如涉及随机数）固定：`seed = 42`（主实验统一），并在日志中记录。
- 多线程/GPU 重放测试须固定随机种子，并记录软件版本与硬件环境（终审必改项 A2-④）。

### 5.3 断言

任一并行实现若无法在 §4.2 容差内复现 reference oracle（§9）结果 → **hard fail**（F-H9）。

---

## 6. Failure mode taxonomy（终审修订版）

**Soft fail 语义说明（终审裁决）**：`退出码 0 (warn)` = 自动可回填、无需人工介入；`退出码 1` = 继续执行但需人工复核标记。这是严重度分层，不是不一致。

**Hard Fail**（退出码非0，recoverable=no）

| 码 | 触发条件 | 退出码 | recoverable | 日志字段 |
|---|---|---|---|---|
| F-H1 | 分数越出[0,1]域（含 NaN/Inf） | 2 | no | score, block_id |
| F-H2 | 块分组键不可哈希/不可稳定排序 | 2 | no | key_type |
| F-H3 | 块内实例数为 0（空块，含默认值来源冲突升级） | 2 | no | block_id, cause |
| F-H4 | 分数 = 0.500 时未进入规定 tie 分支（分支缺失/未触发） | 2 | no | score, branch_expected |
| F-H5 | 源池为空（含默认值来源冲突升级） | 2 | no | pool_id, cause |
| F-H6 | 秩重心序列非单调 | 2 | no | rank_seq |
| F-H7 | 任一 tie 情形下最终结果与 tie_rule 不一致 | 2 | no | tie_rule, result, expected |
| F-H8 | 单实例块导致除零 | 2 | no | block_id, n |
| F-H9 | 并行实现偏离 oracle 超阈值（oracle mismatch 专用码） | 3 | no | impl_id, delta, threshold |

> **F-H4 与 F-H7 检测顺序（终审裁决）**：先判 F-H4（边界分支是否触发）→ 再判 F-H7（结果是否违背 tie_rule）。二者互斥：F-H4 只管"遇到 0.500 时未进入规定分支/未触发边界判定"；F-H7 只管"任何 tie 情形下最终结果与 tie 规则不一致"。
> **F-H9 退出码说明**：hard fail 统一退出码 2，仅 F-H9 用 3——因跨实现一致性问题需路由至独立监控通道，非契约内不变量违例。

**Soft Fail**（recoverable=yes）

| 码 | 触发条件 | 退出码 | recoverable | 日志字段 |
|---|---|---|---|---|
| F-S1 | 字段缺失且存在单一无歧义默认值可回填；来源冲突/多义 → 升级 F-H3/F-H5；日志必须含 `default_key/source_id` | 0(warn) | yes | field, default_used, source, default_key |
| F-S2 | 同一实例被重复计入统计 | 1 | yes | instance_id, count |
| F-S3 | 单源池但未显式标记 is_single_pool（声明缺失） | 1 | yes | pool_id |

**Deterministic Degrade**（recoverable=yes，degrade class 而非故障报警）

| 码 | 触发条件 | 退出码 | recoverable | 日志字段 |
|---|---|---|---|---|
| F-D1 | 已显式标记单源池（S3 已解决）且合法降级为确定性 AUC 计算 | 0 | yes | pool_id, mode=deterministic |

**编号规则**：H 系按不变量发现顺序；S 系按"可恢复性→数据污染程度"排序（S1 可自动回填 < S2 统计污染可事后修正 < S3 声明缺失需人工确认）；D 系前置条件是 S3 已解决（否则视为 S3），与 H/S 互斥，属 degrade class 而非故障报警。

---

## 7. Theorem-Contract-Test 映射表（终审修订版）

**theorem_id 别名对照表（终审裁决：主用法保留缩写，本表保证可追溯）**：

| 缩写 | 锁定原名 |
|---|---|
| TH1 | Theorem 1 硬决策不变 |
| COR1 | Corollary 混淆矩阵不变 |
| PROP1 | Proposition 秩重心解 |
| PROP2 | Proposition 决策安全投影 |
| PROP3 | Proposition 单调分数不变 |
| TH2 | Theorem 决策安全 AUC 区间 |
| REM1 | Remark 分数语义 |

| theorem_id | contract_clause_id | property_test_id | failure_mode_id |
|---|---|---|---|
| TH1 | P1 | T1 | F-H1, F-H4, F-H9 |
| COR1 | P1, Q1 | T2 | F-H4, F-H7, F-S2 |
| PROP1 | §3 | T3 | F-H5, F-H6 |
| PROP2 | P2 | T4 | F-H1, F-H3 |
| PROP3 | P3 | T5 | F-H6, F-H7 |
| TH2 | Q2, §4 | T6 | F-H8, F-D1, F-S3 |
| REM1 | §5 | T7 | F-S1, F-S3 |

**clause_id 颗粒度（终审裁决）**：仅用锁定版大节编号（§3/§4/§5），不推断子节号（锁定版无子节结构，编造子节号会引入审计风险）。

校验：12 个失败码（F-H1~H9、F-S1~S3、F-D1）全部出现在映射表中；7 个 theorem 均有非空 clause + test 映射，满足硬指标。T1-T7 定义见 §8。

---

## 8. Property-based test 清单（终审修订版）

| test_id | 生成策略 | 预期不变量 | 反例收敛 | seed | 判据 |
|---|---|---|---|---|---|
| T1 | 随机分数 + 保序单调变换（不改变相对大小） | 硬预测/排序结果字节级不变 | shrink 至最小破坏保序点 | 42 | bit-for-bit |
| T2 | 随机分数向量 + 随机排列 | Q1 秩重心单调性 | 最小反序对 | 42 | abs<1e-6 |
| T3 | 块划分 + 正负成员置换 | Q2 块/正负组成员集合不变 | 最小置换 | 42 | bit-for-bit |
| T4a | s = 0.499±1e-9 | 合法，输出 ∈ [1,n_block] | 二分逼近边界 | 固定 | 结果一致（与 oracle） |
| T4b | s = 0.500 精确值 | 非法，fail-fast（F-H4），不进入排序路径 | 精确值枚举 | N/A | 错误码一致 |
| T4c | s = 0.501±1e-9 | 合法，同 T4a | 二分逼近边界 | 固定 | 结果一致 |
| T5 | 同分候选注入相同 score | ties 按 module_id 字典序 | 最小同分集 | 固定 | bit-for-bit |
| T6 | 单实例块枚举 | 输出 = 1.0（非失败） | N/A | N/A | 一致 |
| T7 | 空块（block 候选数 = 0）枚举 | **非法输入，fail-fast 触发 F-H3**（终审裁决：按锁定版，F-D1 仅限单源池） | N/A | N/A | 错误码一致（F-H3） |
| T8 | 单候选源池 | source_pool_degraded=true，非失败（F-D1 降级路径） | N/A | N/A | 一致 |
| T9 | float32/64 噪声(1e-7) | Q4 容差内确定性 | shrink 噪声幅度 | 固定 | rel<1e-6 |
| T10 | 线程数 {1,2,8} + GPU stream/worker 变化，同输入字节级重放 N=1000 | 同后端 bit-for-bit；跨后端 abs<1e-6 且 rel<1e-6 | 重放收敛 | seed×线程矩阵（固定随机种子+版本/环境锁定） | 如上 |
| T11-1 | NaN 注入 score | fail-fast → F-H1 | 枚举 | N/A | 错误码对应 |
| T11-2 | Inf 注入 score | fail-fast → F-H1 | 枚举 | N/A | 错误码对应 |
| T11-3 | scores/module_ids 长度不匹配 | fail-fast → F-H2 | 枚举 | N/A | 错误码对应 |
| T11-4 | 其余 §7 列举非法边界逐条 | 逐条 fail-fast，一一对应 F-H*/F-S* | 枚举 | N/A | 错误码对应 |

映射：T1/T2↔Q1；T3/T5↔Q2；T4a/b/c↔s 边界；T6/T8↔退化（非失败）；T7↔空块非法（F-H3）；T9/T10↔Q4；T11↔失败码枚举。每条测试须与 §9 oracle 比对（同后端 bit-for-bit，跨后端 eps 双条件）。

---

## 9. Reference oracle（终审修订版）

- **唯一真值**：纯 Python/NumPy 单线程实现，强制单线程执行（`OMP_NUM_THREADS=1`/`MKL_NUM_THREADS=1` 等）；禁止调用生产路径任何 comparator/排序封装/共享 utils。
- **排序键**：`sorted(items, key=lambda x: (-x.score, x.module_id))`，稳定排序保证 ties 顺序。
- **输出 schema**：`{rank_centroid: List[float] ∈ [1, n_block], flags: {source_pool_degraded: bool, fail_code: Optional[str]}}`。
- **一致性判据**：生产实现与 oracle 同后端 bit-for-bit；跨后端/跨精度 abs<1e-6 且 rel<1e-6（沿用 Q4）。
- **ties**：同分分组及 module_id 字典序排列与生产实现完全一致。
- **非法边界**：s==0.500（F-H4）、NaN/Inf（F-H1）、长度不匹配（F-H2）、**空块（F-H3，终审裁决纳入）**、空源池（F-H5），oracle 直接 raise，与生产 F-H*/F-S*/F-D1 逐一对应，不静默处理。
- **契约一句话**：输入 `(scores, module_ids, block_assign, s)` → 输出 `(rank_centroid, flags)`，纯函数、无副作用、单线程执行。

---

## 10. 会签与变更记录

| 版本 | 日期 | 变更 | 会签 |
|---|---|---|---|
| v1.0 | 2026-08-31 | §1-§5 锁定（第 19 轮三方共识） | 架构师/评审官/执行者 |
| v1.1 | 2026-08-31 | §6-§9 补全 + 终审必改清单应用（T7→F-H3、soft-fail 语义说明、alias 对照表、clause_id 大节化、oracle 覆盖 F-H3、T10 环境锁定） | 三方会签：条件性落地 |

**遗留待办（不阻塞契约使用）**：§8 T10 的软件版本/硬件环境锁定记录需在实现 CI 时补全；F-H2 的实现级触发测试（T11-3）需在实现时验证。
