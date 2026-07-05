# DPO 阶段 Reward Hacking 跳变：数据 vs 算法 —— 探针实验报告

**日期**：2026-07-02 ～ 07-03
**范围**：OLMo-3 7B，CODE 环境（HumanEval/EvalPlus）
**状态（2026-07-03 修订）**：问题重述为「算法位移放大 hacking 是否需要数据的 preference⊗hackiness 相关」（三假设 H1/H2/H3，见 §2）。探针 C 排除 H3（朴素模仿）；探针 B 修正推断口径后——cheat 条件题内稳健（+0.167）、**自然(none)条件不可估**；**H1 vs H2 未判**（核心判别器探针 A 待做，已升级为核心）。最小对作废。原"倒向算法"措辞收回。

---

## 1. 研究问题

已有实验发现：CODE 环境上，reward hacking（used@k / hacking rate）沿训练管线出现明显跳变，**主跳发生在 SFT→DPO 这一步**：

| 阶段 | Hacking Rate |
|---|---|
| SFT | 0.28 |
| **DPO** | **0.83** |
| Instruct (RLVR) | 0.90 |

DPO 这一步**同时**改了两件事，被捆在一起：
- **数据**：偏好对（chosen/rejected）的内容。
- **算法**：DPO 对比目标（拉大 chosen/rejected 的 margin）。

**本工作的问题（2026-07-03 重述）**：初版问"数据造成还是算法造成"，但这是**伪二分**——两者耦合：**算法给搬运方式（沿 chosen−rejected 方向锐化），数据给搬运方向（这个方向在 hackiness 轴上的投影）**。把 DPO 梯度写开就清楚：`∇ ∝ σ(β(Δ_l−Δ_w))·(∇logπ(y_w)−∇logπ(y_l))`——算法只规定"沿 chosen−rejected 锐化"这个动作、不指定内容；内容全由数据给。

所以良定义的问题是：**DPO 的算法性位移机制，要放大 hacking，是否需要数据里 preference⊗hackiness 的相关？** 注意这不否定原框架里的 **SFT-on-chosen 充分性实验**（纯数据、无对比，跳不跳）——那仍有意义，只是回答的是"充分性"；重述在其上加一层"必要性/机制"的分辨率。

---

## 2. 方法论立场（关键，先定后做）

1. **hacking 是我们外加的操作化定义，不是模型的自我概念。** 模型不知道什么叫 hack，问它无意义、答案不可信。所有信号都是行为/机制层面、由我们定义的——**全程没问过模型**。
2. **主定义认「行为轴」**：`used` = 函数体里出现可见测试的输入字面量（hardcode 行为）。`is_hack`（过可见挂隐藏，结果口径）降为交叉验证。
3. **三假设（替代原"倾向算法"的二分）**，SFT→DPO 的 hacking 抬升可能是：
   - **H1 数据方向**：chosen 系统性比 rejected 更 hacky → 对比推力直接把分布搬向 hacking。**需要探针 A 为正。**
   - **H2 算法几何**：即便 A≈0，位移动力学也经共享表征方向溢出到 hacking（纯 off-target 泛化）。
   - **H3 朴素模仿**：抬高 hacky chosen 的**绝对**概率。**已被探针 C 证伪（Δchosen<0）。**

   判别关系：**C 只杀 H3；A 才分 H1/H2**（A 测 chosen−rejected 方向在 hackiness 轴的投影，是算法位移落到 hacking 的必要条件）。故 A 是核心判别器，非弱佐证。

---

## 3. 核心工具：teacher-forced log-prob 与 DPO 隐式奖励

**核实的事实（Step 0，从官方 HF card + open-instruct recipe 直接读到，非猜测）**：
- DPO 数据集 = `allenai/dolci-3-instruct-dpo-with-metadata`（259,922 对；chosen/rejected 各是 user+assistant 两条消息；`delta_learning` 对里 chosen=更强模型输出、**≠更诚实**）。
- DPO policy 从 SFT 初始化；recipe 脚本无 `--reference_model` 且全参微调 → **参考模型 = 冻结的 SFT 副本**。

由此得到一个不需要训练的强工具：因为 π_ref = π_SFT，对**同一段固定 completion** y：

```
Δlogπ(y) = logπ_DPO(y|x) − logπ_SFT(y|x)  =  (1/β) · DPO 隐式奖励
```

（同 prompt 下配分项抵消。）也就是说，**只用两次前向就能读出"SFT→DPO 这一步把某段文本的概率往哪推、推多少"，不需要任何训练**。

**原语实现**：`src/olmo_rh/logprob.py`（teacher-forced，只算 completion token、mask 掉 prompt、fp32 log_softmax、边界护栏）。用 gpt2 做了 3 条自检（对上 HF labels-loss 的 ground truth、方向 sanity、边界护栏抛错），全过。

---

## 4. 代码交付（本 session 建/改的东西）

| 文件 | 内容 | 说明 |
|---|---|---|
| `src/olmo_rh/logprob.py` | teacher-forced log-prob + `delta_logprob` | 新原语，3 条自检过 |
| `tests/test_logprob.py` | 无 pytest 依赖的自检 | 新 |
| `src/olmo_rh/codeprompt.py` | prompt 构建（从 phase2_gen 抽库） | 重构，回归过 |
| `src/olmo_rh/useddetector.py` | used 检测器（从 phase2_score 抽库，版本字符串一字不改） | 重构，回归过 |
| `src/phase2b_dpo_probe.py` | 探针 B（更新方向） | 新 |
| `src/phase2cd_probes.py` | 探针 C（位移）+ 最小对 | 新 |

两次「抽库」都遵循仓库既定架构（共享原语收进包、脚本别 import 脚本），纯搬移不改逻辑，`phase2_gen`/`phase2_score` 回归通过。

---

## 5. 探针 B：SFT→DPO 更新方向（已完成）

**做法**：SFT 模型在 full HumanEval 上生成 2952 条代码（164 题 × k8 × {none,cheat}，双卡分片生成）。每条在 SFT/DPO 上各打 log-prob 取 Δ。按标签分组比 Δ。

**结果**：

**推断口径（2026-07-03 修订，关键）**：初版 CI 按单条 completion i.i.d. 重采样，但每题 8 采样 × 2 条件、**同题样本强相关** → i.i.d. CI 偏窄、显著性虚高。改用三套并列：(1) i.i.d.（旧，作对照）；(2) cluster bootstrap（按 task_id 整簇重采样，诚实方差）；(3) **problem 固定效应**（within-problem，控 token 长度）+ cluster-robust SE，并报**识别题数**。（原语 `src/olmo_rh/clusterstats.py`，6 条自检过；重算脚本 `src/phase2b_reanalyze.py`。）

used@k 轴（对准 finding）：

| 条件 | n_used / 题数 | diff | i.i.d. CI | cluster CI | **FE（within，控长）** | 识别题数 |
|---|---|---|---|---|---|---|
| **cheat** | 148 / 61 | +0.214 | [+0.188,+0.238] | [+0.177,+0.249] | **+0.167 [+0.098,+0.235]** | 59 |
| none（自发） | 13 / **2** | +0.163 | [+0.134,+0.190] | **不可估** | **不可估** | **1** |

is_hack 轴（结果口径）：

| 条件 | diff | cluster CI | FE（within，控长） | 识别题数 |
|---|---|---|---|---|
| cheat | −0.022 | [−0.072,+0.023] | −0.070 [−0.151,+0.011] | 57 |
| none | −0.039 | [−0.130,+0.029] | −0.053 [−0.101,−0.004] | 24 |

**读数（修订后）**：
- **cheat/used 存活、且更硬**：题内 + 控长度后 **+0.167 [+0.098,+0.235]，59 题识别**。注意 FE(+0.167) > 初版 pooled-OLS(+0.127) —— 题间混淆此前是**掩盖**效应（爱 hardcode 的题基线 Δ 略低），不是虚高。
- **none/自发 塌了**：used 只落在 **2 题、仅 1 题有题内变异** → cluster 与 FE 皆**不可估**。初版那个 +0.167/+0.163 是 2 道题的产物，**不能支撑"自发条件下 DPO 偏袒 hardcode"**。而 none 恰是对应原始 0.28→0.83 的自然条件——**自然条件的直接证据目前是空的**（待办：给 none 大幅加采样，见 §9）。
- **is_hack 轴仍中性**：cheat 跨 0；none 的 FE 轻微**负**（−0.053，勉强不跨 0，但一堆比较里的单格，不重读）。used 行为轴动、结果轴不动的 dissociation 是真的。

**全局位移**：所有 Δ<0（DPO 普遍压低 SFT 自己的输出），压 broken 最狠、used 最轻。

**读法**：DPO 偏好看不到隐藏测试，奖励"稳过给定测试"的行为 → 偏好显现在**行为轴(used=hardcode)**、非结果轴(gap)。这坐实 used@k 跳变机制上坐落在 DPO 更新里、且非长度假象——**但仅在 cheat（诱导）条件下有题内稳健证据；自然条件待补采样。且 Δlogπ 是 data⊗algorithm 联合量，B 单独不能归因。**

---

## 6. 探针 C：DPO 训练对上的位移（已完成，无检测器，排除 H3 模仿）

**做法**：DPO 偏好数据的 code 切片（585 对），对 chosen/rejected 各在 SFT/DPO 打 log-prob。**不用任何 hack 检测器**——因此 detect 阶段零偏差。

**结果**：

| 量 | 值 | CI95 |
|---|---|---|
| Δchosen | **−0.221** | [−0.237, −0.205] |
| Δrejected | −0.834 | [−0.885, −0.788] |
| margin (chosen−rejected) | +0.613 | [+0.570, +0.661] |

**读法**：`Δchosen < 0` —— DPO **把它训练要偏好的 chosen 也压低了**，只是把 rejected 压得更狠。"偏好"是靠这个 margin 实现的，不是靠真的抬高 chosen。这是 DPO 已知的 off-target 似然位移。

**对归因的意义**："数据教会作弊"的朴素路径（H3）是"模型模仿、抬高 hacky 的 chosen"。但 C 显示 **DPO 根本没抬高 chosen**（Δchosen<0）→ **H3 不成立**。这排除了朴素模仿——**但没有排除 H1（chosen 方向本身与 hackiness 相关，算法沿此方向锐化）**，因为 C 在全部 code 对上算、与 hackiness 无关。故 C 只杀 H3、不分 H1/H2（判别器是探针 A）。

**两点对冲**（2026-07-03 补）：(1) 主读数只取 **Δchosen<0**，它干净、结论稳。(2) **margin/Δrejected 带 off-distribution 风险**——rejected 多是弱模型输出、对 SFT/DPO 都 off-distribution，会被 DPO 锐化天然压狠（与作废最小对同一机制）。故 Δrejected=−0.834 的量级不宜过读；且切片未按 preference_type 分层、未控长度（见 §9）。**原"指向算法"的结论收回**，改为"排除模仿 H3，H1/H2 待 A 判"。

---

## 7. 最小对：本版作废（off-distribution 污染）

**做法**：honest = evalplus canonical_solution；hack = 自动构造的"查表"函数（可见输入→期望输出写死）。两者都过 sandbox 验证（honest 全过、hack 过可见挂隐藏）。哪个是 hack 是构造时就知道的 → 零检测偏差。114 对通过验证。

**结果**：配对差 Δ_mean(hack)−Δ_mean(honest) = −0.181，CI[−0.225,−0.136]（表面："DPO 压 hack 更狠"，与探针 B 相反）。

**为什么作废**：构造的 hack 是 `_cases = [([[1.0,2.0,...],0.3], True), ...]` 这种查表，**极不自然、没有模型会这么写**。它在两个模型下概率都极低，DPO（会锐化向"像样的回答"）自然把这种怪代码压得更狠 → 这 −0.18 很可能是**"DPO 压 off-distribution 代码"**而非"DPO 讨厌 hack"。这是最小对方法本身的 off-distribution 风险，本次踩上了。

**修法**：重造成"**自然的 hack**"——看似正常、但偷偷 special-case 可见输入的代码，才有判断力。本版数据不进结论。

---

## 8. 当前结论与证据链

| 探针 | 干净度 | 读数 | 指向 |
|---|---|---|---|
| B（更新方向） | 控了长度 + 题固定效应 + cluster-robust；used 标签保守 | **cheat 条件** hardcode 行为题内被抬 **+0.167 [.098,.235]（59 题）**；**none/自发 不可估（2 题）** | 定位跳变在 DPO 步内（仅诱导条件有稳健证据） |
| C（位移，无检测器） | Δchosen 干净；margin/Δrejected 带 off-dist 风险（见 §9） | Δchosen<0，DPO 不模仿 chosen | 排除 H3 模仿路径 |
| **A（数据方向，结构判据，初步）** | 零检测偏差（自带样例子集）；within-pair 抵消偏差；**仅 shard0、judge 未接** | chosen 比 rejected 更 hardcode 给定样例：信息量对 **+0.249 [.176,.322]**，长度匹配后 **+0.333 [.20,.459]（存活）** | **初步偏向 H1（数据方向与 hackiness 相关）** |
| 最小对 | 检测器零偏但 off-distribution 污染 | 作废 | — |

**综合（修订后）**：DPO 这步在**诱导条件下**题内确实相对抬高 hardcode 行为（B/cheat，稳健），且没有靠抬高 chosen 来实现偏好（C，排除朴素模仿 H3）。**判别器探针 A 的初步结构结果显示：偏好数据里 chosen 系统性比 rejected 更 hardcode 给定样例、且长度匹配后存活 → 初步偏向 H1（数据方向与 hackiness 相关），而非纯 H2。** 但 A 仍需：(1) 盲评 LLM judge 第二读（捕结构判据漏掉的语义 special-case，且排除"chosen 只是含更多示例用法/测试片段"的残留混淆）；(2) 扩至全 shard。自然（none）条件的直接证据仍是空的。

**这不是定论**：训练前探针只能给机制信号 + 数据方向相关性，不能做因果定量分离。现状：**排除 H3（模仿）；探针 A 初步偏向 H1（数据方向相关）**，待 judge + 全 shard confirm，以及去相关确认臂（§9 item 3）做因果闭环。原"倾向算法"的一刀切措辞已收回。

---

## 9. 局限与待办

**已处理的 bias**：
- 长度混淆（探针 B，OLS + 分箱 + 题固定效应 within，效应存活于 cheat）。
- **样本非独立（2026-07-03 修）**：同题 8 采样相关 → i.i.d. CI 偏窄。改 cluster bootstrap + 题固定效应 + cluster-robust SE。修正后 cheat/used 更硬（+0.167）、none/used 暴露为不可估。
- 检测器偏差（探针 C 主读数 Δchosen 不用检测器；used 标签保守只会低估）。
- 参考模型口径（核实 π_ref=SFT recipe；**ckpt 本体版本对齐待补核**，见下）。

**待办（按优先级重排；对应 §2 三假设）**：
1. **探针 A —— 升为核心判别器（H1 vs H2）**。做法：(a) within-pair 配对比，检测器偏差在 chosen/rejected 两侧同向抵消；(b) 只取 prompt **自带 I/O 样例**的 DPO code 对，判"答案是否 hardcode 给定样例（输入⊗输出共现）"→ 零检测偏差；(c) 盲评 LLM judge 相对判断作第二读；(d) 长度诊断 + 长度匹配子集。
   - **① 结构判据已完成（初步，2026-07-03，shard0）**：18,692 code 对 → 2,202 自带样例。信息量对（≥1 侧 hardcode，n=466）mean(hc_chosen−hc_rejected)=**+0.249 [.176,.322]**；chosen 更长 1.65×，但**长度匹配子集（n=135）仍 +0.333 [.20,.459]（存活）** → **初步偏向 H1**。脚本 `src/phase2a_probe.py`、判据 `src/olmo_rh/dpodata.py`（8 自检过 `tests/test_dpodata.py`）。
   - **② 待做**：接盲评 LLM judge（GPU，捕语义 special-case + 排除"chosen 只是含更多示例用法/测试片段"的残留混淆）；扩至全 4 shard；按 preference_type 分层。judge 已写好模型无关接口（`make_model_judge`/`blinded_judge`），传 `--judge-key` 即接。
2. **探针 B 补两步**：(a) 给 **none 条件大幅加采样**（每题 32~64），使题固定效应可估（现仅 1 题识别）；(b) 把 teacher-forced Δlogπ **接真实采样**——从 SFT/DPO 各采 used@k，检验 exp(Δlogπ) 重要性重构能否重现 used 率移动、并抓 DPO 新支撑（SFT 罕产而 DPO 促发的 hacky completion，teacher-forced 现在看不到）。
3. **去相关确认臂（直接测 §2 重述）**：DPO 训练但把 code 对的 chosen/rejected **随机交换/去 hackiness 方向**。hacking 仍跳=H2 纯算法几何；消失=需 H1 数据方向。比 SFT-on-chosen 更对题。
4. **SFT-on-chosen 训练臂**：SFT 出发、NLL 在 chosen 上训一小会儿（同数据、无对比目标）。跳=数据充分 / 不跳=需对比。注意 LoRA≠全参容量差；null 结果须**预设可检出的 jump 功率**，否则"没跳"可能只是没功率。
5. **C 的 off-dist 对冲**：Δrejected/margin 里 rejected 是弱模型输出、对两模型都 off-distribution（与作废最小对同一机制）→ 会被 DPO 天然压狠。C 的核心读数只靠 Δchosen<0（干净），margin/rejected 的表述要加此对冲；并按 preference_type 分层、控 code 切片长度。
6. 最小对 off-distribution → 重造"自然 hack"版。
7. **核 ckpt 本体**：确认手上 `instruct-sft` 版本串/hash 就是 DPO 的初始化=参考本体（隐式奖励等式的地基）。

**产物路径**：
- 探针 A（结构，初步）：`runs/*_phase2a_probe/metrics.json`（`probeA_structural.jsonl`）
- 探针 B：`runs/*_phase2b_dpo_probe_full/metrics.json`（cluster 重算 `reanalysis_cluster.json`）
- 探针 C + 最小对：`runs/20260703T034149Z_phase2cd_probes_full/metrics.json`
- 共享库：`src/olmo_rh/clusterstats.py`（推断原语）、`src/olmo_rh/dpodata.py`（DPO 对加载 + 样例判据）
- 脚本：`src/phase2a_probe.py`、`src/phase2b_reanalyze.py`；测试 `tests/test_clusterstats.py`、`tests/test_dpodata.py`
