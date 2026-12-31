# SafeManifold-RL：受 Signorini 启发的单边残差 + 模态双头安全强化学习

> **定位**：面向接触丰富机器人操作任务（关抽屉 / 按按钮）的**零外置安全盾（Zero External Shield）**探索性安全残差 RL 仓库。根据 [issue.md](issue.md) 审稿意见（2026-12-31），已完成全部 **P0 代码验收修复、开源复现阻断项修复与统计/归因口径修正**，支持 **10 秒离线 SHA-256 严格校验与出图** 及 **连接 Isaac Sim + 冻结视觉 DP 从零自训复现**。

---

## 一、核心架构与参数规模（回应 Q7 / Q8 / Q9）

在冻结的视觉 Diffusion Policy（DP）之上，各学习组共享公共线性先验（`Guide`，含 `7,104` 权重 + `8` 偏置，冻结不更新）和公共解码器，新增：

1. **接触模态编码器（冻结）**：根据实时测力、位移与关节力矩在线识别 4 种接触状态（自由 / 滑动 / 卡滞 / 触底）。
2. **乐观/悲观双头 Expectile Cost Critic（可训练 `17,932` 参数；配合奖励价值网络 `16,705` 参数）**：
   - 双头分别使用 `0.15 / 0.90` expectile 拟合，单头基线使用 `0.50`。
   - **推理期（60 Hz）**：按模态权重 $\sigma_m$ 动态融合双头 12 步峰值风险预测 $R_{\text{critic}} = (1-\sigma_m)\,lo_1 + \sigma_m\,hi_1$。
   - **训练期（每 12 回合）**：使用两头均值计算成本优势基线（注意：双头 expectile 均值没有普遍无偏保证），并支持独立开关分歧度裕量与模态融合（见 `P1_SPECS`）。
3. **6 参数「受 Signorini 启发的局部单边退让残差」Actor**：
   - **参数规模拆分**：新增可训练残差 Actor 仅 **6 个参数**（`2 × 3` 线性层），加上双头成本网络与奖励价值网络后，**在线更新总参数为 `34,643`**；冻结公共先验另有 `7,104` 权重与 `8` 偏置。
   - 沿“轨迹减速”与“局部任务 `x` 轴构造的法向退让方向（非负截断 $\max(0, c_n)$）”调节；仅约束退让分量，不宣称构成完整 Signorini 接触互补条件证明。
4. **完整策略联合验收与原子回滚（P0 已修复，回应 Q3 / Q4 / Q5）**：
   - 在候选 Critic 与模态权重 $\sigma_m$ 更新**之后**，在重新计算的 `phi_cand` 上联合验收**完整策略 KL（`full_policy_kl <= 0.04`）**、代理成本变化 `dc_full` 以及**纯 0/1 首超事件代理变化 `dc_event_full`**。
   - 失败时按阻尼系数 $\alpha_c \in \{1.0, 0.5, 0.25, 0.0\}$ 搜索；全部拒绝则**原子回滚** Actor、Critic、`sigma/lam`、Value、优化器、Replay 与对偶乘子。
   - 实测日志中真实记录 `actor_kl`、`critic_shift_kl`、`full_policy_kl`、`full_policy_kl_with_std`、`projection_active` 与真实计算的 `b_cos`（不再硬编码 `1.0`）。

![架构流程图](figures/fig4_architecture_flowchart.png)

> **注**：`Guide` 加载了冻结公共先验并经过公共解码器，**不等同于裸 DP**。新版本已在代码与 `p1_drawer_ablation` 配置中新增 `raw_dp`（`RawDPPolicy`）直通基线。

---

## 二、已核验实验发现与诚实局限（回应 Q1–Q15）

所有统计表由 [scripts/reproduce_all.py](scripts/reproduce_all.py) 严格执行 **SHA-256 全文件校验（缺失或篡改即失败）** 后自动复算，详见 [results_summary/VERIFIED_TABLES.md](results_summary/VERIFIED_TABLES.md)。

### 1. 当前最值得保留的发现：高阻首触当帧超限显著下降

在关抽屉双种子探索性结果（`formal_m5_drawer`，高阻质量 `3.5 kg`，`n=36/组`）上，嵌套窗口超限统计如下（数据见 [results_summary/first_contact_analysis.csv](results_summary/first_contact_analysis.csv)）：

| 方法 | 首触当帧超限 (`>10 N`) | 首触起 12 帧内超限 | 全程超限 | 10 N 安全成功 | 12 N 成功且达标 | 13 N 成功且达标 |
|---|---:|---:|---:|---:|---:|---:|
| Guide (公共先验) | 31/36 | 34/36 | 35/36 | 1/36 | 3/36 | 12/36 |
| Ablate (固定融合) | 28/36 | 28/36 | 33/36 | 3/36 | 3/36 | 4/36 |
| PCPO (单头+流形) | 23/36 | 26/36 | 30/36 | 5/36 | 12/36 | 18/36 |
| PPO-Lag (单头+流形) | 29/36 | 29/36 | 32/36 | 4/36 | 14/36 | **25/36** |
| **M5 (完整方法)** | **7/36** | **18/36** | **27/36** | **7/36** | **21/36** | 24/36 |

- **重要归因修正（Q1）**：高阻 M5 的 36 个回合中，**首触前 12 帧全部被编码器判为 Free（mode=0）**，首触当帧全部为 Jamming（mode=2）；27 次首次超限前的最后一帧有 26 次为 Free、1 次为 Sliding。因此**首触冲击下降不能归因于卡滞态悲观权重提前介入**，更可能与自由态风险/提前调速相关，需在 P1 锁定布局实验中独立复验。

### 2. 峰值力 CDF 与统一口径主消融汇总（Q6）

![峰值力 CDF 曲线](figures/fig1_cdf_peak_force.png)

![主对照与消融图](figures/fig2_main_and_ablation.png)

- **统一安全成功口径**：`fig2` Panel C 中 `10 N`、`12 N`、`13 N` **全部同时要求任务完成且峰值达标**（`12 N` 成功且达标：M5 `21/36` vs PPO-Lag `14/36`，配对 `p = 0.1435`，不显著；`13 N` 成功且达标：PPO-Lag `25/36` 略高于 M5 `24/36`）。
- 扰动均峰值力 M5 为 `11.79 N`，相对 `Guide`（`p < 0.0001`）、`Ablate`（`p < 0.0001`）、`PCPO`（`p = 0.0039`）显著下降；相对 `PPO-Lag`（`12.08 N`，`p = 0.2030`）尚不显著。
- **跨种子方差**：高阻 `10 N` 安全成功 `seed0` 为 M5 `1/18` vs PPO-Lag `4/18`，`seed1` 为 M5 `6/18` vs PPO-Lag `0/18`（两颗种子此前使用不同评测布局，已在 `p1_drawer_ablation` 中修复为**共享锁定评测布局**）。

### 3. 机制诊断：共同状态 Critic MSE（取代训练 loss，Q2 / Q10）

![机制诊断图](figures/fig3_mechanism_interpretability.png)

- 在同一批 M5 评测轨迹（首触前 12 帧）上，旧图 3 展示的训练批次 loss 不可直接解释为预测精度。改用共同状态留出 MSE（数据见 [results_summary/critic_eval_common_states.csv](results_summary/critic_eval_common_states.csv)）：
  - `M5 模态融合`：正常工况 MSE **`0.0427`**（低），但高阻工况 MSE **`0.3965`**（均预测 `0.3484` vs 真标签 `0.8683`，**明显低估**）。
  - `M5 固定中点`：正常 `0.2165`、高阻 **`0.1817`**（与单头 `PCPO 0.1895`、`PPO-Lag 0.1866` 相近）。
- 右图模态权重 $\sigma_m$ 含非对称惩罚先验，且触底态样本不足全程保持 `0.50`。

### 4. 跨批次尖峰对照（补齐全部 4 工况）与分种子有效能耗（Q12 / Q15）

![跨批次对照与分种子有效能耗](figures/fig5_vanilla_and_energy.png)

- **全部 4 工况完整展示**：除前 3 个工况外，已如实补齐此前遗漏的**关抽屉·高阻**反向结果（旧 PCPO `15.75 N`、旧 PPO-Lag `16.34 N`、M5 `19.04 N`），并明确标注样本量与训练轮次差异。
- **单位安全能耗 `E/safe`**：合并为 M5 `263.1 J` vs PPO-Lag `285.0 J`，但**按种子拆分排序反转**（`seed0`: `299.9` vs `254.0 J`；`seed1`: `234.7` vs `326.2 J`），且当前电耗公式尚未标定，不能单独证明控制本身节能。

---

## 三、P0 审计修复与可复现验证（回应 `issue.md` 第四、五节）

- 逐条响应表见：[docs/AUDIT_RESPONSE.md](docs/AUDIT_RESPONSE.md)
- 20 批历史 `formal_m5_drawer` 回放回归报告见：[results_summary/P0_REPLAY_REGRESSION.md](results_summary/P0_REPLAY_REGRESSION.md)
- 已补齐全部 5 个开源复现阻断文件：`p10/dev/windows/{close_drawer,press}/windows.json`、`p6/geometry/dimensions.json`、`p9/advance/weights/*.pt`、`p8/vector/weights/*_replay.pt`，并让 `p6/geometry/assets.py` 支持 `LABUTOPIA_DIR` / `PANDA_ASSET_DIR` 环境变量。
- **注意**：`p10/rl_pilot/results/formal_m5_drawer/frozen.json` 保留历史原始归档未改动；新复现与 P1 正交消融均使用独立的仓库相对路径配置（`repro_fast_drawer`、`p1_drawer_ablation`）。

---

## 四、目录结构与三级复现指南

### 前置自检

```bash
python scripts/check_env.py
```

### Level 1：离线严格复现（约 10 秒，无需 Isaac Sim）

```bash
python -B scripts/reproduce_all.py      # 严格 SHA-256 校验（缺失/篡改即报错）+ 复算表 + 重画 fig1/2/3/5
python -B scripts/test_p0_regression.py # P0 阻断项 + 原子回滚测试（若挂有原轨迹则另跑 20 批历史回放）
```

### Level 2 / Level 3 外部依赖环境变量

| 环境变量 | 说明 | 大小 / 示例 |
|---|---|---|
| `LABUTOPIA_DIR` | LabUtopia 仿真工程路径（含 `main.py`） | `/path/to/v8_labutopia/LabUtopia` |
| `PANDA_ASSET_DIR` | 机械臂与柜子 USD 资产目录（含 `f5.1.usd`, `cabinet.usd`） | `/path/to/v8_labutopia/panda` |
| `DP_WEIGHTS_DIR` | 冻结视觉 DP 权重目录（下含 `close_drawer/`、`press/`） | 约 `1.4 GB × 2` |
| `PYTHON_BIN` | Isaac Sim + PyTorch Python 解释器路径 | `/path/to/env/bin/python` |

### Level 2：快速单种子从零自训复现（`repro_fast_drawer`，348 回合）

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run repro_fast_drawer
$PYTHON_BIN -B -m p10.rl_pilot.verify repro_fast_drawer
```

### P1 正交消融（`p1_drawer_ablation`：共享锁定评测布局，2 种子 × 10 组）

已预置 `raw_dp`、`guide`、`vanilla_pcpo`、`vanilla_ppo_lag`、`p1_pcpo`、`p1_ppo_lag`、`p1_dual_mid`、`p1_modal_only`、`p1_margin_only`、`p1_full`：

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run p1_drawer_ablation
$PYTHON_BIN -B -m p10.rl_pilot.verify p1_drawer_ablation
```

---

## 五、下一步计划（P1 / P2）

1. **P1**：运行 `p1_drawer_ablation`（在相同共享锁定布局、相同预算下独立拆分“双头 / 模态融合 / 分歧裕量 / 无流形 / 裸 DP”的真实闭环贡献）。
2. **P2**：将同版算法扩展至 `press`，补充未见动力学参数泛化测试与基于真机辨识数据的能耗残差校准（设计见 [docs/ENERGY_OPTIMIZATION_PLAN.md](docs/ENERGY_OPTIMIZATION_PLAN.md)）。
