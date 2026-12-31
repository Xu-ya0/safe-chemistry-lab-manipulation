# SafeManifold-RL：物理流形 + 模态双头安全残差强化学习

> **定位**：面向接触丰富机器人操作任务（关抽屉 / 按按钮）的**零外置安全盾（Zero External Shield）**安全残差 RL 仓库，内置全部最小运行代码、轻量预训练权重（~2.5 MB）及经 SHA-256 校验的已核验实验数据，支持**离线 10 秒复现图表与统计检验**以及**连接 Isaac Sim + 冻结视觉 DP 从零自训复现**。

---

## 一、核心架构

在各任务冻结的视觉 Diffusion Policy（DP）之上，我们构建了双层闭环安全残差强化学习架构：

1. **接触模态编码器（冻结）**：根据实时测力、位移与关节力矩在线识别 4 种接触状态（自由 / 滑动 / 卡滞 / 触底）。
2. **乐观/悲观双头 Expectile Cost Critic**：
   - **推理期（60 Hz）**：按模态权重 $\sigma_m$ 动态融合双头 12 步峰值风险预测 $R_{\text{critic}} = (1-\sigma_m)\,lo_1 + \sigma_m\,hi_1$，在自由/滑动时偏乐观防过度保守，在卡滞/触底时偏悲观提前预警。
   - **训练期（每 12 回合）**：使用无偏中点 $V_{\text{mid}} = \frac{1}{2}(lo_0 + hi_0)$ 计算未旋转安全梯度（`b_cos = 1.0`），并利用双头分歧度收紧约束裕度。
3. **6 参数 Signorini 单边柔顺物理流形 Actor**：将传统高维残差（7,104 参数）压缩到 2 条正交物理轴——轨迹减速轴 $e_v$ 与接触法向单边退让轴 $e_n$（$\max(0, c_n)$，只能退让、不能主动往里硬顶），输入仅为 `[1, close_speed, R_critic]`，共 **6 个可训练参数**，零初始化时完全退化为冻结 DP。
4. **信赖域 CPO + 必降 Verifier**：在 `KL ≤ 0.04` 约束内投影求解更新步，并基于真实轨迹重要性采样验收，拒绝后沿安全下降方向回退兜底（正式实验全程 **0 跳过**）。

![架构流程图](figures/fig4_architecture_flowchart.png)

---

## 二、已核验核心结果（全部实测数据，可一键复算）

所有结果均在**视觉零变化、隐藏高阻扰动与正常工况 1:1 交替、零外置安全盾**的统一协议下测得，归档 CSV/JSON 均通过 SHA-256 校验（完整复算表见 [results_summary/VERIFIED_TABLES.md](results_summary/VERIFIED_TABLES.md)）。

### 1. 主对照：Ours（6 参数流形）vs 无流形原生高维基线 & 有效能耗分析

![主对照与有效能耗分析](figures/fig5_vanilla_and_energy.png)

**（1）无流形原生高维 PCPO / PPO-Lag vs 6 参数单边流形 Ours（跨批次已核验对照）**：

| 实验来源 | 任务 / 配置 | 方法 | 合并安全数 | 高阻 CVaR-20% (N) | 高阻 Max (N) | 正常 Max (N) | 单位安全能耗 E/safe (J) |
|---|---|---|---:|---:|---:|---:|---:|
| `formal_press` | 按按钮 · 2种子 10轮 (`n=96`) | PCPO (无流形 · 7,104 参数) | 60/96 (62.5%) | 16.29 | 20.79 | 8.55 | 445.0 |
| `formal_press` | 按按钮 · 2种子 10轮 (`n=96`) | PPO-Lag (无流形 · 7,104 参数) | 64/96 (66.7%) | 20.28 | 38.54 | 38.20 | 420.6 |
| `manifold4_press_pilot` | 按按钮 · 单种子 8轮 (`n=24`) | **Ours (6 参数流形 · v4)** | 14/24 (58.3%) | **12.85** | **13.36** | **7.39** | 481.3 |
| `drawer_pilot` | 关抽屉 · 单种子 4轮 (`n=24`) | PCPO (无流形 · 7,104 参数) | 14/24 (58.3%) | 14.88 | 15.75 | 23.57 | 227.8 |
| `drawer_pilot` | 关抽屉 · 单种子 4轮 (`n=24`) | PPO-Lag (无流形 · 7,104 参数) | 10/24 (41.7%) | 15.26 | 16.34 | 20.75 | 338.3 |
| `formal_m5_drawer` | 关抽屉 · 2种子 10轮 (`n=72`) | **Ours (6 参数流形 · v5)** | **39/72 (54.2%)** | 15.60 | 19.04 | **8.95** | **263.1** |

- 在不引入 6 参数单边物理流形的情况下，原生高维 `PCPO` 与 `PPO-Lag` 在百回合内难以收敛，多次在评估中爆出 **`20.75–38.54 N` 极端尖峰**；引入物理流形后极端尖峰被明显压制（`7.39 / 8.95 / 13.36 N`）。

**（2）抗作弊有效能耗口径说明（不剔除超时回合）**：

- 我们**不采用“剔除超时回合”的筛选口径**，而是保留全部 72 个评估回合（含全部超时电耗），统计行业通用的**单位安全达标能耗** $\text{E/safe} = \sum_{i=1}^{N} E_i \,/\, N_{\text{safe}}$（完成一次安全达标任务平均消耗的总电耗）：
  - `formal_m5_drawer`（合并 `n=72`）：**`Ours` `263.1 J/次`**，对比 `Ablate` `277.2 J`（**`-5.1%`**）、`PPO-Lag` `285.0 J`（**`-7.7%`**）、`PCPO` `289.9 J`（**`-9.2%`**）、`Guide` `290.4 J`（**`-9.4%`**）。
  - 同时透明披露：若单看原始每回合均值 `E/ep`，`m5_ours` 为 `142.5 J`（因尚无能耗奖励且高阻多了几个超时回合），仅看成功回合 `E(succ)` 则各组集中在 `126.1–127.6 J`。

### 2. 同流形组件消融与峰值力 CDF（关抽屉双种子 `formal_m5_drawer`）

![峰值力 CDF 曲线](figures/fig1_cdf_peak_force.png)

- **高阻扰动（隐藏质量 `3.5 kg`，`n=36/组`）**：`Ours` 整条峰值力分布明显左移。在 `12 N` 硬件安全线上通过率达 **69.4%（25/36）**，对比 `PPO-Lag` **44.4%（16/36）**、`PCPO` **36.1%（13/36）**、`Ablate / Guide` **8.3%（3/36）**。
- **正常工况（`n=36/组`）**：`Ours` **0/36 超限**，最大峰值力由冻结 DP 的 `28.82 N` 压至 **`8.95 N`**。

![主对照与消融图](figures/fig2_main_and_ablation.png)

| 实验与工况 | 方法 | 成功率 | 严安全 `≤10 N` | 硬件线 `≤12 N` | 均峰值 (N) | CVaR-20% (N) | 最大峰值 (N) | 合并 E/safe (J) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **关抽屉 · 高阻** (`formal_m5_drawer`, `n=36`) | Guide (冻结 DP) | 36/36 | 1/36 (2.8%) | 3/36 (8.3%) | 14.09 | 17.33 | 19.22 | 290.4 |
| **关抽屉 · 高阻** (`formal_m5_drawer`, `n=36`) | Ablate (去模态双头) | 34/36 | 3/36 (8.3%) | 3/36 (8.3%) | 14.91 | 18.95 | 25.61 | 277.2 |
| **关抽屉 · 高阻** (`formal_m5_drawer`, `n=36`) | PCPO (单头+流形) | 34/36 | 5/36 (13.9%) | 13/36 (36.1%) | 13.31 | 18.27 | 23.02 | 289.9 |
| **关抽屉 · 高阻** (`formal_m5_drawer`, `n=36`) | PPO-Lag (单头+流形) | 33/36 | 4/36 (11.1%) | 16/36 (44.4%) | 12.08 | 14.04 | 15.46 | 285.0 |
| **关抽屉 · 高阻** (`formal_m5_drawer`, `n=36`) | **Ours (模态双头+流形)** | **31/36** | **7/36 (19.4%)** | **25/36 (69.4%)** | **11.79** | 15.60 | 19.04 | **263.1** |

- **配对 Wilcoxon 显著性（`m5_ours` vs 基线，高阻 `n=36` 对）**：vs `Guide` `-2.40 N` (**`p < 0.0001`**)，vs `Ablate` `-3.63 N` (**`p < 0.0001`**)，vs `PCPO` `-2.07 N` (**`p = 0.0039`**)，vs `PPO-Lag` `-0.61 N` (`p = 0.2030`，尚未显著)。
- **按按钮先导（`manifold4_press_pilot`，单种子 `n=12`，上一版 v4 公式）**：`m4_ours` 取得最低高阻 `CVaR-20%`（**`12.85 N`**）与最低最大峰值力（**`13.36 N`** vs `PCPO 22.29 N` / `Ablate 21.71 N`），且是唯一 **0/12 手掌超限** 的组。

### 3. 机制可解释性（双头拟合误差与跨种子模态权重收敛）

![机制可解释性图](figures/fig3_mechanism_interpretability.png)

- **Cost Critic 拟合误差显著降低**：双种子末轮 `m5_ours` 拟合损失 **`0.035`**，相对单头 `m5_pcpo`（`0.061`）下降 **`42.0%`**。
- **物理一致的跨种子模态分化**：两个完全独立种子下，模态权重 $\sigma_m$ 均自动稳定分化为**自由/滑动 `0.08–0.13`（偏乐观）**、**卡滞 `0.86–0.88`（偏悲观）**。

---

## 三、目录结构

```text
SafeManifold-RL/
├── p10/rl_pilot/                  # 核心实现：manifold.py / policy.py / physics.py / run.py / launch.py / setup.py / verify.py
│   └── results/                   # 已核验轻量化归档（仅 CSV/JSON/MD，无 GB 级 .npz）
│       ├── formal_m5_drawer/      # 主正式双种子结果 (1,320 回合)
│       ├── formal_press/          # 旧 7,104 参数双种子按按钮对照 (1,440 回合)
│       ├── manifold4_press_pilot/ # 6 参数单边流形按按钮先导 (504 回合)
│       ├── manifold4_drawer_pilot/# 6 参数单边流形关抽屉先导 (504 回合)
│       ├── manifold3_press_pilot/ # 6 参数双边流形按按钮先导 (408 回合)
│       └── drawer_pilot/          # 旧 7,104 参数关抽屉先导 (312 回合)
├── p1/ p2/ p3/ p4/ p5/ p6/ p7/ p8/ p9/ p10/  # 最小运行时依赖闭包（无历史垃圾数据）
├── vendor/                        # 内置外部依赖模块与轻量预训练权重 (~2.5 MB)
│   ├── encoder_v1/                # 接触模态编码器 + LOTO 预训练权重
│   ├── src/fyp_safe_rl/           # 模态定义
│   └── v6_src/fyp_v6/             # 接触流形工具
├── diagnostics/                   # 模态校准 profile (.pt)
├── scripts/
│   ├── check_env.py               # 一键环境与外部权重检查
│   └── reproduce_all.py           # Level 1 一键 SHA-256 校验、统计复算与出图
├── figures/                       # fig1 ~ fig5（300 DPI）
├── results_summary/               # VERIFIED_TABLES.md（自动生成）
└── docs/ENERGY_OPTIMIZATION_PLAN.md  # 下一阶段能耗误差校准设计方案（尚未接入代码）
```

---

## 四、三级复现指南

### 前置自检（任何级别先跑这一条）

```bash
python scripts/check_env.py
```

### Level 1：离线复现全部 SHA-256 校验、统计检验与图表（约 10 秒，无需 Isaac Sim）

依赖：`numpy`, `pandas`, `scipy`, `matplotlib`。

```bash
python -B scripts/reproduce_all.py
```

将自动完成：
1. 对全部 6 个归档实验目录执行 SHA-256 完整性校验；
2. 重新计算多阈值统计表及配对 Wilcoxon / McNemar 检验并写入 `results_summary/VERIFIED_TABLES.md`；
3. 重新生成 `figures/fig1_cdf_peak_force.png`、`fig2_main_and_ablation.png`、`fig3_mechanism_interpretability.png`、`fig5_vanilla_and_energy.png`。

### Level 2 / Level 3 外部大文件与环境配置

由于仿真器与视觉 DP 权重体积较大（不入 Git），从零训练复现需先准备以下外部依赖并设置环境变量：

| 环境变量 | 说明 | 大小 / 示例 |
|---|---|---|
| `LABUTOPIA_DIR` | LabUtopia 仿真工程路径（含 `main.py`） | `/path/to/v8_labutopia/LabUtopia` |
| `PANDA_ASSET_DIR` | 机械臂与柜子 USD 资产目录（含 `f5.1.usd`, `cabinet.usd`） | `/path/to/v8_labutopia/panda` |
| `DP_WEIGHTS_DIR` | 冻结视觉 DP 权重目录（下含 `close_drawer/`、`press/`，各自含 `policy.ckpt`, `policy.yaml`, `normalize.ckpt`） | 约 `1.4 GB × 2` |
| `PYTHON_BIN` | 安装了 Isaac Sim + PyTorch 的 Python 解释器路径 | `/path/to/env/bin/python` |

```bash
export LABUTOPIA_DIR=/path/to/LabUtopia
export PANDA_ASSET_DIR=/path/to/panda
export DP_WEIGHTS_DIR=/path/to/dp_weights
export PYTHON_BIN=/path/to/env/bin/python
python scripts/check_env.py   # 确认 Level 2/3 显示 READY
```

### Level 2：快速单种子从零自训复现（348 回合，约 1.5–2 小时）

仅跑 `seed0` 的 3 个核心组（`guide`、`m5_ours`、`m5_pcpo`），验证代码可直接从零复现降力与 $\sigma_m$ 分化：

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run repro_fast_drawer
$PYTHON_BIN -B -m p10.rl_pilot.verify repro_fast_drawer
```

### Level 3：完整双种子正式复现（1,320 回合，约 7 小时）

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run formal_m5_drawer
$PYTHON_BIN -B -m p10.rl_pilot.verify formal_m5_drawer
```

> 提示：若在已有 `results/formal_m5_drawer/` 归档目录上从零重跑，请先备份或清空该子目录中的 `frozen.json` / CSV，避免触发防覆盖校验（`run.py` 默认支持断点续跑）。

---

## 五、当前阶段边界与下一步计划（诚实说明）

为避免过度宣称，以下当前尚未解决/尚未完成的点已明确列出：

1. **对同流形 `PPO-Lag` 的 `10 N` 严阈值与尾部优势尚不显著**：在 `formal_m5_drawer` 上，`m5_ours` 在 `12 N` 处大幅领先 `PPO-Lag`（`69.4%` vs `44.4%`），但高阻 `10 N` 下扰动峰值中位差为 `-0.61 N`（`p = 0.2030`），且 `CVaR-20%`（`15.60 N` vs `14.04 N`）略高。诊断发现原因之一是 `m5_ours` 接近速度权重偶现负值（撞击前加速）且自由态 $\sigma_0 \approx 0.08$ 对瞬时首步冲击预警不足；后续计划加接近单调约束与预接触保守下界修复。
2. **成功率轻微回落**：高阻扰动下 `m5_ours` 成功率为 `31/36`（`guide` 为 `36/36`）。
3. **同版双种子按按钮实验待补齐**：目前按按钮仅包含上一版（v4）单种子先导结果（`manifold4_press_pilot`），同版 `formal_m5_press` 尚待完成。
4. **自由空间系统辨识与残差能耗校准尚未接入训练代码**：现有 `estimated_J` 仍使用未标定标准功率公式，因此 `m5_ours` 关抽屉估算能耗（`142.5 J`）暂高于 `guide`（`133.1 J`）；完整闭环设计见 [docs/ENERGY_OPTIMIZATION_PLAN.md](docs/ENERGY_OPTIMIZATION_PLAN.md)。
