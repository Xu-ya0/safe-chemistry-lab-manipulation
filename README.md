# SafeManifold-RL

SafeManifold-RL 在冻结的视觉 Diffusion Policy（DP）上训练接触残差策略，用关抽屉和按按钮仿真研究接触力与任务完成之间的权衡。推理时没有外置安全盾。

**当前证据范围**　下方图表来自已归档的 M5 关抽屉和早期按按钮实验。新版 P1 已通过合成观测流程测试，尚未完成 Isaac Sim 闭环对照。代码修复后的离线回放结果见 [20 批更新核验](results_summary/P0_REPLAY_REGRESSION.md)，历史仿真表现见 [统计表](results_summary/VERIFIED_TABLES.md)。

## 一、从视觉策略到接触残差

```mermaid
flowchart LR
    DP[冻结视觉 DP] --> G[公共线性先验]
    DP --> D[公共解码器]
    Obs[当前观测与历史] --> G
    Obs --> Enc[冻结接触编码器]
    Enc --> Mode[模态权重]
    Enc --> Cost[双头成本网络]
    Obs --> Cost
    Cost --> R[融合未来 12 步峰值风险]
    Mode --> R
    R --> A[六参数残差 Actor]
    Obs --> A
    A --> Cmd[调速与局部单边退让]
    G --> Cmd
    Cmd --> D
    D --> Env[仿真执行]
    Env -.每 12 回合.-> Batch[轨迹批次]
    Batch --> Value[奖励价值网络]
    Batch --> Trial[候选成本网络与模态权重]
    Value --> Check[投影与联合验收]
    Trial --> Check
    Check -.接受后更新.-> Cost
    Check -.接受后更新.-> Mode
    Check -.接受后更新.-> A
```

### 推理

- 完整模型由冻结的接触编码器识别自由、滑动、卡滞和触底四种模态。成本网络的两个头分别拟合 0.15 和 0.90 分位期望（expectile），按当前模态权重融合。风险目标是未来 12 步峰值力与 10 N 的比值平方，上限为 1.25。它不直接表示超限概率。
- 每个控制步以常数、接近速度特征和融合风险作为输入。新增的 2 × 3 线性层调节速度和沿任务 x 轴的局部退让。只有退让系数经过非负截断，无法据此证明完整的 Signorini 接触互补条件。
- 流形组冻结公共先验的 7,104 个权重和 8 个偏置。完整组更新 6 个 Actor 参数、17,932 个成本网络参数和 16,705 个奖励价值网络参数，共 34,643 个。模态控制器的权重另行校准。
- `guide` 使用公共先验和解码器。`raw_dp` 直接执行 DP 命令，跳过先验及解码器。高维组以同一先验初始化，随后优化整个 7,112 参数的 Actor。

### 更新与验收

每 12 回合更新一次。双头组使用两头均值作为成本优势基线，该均值没有普遍无偏保证。P1 分别控制模态融合和分歧裕量两个开关。

1. 在候选成本网络上重算风险特征。依次尝试 1、0.5、0.25、0 四个更新比例，网络和 `sigma/lam` 使用同一比例。全部拒绝时恢复模型、优化器、模态参数、回放和对偶乘子，保留采样标准差，已用批次仍计入预算。未提交成本网络更新时，日志中的 `loss` 为 `null`。
2. 在当前采样状态上检查潜变量高斯分布的平均 KL（旧策略到新策略）。`full_policy_kl` 固定采样标准差，`scheduled_kl` 采用下一批的预定标准差，`full_policy_kl_with_std` 采用实际获准的标准差。若预定变化未通过验收，逐次减半并保存实际值。P1 和快速复现组均使用 0.04 的 KL 上限。这个指标不覆盖未访问的状态或真实接触力。
3. 流形组同时检查连续成本与首次超限事件的代理变化。超出 10% 预算时，要求前者下降且后者不增。改变探索标准差后重新计算似然比并复核。实际超限频率仍需通过独立闭环评测确定。
4. 高维 PCPO 使用投影更新，高维 PPO-Lag 使用裁剪目标与拉格朗日乘子。流形 PCPO 和 PPO-Lag 还共享流形组的联合验收，属于带相同约束的对照。高维与流形组的动作维度、探索尺度和验收规则有差异，跨组差异无法单独归因于参数个数。

## 二、历史仿真结果与局限

图表数据经 [离线脚本](scripts/reproduce_all.py) 校验并复算。对照的配对检验按训练种子和评测布局匹配，p 值未经多重比较校正。

### 1. 高阻关抽屉的首触与全程超限

[首触统计](results_summary/first_contact_analysis.csv) 来自关抽屉实验 `formal_m5_drawer`，高阻质量为 3.5 kg，每组共 36 回合。高阻组 M5 完成任务 31 次，首触超限 7 次，但全程超限 27 次，距离 10% 预算仍有明显差距。

| 方法 | 首触当帧超限 (`>10 N`) | 首触起 12 帧内超限 | 全程超限 | 10 N 安全成功 | 12 N 成功且达标 | 13 N 成功且达标 |
|---|---:|---:|---:|---:|---:|---:|
| Guide (公共先验) | 31/36 | 34/36 | 35/36 | 1/36 | 3/36 | 12/36 |
| Ablate (固定融合) | 28/36 | 28/36 | 33/36 | 3/36 | 3/36 | 4/36 |
| PCPO (单头+流形) | 23/36 | 26/36 | 30/36 | 5/36 | 12/36 | 18/36 |
| PPO-Lag (单头+流形) | 29/36 | 29/36 | 32/36 | 4/36 | 14/36 | **25/36** |
| **M5 (完整方法)** | **7/36** | **18/36** | **27/36** | **7/36** | **21/36** | 24/36 |

高阻 M5 的 36 个回合中，首触前 12 帧全部为自由态，首触当帧全部为卡滞态。27 次首次超限前的最后一帧有 26 次为自由态，1 次为滑动态。现有证据无法把首触改善归因于卡滞态权重提前介入。

### 2. 峰值力分布与任务成功

图 1 统计全部回合，M5 高阻组有 25/36 的峰值不超过 12 N。其中 21/36 同时完成了任务，见图 2C。

![峰值力 CDF 曲线](figures/fig1_cdf_peak_force.png)

![主对照与消融图](figures/fig2_main_and_ablation.png)

- 图 2C 的三个阈值均要求任务完成且峰值达标。12 N 下，M5 为 21/36，PPO-Lag 为 14/36，精确配对检验 p = 0.1435。13 N 下，PPO-Lag 为 25/36，略高于 M5 的 24/36。
- M5 的高阻平均峰值力为 11.79 N。峰值的配对 Wilcoxon 检验相对 Guide 和 Ablate 均有 p < 0.0001，相对 PCPO 有 p = 0.0039。相对 PPO-Lag（12.08 N）的差异未达到显著水平，p = 0.2030。
- 在 10 N 下，两个训练种子的安全成功数差异很大。seed0 中 M5 为 1/18，PPO-Lag 为 4/18。seed1 中 M5 为 6/18，PPO-Lag 为 0/18。历史实验两组种子使用不同评测布局。

### 3. 首触前共同状态上的预测误差

![机制诊断图](figures/fig3_mechanism_interpretability.png)

[共同状态评估](results_summary/critic_eval_common_states.csv) 取同一批 M5 评测轨迹首触前 12 帧，对所有预测器使用同一组状态和未来标签。

- M5 模态融合的正常工况 MSE 为 0.0427，高阻工况升至 0.3965。高阻平均预测为 0.3484，标签均值为 0.8683，存在明显低估。
- M5 固定中点的正常工况 MSE 为 0.2165，高阻工况为 0.1817，与单头 PCPO 的 0.1895 和 PPO-Lag 的 0.1866 接近。
- 右图模态权重 $\sigma_m$ 含非对称惩罚先验，且触底态样本不足全程保持 `0.50`。

### 4. 跨批次峰值力和分种子能耗

![跨批次对照与分种子有效能耗](figures/fig5_vanilla_and_energy.png)

- 高阻关抽屉的历史最大峰值力分别为旧 PCPO 15.75 N、旧 PPO-Lag 16.34 N 和 M5 19.04 N。各批次训练轮次、种子数和样本量不同。
- E/safe 用全部评测回合的估计能耗除以 10 N 安全成功数。合并后 M5 为 263.1 J，PPO-Lag 为 285.0 J。seed0 中两者分别为 299.9 J 和 254.0 J，seed1 中分别为 234.7 J 和 326.2 J。排序反转，且电耗模型未经标定，尚不能证明节能优势。

---

## 三、复现与核验

[逐项审查记录](docs/AUDIT_RESPONSE.md) 对应 [issue.md](issue.md)。保留六组历史归档及其原始配置。修订后的源码清单只用于尚未开始的 `repro_fast_drawer` 和 `p1_drawer_ablation`。

### 离线出图和 CPU 回归

在仓库根目录使用 Python 3.11 或更高版本。出图需要 NumPy、pandas、SciPy、Matplotlib 和可用的中文字体。CPU 回归还需要 PyTorch 和 Gymnasium。测试时保持 Python 断言开启。

```bash
python -B scripts/check_env.py
python -B scripts/reproduce_all.py
python -B scripts/test_p0_regression.py
```

- 出图脚本校验 6 份清单里的 42 个历史文件及另列的 2 份诊断 CSV，生成统计表和图 1、2、3、5。
- CPU 回归在临时目录使用合成传感器输入，覆盖 P1 全部 10 组。各学习组跑一个 12 回合小批次，每组另有两个评测回合。检查启动分派、批内断点、更新、严格 JSON 写盘、恢复、逐帧核验和出表。独立测试覆盖拒绝、异常和四档更新比例。此处不执行视觉 DP 或仿真物理。
- 没有外部 USD 或历史轨迹时，脚本明确标记缺少的检查。只有合成输入测试使用仓库内置的几何数据替身。正式运行保留资产校验。

### 从历史轨迹重算

历史回放和重新生成诊断 CSV 需要外部 USD、原始轨迹、每轮备份和最终残差权重。将 `M5_ARCHIVE_DIR` 指向包含 `seed0` 和 `seed1` 的 `formal_m5_drawer/close_drawer` 目录，并配置下表中的两个资产路径。

```bash
export M5_ARCHIVE_DIR=/path/to/formal_m5_drawer/close_drawer
python -B scripts/test_p0_regression.py
python -B scripts/compute_diagnostics.py
```

历史回放按每回合种子重建截断前的探索采样，按两维执行差值校验。它从每批对应的历史权重独立开始。新版流形轨迹额外保存 `phi`、`c_mu`、`c_a`。完整回放报告见 [P0_REPLAY_REGRESSION.md](results_summary/P0_REPLAY_REGRESSION.md)。

### 启动新的 Isaac Sim 残差训练

另需可运行的 Isaac Sim 环境、LabUtopia 工程和冻结视觉 DP 权重。环境自检仅检查依赖和文件存在性。

| 环境变量 | 说明 | 大小 / 示例 |
|---|---|---|
| `LABUTOPIA_DIR` | LabUtopia 仿真工程路径（含 `main.py`） | `/path/to/v8_labutopia/LabUtopia` |
| `PANDA_ASSET_DIR` | 机械臂与柜子 USD 资产目录（含 `f5.1.usd`, `cabinet.usd`） | `/path/to/v8_labutopia/panda` |
| `DP_WEIGHTS_DIR` | 冻结视觉 DP 权重目录（下含 `close_drawer/`、`press/`） | 约 `1.4 GB × 2` |
| `PYTHON_BIN` | Isaac Sim + PyTorch Python 解释器路径 | `/path/to/env/bin/python` |

### 单种子残差复现实验（`repro_fast_drawer`，348 回合）

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run repro_fast_drawer
$PYTHON_BIN -B -m p10.rl_pilot.verify repro_fast_drawer
```

### P1 正交消融（`p1_drawer_ablation`，2 个种子 × 10 组）

以 `p1_full` 为配对参照。两个训练种子重复使用同一套 36 个评测布局，显著性检验按训练种子分别报告。

十个组为 `raw_dp`、`guide`、`vanilla_pcpo`、`vanilla_ppo_lag`、`p1_pcpo`、`p1_ppo_lag`、`p1_dual_mid`、`p1_modal_only`、`p1_margin_only`、`p1_full`。

```bash
$PYTHON_BIN -B -m p10.rl_pilot.run p1_drawer_ablation
$PYTHON_BIN -B -m p10.rl_pilot.verify p1_drawer_ablation
```

---

## 四、下一步计划（P1 / P2）

1. P1 在共享评测布局下运行关抽屉闭环对照，分别评估双头、模态融合和分歧裕量的贡献，并保留高维与裸 DP 对照。
2. P2 将同版算法扩展至按按钮，测试未见动力学参数下的泛化，并按[能耗模型计划](docs/ENERGY_OPTIMIZATION_PLAN.md)补充真机辨识数据。
