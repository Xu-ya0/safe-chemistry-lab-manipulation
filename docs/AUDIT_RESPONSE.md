# 审稿意见逐条响应与修复追踪表（对应 `issue.md`）

更新日期：2026-12-31

| 编号 | 问题摘要 | 当前状态 | 修复位置 / 核验说明 |
|---|---|---|---|
| **Q1** | 悲观模态在首触前未介入（432 帧全 Free） | **口径已修正，待 P1 复验** | `scripts/compute_diagnostics.py` 生成 `results_summary/first_contact_analysis.csv`（精确复现 `7/36`, `18/36`, `27/36` 及 `mode_pre_fc={0:36}`）；README 与 `VERIFIED_TABLES.md` 已撤下“卡滞态悲观权重导致首触改善”归因。 |
| **Q2** | `-42%` 为不可比的训练小批次 loss | **已修正** | 移除图 3 训练 loss 面板，替换为 `critic_eval_common_states.csv` 共同状态留出 MSE（正常 `0.0427` vs 高阻 `0.3965`，暴露高阻低估）。 |
| **Q3** | 10% 事件预算未受直接约束 | **P0 代码已修复** | `p10/rl_pilot/manifold.py` 新增 `_event_advantages` 与 `safe_event(dc_event_full)` 联合验收；超预算时同时要求代理成本 `dc_full < 0` 且纯 0/1 首超事件代理 `dc_event_full <= 0`。实际闭环达标率待 P1 验证。 |
| **Q4** | KL/验收未覆盖更新后的 Critic/模态权重 | **P0 代码已修复并回放测试** | `ManifoldV5Policy.update()` 改为先产生候选 Critic/sigma 更新，再在 `phi_cand` 上联合验收 `full_policy_kl <= 0.04`（含阻尼 $\alpha_c \in \{1, 0.5, 0.25, 0\}$），失败时原子回滚全部状态（含 `sigma/lam`, `value`, `opt`, `replay`, `dual`）。另记录 `actor_kl`, `critic_shift_kl`, `full_policy_kl_with_std`。见 `results_summary/P0_REPLAY_REGRESSION.md`。 |
| **Q5** | 分歧裕量影响微小且 `b_cos` 硬编码 `1.0` | **P0 代码已修复** | `b_cos` 改为真实计算的 `cos(b_shaped, b_event)`；新增 `projection_active` 与独立开关 `use_spread_margin`（纳入 `P1_SPECS`）。 |
| **Q6** | 10 N 与 12 N 口径不一致 | **已修正** | `fig2` Panel C 统一要求 `success==1 AND peak<=T`（10 N / 12 N / 13 N 并列），`VERIFIED_TABLES.md` 第 4 节完整列出。 |
| **Q7** | 不足以证明完整 Signorini 条件 | **表述已修正** | 仓库文档与图题统一改称“受 Signorini 启发的局部单边退让残差”，明确只约束退让分量。 |
| **Q8** | 六参数范围不明确 | **已补充** | README 明确区分新增 Actor `6` 参数、在线更新总参数 `34,643`（双头 Cost `17,932` + Value `16,705` + Actor `6`）与冻结先验 `7,104 + 8`。 |
| **Q9** | `Guide` 不等于裸 DP | **代码与说明已补齐** | 新增 `RawDPPolicy`（`raw_dp`）直通基线，接入 `launch.py` / `run.py` / `verify.py` 与 `p1_drawer_ablation`，并在 `test_p0_regression.py` 断言零偏差直通。 |
| **Q10** | 模态分化含非对称惩罚先验、触底保持 0.5 | **已披露，待 P1 对比** | 图 3 副标题与 README 明确披露非对称先验与触底态保持 `0.50`。 |
| **Q11** | `m5_ablate` 混淆模态融合与分歧裕量 | **配置已拆分** | `manifold.py` 新增 `P1_SPECS` 与 `setup.py` 新增 `p1_drawer_ablation`（`p1_pcpo`, `p1_ppo_lag`, `p1_dual_mid`, `p1_modal_only`, `p1_margin_only`, `p1_full`）。 |
| **Q12** | 跨批次比较遗漏关抽屉高阻反向结果 | **已修正** | `fig5` Panel A 补齐全部 4 工况（含旧 PCPO `15.75`、PPO-Lag `16.34`、M5 `19.04 N`），并明确标注样本量与轮次差异。 |
| **Q13** | 两个种子使用不同评测布局 | **新配置已修复** | `p1_drawer_ablation` 改为两颗训练种子共享同一套锁定留出评测布局（`shared_eval=True`）。 |
| **Q14** | 仅支持已见动力学下的留出布局 | **表述已收紧，待 P2** | 明确标注当前结果范围，未见动力学泛化与按钮正式版列为 P2。 |
| **Q15** | `E/safe` 分种子排序反转且公式未标定 | **已修正** | `fig5` Panel B 与 `VERIFIED_TABLES.md` 第 6 节如实展示 `seed0`（`299.9` vs `254.0 J`）与 `seed1`（`234.7` vs `326.2 J`）反转，并标注电耗公式未标定。 |

## 开源复现阻断项（`issue.md` 第四节）

- [x] `p10/dev/windows/{close_drawer,press}/windows.json` 已补齐并通过 `setup.collect_avoid()` / `build_p1_drawer_ablation()` 测试。
- [x] `p6/geometry/dimensions.json` 已补齐，且 `p6/geometry/assets.py` 支持 `LABUTOPIA_DIR` / `PANDA_ASSET_DIR` 动态解析。
- [x] `p9/advance/weights/*.pt` 与 `p8/vector/weights/*_replay.pt` 已补齐并纳入 `scripts/check_env.py` 与 `scripts/test_p0_regression.py`。
- [x] `p10/rl_pilot/setup.py` 新配置改用仓库相对路径；历史归档 `formal_m5_drawer/frozen.json` 保留原样未改；`repro_fast_drawer` 已用新代码重新冻结。
- [x] `scripts/reproduce_all.py` 的 `verify_study_dir()` 改为缺失或篡改均直接报错退出非零，并由 `test_p0_regression.py` 负向用例验证。
