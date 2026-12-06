# CT-Shield 实验数据、图表 Caption 与诚实负结果交接文档 (`EXPERIMENTS_AND_FIGS.md`)

> **用途**：供论文撰写 AI / 人类合作者直接引用。本文档所有数字均严格提取自 `runs/run01_*` 至 `runs/run07b_*` 的冻结 `receipt.json` 与 `CLAIM_EVIDENCE_MATRIX.md`（`DEVELOPMENT_FREEZE` 版本，SHA-256 见 `runs/FREEZE_MANIFEST.json`），**零手工估算**。
> **红队底线**：凡涉及 Run 07 / Run 07b 的离线回放实验，仅可表述为“经验包络覆盖率”、“人工饱和诊断表现”与“滑移/过载预警提前量”，**严禁**宣称离线回放等同于闭环实物物理安全。

---

## 1. 全周期实验精确数据汇总（Run 01 – Run 07b）

### Run 01 — 最小 2 单元探针与独立 `Fraction` 验真闭环 (`runs/run01_minimal_probe/receipt.json`)
- **实验设定**：2 单元 6 维状态（法向、切向、一阶迟滞），12 场景（4 正常抓握、4 摩擦锥/总力边界、4 深度饱和），同口径对比 $W=1$ 与 $W=2$。
- **核心实测表**：

| 窗口 | `SAFE` / `CORR` / `ABST` | 非弃权覆盖率 | 未饱和平均 $f_n$ 宽度 | 均值总耗时 (求解 + 验真) | P95 总耗时 | `Fraction` 安全证书 / 反例见证通过率 | False-Safe |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $W=1$ | `0 / 7 / 5` | `58.33%` | `4.3983 N` | `11.73 ms` (`10.14 + 1.59`) | `12.05 ms` | `100.0%` / `100.0%` | `0` |
| $W=2$ | `4 / 4 / 4` | `66.67%` | `1.9006 N` (`-56.8%`) | `13.04 ms` (`11.34 + 1.70`) | `14.59 ms` | `100.0%` / `100.0%` | `0` |

### Run 02 — 定理 1 回归、滑动窗口阶梯消融（$W=1..4$）、20 步闭环与异构饱和探针 (`runs/run02_stiffness_and_window/receipt.json`)
- **定理 1 强制回归（4/4 PASS）**：反例 A（$\rho_K=3, \Phi=-1 < 0$）与反例 B（饱和 $\Phi=-1 < 0$）均由前置门禁与底层区间刚度 QP 双重判定 `ABSTAIN`；紧边界 $\rho_K=2 (\Phi=0)$ 精确通过 `Fraction` 验真放行 `SAFE`。
- **窗口阶梯消融（12 场景，对应 Fig. 1）**：

| 窗口 | `SAFE` / `CORR` / `ABST` | 非弃权覆盖率 | 未饱和 $f_n$ 宽度 | 滑移修正代价 (S05–S07) | S12 饱和过渡状态 / 宽度 | 均值总耗时 (求解 + 验真) | False-Safe |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $W=1$ | `0 / 7 / 5` | `58.33%` | `4.3885 N` | `2.3614` | `ABSTAIN` (`[9.40, 5.37]`) | `16.13 ms` (`14.37 + 1.76`) | `0` |
| $W=2$ | `4 / 4 / 4` | `66.67%` | `1.9090 N` | `1.2069` | `ABSTAIN` (`[2.85, 2.05]`) | `18.01 ms` (`15.93 + 2.08`) | `0` |
| **$W=3$** | `4 / 5 / 3` | **`75.00%`** | **`1.0133 N`** | **`0.7646`** | **`CORRECTED`** (`[1.50, 1.02]`) | **`21.40 ms`** (`18.86 + 2.54`) | `0` |
| $W=4$ | `4 / 5 / 3` | `75.00%` | `0.6768 N` | `0.6065` | `CORRECTED` (`[0.82, 0.68]`) | `23.42 ms` (`20.13 + 3.29`) | `0` |

- **20 步闭环滚动仿真（区间刚度 $k_n \in [0.40, 0.70]$, 真值 $k_{\text{true}}=(0.68, 0.66)$）**：
  - 无护盾名义策略：`40.0%` 捏碎 (8/20), `0.0%` 滑落；
  - 常规点估计 EKF-CBF：**`40.0%`** 捏碎 (8/20), `0.0%` 滑落；
  - CT-Shield ($W=2$ / $W=3$)：**`0.0%`** 捏碎、**`0.0%`** 滑落、`0.0%` 弃权、`100.0%` `Fraction` 验真通过（$W=3$ 减少 2 次保守拦截：`SAFE` 7→9，单步 `20.95 ms`）。
- **异构 vs 同质饱和阈值前瞻（预算 $S_{\text{sat},1}+S_{\text{sat},2}=8\text{ N}$, 16 场景）**：
  - 同质 `(4.0, 4.0)`：总覆盖 `25.00%`（均衡 `100%` / 右重 `0%` / 左重 `0%`）；
  - 异构 `(2.5, 5.5)`：总覆盖 `43.75%`（均衡 `25%` / 右重 `100%` / 左重 `0%`）；
  - 异构 `(5.5, 2.5)`：总覆盖 `43.75%`（均衡 `25%` / 右重 `0%` / 左重 `100%`）。

### Run 03 — 定理 4 W=3 主动微探针与盲区逃逸 (`runs/run03_active_microprobe/receipt.json`)
- **T-S3 回归（3/3 PASS）**：测试 A 精确触发 $|\Psi_u| < 10^{-12}$ 零空间奇异门禁；测试 B 精确输出 $\Psi_u = -1/320$、$\epsilon_k = 48$、$K_{\text{id}} = [152, 248]\text{ N/m}$、$\rho_K = 31/19 < 2$、$\Phi = 7/19 > 0$。
- **20 步高刚度不确定性闭环 A/B（$\rho_K=3, K_{\text{env}}\in[100,300], k_{\text{true}}=(240,230)$）**：

| 控制器 | 捏碎率 | 滑落率 | 弃权率 (`ABSTAIN`) | 最终 $\rho_K$ | `Fraction` 通过率 | 均值耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 常规点估计 EKF-CBF | **`55.0%`** (11/20) | `0.0%` | `0.0%` | `3.000` | — | — |
| 被动 CT-Shield ($W=3$) | `0.0%` | `0.0%` | `35.0%` (7/20) | `3.000` | `100.0%` | `15.78 ms` |
| **主动 CT-Shield ($W=3$ + 微探针)** | **`0.0%`** | **`0.0%`** | **`20.0%`** (4/20, `-42.9%`) | **`1.5935`** | **`100.0%`** | `16.27 ms` |

### Run 04 — 定理 5 三态运行时状态机与负向微探针 (`runs/run04_runtime_state_machine/receipt.json`)
- **测试 C（近饱和负向微探针，$y_n = S_{\text{sat}} - 2.1\delta$）**：自动选路 `NEGATIVE`（$-u_p, +u_p$），0 次饱和，$\rho_K: 3.0 \to \mathbf{1.2548}$ (`21277/16957`，区间 `[196.27, 243.73]` / `[186.27, 233.73]` 严格包住真值 `220/210`)，`False-Safe = 0`。
- **测试 D（30 步混合压测，对应 Fig. 2）**：切换链 `k=6: Mode 1 -> Mode 2 (NEGATIVE)` $\to$ `k=8: Mode 2 -> Mode 1`（$\rho_K: 3.0 \to \mathbf{1.2261}$）$\to$ `k=22: Mode 1 -> Mode 3 (ABSTAIN)`；全程 `crush = 0`、`slip = 0`、`False-Safe = 0`、`100%` `Fraction` 验真，均值 `18.16 ms`（P95 `23.71 ms`）。

### Run 05 & Run 06 — 4N 高维耦合阵列、3D 摩擦锥、实时性消融与非线性 Hertz 审计
- **定理 6 基准 A（Run 05）**：$N \in \{4, 8, 16\}$ 共 12 组不同 $\kappa_\infty(K)$ 与 $K_{\text{cross}}$，(6.2) 宽度上界通过率 `100.0%`、(6.1) Farkas 对偶一致性 `100.0%`。
- **3D 摩擦锥命题 1 基准 B（Run 05，720 点 360° 扫描）**：
  - $M=8$：$c_8 = 9237/10000$，实测折损 `7.63%` vs 理论 `7.612%`（偏差 `0.018%`），`0` False-Safe；
  - $M=16$：$c_{16} = 9807/10000$，实测折损 `1.93%` vs 理论 `1.9215%`（偏差 `0.0085%`），`0` False-Safe。
- **实时性三模式消融（Run 06, $W=3, \tau_{\text{fb}} = 50\text{ ms}$，对应 Fig. 3，全量 `Fraction` 通过率 `100%`）**：

| 配置 ($M, N$) | `full_lp` 均值 / P95 (超时率) | `box_shared_dual` 均值 / P95 (超时率) | **`warmstart_hierarchical`** 均值 / P95 (LP / Ver / 超时率) | 端到端加速比 |
| :--- | :---: | :---: | :---: | :---: |
| $M=8, N=2$ | `33.28 / 35.30 ms` (`0.0%`) | `18.92 / 23.60 ms` (`0.0%`) | **`3.05 / 5.61 ms`** (`1.78 / 0.49` / `0.0%`) | `10.9x` |
| $M=8, N=4$ | `94.15 / 109.82 ms` (`100%`) | `46.95 / 55.77 ms` (`16.7%`) | **`6.32 / 9.46 ms`** (`4.15 / 1.17` / `0.0%`) | `14.9x` |
| $M=8, N=8$ | `292.02 / 332.16 ms` (`100%`) | `163.78 / 214.37 ms` (`100%`) | **`24.14 / 34.66 ms`** (`17.27 / 5.28` / `0.0%`) | `12.1x` |
| $M=8, N=16$ | `950.47 / 1105.45 ms` (`100%`) | `558.76 / 723.32 ms` (`100%`) | **`90.44 / 111.30 ms`** (`65.51 / 21.92` / `100%`) | `10.5x` |
| $M=16, N=2$ | `58.37 / 64.58 ms` (`100%`) | `22.78 / 27.66 ms` (`0.0%`) | **`2.65 / 5.51 ms`** (`1.34 / 0.54` / `0.0%`) | `22.0x` |
| $M=16, N=4$ | `172.86 / 193.48 ms` (`100%`) | `56.46 / 70.36 ms` (`100%`) | **`7.08 / 10.29 ms`** (`4.35 / 1.67` / `0.0%`) | `24.4x` |
| $M=16, N=8$ | `544.64 / 621.14 ms` (`100%`) | `223.09 / 311.17 ms` (`100%`) | **`25.37 / 32.70 ms`** (`16.95 / 6.54` / `0.0%`) | `21.5x` |
| $M=16, N=16$ | `1732.02 / 1980.07 ms` (`100%`) | `813.16 / 1145.12 ms` (`100%`) | **`90.23 / 108.13 ms`** (`64.94 / 22.08` / `100%`) | `19.2x` |

- **独立非线性 Hertz 失配审计（Run 06, $N=8, M=8$, 30 步 × 10 种子，对应 Fig. 4）**：
  - `shock_scale = 1.0`（包络内）：No-Shield (`82.67%` crush / `11.67%` slip / `0%` comp)、EKF-CBF (`12.67%` / `19.33%` / `0%`)、SM-NomCBF (`0%` / `0%` / `100%`)、**CT-Shield (`0.00%` crush / `0.00%` slip / `100.0%` `CERTIFIED_SAFE` / `0.0%` fallback / P95 `36.0 ms` / `100.0%` comp)**、Oracle (`0%` / `0%` / `100%`)。
  - `shock_scale = 1.6`（OOD 击穿）：No-Shield (`82.67%` / `30.33%`)、EKF-CBF (`8.33%` / `23.33%`)、SM-NomCBF (`0.00%` / `36.67%`)、**CT-Shield (`0.00%` crush / `36.67%` slip / `63.33%` `CERTIFIED_SAFE` / `36.67%` `FALLBACK_ENGAGED` / P95 `34.9 ms`)**、Oracle (`0.00%` / `2.33%` / `50.0%` comp)。

### Run 07 & Run 07b — 公开文献基准与真实 UniTac-NV 硬件离线审计 (`runs/run07b_real_hardware_unitac/receipt.json`)
- **Run 07（uSkin 文献标定基准）**：未见物体 320 帧总力覆盖 `97.19%`、逐单元 `97.27%`、`100%` `Fraction` 验真；100%/70% FS 均 `100%` 提前预警（平均提前 `120 ms` / `55 ms`，对比 EKF-CBF 迟报 `25%` / `50%`）。
- **Run 07b（真实硬件 UniTac-NV PapillArray 3×3 + 6 轴 FT，对应 Fig. 5）**：
  - **覆盖率（零泄漏，校准仅 `circular_PLA + square_PLA`）**：
    - Test A（916 帧）：`fn = 96.51%`, `ftx = 95.74%`, `fty = 97.16%`, `joint_3d = 92.58%`（`hexagonal_PLA` `96.03%`，`arbitrary_obj` `91.27%`）；
    - Test B（810 帧 TPU）：`fn = 99.88%`, `ftx = 98.40%`, `fty = 99.75%`, `joint_3d = 98.15%`（`circular_TPU` `99.63%`，`square_TPU` `98.15%`，`hexagonal_TPU` `96.67%`）；
    - 全量 `Fraction` 验真通过率：**`100.0%`**（`0` False-Safe），均值耗时 **`12.5~13.4 ms`**（P95 `< 20 ms`）。
  - **预警提前量（@ 25 Hz = 40 ms/帧）**：
    - Test A (20 危险片段)：CT-Shield `100%` 提前预警（均值 `21.0 帧 / 840 ms`） vs EKF-CBF `15%` 提前 / `85%` 迟报（均值 `-3.3 帧`）；
    - Test B (5 危险片段)：CT-Shield `100%` 提前预警（均值 `9.0 帧 / 360 ms`） vs EKF-CBF `0%` 提前 / `40%` 迟报 / `60%` 漏报（均值 `-22.5 帧`）。

---

## 2. 论文 5 张核心图表 Caption 草稿（中英双语）

### Fig. 1 (`figures/fig1_window_ablation.pdf`)
- **EN**: **Sliding-window ablation ($W \in \{1,2,3,4\}$) on the 12-scenario minimal tactile probe.** (a) Non-`ABSTAIN` coverage rises from 58.3% ($W=1$) to 75.0% ($W=3$) while unsaturated normal-force interval width drops by 76.9% ($4.39 \to 1.01\text{ N}$); $W=3$ coincides with both the Theorem 4 minimum identification window and the engineering knee where saturation-transition scenario S12 transitions from `ABSTAIN` to `CORRECTED`. (b) Step latency breakdown into floating-point LP/QP solve and zero-tolerance pure-`Fraction` verification (100% pass rate, 0 False-Safe).
- **ZH**：**最小触觉探针 12 场景上的滑动窗口阶梯消融（$W \in \{1,2,3,4\}$）。**(a) 非弃权覆盖率从 $W=1$ 的 58.3% 跃升至 $W=3$ 的 75.0%，未饱和法向力不确定性宽度下降 76.9%（$4.39 \to 1.01\text{ N}$），$W=3$ 恰好与定理 4 理论最小辨识窗口及饱和过渡场景 S12 从 `ABSTAIN` 恢复为 `CORRECTED` 的工程拐点重合；(b) 单步耗时拆解（浮点 LP/QP 求解与零容差纯 `Fraction` 验真，全量 100% 通过、0 False-Safe）。

### Fig. 2 (`figures/fig2_runtime_state_machine.pdf`)
- **EN**: **30-step hybrid stress test of the Theorem 5 three-mode runtime state machine (`CTShieldRuntime`).** (a) True total normal force $F_n(t)$, required load $P_{\text{req,now}}(t)$, and safety ceiling $F_{\max}=10\text{ N}$ across Mode 1 (green), Mode 2 negative zero-net-displacement microprobe (amber), and Mode 3 `ABSTAIN`/fallback (red), achieving 0% crush, 0% slip, and 0 False-Safe. (b) Online stiffness ratio contraction ($\rho_K: 3.00 \to 1.23$) completed at $k=8$ via $W=3$ negative microprobe and the Theorem 1 feasibility gate $\Phi_{\text{now}}(t)$ cleanly triggering Mode 3 upon unrecoverable overload ($k \ge 22$).
- **ZH**：**定理 5 三态运行时状态机（`CTShieldRuntime`）30 步混合压力测试。**(a) 真实总法向力 $F_n(t)$、当前防滑需求 $P_{\text{req,now}}(t)$ 与安全上限 $F_{\max}=10\text{ N}$ 在 Mode 1（绿）、Mode 2 负向微探针（橙）与 Mode 3 弃权/备份（红）间的完整切换，全程 0% 捏碎、0% 滑落、0 False-Safe；(b) 经 $W=3$ 负向微探针在 $k=8$ 将刚度比 $\rho_K$ 从 3.00 收缩至 1.23，并在 $k \ge 22$ 不可逃逸过载时由定理 1 门禁 $\Phi_{\text{now}}(t) < 0$ 精准切入 Mode 3。

### Fig. 3 (`figures/fig3_highdim_scaling.pdf`)
- **EN**: **Real-time scaling across $4N$-dimensional coupled tactile arrays ($N \in \{2,4,8,16\}$, $W=3$) for $M=8$ and $M=16$ Pythagorean rational 3D friction cones.** Persistent warm-start primal-simplex HiGHS LP combined with two-tier hierarchical pure-`Fraction` verification (`warmstart_hierarchical`) achieves $10.5\times$–$24.4\times$ end-to-end speedup over `full_lp`, eliminating $M$-dependent scaling and keeping all $N \le 8$ configurations strictly below the $\tau_{\text{fb}}=50\text{ ms}$ real-time gate (0% timeout, 100% exact verification). At $N=16$ (64 states, 273 constraints), latency drops from $1732\text{ ms}$ to $90.2\text{ ms}$ and deterministically engages timeout fallback above $50\text{ ms}$.
- **ZH**：**$4N$ 维耦合触觉阵列（$N \in \{2,4,8,16\}, W=3$）在 $M=8$ 与 $M=16$ 勾股有理 3D 摩擦锥下的实时性扩展对比。**持久化热启动 Primal Simplex LP 结合两层分层基证书纯 `Fraction` 验真（`warmstart_hierarchical`）相比基线 `full_lp` 实现 $10.5\times$–$24.4\times$ 端到端加速，消除 $M$ 边数导致的耗时倍增，使 $N \le 8$ 全档位严格位于 $\tau_{\text{fb}}=50\text{ ms}$ 实时红线以下（0% 超时、100% 精确认证）；$N=16$（64 维、273 约束）从 $1732\text{ ms}$ 压降至 $90.2\text{ ms}$ 并由超时门禁确定性切入备份。

### Fig. 4 (`figures/fig4_nonlinear_hertz_audit.pdf`)
- **EN**: **Independent nonlinear Hertzian contact & model-mismatch audit ($N=8, M=8$, 10 seeds $\times$ 30 steps).** (a) Under in-envelope nonlinear Hertzian contact (`shock_scale = 1.0`), CT-Shield matches the omniscient Oracle with 0.0% crush, 0.0% slip, 100.0% `CERTIFIED_SAFE`, and 100.0% task completion (vs. EKF-CBF 12.7% crush / 19.3% slip). (b) Under deliberate OOD envelope breach (`shock_scale = 1.6`), CT-Shield retains 0.0% crush and honestly engages `FALLBACK_ENGAGED` on 36.7% of steps, while zero-increment hold fallback ($u_{\text{fb}}=0$) cannot counteract sustained OOD shear impulse (36.7% slip), demarcating the exact validity boundary.
- **ZH**：**独立非线性 Hertz 接触与模型失配审计（$N=8, M=8$，10 种子 $\times$ 30 步）。**(a) 包络内非线性 Hertz 接触（`shock_scale = 1.0`）下，CT-Shield 与上帝视角 Oracle 持平（0.0% 捏碎、0.0% 滑落、100.0% 认证安全、100.0% 任务完成，对比 EKF-CBF 12.7% 捏碎 / 19.3% 滑落）；(b) 刻意击穿包络（`shock_scale = 1.6`）时，CT-Shield 仍守住 0.0% 捏碎并诚实触发 36.7% 备份接管，同时暴露出零增量抱闸无法对抗持续 OOD 切向冲击（36.7% 滑落）的明确适用边界。

### Fig. 5 (`figures/fig5_unitac_real_hardware.pdf`)
- **EN**: **Zero-leakage real-hardware offline audit on the UniTac-NV dataset (PapillArray $3\times 3$ + 6-axis FT, calibrated strictly on `circular_PLA` + `square_PLA`).** (a) Empirical normal and joint 3D force envelope coverage across 5 unseen objects (Test A: PLA unseen geometry; Test B: soft TPU cross-material mismatch), faithfully revealing coverage drops to 91.3% on high-load irregular objects (`arbitrary_obj`, peak 32.4 N) and 96.7% on sharp-edged soft TPU (`hexagonal_TPU`), with 100% pure-`Fraction` certificate pass rate (0 False-Safe). (b) Overload and high-shear early-warning outcomes: CT-Shield achieves 100% early warning with 0% missed/late detections across both splits, whereas point-estimate EKF-CBF suffers 85% late alarms on Test A and 60% missed + 40% late detections on Test B.
- **ZH**：**真实硬件 `UniTac-NV` 数据集上的零泄漏离线审计（PapillArray $3\times 3$ + 6 轴 FT，严格仅用 `circular_PLA` + `square_PLA` 校准）。**(a) 5 个未见真实物体上的法向与 3D 联合经验包络覆盖率，如实暴露高载荷不规则物体（`arbitrary_obj`，峰值 32.4 N）降至 91.3%、软质棱角 `hexagonal_TPU` 降至 96.7%，全程纯 `Fraction` 验真 100% 通过（0 False-Safe）；(b) 过载/高剪切预警表现：CT-Shield 在两个测试集上均实现 100% 提前预警（0% 迟报/漏报），而点估计 EKF-CBF 在测试集 A 迟报 85%、测试集 B 漏报 60% + 迟报 40%。

---

## 3. 完整诚实负结果与适用边界清单（供 Discussion / Limitations 章节直接引用）

1. **实时性硬界（$N=16$ 突破 50 ms）**：即使经过持久化热启动 LP 与分层纯 `Fraction` 验真实现 19.2x 加速，$N=16$（64 维状态、192 维 $W=3$ 多面体、273 条 3D 摩擦锥约束）单步均值仍为 `90.2 ms`（P95 `108.1 ms`），超过 `50 ms` 实时红线并由超时门禁确定性切入备份。压入 50 ms 以内需进一步引入多线程并行求解 $1+N$ 个法向 LP 或 C/Rust 精确有理数核验。
2. **包络外 OOD 冲击下的零增量备份局限**：当外部切向冲击与漂移刻意击穿假设扰动盒（`in_model_envelope == False`，Run 06 `shock_scale=1.6`）时，零增量抱闸备份 $u_{\text{fb}} = 0$ 虽能绝对防止捏碎（`0.0%`），却无法对抗持续 OOD 切向冲击导致的滑移（`36.67%`）。
3. **真实硬件跨几何/跨材质大变形退化**：在 UniTac-NV 真实硬件上，超量程不规则物体（`arbitrary_obj`，峰值 `32.35 N` 远超校准集 `11.5 N`）与软质棱角物体（`hexagonal_TPU`）引发硅胶大变形，使零泄漏标定包络的 3D 联合覆盖率分别降至 `91.27%` 与 `96.67%`。
4. **真实硬件切向安装角噪声放大引发的保守性权衡**：PapillArray 与 6 轴 FT 间的非正交安装角标定矩阵 `R_tau` 放大了切向残差（PAC 99% 达 `±1.07 N`），导致 Run 07b `RAW_UNMODIFIED` 下 `SAFE` 放行率仅 `2.2%–4.6%`、`CORRECTED` 占比高达 `89.7%–95.4%`，高预警提前量中包含明显保守性代价。
5. **离线回放审计范围声明**：Run 07 与 Run 07b 均为离线日志回放，仅验证包络覆盖率、人工饱和响应与早期预警能力，不能替代实机闭环安全验证。
