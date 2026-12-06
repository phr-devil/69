# CT-Shield 论文撰写交接总纲（供合作者及写作 AI 读取）

## 1. 项目定位与目标期刊
- **项目全称**：CT-Shield — Physically Certified State Estimation and Safety Control Shielding for Embodied Tactile Manipulation
- **代码与证据仓库**：`https://github.com/phr-devil/69`（已冻结 v1.0，所有数值溯源至 `runs/FREEZE_MANIFEST.json`）
- **目标期刊**：主攻 ***Nature Communications***（主打高维耦合触觉系统的安全不可辨识极限、主动微探针破局原理与零容差形式化认证）；备选保底 ***IEEE Transactions on Robotics (T-RO)*** / ***Automatica***。**不强行对标 *Science Robotics***（本项目无实体机械臂闭环硬件部署）。

## 2. 核心科学故事与三大贡献
当前具身操作策略（VLA / Diffusion Policy）为概率黑盒，在面对触觉传感器粘弹性迟滞、硬饱和截断、机械耦合串扰及未知接触刚度时缺乏形式化安全保证。CT-Shield 不验证黑盒网络本身，而是作为物理认证安全护盾挂载其后，实时输出 `SAFE` / `CORRECTED` / `ABSTAIN`。

1. **物理-信息安全极限（定理 1–3, 6）**：
   - 严格区分“观测不可辨识”与“控制不可行”，给出高维 $4N$ 耦合阵列的 Farkas 对偶盲区充要判据，以及机械耦合条件数 $\kappa_\infty(K)$ 与剪切串扰 $\|K^{-1}K_{\text{cross}}\|_\infty$ 的解析放大界。
   - 证明单步（$W=1$）存在迟滞-力共线歧义；在未知初态与迟滞下，消除初态歧义以辨识未知刚度的**最小观测窗口严格为 $W=3$**（与工程消融最优拐点完全重合）。
2. **双向主动安全微探针与三态运行时架构（定理 4, 5', 命题 1–2）**：
   - 提出零净位移正向 $(+u_p, -u_p)$ 与近饱和负向 $(-u_p, +u_p)$ 主动安全微探针，避开迟滞盲探针零空间（$\Psi_u = 0$），在载荷尖峰前在线压缩刚度比 $\rho_K$ 逃离 No-Go 盲区。
   - 建立 `Mode 1 (放行/修正) <-> Mode 2 (W=3 主动微探针) <-> Mode 3 (ABSTAIN/备份接管)` 状态机，并给出 3D 摩擦锥 $M$ 边内接多边形保守误差界 $\mu_{\text{eff}}(M) = \mu_{\min}\cos(\pi/M)$ 及轨迹级有限样本 PAC/共形分布偏移退化界。
3. **零容差分层认证引擎与多层级实证（Run 01–08）**：
   - 采用“持久化 `highspy` 热启动 LP 提议候选 + Neumaier-Shcherbina 对偶修复 + **纯 Python 标准库 `fractions.Fraction` 分层验真**”，在保持 `0% False-Safe` 下实现最高 `24.4x` 加速（$N \le 8, M=16$ 全程 `< 50 ms` 零超时）。
   - 完成合成闭环、独立非线性 Hertz 接触失配（含 OOD 击穿）以及真实硬件开源日志（UniTac-NV：PLA 标定，未见几何与软质 TPU 测试）的完整审计。

## 3. 统一符号锁（写作全程严禁擅自更改）
| 符号 | 含义 | 符号 | 含义 |
| :--- | :--- | :--- | :--- |
| $p_n \in \mathbb{R}_{\ge 0}^N$ | 法向接触力分布 | $\rho_K = K_{\max}/K_{\min}$ | 接触刚度不确定性比 |
| $p_\tau \in \mathbb{R}^{2N}$ | 二维切向接触力分布 | $\Phi(\Omega_t, \mathcal{K}_t; P)$ | 定理 1 安全可行性裕量泛函 |
| $z \in \mathbb{R}_{\ge 0}^N$ | 逐单元一阶线性粘弹性迟滞状态 | $\Psi_u$ | 定理 4 有效探针激励（$\Psi_u=0$ 为盲探针零空间） |
| $K, K_{\text{cross}}$ | 非对角机械耦合矩阵、剪切串扰矩阵 | $\mu_{\min}, \mu_{\text{eff}}(M)$ | 库仑摩擦下界、$M$ 边内接多边形有效摩擦系数 |
| $S_{\text{sat}}, \delta$ | 传感器硬饱和阈值、$\ell_\infty$ 噪声界 | $\tau_{\text{fb}}, u_{\text{fb}}$ | 确定性超时门禁（50 ms）、硬件备份控制律 |

## 4. 写作 AI 必须严格遵守的四条红线（防审稿人一票否决）
1. **严格剥离“认证可靠性”与“闭环物理安全”**：
   - `CERTIFIED_SAFE` 保证的是模型包络内的 **Zero False-Safe（0% 误放行）**；
   - `ABSTAIN` / `FALLBACK_ENGAGED` 仅代表拒绝签发虚假安全证书并移交备份控制 $u_{\text{fb}}$，**严禁**写成“触发弃权就等于物理上绝对不会滑落”。
2. **严禁把真实硬件离线回放包装为闭环实物实验**：
   - `Run 07b`（UniTac-NV 原始硬件日志）证明的是**离线包络覆盖率、饱和诊断响应与相对 EKF-CBF 的零漏报预警提前量**，必须明确说明无实体机械臂闭环部署。
3. **如实呈现强基线对比与负结果（禁止粉饰）**：
   - 非线性 Hertz 包络内工况中，强基线 `SetMembership-NominalCBF` 同样达到 0% 违约；正文必须清晰界定 CT-Shield 的不可替代增量：**纯 `Fraction` 零容差可审计证书 + 显式 OOD 告警 + 高 $\rho_K$ 盲区下的主动微探针逃逸**。
   - 必须如实讨论四大负结果/边界：(a) `arbitrary_obj` 32.35 N 超量程致覆盖率降至 91.27%；(b) 切向标定残差（$\pm 1.07\text{ N}$）致真实数据高保守干预率（89.7%–95.4%）；(c) OOD 冲击下零增量抱闸无法阻止外部切向滑落；(d) $N=16$ 耗时 ~90 ms 触发 50 ms 超时备份。
4. **数据绝对溯源**：
   - 论文中出现的每一个百分比、耗时与区间数字，必须严格取自根目录 `CLAIM_EVIDENCE_MATRIX.md`、`docs/handoff/EXPERIMENTS_AND_FIGS.md` 与各阶段 `receipt.json`，严禁 AI 自行四舍五入捏造或外推数据。
