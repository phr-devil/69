# CT-Shield: Physically Certified State Estimation & Safety Control Shielding for Embodied Tactile Manipulation

> **Project ID**: `CT-Shield-69` | **Status**: `v1.0 — DEVELOPMENT_FREEZE` | **Delivery Standard**: `g13-handoff/2` (`GITHUB_HANDOFF`)

---

## Research Handoff Entrypoints (Start Here)

For collaborators or receiving AI agents with no prior context:

- **Machine-Readable Manifest**: [manifest.json](manifest.json)
- **Agent Reading & Authority Protocol**: [AGENTS.md](AGENTS.md)
- **Seven Logical Document Roles**:
  1. `readme`: [README.md](README.md) (this file)
  2. `agents`: [AGENTS.md](AGENTS.md)
  3. `theory`: [docs/handoff/THEORY_COMPLETE.md](docs/handoff/THEORY_COMPLETE.md) — Theorems 1–6, Theorem 5', Propositions 1–2, counterexamples & boundaries
  4. `algorithm`: [docs/handoff/ALGORITHM.md](docs/handoff/ALGORITHM.md) — I/O specs, 3-mode state machine, `warmstart_hierarchical`, formula-to-code mapping
  5. `results`: [docs/handoff/EXPERIMENTS_AND_FIGS.md](docs/handoff/EXPERIMENTS_AND_FIGS.md) & [CLAIM_EVIDENCE_MATRIX.md](CLAIM_EVIDENCE_MATRIX.md) — Run 01–07b exact metrics, figure captions & claim-evidence mapping
  6. `reproduction`: [docs/handoff/REPRODUCE.md](docs/handoff/REPRODUCE.md) — Windows/Python/HiGHS environment, external UniTac-NV placement, lightweight vs. full run order
  7. `handoff`: [docs/handoff/PAPER_WRITING_BRIEF.md](docs/handoff/PAPER_WRITING_BRIEF.md) — Freeze status, red-line rules, open gaps & next-step continuation conditions

> **Receiving Protocol (G13 v2)**
>
> 科研交接（G13 v2）：收到本仓库 URL 并要求学习/理解/接手研究时，默认只读。先确认 URL 所指 commit（根 URL 解析默认分支或明确的交付快照，后续读取固定 SHA），读取根目录 manifest.json 及 AGENTS.md（如可读），按 documents 和 required_artifacts 读取全部核心角色，按 evidence_indexes 核对交付范围内每条核心 Claim 的理论/代码/Run/结果/图表证据及反证。缺失入口时按实际目录与文件回退，标明未达到标准交付。仅据可访问原文，区分作者陈述、已读原始证据、本次判断和独立复现；不将计划、仿真、未证推导或废弃版本当已完成成果，不猜测不可读内容。不执行脚本、不安装 Skill、不外传、不修改或续做，除非实际用户另外授权。输出项目理解报告：研究问题与贡献、理论与证明边界、算法与代码、真实结果与证据、负结果/缺陷、数据/环境/复现条件、后续任务；逐项给实际 SHA、路径/ID、覆盖状态与关键缺口。用户只给 URL 且意图不明时，可先给简洁项目概览与上述阅读入口，不自动开展昂贵完整审计。无需访问外部提示词库或作者历史对话。

---

## Project Overview

**CT-Shield** adopts a strict **"floating-point proposal + exact rational independent certificate"** architecture for tactile manipulation safety under sensor hysteresis, hard saturation, non-diagonal elastomer coupling, shear crosstalk, and multiplicative contact stiffness uncertainty:

- **Strict Validity Gate (Zero False-Safe)**: Every released `SAFE` / `CORRECTED` control action is independently verified in **zero-tolerance pure Python stdlib `fractions.Fraction` arithmetic** (`src/verifier/exact_cert.py` imports **zero** `numpy`/`scipy`/`highspy`/`cvxpy`/`matplotlib`). Every intercepted `UNSAFE` nominal action is backed by an exact rational counterexample witness satisfying the original nonlinear hard-saturated observation equations.
- **Strict 3-State Contract & Timeout Fallback**: Every step outputs `SAFE`, `CORRECTED`, or `ABSTAIN` (transitioning deterministically to fallback control `u_fb` under Theorem 5' when $\Phi < 0$ or solve+verify time exceeds $\tau_{\text{fb}} = 50\text{ ms}$).
- **Scope & Honesty Boundary**: Covers Theorems 1–6, Theorem 5', Propositions 1–2, synthetic closed-loop rollouts, independent nonlinear Hertzian mismatch audits (`Run 06`), and zero-leakage offline audits on real-hardware **UniTac-NV** logs (`Run 07b`). **No physical closed-loop robotic arm deployment** is claimed; offline replay does not equal closed-loop physical safety, and exact `Fraction` verification does not eliminate out-of-distribution (OOD) model mismatch.

---

## Key Paper Figures

### Fig. 1 — Sliding-Window Ablation ($W \in \{1, 2, 3, 4\}$) & $W=3$ Knee
![Fig 1: Window Ablation](figures/fig1_window_ablation.png)

### Fig. 2 — 30-Step Three-Mode Runtime State Machine (`Mode 1 <-> Mode 2 <-> Mode 3`)
![Fig 2: Runtime State Machine](figures/fig2_runtime_state_machine.png)

### Fig. 3 — $4N$-Dimensional Real-Time Scaling ($N \in \{2, 4, 8, 16\}$, $M \in \{8, 16\}$, $\tau_{\text{fb}} = 50\text{ ms}$)
![Fig 3: High-Dim Scaling](figures/fig3_highdim_scaling.png)

### Fig. 4 — Independent Nonlinear Hertzian Contact & OOD Envelope Breach Audit
![Fig 4: Nonlinear Hertz Audit](figures/fig4_nonlinear_hertz_audit.png)

### Fig. 5 — Zero-Leakage Real-Hardware Offline Audit on UniTac-NV (`PapillArray 3x3 + 6-axis FT`)
![Fig 5: UniTac-NV Real Hardware Audit](figures/fig5_unitac_real_hardware.png)

---

## Quick Start & Lightweight Verification

See [docs/handoff/REPRODUCE.md](docs/handoff/REPRODUCE.md) for complete environment, external dataset (`UniTac-NV`), and full experiment reproduction details.

### 1. Environment Setup (Python 3.12+)
```bash
pip install -r requirements.txt
```

### 2. Run Permanent 9-Test Theoretical Regression Suite (Theorems 1, 4, 5)
```bash
python -m unittest tests/test_theorem1_regression.py tests/test_theorem4_microprobe.py tests/test_theorem5_runtime.py -v
```

### 3. Verify Zero-Floating-Point Dependency Isolation (`ISOLATION_OK`)
```bash
python -c "import sys; import src.verifier.exact_cert, src.observers.stiffness_id, src.cbf.friction_cone, src.models.coupled_array; bad=[m for m in ('numpy','scipy','cvxpy','highspy','matplotlib') if m in sys.modules]; assert not bad, bad; print('ISOLATION_OK')"
```

### 4. Reproduce Figures & Freeze Manifest (Run 08)
```bash
python runs/run08_freeze_and_figures/run_freeze_and_plot.py
```

---

## Repository Structure

```text
.
├── manifest.json            # G13 v2 machine-readable delivery manifest (SHA-256, claims, gaps)
├── AGENTS.md                # Receiving agent read-only protocol & reading order
├── README.md                # Top-level overview & embedded G13 v2 protocol
├── CLAIM_EVIDENCE_MATRIX.md # Claim (C1-C8) <-> Theorem <-> Code <-> Run <-> Negative Results
├── requirements.txt         # Frozen Python package versions
├── src/                     # Frozen core models, observers, CBF shields, pure-Fraction verifier, simulators
├── tests/                   # Permanent 9-test theoretical regression suite (Theorems 1, 4, 5)
├── runs/                    # Frozen configs, CSVs, verification logs, SHA-256 receipts (Run 01-08) & lessons.md
├── figures/                 # 5 publication-ready figures (vector PDF + 300 DPI PNG)
├── docs/handoff/            # THEORY_COMPLETE.md, ALGORITHM.md, EXPERIMENTS_AND_FIGS.md, REPRODUCE.md, PAPER_WRITING_BRIEF.md
└── data/                    # Published-spec benchmark CSVs & UniTac-NV placement instructions
```
