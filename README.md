# CT-Shield: Physically Certified State Estimation & Safety Control Shielding for Embodied Tactile Manipulation

> **Release Status**: `v1.0 — DEVELOPMENT_FREEZE` (see [runs/FREEZE_MANIFEST.json](runs/FREEZE_MANIFEST.json) and [CLAIM_EVIDENCE_MATRIX.md](CLAIM_EVIDENCE_MATRIX.md))

**CT-Shield** adopts a strict **"floating-point proposal + exact rational independent certificate"** architecture for tactile manipulation safety under sensor hysteresis, hard saturation, non-diagonal elastomer coupling, shear crosstalk, and multiplicative contact stiffness uncertainty:

- **Strict Validity Gate (Zero False-Safe)**: Every released `SAFE` / `CORRECTED` control action is independently verified in **zero-tolerance pure Python stdlib `fractions.Fraction` arithmetic** (`src/verifier/exact_cert.py` imports **zero** `numpy`/`scipy`/`highspy`/`cvxpy`). Every intercepted `UNSAFE` nominal action is backed by an exact rational counterexample witness satisfying the original nonlinear hard-saturated observation equations.
- **Strict 3-State Contract & Timeout Fallback**: Every step outputs `SAFE`, `CORRECTED`, or `ABSTAIN` (transitioning deterministically to fallback control `u_fb` under Theorem 5' when $\Phi < 0$ or solve+verify time exceeds $\tau_{\text{fb}} = 50\text{ ms}$).
- **Theorems 1–6 & Real-Hardware Audited**: Covers Theorem 1 blind-zone No-Go gate, Theorem 4 $W=3$ active zero-net-displacement microprobe with nullspace singularity gate, Theorem 5 3-mode runtime state machine + near-saturation negative microprobe, Theorem 6 $4N$-dimensional coupled arrays + Proposition 1 Pythagorean rational 3D friction cones ($M \in \{8, 16\}$), independent nonlinear Hertzian mismatch audits, and zero-leakage offline audits on the real-hardware **UniTac-NV** dataset.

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

## Quick Start & Verification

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
├── src/
│   ├── models/        # Exact rational 2-taxel (minimal_contact.py) & 4N coupled array (coupled_array.py)
│   ├── observers/     # Sliding-window polytope (sliding_window.py) & pure-Fraction W=3 stiffness ID (stiffness_id.py)
│   ├── cbf/           # 3D Pythagorean friction cone, 2-taxel/4N certified shields, 3-mode runtime, EKF-CBF baseline
│   ├── verifier/      # Pure-stdlib Fraction independent certificate & counterexample verifier (exact_cert.py)
│   └── sim/           # Nonlinear Hertz mismatch env, published uSkin benchmark, UniTac-NV zero-leakage loader
├── tests/             # Permanent regression tests for Theorems 1, 4, and 5 (9 tests)
├── runs/              # Frozen configs, CSVs, verification logs, SHA-256 receipts (Run 01–08) & lessons.md
├── figures/           # 5 publication-ready figures (vector PDF + 300 DPI PNG)
├── docs/handoff/      # Experiment & figure handoff documentation for paper writing
├── data/              # Published-spec benchmark CSVs & UniTac-NV placement instructions
├── CLAIM_EVIDENCE_MATRIX.md
└── requirements.txt
```
