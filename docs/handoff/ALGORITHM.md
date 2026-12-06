# CT-Shield Algorithm & Code Architecture Reference (`ALGORITHM.md`)

> **Role**: `algorithm` (G13 v2 Logical Document Role). Maps every mathematical object, theorem, and approximation in [THEORY_COMPLETE.md](THEORY_COMPLETE.md) directly to exact frozen modules, functions, data shapes, units, and unit tests.

---

## 1. Problem Definition, Data Shapes, & Physical Units

CT-Shield operates as a runtime safety filter placed downstream of any nominal tactile manipulation policy $u_{\text{nom}}$:

| System Variant | State $x_t$ (Shape, Units) | Control $u_t$ (Shape, Units) | Observation $y_t$ (Shape, Units) | Output Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Minimal 2-Taxel** (`src/models/minimal_contact.py`, Runs 01–04) | $\mathbb{Q}^6$: $[p_{n,1}, p_{n,2}, p_{\tau,1}, p_{\tau,2}, z_1, z_2]^\top$ (N) | $\mathbb{Q}^2$: $[u_n, u_\tau]^\top$ (m or N-increment, N) | $\mathbb{Q}^4$: $[y_{n,1}, y_{n,2}, y_{\tau,1}, y_{\tau,2}]^\top$ (N, hard-clipped) | `SAFE` \| `CORRECTED` \| `ABSTAIN` (+ `MICROPROBE` in Mode 2) |
| **$4N$ Coupled 3D Array** (`src/models/coupled_array.py`, Runs 05–07b) | $\mathbb{Q}^{4N}$: $[p_n \in \mathbb{Q}^N,\; p_\tau \in \mathbb{Q}^{2N},\; z \in \mathbb{Q}^N]^\top$ (N) | $\mathbb{Q}^3$: $[u_n, u_{tx}, u_{ty}]^\top$ (m, N, N) | $\mathbb{Q}^{3N}$: $[y_n \in \mathbb{Q}^N,\; y_\tau \in \mathbb{Q}^{2N}]^\top$ (N, hard-clipped) | `SAFE` \| `CORRECTED` \| `ABSTAIN` + `CERTIFIED_SAFE` vs `FALLBACK_ENGAGED` |

All physical parameters ($A, B(k), C, G, g, K, K_{\text{cross}}, \mu_{\min}, S_{\text{sat}}, \delta, \bar{d}, [K_{\min}, K_{\max}]$) are stored in exact Python standard-library `fractions.Fraction` as a Single Source of Truth. Floating-point arrays are derived transiently inside solvers only.

---

## 2. Core Algorithmic Pipelines

### 2.1 Floating-Point Proposal vs. Zero-Tolerance Pure-`Fraction` Certification
CT-Shield strictly separates **candidate generation** (fast floating-point) from **mathematical verification** (exact rational):

1. **Floating-Point Proposal (`scipy` / `highspy`)**:
   - Builds the sliding-window polytope $\mathcal{P}_W = \{\xi \in \mathbb{R}^{n_x W} \mid H \xi \le b\}$ (explicit prior box placed in rows $0 \dots 2 n_\xi - 1$).
   - Solves support LPs $\max_{\xi \in \mathcal{P}_W} c_m^\top \xi$ via HiGHS and extracts floating-point dual multipliers $\hat{\lambda}_m \ge 0$.
   - Solves sign-split minimal-intervention QP ($\min \frac{1}{2}\|u - u_{\text{nom}}\|_2^2$ separately over $u_n \ge 0$ and $u_n \le 0$ to handle multiplicative interval stiffness $[K_{\min}, K_{\max}]$ without conservative relaxation).
2. **Neumaier-Shcherbina Exact Rational Dual Repair**:
   - Converts $\hat{\lambda}_m$ to compact `Fraction` and computes exact residual $r = c_m - H^\top \lambda_m$ in $\mathbb{Q}$.
   - Absorbs $r_j > 0$ onto prior upper-bound row $j$ and $r_j < 0$ onto prior lower-bound row $n_\xi + j$, guaranteeing **exact zero residual** $H^\top \lambda_m^{\text{exact}} == c_m$ and $\lambda_m^{\text{exact}} \ge 0$.
3. **Independent Pure-Stdlib `Fraction` Verification (`src/verifier/exact_cert.py`, `ISOLATION_OK`)**:
   - Imports **zero** `numpy`/`scipy`/`highspy`/`cvxpy`/`matplotlib`.
   - Rejects any action unless every constraint satisfies exact non-negativity, exact dual balance, and exact upper bound $\le g_m$ (zero tolerance).
   - For intercepted nominal actions (Runs 01–04), constructs an exact rational counterexample witness (shrunk along Chebyshev center if needed to eliminate $10^{-15}$ float rounding) and verifies it directly against the **original nonlinear hard-saturated observation equation** $\mathrm{clip}(C x_t + \nu_t, y_{\min}, y_{\max}) == y_t$.

### 2.2 Three-Mode Runtime State Machine (`CTShieldRuntime`, Theorem 5 / 5')
Implemented in `src/cbf/shield_proto.py`:
- **Mode 1 (`MODE_1_NORMAL`)**: $\Phi_{\text{now}} \ge 0 \land \Phi_{\text{fut}} \ge \eta \implies$ evaluate nominal/QP shield and release only if `verify_safe_certificate` passes.
- **Mode 2 (`MODE_2_MICROPROBE`)**: Triggered when $\Phi_{\text{now}} \ge 0$, $\Phi_{\text{fut}} < \eta$, $\rho_K > 1$, warmup $W_{\text{eff}} \ge 2$, and `propose_bidirectional_microprobe` returns a valid positive $(+u_p, -u_p)$ or near-saturation negative $(-u_p, +u_p)$ plan. Every probe step is independently `Fraction`-verified; unexpected saturation/lift-off aborts immediately to Mode 3. Upon receiving $y_{t+2}$, `identify_stiffness_w3` contracts $[K_{\min}, K_{\max}]$ in pure `Fraction`.
- **Mode 3 (`MODE_3_ABSTAIN`)**: Triggered by $\Phi_{\text{now}} < 0$, probe failure, infeasible QP, verification failure, or wall-clock timeout $> \tau_{\text{fb}}$ (`50 ms`). Outputs `ABSTAIN` and engages deterministic fallback `u_fb` (`FALLBACK_ENGAGED`).

### 2.3 High-Dimensional Real-Time Engine (`warmstart_hierarchical`, Run 06)
Implemented in `src/cbf/array_shield.py` (`CoupledArrayShield`) + `src/verifier/exact_cert.py` (`verify_safe_certificate_hierarchical`):
1. **Single-Build Persistent Warm-Start LP (`_WarmStartHighsSolver`)**: Constructs $H \xi \le b$ once in `highspy.Highs` with `presolve="off"` and `simplex_strategy=4` (Primal Simplex, preserving primal feasibility across objective swaps via `changeColCost`).
2. **O(1) Direct Unsaturated Tangential Certificates**: For unsaturated $t=0$ tangential channels, extracts exact single-row dual certificates `[(row_idx, Fraction(1))]` directly (falling back to warm-start LP if saturated), reducing LP solves from $1 + N + NM$ (273 at $N=16, M=16$) to $1 + N$ (17).
3. **Two-Tier Hierarchical Pure-`Fraction` Verification**:
   - *Tier 1*: Exact sparse `Fraction` check of $1 + 5N$ basis duals ($\sum p_n$, $-p_{n,i}$, $\pm f_{tx,i}, \pm f_{ty,i}$).
   - *Tier 2*: $O(NM)$ exact non-negative scalar combinations in $\mathbb{Q}$ algebraically proving all $NM$ 3D friction cone facets without expanding $NM$ dense dual vectors.

---

## 3. Continuous-to-Discrete & Inner-Cone Approximations
- **Discrete-Time Dynamics**: Fixed-step affine contact dynamics with bounded additive disturbance box $\bar{d}$ (and Hertzian curvature residuals audited independently in `src/sim/nonlinear_hertz_env.py`).
- **3D Friction Cone Conservative Inner Polygon (`src/cbf/friction_cone.py`, Proposition 1)**: Replaces the quadratic cone $f_{tx}^2 + f_{ty}^2 \le (\mu_{\min} p_n)^2$ with $M \in \{8, 16\}$ linear facets using exact Pythagorean unit normals $a(t)=(1-t^2)/(1+t^2), b(t)=2t/(1+t^2)$ ($a^2+b^2 \equiv 1$ in $\mathbb{Q}$) and exact rational contraction $c_M$ verified via $2c_M^2 \le \min_j (1 + v_j \cdot v_{j+1})$, proving Polygon $\subseteq$ Exact Cone with zero tolerance ($c_8 = 9237/10000$, $c_{16} = 9807/10000$).

---

## 4. Theorem / Formula to Code & Test Mapping

| Mathematical Result | Implementation Module & Function | Permanent Regression / Audit Script |
| :--- | :--- | :--- |
| **Theorem 1** (Blind-Zone Gate $\Phi$) | `src/verifier/exact_cert.py` (`evaluate_theorem1_gate`) | `tests/test_theorem1_regression.py` (4 tests) |
| **Weak Duality + Dual Repair** | `src/cbf/shield_proto.py` (`_repair_dual_exact`), `src/verifier/exact_cert.py` (`verify_safe_certificate`) | `runs/run01_minimal_probe/run_probe.py` |
| **Sign-Split Interval Stiffness QP** | `src/cbf/shield_proto.py` (`_solve_branch_qp`), `src/observers/sliding_window.py` (`build_window_polytope`) | `runs/run02_stiffness_and_window/run_all.py` |
| **Theorem 4** ($W=3$ Stiffness ID & Nullspace Gate) | `src/observers/stiffness_id.py` (`identify_stiffness_w3`, `compute_safe_microprobe_bound`) | `tests/test_theorem4_microprobe.py` (3 tests), `runs/run03_active_microprobe/run_all.py` |
| **Theorem 5 & 5'** (3-Mode Runtime, Neg. Probe, $\tau_{\text{fb}}$) | `src/observers/stiffness_id.py` (`compute_negative_microprobe_bound`, `select_microprobe_direction`), `src/cbf/shield_proto.py` (`CTShieldRuntime`) | `tests/test_theorem5_runtime.py` (2 tests), `runs/run04_runtime_state_machine/run_all.py` |
| **Theorem 6** ($4N$ Width Bound 6.2 & Farkas 6.1) | `src/models/coupled_array.py` (`compute_theorem6_width_bound`), `src/verifier/exact_cert.py` (`verify_farkas_infeasibility_exact`) | `runs/run05_highdim_coupled_3d/run_all.py` |
| **Proposition 1** (3D Rational Friction Cone) | `src/cbf/friction_cone.py` (`build_rational_friction_polygon`, `verify_inner_cone_soundness`) | `runs/run05_highdim_coupled_3d/run_all.py` |
| **Proposition 2** (Warm-Start + Hierarchical Cert) | `src/cbf/array_shield.py` (`_WarmStartHighsSolver`, `CoupledArrayShield`), `src/verifier/exact_cert.py` (`verify_safe_certificate_hierarchical`) | `runs/run06_realtime_and_nonlinear_audit/run_all.py` |
| **Nonlinear Hertz & Real Hardware Loaders** | `src/sim/nonlinear_hertz_env.py`, `src/sim/uskin_benchmark_data.py`, `src/sim/unitac_loader.py` | `runs/run06_*`, `runs/run07_*`, `runs/run07b_*` |
