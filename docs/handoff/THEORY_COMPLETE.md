# CT-Shield Complete Theoretical Reference (`THEORY_COMPLETE.md`)

> **Scope**: Unified mathematical reference for paper writing and independent review, aligned 1:1 with the frozen CT-Shield v1.0 implementation (`src/`), regression suite (`tests/`), and experimental receipts (`runs/run01_*` – `runs/run08_*`).
> **Core Architectural Invariant**: Floating-point solvers (HiGHS LP / SLSQP QP) only *propose* candidates and dual multipliers; every safety verdict is certified in zero-tolerance exact rational arithmetic (`fractions.Fraction`, zero floating-point solver dependencies).

---

## 1. System & Degraded Sensor Formulation

### 1.1 Minimal 2-Taxel Contact Dynamics (Runs 01–04)
State vector $x_t = [p_{n,1}, p_{n,2}, p_{\tau,1}, p_{\tau,2}, z_1, z_2]^\top \in \mathbb{Q}^6$, control input $u_t = [u_{n,t}, u_{\tau,t}]^\top \in \mathcal{U} = [u_{\text{lo}}, u_{\text{hi}}]$.
- **Multiplicative Interval Contact Stiffness**: Unknown bounded per-taxel stiffness $k_{n,i} \in [K_{\text{env,min},i}, K_{\text{env,max},i}]$ with stiffness uncertainty ratio:
  $$\rho_K \triangleq \max_{i} \frac{K_{\text{env,max},i}}{K_{\text{env,min},i}} \ge 1.$$
- **Unilateral Normal Force & First-Order Viscoelastic Hysteresis**:
  $$p_{n,i,t+1} = \max\bigl(0,\; (1-\alpha_n) p_{n,i,t} + \gamma_h z_{i,t} + k_{n,i} u_{n,t} + d_{n,i,t}\bigr),$$
  $$z_{i,t+1} = \alpha_z z_{i,t} + \beta_z p_{n,i,t} + d_{z,i,t}.$$
- **Hard-Saturated Degraded Sensor Observation**:
  $$y_{i,t} = \mathrm{clip}\bigl(s_p p_{n,i,t} + c_z z_{i,t} + \nu_{i,t},\; y_{\min,i},\; S_{\text{sat},i}\bigr), \quad |\nu_{i,t}| \le \delta.$$
  When $y_{i,t} = S_{\text{sat},i}$ (upper saturation), the observation yields **only a lower bound** $s_p p_{n,i,t} + c_z z_{i,t} \ge S_{\text{sat},i} - \delta$; the upper bound collapses to the physical prior box.

### 1.2 General $4N$-Dimensional Coupled 3D Array (Runs 05–07b)
State vector $x_t = [p_n \in \mathbb{Q}^N,\; p_\tau \in \mathbb{Q}^{2N},\; z \in \mathbb{Q}^N]^\top \in \mathbb{Q}^{4N}$, control $u_t = [u_n, u_{tx}, u_{ty}]^\top \in \mathbb{Q}^3$, observation $y_t = [y_n \in \mathbb{Q}^N,\; y_\tau \in \mathbb{Q}^{2N}]^\top \in \mathbb{Q}^{3N}$:
$$y_{n,t} = \mathrm{clip}\bigl(K p_{n,t} + K_{\text{cross}} p_{\tau,t} + C_z z_t + \nu_{n,t},\; y_{n,\min},\; y_{n,\max}\bigr), \quad y_{\tau,t} = \mathrm{clip}\bigl(p_{\tau,t} + \nu_{\tau,t},\; y_{\tau,\min},\; y_{\tau,\max}\bigr),$$
where $K \in \mathbb{Q}^{N \times N}$ is an invertible non-diagonal elastomer coupling matrix and $K_{\text{cross}} \in \mathbb{Q}^{N \times 2N}$ is the shear-to-normal crosstalk matrix.

### 1.3 Physical Safety Set $\mathcal{S}$
1. **Total Normal Force Ceiling (Anti-Crush)**: $\sum_{i=1}^N p_{n,i} \le F_{\max}$.
2. **Minimum Contact Force (Anti-Lift-off)**: $p_{n,i} \ge f_{\min} \;\; \forall i$.
3. **Coulomb Friction Cone (Anti-Slip)**:
   - 2D: $|p_{\tau,i}| \le \mu_{\min} p_{n,i}$;
   - 3D: $\|p_{\tau,i}\|_2 = \sqrt{f_{tx,i}^2 + f_{ty,i}^2} \le \mu_{\min} p_{n,i}$.

### 1.4 Standing Assumptions (A1–A3) & Proof-Artifact Note
- **A1 (Bounded Observation Noise & Process Disturbance)**: Sensor noise $|\nu_{t}| \le \delta$ and process disturbance $|d_t| \le \bar{d}$ lie strictly inside known rational $\ell_\infty$ boxes.
- **A2 (Bounded Multiplicative Contact Stiffness & Sustained Contact)**: Unknown per-taxel normal stiffness satisfies $0 < K_{\text{env,min},i} \le k_{n,i} \le K_{\text{env,max},i}$ with ratio $\rho_K \ge 1$; Theorem 4 identification additionally requires strictly unsaturated readings and sustained contact across 3 consecutive steps.
- **A3 (Invertible Coupling & First-Order Linear Viscoelastic Hysteresis)**: In the $4N$ coupled array, normal coupling matrix $K \in \mathbb{Q}^{N \times N}$ is invertible ($\|K^{-1}\|_\infty < \infty$) and hysteresis follows first-order linear recursion $z_{t+1} = \alpha_z z_t + \beta_z p_{n,t}$.
- **Missing-Artifact Disclosure**: Full line-by-line LaTeX proof appendices originate from the theory track (CT-T) manuscript draft and are not duplicated verbatim here; this document records exact statements, formulas, rational counterexamples, executable regression links, and applicable boundaries.

---

## 2. Core Theorems & Propositions

### Theorem 1 — Safety Control Blind-Zone No-Go Theorem (CT-T T-S1)
- **Statement**: Given feasible set $\Omega_t$ induced by observation $y_t$ with certified total normal-force bounds $P_{n,\min}(y_t) \le \sum_i p_{n,i,t} \le P_{n,\max}(y_t)$, stiffness ratio $\rho_K = K_{\text{env,max}} / K_{\text{env,min}} \ge 1$, and required next-step anti-slip total normal force $P_{\text{req}}$, define the **Pre-Shield Feasibility Gate**:
  $$\Phi(y_t) \triangleq \bigl(F_{\max} - P_{n,\max}(y_t)\bigr) - \rho_K \cdot \max\bigl(0,\; P_{\text{req}} - P_{n,\min}(y_t)\bigr).$$
  Whenever $\Phi(y_t) < 0$, **no physically safe normal control input $u_n$ exists** that simultaneously guarantees anti-crush ($\le F_{\max}$ under $K_{\text{env,max}}$) and anti-slip ($\ge P_{\text{req}}$ under $K_{\text{env,min}}$). Any certified shield MUST output `ABSTAIN` / `INFEASIBLE`.
- **Exact Rational Counterexamples (Permanent Regression Tests in `tests/test_theorem1_regression.py`)**:
  - **Counterexample A (Omniscient Stiffness Blind Zone)**: $F_{\max}=10, \mu_{\min}=1/2, K=I_2, S_{\text{sat}}=(4,4), \delta=1/2, K_{\text{env}} \in [100, 300]$ ($\rho_K = 3$), exact state $p_n=(4,4)$ ($P_{n,\min}=P_{n,\max}=8$), next tangential load $p_\tau=(9/4, 9/4) \implies P_{\text{req}} = 9$. Then $\Phi = (10-8) - 3(9-8) = -1 < 0 \implies$ `ABSTAIN`.
  - **Counterexample B (Saturation-Induced Blind Zone)**: Same parameters with $K_{\text{env}}=100$ ($\rho_K=1$), saturated observation $y_t=(4,4)$, prior $P_{n,\max}=10$, lower bound $P_{n,\min}=2(4-1/2)=7$, $P_{\text{req}}=8$. Then $\Phi = (10-10) - 1(8-7) = -1 < 0 \implies$ `ABSTAIN`.
  - **Tight Feasibility Boundary**: Reducing Counterexample A to $K_{\text{env}} \in [100, 200]$ ($\rho_K=2$) gives $\Phi = 0 \ge 0$, and $u_n = 1/200$ is certified `SAFE` in exact `Fraction`.
- **Implementation & Evidence**: `src/verifier/exact_cert.py` (`evaluate_theorem1_gate`), Run 02 (`4/4 PASS`).

### Theorem 2 & Theorem 3 — Sliding-Window Set-Valued Inversion & Heterogeneous Threshold Trade-off (CT-T T-S2)
- **Sliding-Window Polytope ($\mathcal{P}_W$)**: Over window $W \ge 1$ with joint state $\xi = [x_t; x_{t-1}; \dots; x_{t-W+1}] \in \mathbb{Q}^{n_x W}$, exact linear observation inequalities (two-sided if unsaturated, one-sided if saturated) and exact interval-stiffness dynamics coupling form a rational polytope $\mathcal{P}_W = \{\xi \mid H \xi \le b\}$.
- **Exact Dual Certification (Weak Duality + Neumaier-Shcherbina Dual Repair)**: For each safety constraint $m$, any $\lambda_m \in \mathbb{Q}_{\ge 0}^M$ satisfying exact zero-residual stationarity $H^\top \lambda_m = c_m$ and $\lambda_m^\top b + \max_{k \in [k_{\min}, k_{\max}]}(G_m B(k) u) + \sum_i |G_{m,i}| \bar{d}_i \le g_m$ proves next-step safety over **all** points (including all extreme vertices) of $\mathcal{P}_W$. Floating-point dual residuals $r = c_m - H^\top \hat{\lambda}_m$ are repaired exactly onto explicit prior-box rows $0 \dots 2n_\xi - 1$ in `Fraction`.
- **Heterogeneous vs. Homogeneous Saturation Budget ($S_{\text{sat},1} + S_{\text{sat},2} = B$)**: Under asymmetric load distributions, matching heterogeneous thresholds (e.g., $(2.5, 5.5)$ vs. $(4.0, 4.0)$) raises coverage on matched asymmetric regimes from `0%` to `100%` (overall `25.0% -> 43.75%` in Run 02), at the cost of reduced coverage on balanced loads (`100% -> 25%`) and zero coverage on reversed asymmetry.
- **Window Knee**: Empirically verified in Run 02 ($W \in \{1,2,3,4\}$) that $W=3$ is the engineering knee (coverage `58.3% -> 66.7% -> 75.0%`, rescuing saturation-transition scenario S12; $W=4$ plateaus at `75.0%`), coinciding with the theoretical minimum window of Theorem 4.

### Theorem 4 — $W=3$ Active Safe Microprobe & Online Stiffness Identification (CT-T T-S3)
- **Exact 3-Step Identification Equations** (strictly unsaturated across $t, t+1, t+2$, sustained contact):
  $$\Delta_2 y_i \triangleq y_{i,t+2} - (1 + \alpha_z) y_{i,t+1} + \alpha_z y_{i,t}, \qquad \Psi_u \triangleq s_p u_{n,t+1} + (c_z \beta_z - s_p \alpha_z) u_{n,t}.$$
  With noise bound $|\nu| \le \delta$ (and optional process disturbance pads), the true stiffness $k_i$ is guaranteed to lie in the contracted interval:
  $$K_{\text{id},i} = [K_{\text{env,min},i}, K_{\text{env,max},i}] \cap \left[\frac{\Delta_2 y_i}{\Psi_u} - \epsilon_k,\; \frac{\Delta_2 y_i}{\Psi_u} + \epsilon_k\right], \qquad \epsilon_k = \frac{2(1 + \alpha_z)\delta}{|\Psi_u|}.$$
- **Hysteresis Blind-Probe Nullspace Singularity Gate**: Whenever $|\Psi_u| < 10^{-12}$ (exact nullspace $u_{n,t+1} = (\alpha_z - c_z \beta_z) u_{n,t}$ for $s_p=1$), the identifier MUST trigger `SINGULAR_BLIND_PROBE`, reject the update, and preserve the prior interval.
- **Zero-Net-Displacement Positive Safe Microprobe**: Applying $u_{n,t} = +u_p, u_{n,t+1} = -u_p$ returns net displacement to zero and guarantees anti-crush whenever:
  $$0 < u_p \le u_{p,\text{crush}} \triangleq \frac{F_{\max} - P_{n,\max}(y_t)}{K_{\text{env,max},1} + K_{\text{env,max},2}}.$$
- **Exact Rational Benchmark (Test B in `tests/test_theorem4_microprobe.py`)**: On Counterexample A with $\alpha_z=1/2, \beta_z=1/4, c_z=1, \delta=1/20, S_{\text{sat}}=(9,9), k_{\text{true}}=200, u_p=1/400 \le u_{p,\text{crush}}=1/300$:
  $$\Psi_u = -\frac{1}{320}, \quad \epsilon_k = 48\text{ N/m}, \quad K_{\text{id}} = [152, 248]\text{ N/m}, \quad \rho_K = \frac{31}{19} < 2, \quad \Phi = \frac{7}{19} > 0.$$
- **Implementation & Evidence**: `src/observers/stiffness_id.py` (pure stdlib `Fraction`), Run 03 (`3/3 PASS`, closed-loop `ABSTAIN` reduced by `42.9%` relative to passive shield).

### Theorem 5 — Three-Mode Runtime State Machine & Near-Saturation Negative Microprobe (CT-T T-S4)
- **Near-Saturation Negative Zero-Net-Displacement Microprobe**: When near upper saturation ($u_{p,\text{sat}}$ small/zero) and both taxels possess strict anti-slip margin $p_{n,i,\min}(\Omega_t) > p_{n,i,\text{req}}$, apply $u_{n,t} = -u_p, u_{n,t+1} = +u_p$ bounded by:
  $$0 < u_p \le u_{p,\text{slip}} \triangleq \min_{i=1,2} \frac{p_{n,i,\min}(\Omega_t) - p_{n,i,\text{req}}}{K_{\text{env,max},i}}$$
  (strict inequality $u_p < u_{p,\text{slip}}$ when $p_{n,i,\text{req}} = 0$ to prevent contact lift-off). By symmetry $|\Psi_u^{(-)}| = |\Psi_u^{(+)}|$, Theorem 4 contracts $[K_{\min}, K_{\max}]$ without triggering saturation.
- **Three-Mode Runtime Transitions (`CTShieldRuntime`)**:
  - **Mode 1 (`MODE_1_NORMAL`)**: $\Phi_{\text{now}} \ge 0$ and $\Phi_{\text{fut}} \ge \eta \implies$ certified `SAFE` / `CORRECTED`.
  - **Mode 2 (`MODE_2_MICROPROBE`)**: $\Phi_{\text{now}} \ge 0$, $\Phi_{\text{fut}} < \eta$, $\rho_K > 1$, warmup $W_{\text{eff}} \ge 2$, and legal positive/negative probe exists (each probe step independently verified in `Fraction`). Unexpected saturation/lift-off aborts immediately to Mode 3. Upon completion, returns to Mode 1 iff $\Phi_{\text{now}} \ge 0 \land \Phi_{\text{fut}} \ge 0$, else enters Mode 3.
  - **Mode 3 (`MODE_3_ABSTAIN`)**: $\Phi_{\text{now}} < 0$, probe failure, or no certified safe action $\implies$ `ABSTAIN`.
- **Implementation & Evidence**: `src/cbf/shield_proto.py` (`CTShieldRuntime`), `tests/test_theorem5_runtime.py`, Run 04 (Tests C & D: `0%` crush, `0%` slip, `0` False-Safe).

### Theorem 5' — Deterministic Timeout Gate & Fallback Control (CT-T T-S5)
- **Statement**: Every online evaluation is guarded by a hard wall-clock deadline $\tau_{\text{fb}}$ (e.g., $50\text{ ms}$). If solve + exact `Fraction` verification exceeds $\tau_{\text{fb}}$ or Mode 3 (`ABSTAIN`) is entered, the runtime deterministically disengages nominal/filtered control and applies fallback control $u_{\text{fb}}$ (e.g., zero-increment hold brake), explicitly separating telemetry into `CERTIFIED_SAFE` vs. `FALLBACK_ENGAGED`. Never disguises timeout as safe.
- **Implementation & Evidence**: `src/cbf/shield_proto.py`, `src/cbf/array_shield.py`, Run 05 & Run 06.

### Theorem 6 — $4N$-Dimensional Coupled Array Dual Feasibility & Width Bound (CT-T T-S5)
- **Dual Infeasibility Criterion (6.1 — Farkas Certificate)**: Compatible set $\mathcal{P} = \{\xi \mid H\xi \le b\}$ is empty iff there exists $\lambda \in \mathbb{Q}_{\ge 0}^M$ such that $H^\top \lambda = 0$ and $\lambda^\top b < 0$ (verified in pure `Fraction` via `verify_farkas_infeasibility_exact`).
- **Condition-Number & Crosstalk Width Upper Bound (6.2)**: Under invertible coupling $K \in \mathbb{Q}^{N \times N}$, crosstalk $K_{\text{cross}}$, and hysteresis $C_z$:
  $$\mathrm{Width}_{\text{total}} \le N \cdot \Bigl(2 \|K^{-1}\|_\infty \delta_n + \|K^{-1} K_{\text{cross}}\|_\infty \Delta_\tau + \|K^{-1} C_z\|_\infty \Delta_z\Bigr).$$
- **Implementation & Evidence**: `src/models/coupled_array.py` (pure `Fraction` Gauss-Jordan $K^{-1}$), `src/verifier/exact_cert.py`, Run 05 Benchmark A (`12/12` 100% bound & Farkas consistency across $N \in \{4, 8, 16\}$).

### Proposition 1 & Proposition 2 — Pure-`Fraction` 3D Friction Cone & Hierarchical Basis Certification (CT-T T-S5 / Run 06)
- **Proposition 1 (Pythagorean Rational Inner Polygon)**: Parameterizing normals via $a(t)=(1-t^2)/(1+t^2), b(t)=2t/(1+t^2)$ guarantees $a_j^2 + b_j^2 \equiv 1$ in $\mathbb{Q}$. Choosing rational $c_M > 0$ satisfying $2 c_M^2 \le \min_j (1 + a_j a_{j+1} + b_j b_{j+1})$ proves every polygon vertex lies strictly inside the Euclidean 3D cone $\|p_\tau\|_2 \le \mu_{\min} p_n$ (`0%` False-Safe):
  - $M=8$: $c_8 = 9237/10000$ (empirical loss `7.63%` vs. theoretical $1-\cos(\pi/8)=7.612\%$);
  - $M=16$: $c_{16} = 9807/10000$ (empirical loss `1.93%` vs. theoretical $1-\cos(\pi/16)=1.9215\%$).
- **Proposition 2 (Two-Tier Hierarchical Basis-Certificate Verification)**: Verifying only $1 + 5N$ basis duals (total normal max, per-taxel normal min, per-taxel $\pm f_{tx}, \pm f_{ty}$) in exact sparse `Fraction`, then combining them via $O(NM)$ non-negative rational scalars, is algebraically equivalent to full $1+N+NM$ dual certification while reducing verification cost by $17\times$–$23\times$ (`22.1 ms` at $N=16, M=16$).

---

## 3. Applicable Boundaries & Known Failure Modes
1. **Model-Envelope Requirement**: Mathematical safety certificates hold strictly when true physical evolution lies inside the assumed $[K_{\min}, K_{\max}]$, $\delta$, and $\bar{d}$ bounds (`in_model_envelope == True`). Under deliberate OOD breaches (Run 06 `shock_scale=1.6`), CT-Shield refuses false certification (`FALLBACK_ENGAGED = 36.7%`, `0%` crush), but zero-increment hold $u_{\text{fb}}=0$ cannot counteract sustained external OOD shear impulses (`36.7%` slip).
2. **Real-Time Ceiling at $N=16$**: With `warmstart_hierarchical`, $N \le 8$ ($M=16$) stays strictly below $50\text{ ms}$ (`0%` timeout), whereas $N=16$ averages `90.2 ms` and triggers deterministic timeout fallback.
3. **Real-Hardware Calibration & Offline Scope**: On UniTac-NV (Run 07b), extreme irregular loads (`arbitrary_obj`, peak `32.35 N`) and non-orthogonal sensor-FT alignment residuals (`±1.07 N`) reduce 3D coverage to `91.3%` and `SAFE` pass-through to `2.2%–4.6%`. Offline replay does not substitute for closed-loop hardware experiments.
