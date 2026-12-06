"""Independent exact rational certificate verifier (pure Python stdlib only).

CRITICAL ENGINEERING INVARIANT:
- This module MUST NOT import numpy, scipy, cvxpy, or any floating-point solver.
- All arithmetic is performed in exact ``fractions.Fraction`` with ZERO tolerance.
- A SAFE action is accepted ONLY if exact non-negative dual multipliers prove
  that EVERY point (including all extreme vertices) in the feasible state polytope
  satisfies all next-step safety constraints under worst-case bounded disturbances.
- An UNSAFE verdict is accepted ONLY if an explicit state & disturbance witness
  satisfies the original nonlinear hard-saturated observation and dynamics equations
  and strictly violates at least one safety constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple


def _dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    if len(a) != len(b):
        raise ValueError(f"Dimension mismatch in dot product: {len(a)} vs {len(b)}")
    acc = Fraction(0)
    for x, y in zip(a, b):
        acc += x * y
    return acc


def _matvec(M: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> List[Fraction]:
    return [_dot(row, v) for row in M]


def _matTvec(M: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> List[Fraction]:
    """Compute M^T v in exact Fraction arithmetic."""
    if not M:
        return []
    n_rows = len(M)
    n_cols = len(M[0])
    if len(v) != n_rows:
        raise ValueError(f"Dimension mismatch in M^T v: {n_rows} vs {len(v)}")
    out = [Fraction(0)] * n_cols
    for i in range(n_rows):
        vi = v[i]
        if vi == 0:
            continue
        row = M[i]
        for j in range(n_cols):
            if row[j] != 0:
                out[j] += row[j] * vi
    return out


def _clip(val: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@dataclass(frozen=True)
class ConstraintCertCheck:
    name: str
    passed: bool
    dual_nonneg: bool
    dual_exact_balance: bool
    upper_bound: Fraction
    rhs_limit: Fraction
    margin: Fraction
    disturbance_pad: Fraction
    reason: str = ""


@dataclass(frozen=True)
class SafeCertReport:
    passed: bool
    control_in_bounds: bool
    min_margin: Fraction
    constraint_checks: List[ConstraintCertCheck]
    vertices_checked: int = 0
    vertices_all_safe: bool = True
    reason: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "control_in_bounds": self.control_in_bounds,
            "min_margin_exact": f"{self.min_margin.numerator}/{self.min_margin.denominator}",
            "min_margin_float": float(self.min_margin),
            "vertices_checked": self.vertices_checked,
            "vertices_all_safe": self.vertices_all_safe,
            "reason": self.reason,
            "constraints": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "dual_nonneg": c.dual_nonneg,
                    "dual_exact_balance": c.dual_exact_balance,
                    "margin_float": float(c.margin),
                    "reason": c.reason,
                }
                for c in self.constraint_checks
            ],
        }


@dataclass(frozen=True)
class UnsafeWitnessReport:
    passed: bool
    prior_bounds_ok: bool
    disturbance_bounds_ok: bool
    dynamics_ok: bool
    nonlinear_observation_ok: bool
    safety_violated: bool
    violated_constraints: List[Tuple[str, Fraction]] = field(default_factory=list)
    constructed_noises: List[List[Fraction]] = field(default_factory=list)
    reason: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "prior_bounds_ok": self.prior_bounds_ok,
            "disturbance_bounds_ok": self.disturbance_bounds_ok,
            "dynamics_ok": self.dynamics_ok,
            "nonlinear_observation_ok": self.nonlinear_observation_ok,
            "safety_violated": self.safety_violated,
            "violated_constraints": [
                {"name": name, "violation_exact": f"{v.numerator}/{v.denominator}", "violation_float": float(v)}
                for name, v in self.violated_constraints
            ],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class NoGoGateReport:
    """Exact rational evaluation of Theorem 1 (Safety Control Blind-Zone No-Go Gate):
        Phi(y_t) = (F_max - P_{n,max}(y_t)) - rho_K * max(0, P_req - P_{n,min}(y_t))
    When Phi(y_t) < 0, no safe normal control input exists physically -> ABSTAIN.
    """

    feasible: bool
    phi: Fraction
    rho_K: Fraction
    f_max_total: Fraction
    p_n_min: Fraction
    p_n_max: Fraction
    p_req: Fraction
    reason: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "feasible": self.feasible,
            "phi_exact": f"{self.phi.numerator}/{self.phi.denominator}",
            "phi_float": float(self.phi),
            "rho_K_exact": f"{self.rho_K.numerator}/{self.rho_K.denominator}",
            "f_max_total": float(self.f_max_total),
            "p_n_min": float(self.p_n_min),
            "p_n_max": float(self.p_n_max),
            "p_req": float(self.p_req),
            "reason": self.reason,
        }


def evaluate_theorem1_gate(
    f_max_total: Fraction,
    p_n_min: Fraction,
    p_n_max: Fraction,
    p_req: Fraction,
    k_env_min: Sequence[Fraction],
    k_env_max: Sequence[Fraction],
) -> NoGoGateReport:
    """Exact pure-Fraction evaluation of Theorem 1 Pre-Shield Feasibility Gate."""
    if len(k_env_min) != len(k_env_max) or len(k_env_min) == 0:
        raise ValueError("k_env_min and k_env_max must be non-empty sequences of equal length")
    rho_K = Fraction(1)
    for k_lo, k_hi in zip(k_env_min, k_env_max):
        if k_lo <= 0 or k_hi < k_lo:
            raise ValueError(f"Invalid stiffness interval [{k_lo}, {k_hi}]")
        ratio = k_hi / k_lo
        if ratio > rho_K:
            rho_K = ratio

    deficit = p_req - p_n_min
    if deficit < 0:
        deficit = Fraction(0)

    phi = (f_max_total - p_n_max) - rho_K * deficit
    feasible = phi >= 0
    reason = "" if feasible else "THEOREM1_NOGO_BLIND_ZONE"
    return NoGoGateReport(
        feasible=feasible,
        phi=phi,
        rho_K=rho_K,
        f_max_total=f_max_total,
        p_n_min=p_n_min,
        p_n_max=p_n_max,
        p_req=p_req,
        reason=reason,
    )


def _worst_case_control_term_exact(
    Gm: Sequence[Fraction],
    B: Sequence[Sequence[Fraction]],
    u: Sequence[Fraction],
    k_env_min: Optional[Sequence[Fraction]] = None,
    k_env_max: Optional[Sequence[Fraction]] = None,
) -> Fraction:
    """Compute exact worst-case (G_m B(k)) u over k_ni in [k_env_min[i], k_env_max[i]]."""
    n_x = len(Gm)
    n_u = len(u)
    if k_env_min is None or k_env_max is None:
        ctrl_term = Fraction(0)
        for j in range(n_u):
            gb_j = Fraction(0)
            for i in range(n_x):
                if Gm[i] != 0 and B[i][j] != 0:
                    gb_j += Gm[i] * B[i][j]
            ctrl_term += gb_j * u[j]
        return ctrl_term

    # Normal control u[0] acts on indices 0..N_normal-1 through multiplicative stiffness k_ni in [k_lo, k_hi]
    n_normal = len(k_env_min)
    u_n = u[0]
    ctrl_term = Fraction(0)
    for i in range(n_normal):
        if Gm[i] != 0 and u_n != 0:
            v_lo = Gm[i] * k_env_min[i] * u_n
            v_hi = Gm[i] * k_env_max[i] * u_n
            ctrl_term += v_lo if v_lo >= v_hi else v_hi
    # Remaining state/control channels (tangential u[1..], etc.) use exact B entries
    for i in range(n_x):
        if Gm[i] == 0:
            continue
        for j in range(n_u):
            if j == 0 and i < n_normal:
                continue
            if B[i][j] != 0 and u[j] != 0:
                ctrl_term += Gm[i] * B[i][j] * u[j]
    return ctrl_term


def verify_safe_certificate(
    H: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    B: Sequence[Sequence[Fraction]],
    G: Sequence[Sequence[Fraction]],
    g: Sequence[Fraction],
    constraint_names: Sequence[str],
    d_max: Sequence[Fraction],
    u_lo: Sequence[Fraction],
    u_hi: Sequence[Fraction],
    u: Sequence[Fraction],
    lambdas: Sequence[Sequence[Fraction]],
    extreme_vertices: Optional[Sequence[Sequence[Fraction]]] = None,
    k_env_min: Optional[Sequence[Fraction]] = None,
    k_env_max: Optional[Sequence[Fraction]] = None,
) -> SafeCertReport:
    """Independently verify a SAFE control action via exact LP weak duality.

    Proves mathematically that for every xi in P = {xi | H xi <= b} (where the
    first n_x entries of xi are the current state x_k) and every disturbance
    d_k with |d_{k,j}| <= d_max[j], the next state x_{k+1} = A x_k + B u + d_k
    satisfies G x_{k+1} <= g.
    """
    n_x = len(A)
    n_u = len(B[0])
    n_xi = len(H[0]) if H else n_x
    n_ineq = len(H)
    n_cons = len(G)

    # 1. Control input box check
    control_ok = (len(u) == n_u) and all(u_lo[j] <= u[j] <= u_hi[j] for j in range(n_u))

    if len(lambdas) != n_cons:
        return SafeCertReport(
            passed=False,
            control_in_bounds=control_ok,
            min_margin=Fraction(-1),
            constraint_checks=[],
            reason=f"Expected {n_cons} dual vectors, got {len(lambdas)}",
        )

    checks: List[ConstraintCertCheck] = []
    min_margin: Optional[Fraction] = None
    all_cons_passed = True

    # 2. Exact Farkas / LP Weak Duality verification per safety constraint
    for m in range(n_cons):
        lam = lambdas[m]
        name = constraint_names[m]
        if len(lam) != n_ineq:
            all_cons_passed = False
            checks.append(
                ConstraintCertCheck(
                    name=name,
                    passed=False,
                    dual_nonneg=False,
                    dual_exact_balance=False,
                    upper_bound=Fraction(0),
                    rhs_limit=g[m],
                    margin=Fraction(-1),
                    disturbance_pad=Fraction(0),
                    reason=f"Dual length mismatch: {len(lam)} vs {n_ineq}",
                )
            )
            continue

        # 2a. Non-negativity: lambda_m >= 0
        dual_nonneg = all(val >= 0 for val in lam)

        # 2b. Compute target linear functional c_m = [G_m A, 0_{n_xi - n_x}]
        # G_m A has length n_x
        c_m = [Fraction(0)] * n_xi
        Gm = G[m]
        for j in range(n_x):
            acc = Fraction(0)
            for i in range(n_x):
                if Gm[i] != 0 and A[i][j] != 0:
                    acc += Gm[i] * A[i][j]
            c_m[j] = acc

        # Exact dual stationarity: H^T lambda_m == c_m
        HT_lam = _matTvec(H, lam)
        dual_exact_balance = all(HT_lam[j] == c_m[j] for j in range(n_xi))

        # 2c. Exact control contribution max_{k in [k_min, k_max]} (G_m B(k)) u
        ctrl_term = _worst_case_control_term_exact(
            Gm=Gm, B=B, u=u, k_env_min=k_env_min, k_env_max=k_env_max
        )

        # 2d. Exact worst-case bounded disturbance padding: sum_i |G_{m,i}| d_max[i]
        dist_pad = Fraction(0)
        for i in range(n_x):
            if Gm[i] != 0:
                dist_pad += abs(Gm[i]) * d_max[i]

        # 2e. Exact dual upper bound: lambda_m^T b + (G_m B) u + dist_pad <= g_m
        dual_obj = _dot(lam, b)
        upper_bound = dual_obj + ctrl_term + dist_pad
        margin = g[m] - upper_bound

        passed_m = dual_nonneg and dual_exact_balance and (margin >= 0)
        reason_parts: List[str] = []
        if not dual_nonneg:
            reason_parts.append("negative_dual_multiplier")
        if not dual_exact_balance:
            reason_parts.append("dual_balance_residual_nonzero")
        if margin < 0:
            reason_parts.append("upper_bound_exceeds_safety_limit")

        if not passed_m:
            all_cons_passed = False
        if min_margin is None or margin < min_margin:
            min_margin = margin

        checks.append(
            ConstraintCertCheck(
                name=name,
                passed=passed_m,
                dual_nonneg=dual_nonneg,
                dual_exact_balance=dual_exact_balance,
                upper_bound=upper_bound,
                rhs_limit=g[m],
                margin=margin,
                disturbance_pad=dist_pad,
                reason=";".join(reason_parts),
            )
        )

    # 3. Optional explicit extreme-vertex verification
    vertices_checked = 0
    vertices_all_safe = True
    if extreme_vertices:
        for v in extreme_vertices:
            vertices_checked += 1
            # Check vertex belongs to P: H v <= b
            Hv = _matvec(H, v)
            if any(Hv[r] > b[r] for r in range(n_ineq)):
                vertices_all_safe = False
                continue
            x_v = v[:n_x]
            Ax = _matvec(A, x_v)
            for m in range(n_cons):
                Gm = G[m]
                ctrl_m = _worst_case_control_term_exact(
                    Gm=Gm, B=B, u=u, k_env_min=k_env_min, k_env_max=k_env_max
                )
                dist_pad = sum(abs(Gm[i]) * d_max[i] for i in range(n_x))
                val = _dot(Gm, Ax) + ctrl_m + dist_pad
                if val > g[m]:
                    vertices_all_safe = False

    overall_passed = control_ok and all_cons_passed and vertices_all_safe
    reason = ""
    if not control_ok:
        reason = "control_out_of_bounds"
    elif not all_cons_passed:
        reason = "dual_certificate_failed"
    elif not vertices_all_safe:
        reason = "extreme_vertex_check_failed"

    return SafeCertReport(
        passed=overall_passed,
        control_in_bounds=control_ok,
        min_margin=min_margin if min_margin is not None else Fraction(0),
        constraint_checks=checks,
        vertices_checked=vertices_checked,
        vertices_all_safe=vertices_all_safe,
        reason=reason,
    )


def verify_unsafe_witness(
    x_window: Sequence[Sequence[Fraction]],
    y_window: Sequence[Sequence[Fraction]],
    u_prev_window: Sequence[Sequence[Fraction]],
    d_prev_window: Sequence[Sequence[Fraction]],
    d_next: Sequence[Fraction],
    u_cand: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    B: Sequence[Sequence[Fraction]],
    C: Sequence[Sequence[Fraction]],
    G: Sequence[Sequence[Fraction]],
    g: Sequence[Fraction],
    constraint_names: Sequence[str],
    noise_bound: Sequence[Fraction],
    y_min: Sequence[Fraction],
    y_max: Sequence[Fraction],
    x_lo: Sequence[Fraction],
    x_hi: Sequence[Fraction],
    d_max: Sequence[Fraction],
    k_env_min: Optional[Sequence[Fraction]] = None,
    k_env_max: Optional[Sequence[Fraction]] = None,
    k_prev_window: Optional[Sequence[Sequence[Fraction]]] = None,
    k_next: Optional[Sequence[Fraction]] = None,
) -> UnsafeWitnessReport:
    """Independently verify an UNSAFE counterexample witness against the ORIGINAL
    nonlinear hard-saturated sensor equations and interval-stiffness dynamics in
    exact Fraction arithmetic.

    Ordering convention:
        x_window[0] = x_k (most recent), x_window[1] = x_{k-1}, ...
        y_window[0] = y_k (most recent), y_window[1] = y_{k-1}, ...
        u_prev_window[0] = u_{k-1} (when len(x_window) >= 2), ...
        d_prev_window[0] = d_{k-1} (when len(x_window) >= 2), ...
    """
    n_x = len(A)
    n_y = len(C)
    W = len(x_window)

    if W < 1 or len(y_window) != W:
        return UnsafeWitnessReport(
            passed=False,
            prior_bounds_ok=False,
            disturbance_bounds_ok=False,
            dynamics_ok=False,
            nonlinear_observation_ok=False,
            safety_violated=False,
            reason="invalid_window_length",
        )

    def _apply_B(u_vec: Sequence[Fraction], k_pair: Optional[Sequence[Fraction]]) -> List[Fraction]:
        if k_pair is None:
            return _matvec(B, u_vec)
        out = _matvec(B, u_vec)
        out[0] = k_pair[0] * u_vec[0]
        out[1] = k_pair[1] * u_vec[0]
        return out

    def _stiffness_in_bounds(k_pair: Optional[Sequence[Fraction]]) -> bool:
        if k_pair is None or k_env_min is None or k_env_max is None:
            return True
        return len(k_pair) == 2 and all(k_env_min[i] <= k_pair[i] <= k_env_max[i] for i in (0, 1))

    # 1. Prior state bounds
    prior_ok = True
    for x in x_window:
        if len(x) != n_x or any(x[j] < x_lo[j] or x[j] > x_hi[j] for j in range(n_x)):
            prior_ok = False
            break

    # 2. Disturbance bounds
    dist_ok = (len(d_next) == n_x) and all(abs(d_next[j]) <= d_max[j] for j in range(n_x))
    if dist_ok:
        for d_prev in d_prev_window:
            if len(d_prev) != n_x or any(abs(d_prev[j]) > d_max[j] for j in range(n_x)):
                dist_ok = False
                break

    # 3. Exact dynamics equations across the window (for W >= 2) + stiffness bounds
    dynamics_ok = _stiffness_in_bounds(k_next)
    if dynamics_ok and W >= 2:
        if len(u_prev_window) < W - 1 or len(d_prev_window) < W - 1:
            dynamics_ok = False
        else:
            for t in range(W - 1):
                k_prev_t = k_prev_window[t] if k_prev_window is not None else None
                if not _stiffness_in_bounds(k_prev_t):
                    dynamics_ok = False
                    break
                Ax = _matvec(A, x_window[t + 1])
                Bu = _apply_B(u_prev_window[t], k_prev_t)
                x_pred = [Ax[i] + Bu[i] + d_prev_window[t][i] for i in range(n_x)]
                if any(x_pred[i] != x_window[t][i] for i in range(n_x)):
                    dynamics_ok = False
                    break

    # 4. Exact nonlinear hard-saturated observation equations:
    #    exists nu_t in [-eps, eps] s.t. clip(C x_t + nu_t, y_min, y_max) == y_t
    obs_ok = True
    constructed_noises: List[List[Fraction]] = []
    for t in range(W):
        Cx = _matvec(C, x_window[t])
        y_t = y_window[t]
        nu_t: List[Fraction] = []
        for j in range(n_y):
            eps = noise_bound[j]
            lo = y_min[j]
            hi = y_max[j]
            z = Cx[j]
            yj = y_t[j]
            if yj >= hi:
                # Upper saturation: valid iff z + eps >= hi
                nu_j = eps
            elif yj <= lo:
                # Lower saturation: valid iff z - eps <= lo
                nu_j = -eps
            else:
                # Interior reading: valid iff |yj - z| <= eps
                nu_j = yj - z
            if abs(nu_j) > eps:
                obs_ok = False
            # Explicitly evaluate nonlinear hard-saturation equation
            if _clip(z + nu_j, lo, hi) != yj:
                obs_ok = False
            nu_t.append(nu_j)
        constructed_noises.append(nu_t)

    # 5. Next-step safety violation under u_cand, k_next, and d_next
    Ax_k = _matvec(A, x_window[0])
    Bu_cand = _apply_B(u_cand, k_next)
    x_next = [Ax_k[i] + Bu_cand[i] + d_next[i] for i in range(n_x)]
    violated: List[Tuple[str, Fraction]] = []
    for m in range(len(G)):
        lhs = _dot(G[m], x_next)
        if lhs > g[m]:
            violated.append((constraint_names[m], lhs - g[m]))

    safety_violated = len(violated) > 0
    passed = prior_ok and dist_ok and dynamics_ok and obs_ok and safety_violated

    reason_parts: List[str] = []
    if not prior_ok:
        reason_parts.append("prior_bounds_violated")
    if not dist_ok:
        reason_parts.append("disturbance_bounds_violated")
    if not dynamics_ok:
        reason_parts.append("dynamics_mismatch")
    if not obs_ok:
        reason_parts.append("nonlinear_observation_mismatch")
    if not safety_violated:
        reason_parts.append("no_safety_constraint_violated")

    return UnsafeWitnessReport(
        passed=passed,
        prior_bounds_ok=prior_ok,
        disturbance_bounds_ok=dist_ok,
        dynamics_ok=dynamics_ok,
        nonlinear_observation_ok=obs_ok,
        safety_violated=safety_violated,
        violated_constraints=violated,
        constructed_noises=constructed_noises,
        reason=";".join(reason_parts),
    )


def verify_box_extreme_vertices(
    x_box_lo: Sequence[Fraction],
    x_box_hi: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    B: Sequence[Sequence[Fraction]],
    G: Sequence[Sequence[Fraction]],
    g: Sequence[Fraction],
    d_max: Sequence[Fraction],
    u: Sequence[Fraction],
) -> Tuple[bool, int, Fraction]:
    """Exhaustively check all 2^n_x extreme vertices of an axis-aligned state box
    in exact Fraction arithmetic (for n_x = 6, checks all 64 vertices)."""
    n_x = len(x_box_lo)
    n_cons = len(G)
    Bu = _matvec(B, u)
    dist_pads = [sum(abs(G[m][i]) * d_max[i] for i in range(n_x)) for m in range(n_cons)]

    total_vertices = 1 << n_x
    min_margin: Optional[Fraction] = None
    all_safe = True

    for mask in range(total_vertices):
        x_v = [x_box_hi[j] if (mask & (1 << j)) else x_box_lo[j] for j in range(n_x)]
        Ax = _matvec(A, x_v)
        x_nom_next = [Ax[i] + Bu[i] for i in range(n_x)]
        for m in range(n_cons):
            margin = g[m] - (_dot(G[m], x_nom_next) + dist_pads[m])
            if min_margin is None or margin < min_margin:
                min_margin = margin
            if margin < 0:
                all_safe = False

    return all_safe, total_vertices, (min_margin if min_margin is not None else Fraction(0))


@dataclass(frozen=True)
class FarkasInfeasibilityReport:
    """Exact pure-Fraction verification of Theorem 6 eq. (6.1) Farkas dual infeasibility:
        lambda >= 0,  H^T lambda == 0,  lambda^T b < 0  =>  {xi | H xi <= b} is EMPTY.
    """

    passed: bool
    dual_nonneg: bool
    dual_zero_balance: bool
    strictly_negative_rhs: bool
    dual_obj: Fraction
    reason: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "dual_nonneg": self.dual_nonneg,
            "dual_zero_balance": self.dual_zero_balance,
            "strictly_negative_rhs": self.strictly_negative_rhs,
            "dual_obj_float": float(self.dual_obj),
            "reason": self.reason,
        }


def verify_farkas_infeasibility_exact(
    H_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    b: Sequence[Fraction],
    n_xi: int,
    lam_farkas: Sequence[Tuple[int, Fraction]],
) -> FarkasInfeasibilityReport:
    """Verify Farkas infeasibility certificate (Theorem 6 eq. 6.1) in pure Fraction arithmetic.

    Args:
        H_sparse: Sparse row representation of H, where H_sparse[r] = [(col, val), ...].
        b: Exact Fraction RHS vector of length len(H_sparse).
        n_xi: Number of variables.
        lam_farkas: Sparse list of (row_idx, lam_val) pairs.
    """
    dual_nonneg = all(val >= 0 for _, val in lam_farkas)
    ht_lam = [Fraction(0)] * n_xi
    dual_obj = Fraction(0)
    for r, val in lam_farkas:
        if val == 0:
            continue
        dual_obj += val * b[r]
        for col, h_val in H_sparse[r]:
            ht_lam[col] += h_val * val

    zero_bal = all(v == 0 for v in ht_lam)
    neg_rhs = dual_obj < 0
    passed = dual_nonneg and zero_bal and neg_rhs
    reason_parts = []
    if not dual_nonneg:
        reason_parts.append("negative_farkas_multiplier")
    if not zero_bal:
        reason_parts.append("HT_lambda_nonzero")
    if not neg_rhs:
        reason_parts.append("lambda_dot_b_not_negative")
    return FarkasInfeasibilityReport(
        passed=passed,
        dual_nonneg=dual_nonneg,
        dual_zero_balance=zero_bal,
        strictly_negative_rhs=neg_rhs,
        dual_obj=dual_obj,
        reason=";".join(reason_parts),
    )


def verify_safe_certificate_sparse(
    H_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    b: Sequence[Fraction],
    n_xi: int,
    n_x: int,
    G_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    g: Sequence[Fraction],
    constraint_names: Sequence[str],
    c_targets_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    B_cols_for_u: Sequence[Sequence[Tuple[int, Fraction]]],
    d_max: Sequence[Fraction],
    u_lo: Sequence[Fraction],
    u_hi: Sequence[Fraction],
    u: Sequence[Fraction],
    lambdas_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    k_env_min: Sequence[Fraction],
    k_env_max: Sequence[Fraction],
) -> SafeCertReport:
    """High-dimensional (4N) sparse pure-Fraction exact dual certificate verifier.

    Identical mathematical soundness (ZERO tolerance in Q) to ``verify_safe_certificate``,
    operating directly on sparse row/dual representations to avoid O(N^3) zero products.
    """
    n_u = len(u_lo)
    n_cons = len(G_sparse)
    n_normal = len(k_env_min)
    control_ok = (len(u) == n_u) and all(u_lo[j] <= u[j] <= u_hi[j] for j in range(n_u))

    if len(lambdas_sparse) != n_cons:
        return SafeCertReport(
            passed=False,
            control_in_bounds=control_ok,
            min_margin=Fraction(-1),
            constraint_checks=[],
            reason=f"Expected {n_cons} sparse duals, got {len(lambdas_sparse)}",
        )

    checks: List[ConstraintCertCheck] = []
    min_margin: Optional[Fraction] = None
    all_passed = True
    u_n = u[0]

    for m in range(n_cons):
        lam_sp = lambdas_sparse[m]
        dual_nonneg = all(val >= 0 for _, val in lam_sp)

        # Compute H^T lambda_m in sparse exact Fraction
        ht_lam: Dict[int, Fraction] = {}
        dual_obj = Fraction(0)
        for r, lval in lam_sp:
            if lval == 0:
                continue
            dual_obj += lval * b[r]
            for col, hval in H_sparse[r]:
                ht_lam[col] = ht_lam.get(col, Fraction(0)) + hval * lval

        # Exact dual balance: H^T lambda_m == c_m
        target_dict = {col: val for col, val in c_targets_sparse[m] if val != 0}
        all_cols = set(ht_lam.keys()) | set(target_dict.keys())
        dual_bal = all(ht_lam.get(col, Fraction(0)) == target_dict.get(col, Fraction(0)) for col in all_cols)

        # Exact worst-case control term over interval stiffness k_ni in [k_min, k_max]
        ctrl_term = Fraction(0)
        dist_pad = Fraction(0)
        for state_idx, g_val in G_sparse[m]:
            if g_val == 0:
                continue
            if d_max[state_idx] != 0:
                dist_pad += abs(g_val) * d_max[state_idx]
            if state_idx < n_normal and u_n != 0:
                v_lo = g_val * k_env_min[state_idx] * u_n
                v_hi = g_val * k_env_max[state_idx] * u_n
                ctrl_term += v_lo if v_lo >= v_hi else v_hi
            else:
                for u_j, b_val in B_cols_for_u[state_idx]:
                    if u_j == 0 and state_idx < n_normal:
                        continue
                    if u[u_j] != 0:
                        ctrl_term += g_val * b_val * u[u_j]

        upper_bound = dual_obj + ctrl_term + dist_pad
        margin = g[m] - upper_bound
        passed_m = dual_nonneg and dual_bal and (margin >= 0)
        if not passed_m:
            all_passed = False
        if min_margin is None or margin < min_margin:
            min_margin = margin

        reason_parts = []
        if not dual_nonneg:
            reason_parts.append("negative_dual_multiplier")
        if not dual_bal:
            reason_parts.append("dual_balance_residual_nonzero")
        if margin < 0:
            reason_parts.append("upper_bound_exceeds_safety_limit")

        checks.append(
            ConstraintCertCheck(
                name=constraint_names[m],
                passed=passed_m,
                dual_nonneg=dual_nonneg,
                dual_exact_balance=dual_bal,
                upper_bound=upper_bound,
                rhs_limit=g[m],
                margin=margin,
                disturbance_pad=dist_pad,
                reason=";".join(reason_parts),
            )
        )

    overall_passed = control_ok and all_passed
    return SafeCertReport(
        passed=overall_passed,
        control_in_bounds=control_ok,
        min_margin=min_margin if min_margin is not None else Fraction(0),
        constraint_checks=checks,
        reason="" if overall_passed else ("control_out_of_bounds" if not control_ok else "dual_certificate_failed"),
    )


def verify_safe_certificate_hierarchical(
    H_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    b: Sequence[Fraction],
    N: int,
    f_max_total: Fraction,
    f_min_taxel: Fraction,
    mu_min: Fraction,
    c_M: Fraction,
    cone_normals: Sequence[Tuple[Fraction, Fraction]],
    beta_tau: Fraction,
    d_max: Sequence[Fraction],
    u_lo: Sequence[Fraction],
    u_hi: Sequence[Fraction],
    u: Sequence[Fraction],
    k_env_min: Sequence[Fraction],
    k_env_max: Sequence[Fraction],
    lam_total: Sequence[Tuple[int, Fraction]],
    lam_pn_min: Sequence[Sequence[Tuple[int, Fraction]]],
    lam_tx_pos: Sequence[Sequence[Tuple[int, Fraction]]],
    lam_tx_neg: Sequence[Sequence[Tuple[int, Fraction]]],
    lam_ty_pos: Sequence[Sequence[Tuple[int, Fraction]]],
    lam_ty_neg: Sequence[Sequence[Tuple[int, Fraction]]],
) -> SafeCertReport:
    """Two-tier hierarchical pure-Fraction exact certificate verifier (ZERO numpy/scipy).

    Tier 1: Verifies ONLY the 1 + 5N basis dual certificates via exact sparse H^T lambda == c:
      - lam_total      for sum_{i=0}^{N-1} p_{n,i}
      - lam_pn_min[i]  for -p_{n,i}
      - lam_tx_pos[i], lam_tx_neg[i], lam_ty_pos[i], lam_ty_neg[i] for +-f_{tx,i}, +-f_{ty,i}
    Tier 2: Algebraically proves all 1 + N + N*M safety constraints (including all N*M
      3D friction cone facets) via O(NM) exact non-negative scalar combinations in Q.
    """
    zero = Fraction(0)
    one = Fraction(1)
    neg_one = Fraction(-1)
    control_ok = (len(u) == 3) and all(u_lo[j] <= u[j] <= u_hi[j] for j in range(3))

    def _verify_basis_dual(
        lam_sp: Sequence[Tuple[int, Fraction]], target: Dict[int, Fraction]
    ) -> Tuple[bool, bool, Fraction]:
        nonneg = True
        ht_lam: Dict[int, Fraction] = {}
        obj = zero
        for r, lv in lam_sp:
            if lv < 0:
                nonneg = False
            if lv == 0:
                continue
            obj += lv * b[r]
            for col, hv in H_sparse[r]:
                ht_lam[col] = ht_lam.get(col, zero) + hv * lv
        all_cols = set(ht_lam.keys()) | set(target.keys())
        bal = all(ht_lam.get(c, zero) == target.get(c, zero) for c in all_cols)
        return nonneg, bal, obj

    # --- Tier 1: Verify 1 + 5N basis certificates ---
    ok_tot_nn, ok_tot_bal, ub_tot = _verify_basis_dual(lam_total, {i: one for i in range(N)})
    basis_ok = ok_tot_nn and ok_tot_bal

    ub_pn_min: List[Fraction] = []
    ub_tx_pos: List[Fraction] = []
    ub_tx_neg: List[Fraction] = []
    ub_ty_pos: List[Fraction] = []
    ub_ty_neg: List[Fraction] = []

    for i in range(N):
        nn, bl, ub = _verify_basis_dual(lam_pn_min[i], {i: neg_one})
        basis_ok = basis_ok and nn and bl
        ub_pn_min.append(ub)

        nn, bl, ub = _verify_basis_dual(lam_tx_pos[i], {N + 2 * i: one})
        basis_ok = basis_ok and nn and bl
        ub_tx_pos.append(ub)

        nn, bl, ub = _verify_basis_dual(lam_tx_neg[i], {N + 2 * i: neg_one})
        basis_ok = basis_ok and nn and bl
        ub_tx_neg.append(ub)

        nn, bl, ub = _verify_basis_dual(lam_ty_pos[i], {N + 2 * i + 1: one})
        basis_ok = basis_ok and nn and bl
        ub_ty_pos.append(ub)

        nn, bl, ub = _verify_basis_dual(lam_ty_neg[i], {N + 2 * i + 1: neg_one})
        basis_ok = basis_ok and nn and bl
        ub_ty_neg.append(ub)

    # --- Tier 2: Algebraic O(NM) exact safety verification ---
    u_n, u_tx, u_ty = u[0], u[1], u[2]
    c_mu = c_M * mu_min
    if c_mu < 0:
        basis_ok = False

    min_margin: Optional[Fraction] = None
    all_cons_ok = basis_ok
    checks: List[ConstraintCertCheck] = []

    # 2a. Total normal force ceiling: sum_i p_ni + sum_i max(k_lo*u_n, k_hi*u_n) + sum_i d_i <= F_max
    ctrl_tot = zero
    dist_tot = zero
    for i in range(N):
        v1, v2 = k_env_min[i] * u_n, k_env_max[i] * u_n
        ctrl_tot += v1 if v1 >= v2 else v2
        dist_tot += d_max[i]
    upper_tot = ub_tot + ctrl_tot + dist_tot
    margin_tot = f_max_total - upper_tot
    passed_tot = ok_tot_nn and ok_tot_bal and (margin_tot >= 0)
    all_cons_ok = all_cons_ok and passed_tot
    min_margin = margin_tot
    checks.append(
        ConstraintCertCheck(
            name="total_normal_force_max",
            passed=passed_tot,
            dual_nonneg=ok_tot_nn,
            dual_exact_balance=ok_tot_bal,
            upper_bound=upper_tot,
            rhs_limit=f_max_total,
            margin=margin_tot,
            disturbance_pad=dist_tot,
            reason="" if passed_tot else "total_force_failed",
        )
    )

    # 2b. Per-taxel minimum normal force & N*M 3D friction cone facets
    for i in range(N):
        # Minimum normal force: -p_ni + max(-k_lo*u_n, -k_hi*u_n) + d_i <= -f_min
        v1, v2 = -k_env_min[i] * u_n, -k_env_max[i] * u_n
        ctrl_min_i = v1 if v1 >= v2 else v2
        upper_min_i = ub_pn_min[i] + ctrl_min_i + d_max[i]
        margin_min_i = (-f_min_taxel) - upper_min_i
        if margin_min_i < min_margin:
            min_margin = margin_min_i
        if margin_min_i < 0:
            all_cons_ok = False

        # Precompute per-taxel normal term for friction cone: c_mu * (ub_pn_min + ctrl_min_i + d_i)
        cone_pn_term = c_mu * (ub_pn_min[i] + ctrl_min_i + d_max[i])
        d_tx = d_max[N + 2 * i]
        d_ty = d_max[N + 2 * i + 1]
        bu_tx = beta_tau * u_tx
        bu_ty = beta_tau * u_ty

        for a_m, b_m in cone_normals:
            val_m = cone_pn_term + a_m * bu_tx + b_m * bu_ty
            if a_m > 0:
                val_m += a_m * (ub_tx_pos[i] + d_tx)
            elif a_m < 0:
                val_m += (-a_m) * (ub_tx_neg[i] + d_tx)
            if b_m > 0:
                val_m += b_m * (ub_ty_pos[i] + d_ty)
            elif b_m < 0:
                val_m += (-b_m) * (ub_ty_neg[i] + d_ty)
            margin_m = -val_m
            if margin_m < min_margin:
                min_margin = margin_m
            if margin_m < 0:
                all_cons_ok = False

    overall_passed = control_ok and all_cons_ok
    return SafeCertReport(
        passed=overall_passed,
        control_in_bounds=control_ok,
        min_margin=min_margin if min_margin is not None else zero,
        constraint_checks=checks,
        reason="" if overall_passed else ("control_out_of_bounds" if not control_ok else "hierarchical_cert_failed"),
    )
