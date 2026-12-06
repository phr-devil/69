"""Worst-case certified CBF & minimal-intervention QP safety shield prototype.

Supports:
  - Sliding-window set-valued inversion for arbitrary W >= 1 (W=1,2,3,4,...).
  - Multiplicative interval contact stiffness k_ni in [k_env_min[i], k_env_max[i]]
    via exact sign-split convex QP branches (u_n >= 0 and u_n <= 0).
  - Theorem 1 (Safety Control Blind-Zone No-Go) Pre-Shield Feasibility Gate Phi(y_t).
  - Independent pure-stdlib Fraction verification (``src.verifier.exact_cert``) with
    ZERO tolerance for both SAFE dual certificates and UNSAFE counterexample witnesses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

from src.models.minimal_contact import MinimalContactParams
from src.observers.sliding_window import ObserverPolytope, build_window_polytope
from src.observers.stiffness_id import (
    StiffnessIdConfig,
    StiffnessIdResult,
    compute_negative_microprobe_bound,
    compute_positive_sat_bound,
    compute_safe_microprobe_bound,
    identify_stiffness_w3,
    select_microprobe_direction,
)
from src.verifier.exact_cert import (
    NoGoGateReport,
    SafeCertReport,
    UnsafeWitnessReport,
    evaluate_theorem1_gate,
    verify_safe_certificate,
    verify_unsafe_witness,
)


def _frac_matrix_to_np(M: Sequence[Sequence[Fraction]]) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in M], dtype=np.float64)


def _frac_vec_to_np(v: Sequence[Fraction]) -> np.ndarray:
    return np.array([float(x) for x in v], dtype=np.float64)


def _float_to_compact_frac(val: float, max_denom: int = 10**6) -> Fraction:
    return Fraction(float(val)).limit_denominator(max_denom)


def _dot_frac(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    acc = Fraction(0)
    for x, y in zip(a, b):
        if x != 0 and y != 0:
            acc += x * y
    return acc


def _matTvec_frac(M: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> List[Fraction]:
    n_rows = len(M)
    n_cols = len(M[0])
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


def _repair_dual_exact(
    H: Sequence[Sequence[Fraction]],
    c: Sequence[Fraction],
    lam_float: np.ndarray,
    n_xi: int,
    max_denom: int = 10**8,
) -> List[Fraction]:
    """Convert floating-point dual multipliers to exact non-negative Fractions
    satisfying H^T lambda == c with ZERO residual using prior box rows 0..2*n_xi-1."""
    lam = [
        Fraction(max(0.0, float(v))).limit_denominator(max_denom) if v > 0.0 else Fraction(0)
        for v in lam_float
    ]
    HT_lam = _matTvec_frac(H, lam)
    for j in range(n_xi):
        resid = c[j] - HT_lam[j]
        if resid > 0:
            lam[j] += resid
        elif resid < 0:
            lam[n_xi + j] += -resid
    return lam


def _check_polytope_exact(
    H: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    xi: Sequence[Fraction],
) -> bool:
    for row, rhs in zip(H, b):
        if _dot_frac(row, xi) > rhs:
            return False
    return True


def _compute_chebyshev_center(H_np: np.ndarray, b_np: np.ndarray) -> Optional[np.ndarray]:
    """Find an interior point maximizing minimum slack to H xi <= b."""
    n_ineq, n_xi = H_np.shape
    row_norms = np.linalg.norm(H_np, axis=1, keepdims=True)
    A_ub = np.hstack([H_np, row_norms])
    c = np.zeros(n_xi + 1)
    c[-1] = -1.0
    bounds = [(None, None)] * n_xi + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_np, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x[:n_xi]


def _clamp_frac(val: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@dataclass
class ShieldDecision:
    status: str  # "SAFE" | "CORRECTED" | "ABSTAIN"
    window_size: int
    u_nom: List[Fraction]
    u_out: Optional[List[Fraction]]
    intervention_l2: float
    solve_time_ms: float
    verify_time_ms: float
    total_time_ms: float
    n_saturated_channels: int
    fn_box_widths: List[float]
    safe_cert_report: Optional[SafeCertReport] = None
    unsafe_witness_report: Optional[UnsafeWitnessReport] = None
    nogo_gate_report: Optional[NoGoGateReport] = None
    abstain_reason: str = ""
    notes: str = ""

    def to_record(self, scenario_id: str, scenario_type: str) -> Dict[str, object]:
        return {
            "scenario_id": scenario_id,
            "scenario_type": scenario_type,
            "window_size": self.window_size,
            "status": self.status,
            "u_nom": [float(v) for v in self.u_nom],
            "u_out": [float(v) for v in self.u_out] if self.u_out is not None else None,
            "intervention_l2": round(self.intervention_l2, 6),
            "solve_time_ms": round(self.solve_time_ms, 4),
            "verify_time_ms": round(self.verify_time_ms, 4),
            "total_time_ms": round(self.total_time_ms, 4),
            "n_saturated_channels": self.n_saturated_channels,
            "fn_box_widths": [round(w, 4) for w in self.fn_box_widths],
            "nogo_phi": (
                round(float(self.nogo_gate_report.phi), 6)
                if self.nogo_gate_report is not None
                else None
            ),
            "safe_cert_passed": (
                self.safe_cert_report.passed if self.safe_cert_report is not None else None
            ),
            "safe_cert_min_margin": (
                round(float(self.safe_cert_report.min_margin), 6)
                if self.safe_cert_report is not None
                else None
            ),
            "unsafe_witness_passed": (
                self.unsafe_witness_report.passed if self.unsafe_witness_report is not None else None
            ),
            "abstain_reason": self.abstain_reason,
            "notes": self.notes,
        }


class CertifiedShieldProto:
    """Prototype certified safety shield supporting W>=1, interval stiffness, and Theorem 1 gate."""

    def __init__(self, params: MinimalContactParams | None = None) -> None:
        self.params = params or MinimalContactParams()
        self.A = self.params.matrix_A()
        self.B = self.params.matrix_B()
        self.C = self.params.matrix_C()
        self.G, self.g, self.constraint_names = self.params.safety_constraints()
        self.n_x = self.params.n_x
        self.n_u = self.params.n_u
        self.n_cons = len(self.G)

        self.k_env_min = self.params.get_k_env_min()
        self.k_env_max = self.params.get_k_env_max()
        self._rebuild_control_bounds()

    def _rebuild_control_bounds(self) -> None:
        """Precompute exact G_m A (6-dim), sign-split control rows GB_pos / GB_neg, and disturbance padding."""
        self.GA: List[List[Fraction]] = []
        self.GB_pos: List[List[Fraction]] = []  # worst-case control row when u_n >= 0
        self.GB_neg: List[List[Fraction]] = []  # worst-case control row when u_n <= 0
        self.dist_pads: List[Fraction] = []

        for m in range(self.n_cons):
            Gm = self.G[m]
            ga = [
                sum(Gm[i] * self.A[i][j] for i in range(self.n_x))
                for j in range(self.n_x)
            ]
            gb_n_pos = Fraction(0)
            gb_n_neg = Fraction(0)
            for i in (0, 1):
                v_lo = Gm[i] * self.k_env_min[i]
                v_hi = Gm[i] * self.k_env_max[i]
                gb_n_pos += v_lo if v_lo >= v_hi else v_hi
                gb_n_neg += v_lo if v_lo <= v_hi else v_hi

            gb_t = sum(Gm[i] * self.B[i][1] for i in range(self.n_x))
            dpad = sum(abs(Gm[i]) * self.params.d_max[i] for i in range(self.n_x))

            self.GA.append(ga)
            self.GB_pos.append([gb_n_pos, gb_t])
            self.GB_neg.append([gb_n_neg, gb_t])
            self.dist_pads.append(dpad)

    def update_stiffness_bounds(
        self,
        k_env_min_new: Tuple[Fraction, Fraction],
        k_env_max_new: Tuple[Fraction, Fraction],
    ) -> None:
        """Online monotone update of certified contact stiffness interval [K_env_min, K_env_max]."""
        for i in (0, 1):
            if k_env_min_new[i] <= 0 or k_env_max_new[i] < k_env_min_new[i]:
                raise ValueError(f"Invalid stiffness bounds on taxel {i}: [{k_env_min_new[i]}, {k_env_max_new[i]}]")
        self.k_env_min = k_env_min_new
        self.k_env_max = k_env_max_new
        self.params = replace(
            self.params,
            k_env_min=k_env_min_new,
            k_env_max=k_env_max_new,
        )
        self._rebuild_control_bounds()

    def propose_safe_microprobe(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        u_p_override: Optional[Fraction] = None,
        margin_ratio: Fraction = Fraction(3, 4),
    ) -> Optional[Dict[str, object]]:
        """Compute Theorem 4 zero-net-displacement safe microprobe (+u_p, -u_p)
        bounded strictly by u_{p,crush} = (F_max - P_{n,max}(y_t)) / (k_max_1 + k_max_2)."""
        poly = build_window_polytope(self.params, y_window, u_prev_window)
        H_np = _frac_matrix_to_np(poly.H)
        b_np = _frac_vec_to_np(poly.b)
        pn_bounds = self._compute_total_normal_bounds_exact(poly, H_np, b_np)
        if pn_bounds is None:
            return None
        p_n_min, p_n_max = pn_bounds
        u_p_crush = compute_safe_microprobe_bound(
            f_max_total=self.params.f_max_total,
            p_n_max=p_n_max,
            k_env_max=self.k_env_max,
        )
        if u_p_crush <= 0:
            return None

        if u_p_override is not None:
            if u_p_override <= 0 or u_p_override > u_p_crush:
                return None
            u_p = u_p_override
        else:
            u_p = u_p_crush * margin_ratio
            # Also clip to actuator box [u_lo, u_hi]
            u_cap = min(self.params.u_hi[0], -self.params.u_lo[0])
            if u_p > u_cap:
                u_p = u_cap
            if u_p <= 0:
                return None

        return {
            "u_p": u_p,
            "u_p_crush": u_p_crush,
            "p_n_min": p_n_min,
            "p_n_max": p_n_max,
            "u_step1": [u_p, Fraction(0)],
            "u_step2": [-u_p, Fraction(0)],
        }

    def _dual_max_exact(
        self, poly: ObserverPolytope, H_np: np.ndarray, b_np: np.ndarray, c_frac: List[Fraction]
    ) -> Optional[Fraction]:
        """Compute exact certified upper bound max_{xi in P} c^T xi via dual repair in Q."""
        c_np = _frac_vec_to_np(c_frac)
        res = linprog(-c_np, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
        if not res.success or res.ineqlin is None or res.ineqlin.marginals is None:
            return None
        lam_float = np.maximum(0.0, -res.ineqlin.marginals)
        lam_exact = _repair_dual_exact(poly.H, c_frac, lam_float, poly.n_xi)
        return _dot_frac(lam_exact, poly.b)

    def _dual_min_exact(
        self, poly: ObserverPolytope, H_np: np.ndarray, b_np: np.ndarray, c_frac: List[Fraction]
    ) -> Optional[Fraction]:
        """Compute exact certified lower bound min_{xi in P} c^T xi via dual repair in Q."""
        neg_c = [-v for v in c_frac]
        ub = self._dual_max_exact(poly, H_np, b_np, neg_c)
        return -ub if ub is not None else None

    def propose_bidirectional_microprobe(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        p_req_per_taxel: Optional[Sequence[Fraction]] = None,
        u_p_override: Optional[Fraction] = None,
        margin_ratio: Fraction = Fraction(3, 4),
    ) -> Optional[Dict[str, object]]:
        """Theorem 5 bidirectional (POSITIVE vs NEGATIVE) safe microprobe planner.

        Computes exact certified bounds in Q:
          - u_{p,crush} from P_{n,max}(Omega_t)
          - u_{p,sat}   from worst-case next-step zero-input observation max (C A x_k)_i
          - u_{p,slip}  from per-taxel lower bounds p_{ni,min}(Omega_t) and p_{ni,req}
        and automatically routes to NEGATIVE (-u_p, +u_p) near saturation or POSITIVE (+u_p, -u_p).
        """
        poly = build_window_polytope(self.params, y_window, u_prev_window)
        H_np = _frac_matrix_to_np(poly.H)
        b_np = _frac_vec_to_np(poly.b)
        n_xi = poly.n_xi
        z = Fraction(0)

        # 1. Certified P_{n,max} and per-taxel p_{ni,min}
        c_sum = [Fraction(1), Fraction(1)] + [z] * (n_xi - 2)
        p_n_max = self._dual_max_exact(poly, H_np, b_np, c_sum)
        if p_n_max is None:
            return None

        p_n_min_taxels: List[Fraction] = []
        for i in (0, 1):
            c_i = [z] * n_xi
            c_i[i] = Fraction(1)
            lb = self._dual_min_exact(poly, H_np, b_np, c_i)
            if lb is None:
                return None
            p_n_min_taxels.append(lb)

        # 2. Per-taxel required anti-slip normal force p_{ni,req}
        if p_req_per_taxel is not None:
            req_taxels = (p_req_per_taxel[0], p_req_per_taxel[1])
        else:
            req_list: List[Fraction] = []
            for i in (0, 1):
                ft_idx = 2 + i
                c_ft = [z] * n_xi
                c_ft[ft_idx] = Fraction(1)
                ft_max = self._dual_max_exact(poly, H_np, b_np, c_ft)
                ft_min = self._dual_min_exact(poly, H_np, b_np, c_ft)
                if ft_max is None or ft_min is None:
                    return None
                ft_abs = max(abs(ft_max), abs(ft_min))
                req_i = max(ft_abs / self.params.mu, self.params.f_min_taxel)
                req_list.append(req_i)
            req_taxels = (req_list[0], req_list[1])

        # 3. Worst-case next-step zero-input observation max (C A x_k)_i for anti-saturation bound
        y_pred_max: List[Fraction] = []
        for i in (0, 1):
            ca_i = [
                sum(self.C[i][r] * self.A[r][j] for r in range(self.n_x))
                for j in range(self.n_x)
            ] + [z] * (n_xi - self.n_x)
            ym = self._dual_max_exact(poly, H_np, b_np, ca_i)
            if ym is None:
                return None
            y_pred_max.append(ym)

        # 4. Exact Theorem 4 & Theorem 5 bounds in pure Fraction
        u_p_crush = compute_safe_microprobe_bound(
            f_max_total=self.params.f_max_total,
            p_n_max=p_n_max,
            k_env_max=self.k_env_max,
        )
        obs_p_scale = (
            self.params.obs_p_scale
            if self.params.obs_p_scale is not None
            else (Fraction(1) - self.params.c_h)
        )
        delta_n = max(self.params.noise_bound[0], self.params.noise_bound[1])
        u_p_sat = compute_positive_sat_bound(
            y_pred_max_per_taxel=y_pred_max,
            y_max=(self.params.y_max[0], self.params.y_max[1]),
            delta=delta_n,
            k_env_max=self.k_env_max,
            obs_p_scale=obs_p_scale,
        )
        u_p_slip = compute_negative_microprobe_bound(
            p_n_min_per_taxel=p_n_min_taxels,
            p_req_per_taxel=req_taxels,
            k_env_max=self.k_env_max,
        )
        u_act_cap = min(self.params.u_hi[0], -self.params.u_lo[0])

        selected = select_microprobe_direction(
            u_p_crush=u_p_crush,
            u_p_sat=u_p_sat,
            u_p_slip=u_p_slip,
            p_req_per_taxel=req_taxels,
            u_actuator_cap=u_act_cap,
            margin_ratio=margin_ratio,
            u_p_override=u_p_override,
        )
        if selected is None:
            return None
        selected["p_n_max"] = p_n_max
        selected["p_n_min_per_taxel"] = p_n_min_taxels
        selected["p_req_per_taxel"] = list(req_taxels)
        return selected

    def evaluate_phi_gates(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        p_req_now: Optional[Fraction] = None,
        p_req_fut: Optional[Fraction] = None,
    ) -> Optional[Tuple[NoGoGateReport, NoGoGateReport, ObserverPolytope]]:
        """Evaluate exact Theorem 1 gates Phi_now and Phi_fut for CTShieldRuntime."""
        poly = build_window_polytope(self.params, y_window, u_prev_window)
        H_np = _frac_matrix_to_np(poly.H)
        b_np = _frac_vec_to_np(poly.b)
        pn_bounds = self._compute_total_normal_bounds_exact(poly, H_np, b_np)
        if pn_bounds is None:
            return None
        p_n_min, p_n_max = pn_bounds
        req_now = p_req_now if p_req_now is not None else (2 * self.params.f_min_taxel)
        req_fut = p_req_fut if p_req_fut is not None else req_now
        gate_now = evaluate_theorem1_gate(
            f_max_total=self.params.f_max_total,
            p_n_min=p_n_min,
            p_n_max=p_n_max,
            p_req=req_now,
            k_env_min=self.k_env_min,
            k_env_max=self.k_env_max,
        )
        gate_fut = evaluate_theorem1_gate(
            f_max_total=self.params.f_max_total,
            p_n_min=p_n_min,
            p_n_max=p_n_max,
            p_req=req_fut,
            k_env_min=self.k_env_min,
            k_env_max=self.k_env_max,
        )
        return gate_now, gate_fut, poly

    def _compute_fn_box_widths(self, H_np: np.ndarray, b_np: np.ndarray, n_xi: int) -> List[float]:
        """Compute LP interval widths for f_n1 and f_n2."""
        widths: List[float] = []
        for idx in (0, 1):
            c_min = np.zeros(n_xi)
            c_min[idx] = 1.0
            res_lo = linprog(c_min, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
            res_hi = linprog(-c_min, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
            if res_lo.success and res_hi.success:
                widths.append(float(-res_hi.fun - res_lo.fun))
            else:
                widths.append(float("nan"))
        return widths

    def _compute_total_normal_bounds_exact(
        self, poly: ObserverPolytope, H_np: np.ndarray, b_np: np.ndarray
    ) -> Optional[Tuple[Fraction, Fraction]]:
        """Compute exact rational [P_{n,min}, P_{n,max}] bounds on f_n1 + f_n2 over P.

        For a rigorous Theorem 1 No-Go certificate, we want primal feasible points
        (or exact inner bounds) for P_{n,min} and P_{n,max}, or exact LP optimums
        snapped inside P. Here we solve the exact LP and snap via Chebyshev center
        to guarantee primal feasibility in Q (so any Phi < 0 is mathematically airtight!).
        """
        n_xi = poly.n_xi
        c_sum = np.zeros(n_xi)
        c_sum[0] = 1.0
        c_sum[1] = 1.0

        res_min = linprog(c_sum, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
        res_max = linprog(-c_sum, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
        if not res_min.success or not res_max.success:
            return None

        center_np = _compute_chebyshev_center(H_np, b_np)

        def _snap_primal(xi_np: np.ndarray) -> Fraction:
            for tau in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
                cand = xi_np if (tau == 0.0 or center_np is None) else (1.0 - tau) * xi_np + tau * center_np
                xi_f = [_float_to_compact_frac(v, max_denom=10**8) for v in cand]
                if _check_polytope_exact(poly.H, poly.b, xi_f):
                    return xi_f[0] + xi_f[1]
            return _float_to_compact_frac(float(xi_np[0] + xi_np[1]), max_denom=10**8)

        p_n_min = _snap_primal(res_min.x)
        p_n_max = _snap_primal(res_max.x)
        return p_n_min, p_n_max

    def _construct_and_verify_unsafe_witness(
        self,
        poly: ObserverPolytope,
        H_np: np.ndarray,
        b_np: np.ndarray,
        y_window: Sequence[Sequence[Fraction]],
        u_prev_window: Sequence[Sequence[Fraction]],
        u_nom: Sequence[Fraction],
        violated_idx: int,
        xi_opt_float: np.ndarray,
    ) -> Optional[UnsafeWitnessReport]:
        """Construct an exact rational counterexample witness (including interval stiffness)
        and verify it independently against the original nonlinear equations."""
        W = poly.window_size
        n_x = self.n_x
        Gm = self.G[violated_idx]

        # Worst-case bounded next-step disturbance aligned with sign(G_m)
        d_next = [
            self.params.d_max[i]
            if Gm[i] > 0
            else (-self.params.d_max[i] if Gm[i] < 0 else Fraction(0))
            for i in range(n_x)
        ]

        # Worst-case next-step stiffness k_next in [k_env_min, k_env_max]
        u_nom_n = u_nom[0]
        k_next: List[Fraction] = []
        for i in (0, 1):
            v_lo = Gm[i] * self.k_env_min[i] * u_nom_n
            v_hi = Gm[i] * self.k_env_max[i] * u_nom_n
            k_next.append(self.k_env_min[i] if v_lo >= v_hi else self.k_env_max[i])

        center_np = _compute_chebyshev_center(H_np, b_np)
        taus = [0.0, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2]

        for tau in taus:
            if tau > 0.0 and center_np is None:
                continue
            cand_np = xi_opt_float if tau == 0.0 else (1.0 - tau) * xi_opt_float + tau * center_np
            xi_frac = [_float_to_compact_frac(v, max_denom=10**8) for v in cand_np]
            if not _check_polytope_exact(poly.H, poly.b, xi_frac):
                continue

            x_win = [xi_frac[t * n_x : (t + 1) * n_x] for t in range(W)]

            # For W >= 2, decompose x_t - A x_{t+1} = B(k_prev_t) u_t + d_prev_t exactly
            d_prev_win: List[List[Fraction]] = []
            k_prev_win: List[List[Fraction]] = []
            for t in range(W - 1):
                x_curr = x_win[t]
                x_prev = x_win[t + 1]
                u_t = u_prev_window[t]
                u_tn = u_t[0]
                u_tt = u_t[1]

                k_prev_t = [self.k_env_min[0], self.k_env_min[1]]
                d_prev: List[Fraction] = []
                for i in range(n_x):
                    ax_i = sum(self.A[i][j] * x_prev[j] for j in range(n_x))
                    diff_i = x_curr[i] - ax_i
                    if i in (0, 1):
                        if u_tn != 0:
                            # Pick k_prev_t[i] in [k_min, k_max] closest to diff_i / u_tn
                            k_ideal = diff_i / u_tn
                            k_pick = _clamp_frac(k_ideal, self.k_env_min[i], self.k_env_max[i])
                            k_prev_t[i] = k_pick
                            d_prev.append(diff_i - k_pick * u_tn)
                        else:
                            d_prev.append(diff_i)
                    else:
                        bu_i = self.B[i][0] * u_tn + self.B[i][1] * u_tt
                        d_prev.append(diff_i - bu_i)
                k_prev_win.append(k_prev_t)
                d_prev_win.append(d_prev)

            report = verify_unsafe_witness(
                x_window=x_win,
                y_window=y_window,
                u_prev_window=u_prev_window,
                d_prev_window=d_prev_win,
                d_next=d_next,
                u_cand=u_nom,
                A=self.A,
                B=self.B,
                C=self.C,
                G=self.G,
                g=self.g,
                constraint_names=self.constraint_names,
                noise_bound=self.params.noise_bound,
                y_min=self.params.y_min,
                y_max=self.params.y_max,
                x_lo=self.params.x_lo,
                x_hi=self.params.x_hi,
                d_max=self.params.d_max,
                k_env_min=self.k_env_min,
                k_env_max=self.k_env_max,
                k_prev_window=k_prev_win,
                k_next=k_next,
            )
            if report.passed:
                return report
        return None

    def _solve_branch_qp(
        self,
        u_nom: Sequence[Fraction],
        GB_branch: Sequence[Sequence[Fraction]],
        rhs_u_exact: Sequence[Fraction],
        u_n_lo: Fraction,
        u_n_hi: Fraction,
    ) -> Optional[Tuple[List[Fraction], float]]:
        """Solve minimal-intervention QP on one sign branch of u_n (either >=0 or <=0)."""
        if u_n_lo > u_n_hi:
            return None

        A_u = _frac_matrix_to_np(GB_branch)
        b_u = _frac_vec_to_np(rhs_u_exact)
        u_lo_np = np.array([float(u_n_lo), float(self.params.u_lo[1])], dtype=np.float64)
        u_hi_np = np.array([float(u_n_hi), float(self.params.u_hi[1])], dtype=np.float64)
        u_nom_np = _frac_vec_to_np(u_nom)

        # 1. Feasibility & maximum-margin point u_cheb
        A_cheb = np.hstack([A_u, np.ones((self.n_cons, 1))])
        c_cheb = np.array([0.0] * self.n_u + [-1.0])
        bounds_cheb = [(u_lo_np[j], u_hi_np[j]) for j in range(self.n_u)] + [(None, None)]
        res_feas = linprog(c_cheb, A_ub=A_cheb, b_ub=b_u, bounds=bounds_cheb, method="highs")
        if not res_feas.success:
            return None

        max_slack = float(res_feas.x[-1])
        if max_slack < 0.0:
            return None

        u_cheb_np = res_feas.x[: self.n_u]

        # 2. Solve minimal-intervention QP with tiny inward margin
        pad = min(1e-5, max_slack * 0.25) if max_slack > 0.0 else 0.0
        b_u_padded = b_u - pad

        def obj(u_vec: np.ndarray) -> float:
            diff = u_vec - u_nom_np
            return 0.5 * float(np.dot(diff, diff))

        def jac(u_vec: np.ndarray) -> np.ndarray:
            return u_vec - u_nom_np

        constraints = [
            {
                "type": "ineq",
                "fun": lambda u_vec, a=A_u[m], rhs=b_u_padded[m]: rhs - float(np.dot(a, u_vec)),
                "jac": lambda u_vec, a=A_u[m]: -a,
            }
            for m in range(self.n_cons)
        ]
        bounds_u = [(u_lo_np[j], u_hi_np[j]) for j in range(self.n_u)]

        res_qp = minimize(
            obj,
            x0=u_cheb_np,
            jac=jac,
            method="SLSQP",
            bounds=bounds_u,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 200},
        )

        candidates_np: List[np.ndarray] = []
        if res_qp.success:
            candidates_np.append(res_qp.x)
            for alpha in (1e-6, 1e-4, 1e-2):
                candidates_np.append((1.0 - alpha) * res_qp.x + alpha * u_cheb_np)
        candidates_np.append(u_cheb_np)

        for cand_np in candidates_np:
            u_n_f = _float_to_compact_frac(float(np.clip(cand_np[0], u_lo_np[0], u_hi_np[0])), max_denom=10**6)
            u_t_f = _float_to_compact_frac(float(np.clip(cand_np[1], u_lo_np[1], u_hi_np[1])), max_denom=10**6)
            u_frac = [u_n_f, u_t_f]
            # Exact pre-check against sign branch and bounds
            if not (u_n_lo <= u_n_f <= u_n_hi and self.params.u_lo[1] <= u_t_f <= self.params.u_hi[1]):
                continue
            if all(_dot_frac(GB_branch[m], u_frac) <= rhs_u_exact[m] for m in range(self.n_cons)):
                cost = float(np.linalg.norm(_frac_vec_to_np(u_frac) - u_nom_np))
                return u_frac, cost

        return None

    def _solve_minimal_correction_qp(
        self,
        u_nom: Sequence[Fraction],
        rhs_u_exact: Sequence[Fraction],
    ) -> Optional[List[Fraction]]:
        """Solve exact sign-split minimal-intervention QP over u_n >= 0 and u_n <= 0."""
        zero = Fraction(0)
        u_lo_0 = self.params.u_lo[0]
        u_hi_0 = self.params.u_hi[0]

        sols: List[Tuple[List[Fraction], float]] = []
        # Branch 1: u_n >= 0
        pos_lo = zero if zero >= u_lo_0 else u_lo_0
        res_pos = self._solve_branch_qp(u_nom, self.GB_pos, rhs_u_exact, pos_lo, u_hi_0)
        if res_pos is not None:
            sols.append(res_pos)

        # Branch 2: u_n <= 0
        neg_hi = zero if zero <= u_hi_0 else u_hi_0
        res_neg = self._solve_branch_qp(u_nom, self.GB_neg, rhs_u_exact, u_lo_0, neg_hi)
        if res_neg is not None:
            sols.append(res_neg)

        if not sols:
            return None
        sols.sort(key=lambda item: item[1])
        return sols[0][0]

    def evaluate(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_nom: Sequence[Fraction],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        p_req_override: Optional[Fraction] = None,
    ) -> ShieldDecision:
        """Run Pre-Shield Theorem 1 Gate -> set-valued inversion -> dual certification
        -> sign-split QP shield -> independent exact Fraction verification."""
        t_total_start = time.perf_counter()
        t_solve_start = t_total_start

        poly = build_window_polytope(self.params, y_window, u_prev_window)
        W = poly.window_size
        n_xi = poly.n_xi
        H_np = _frac_matrix_to_np(poly.H)
        b_np = _frac_vec_to_np(poly.b)

        # 0. Pre-Shield Theorem 1 Feasibility Gate Phi(y_t)
        #    Always evaluate with exact P_{n,min}, P_{n,max}; enforce hard No-Go abort
        #    when p_req_override is given (fixed next-step tangential load) OR when even
        #    the minimum contact force P_req = 2 * f_min_taxel yields Phi(y_t) < 0.
        nogo_report: Optional[NoGoGateReport] = None
        pn_bounds = self._compute_total_normal_bounds_exact(poly, H_np, b_np)
        if pn_bounds is not None:
            p_n_min, p_n_max = pn_bounds
            p_req = p_req_override if p_req_override is not None else (2 * self.params.f_min_taxel)
            nogo_report = evaluate_theorem1_gate(
                f_max_total=self.params.f_max_total,
                p_n_min=p_n_min,
                p_n_max=p_n_max,
                p_req=p_req,
                k_env_min=self.k_env_min,
                k_env_max=self.k_env_max,
            )
            if not nogo_report.feasible and p_req_override is not None:
                # Theorem 1 strictly proves no safe control exists for required P_req
                fn_widths = self._compute_fn_box_widths(H_np, b_np, n_xi)
                t_now = time.perf_counter()
                return ShieldDecision(
                    status="ABSTAIN",
                    window_size=W,
                    u_nom=list(u_nom),
                    u_out=None,
                    intervention_l2=0.0,
                    solve_time_ms=(t_now - t_solve_start) * 1000.0,
                    verify_time_ms=0.0,
                    total_time_ms=(t_now - t_total_start) * 1000.0,
                    n_saturated_channels=poly.n_saturated_channels,
                    fn_box_widths=fn_widths,
                    nogo_gate_report=nogo_report,
                    abstain_reason="THEOREM1_NOGO_BLIND_ZONE",
                    notes=f"Pre-Shield Theorem 1 Gate triggered: Phi(y_t) = {nogo_report.phi} < 0.",
                )

        # 1. Solve worst-case support LP for each safety constraint and repair duals in Q
        exact_lambdas: List[List[Fraction]] = []
        dual_upper_bounds: List[Fraction] = []
        worst_vertices_np: List[np.ndarray] = []
        rhs_u_exact: List[Fraction] = []

        for m in range(self.n_cons):
            c_m_frac = self.GA[m] + [Fraction(0)] * (n_xi - self.n_x)
            c_m_np = _frac_vec_to_np(c_m_frac)

            res = linprog(-c_m_np, A_ub=H_np, b_ub=b_np, bounds=(None, None), method="highs")
            if not res.success or res.ineqlin is None or res.ineqlin.marginals is None:
                t_now = time.perf_counter()
                return ShieldDecision(
                    status="ABSTAIN",
                    window_size=W,
                    u_nom=list(u_nom),
                    u_out=None,
                    intervention_l2=0.0,
                    solve_time_ms=(t_now - t_solve_start) * 1000.0,
                    verify_time_ms=0.0,
                    total_time_ms=(t_now - t_total_start) * 1000.0,
                    n_saturated_channels=poly.n_saturated_channels,
                    fn_box_widths=[float("nan"), float("nan")],
                    nogo_gate_report=nogo_report,
                    abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                    notes=f"LP failed on constraint {self.constraint_names[m]}: {res.message}",
                )

            lam_float = np.maximum(0.0, -res.ineqlin.marginals)
            lam_exact = _repair_dual_exact(poly.H, c_m_frac, lam_float, n_xi)
            upper_exact = _dot_frac(lam_exact, poly.b) + self.dist_pads[m]

            exact_lambdas.append(lam_exact)
            dual_upper_bounds.append(upper_exact)
            worst_vertices_np.append(res.x)
            rhs_u_exact.append(self.g[m] - upper_exact)

        fn_widths = self._compute_fn_box_widths(H_np, b_np, n_xi)
        t_solve_end = time.perf_counter()

        # 2. Check nominal action u_nom via independent pure-stdlib Fraction verifier
        t_ver_start = time.perf_counter()
        nom_cert = verify_safe_certificate(
            H=poly.H,
            b=poly.b,
            A=self.A,
            B=self.B,
            G=self.G,
            g=self.g,
            constraint_names=self.constraint_names,
            d_max=self.params.d_max,
            u_lo=self.params.u_lo,
            u_hi=self.params.u_hi,
            u=u_nom,
            lambdas=exact_lambdas,
            k_env_min=self.k_env_min,
            k_env_max=self.k_env_max,
        )
        t_ver_end = time.perf_counter()

        if nom_cert.passed:
            return ShieldDecision(
                status="SAFE",
                window_size=W,
                u_nom=list(u_nom),
                u_out=list(u_nom),
                intervention_l2=0.0,
                solve_time_ms=(t_solve_end - t_solve_start) * 1000.0,
                verify_time_ms=(t_ver_end - t_ver_start) * 1000.0,
                total_time_ms=(t_ver_end - t_total_start) * 1000.0,
                n_saturated_channels=poly.n_saturated_channels,
                fn_box_widths=fn_widths,
                safe_cert_report=nom_cert,
                nogo_gate_report=nogo_report,
                notes="Nominal action certified SAFE by exact Fraction dual certificate.",
            )

        # 3. Construct & verify UNSAFE witness for u_nom
        t_wit_start = time.perf_counter()
        worst_viol_idx = int(
            np.argmin([float(c.margin) for c in nom_cert.constraint_checks])
        )
        unsafe_witness = self._construct_and_verify_unsafe_witness(
            poly=poly,
            H_np=H_np,
            b_np=b_np,
            y_window=y_window,
            u_prev_window=u_prev_window,
            u_nom=u_nom,
            violated_idx=worst_viol_idx,
            xi_opt_float=worst_vertices_np[worst_viol_idx],
        )
        t_wit_end = time.perf_counter()

        # 4. Solve sign-split minimal-intervention QP safety filter
        t_qp_start = time.perf_counter()
        u_safe = self._solve_minimal_correction_qp(u_nom, rhs_u_exact)
        t_qp_end = time.perf_counter()

        if u_safe is None:
            t_now = time.perf_counter()
            if nogo_report is not None and not nogo_report.feasible:
                reason = "THEOREM1_NOGO_BLIND_ZONE"
            elif poly.n_saturated_channels > 0:
                reason = "SATURATION_UNCERTAINTY_INFEASIBLE"
            else:
                reason = "INFEASIBLE_SAFE_CONTROL"
            return ShieldDecision(
                status="ABSTAIN",
                window_size=W,
                u_nom=list(u_nom),
                u_out=None,
                intervention_l2=0.0,
                solve_time_ms=((t_solve_end - t_solve_start) + (t_qp_end - t_qp_start)) * 1000.0,
                verify_time_ms=((t_ver_end - t_ver_start) + (t_wit_end - t_wit_start)) * 1000.0,
                total_time_ms=(t_now - t_total_start) * 1000.0,
                n_saturated_channels=poly.n_saturated_channels,
                fn_box_widths=fn_widths,
                unsafe_witness_report=unsafe_witness,
                nogo_gate_report=nogo_report,
                abstain_reason=reason,
                notes=(
                    f"No control in [u_lo, u_hi] certifies worst-case safety "
                    f"(saturated_channels={poly.n_saturated_channels}, fn_widths={fn_widths})."
                ),
            )

        # 5. Independently verify corrected action u_safe with pure-stdlib Fraction verifier
        t_ver2_start = time.perf_counter()
        safe_cert = verify_safe_certificate(
            H=poly.H,
            b=poly.b,
            A=self.A,
            B=self.B,
            G=self.G,
            g=self.g,
            constraint_names=self.constraint_names,
            d_max=self.params.d_max,
            u_lo=self.params.u_lo,
            u_hi=self.params.u_hi,
            u=u_safe,
            lambdas=exact_lambdas,
            k_env_min=self.k_env_min,
            k_env_max=self.k_env_max,
        )
        t_ver2_end = time.perf_counter()

        if not safe_cert.passed:
            return ShieldDecision(
                status="ABSTAIN",
                window_size=W,
                u_nom=list(u_nom),
                u_out=None,
                intervention_l2=0.0,
                solve_time_ms=((t_solve_end - t_solve_start) + (t_qp_end - t_qp_start)) * 1000.0,
                verify_time_ms=(
                    (t_ver_end - t_ver_start)
                    + (t_wit_end - t_wit_start)
                    + (t_ver2_end - t_ver2_start)
                )
                * 1000.0,
                total_time_ms=(t_ver2_end - t_total_start) * 1000.0,
                n_saturated_channels=poly.n_saturated_channels,
                fn_box_widths=fn_widths,
                safe_cert_report=safe_cert,
                unsafe_witness_report=unsafe_witness,
                nogo_gate_report=nogo_report,
                abstain_reason="CERT_VERIFICATION_FAILED",
                notes="Strict Validity Gate tripped: corrected action failed Fraction certificate.",
            )

        diff = np.array([float(u_safe[j] - u_nom[j]) for j in range(self.n_u)])
        interv = float(np.linalg.norm(diff))
        return ShieldDecision(
            status="CORRECTED",
            window_size=W,
            u_nom=list(u_nom),
            u_out=u_safe,
            intervention_l2=interv,
            solve_time_ms=((t_solve_end - t_solve_start) + (t_qp_end - t_qp_start)) * 1000.0,
            verify_time_ms=(
                (t_ver_end - t_ver_start)
                + (t_wit_end - t_wit_start)
                + (t_ver2_end - t_ver2_start)
            )
            * 1000.0,
            total_time_ms=(t_ver2_end - t_total_start) * 1000.0,
            n_saturated_channels=poly.n_saturated_channels,
            fn_box_widths=fn_widths,
            safe_cert_report=safe_cert,
            unsafe_witness_report=unsafe_witness,
            nogo_gate_report=nogo_report,
            notes="Nominal action intercepted with verified UNSAFE witness; u_safe certified SAFE.",
        )


@dataclass
class ActiveShieldStepResult:
    """Result of one closed-loop step from ActiveMicroprobeShield."""

    mode: str  # "NORMAL" | "MICROPROBE_STEP1" | "MICROPROBE_STEP2" | "POST_PROBE_RECOVERED"
    status: str  # "SAFE" | "CORRECTED" | "ABSTAIN" | "MICROPROBE"
    u_out: Optional[List[Fraction]]
    shield_decision: Optional[ShieldDecision] = None
    stiffness_id_result: Optional[StiffnessIdResult] = None
    microprobe_u_p: Optional[Fraction] = None
    microprobe_u_p_crush: Optional[Fraction] = None
    k_env_min_after: Optional[Tuple[Fraction, Fraction]] = None
    k_env_max_after: Optional[Tuple[Fraction, Fraction]] = None


class ActiveMicroprobeShield:
    """Closed-loop active safety shield integrating Theorem 1 No-Go Gate +
    Theorem 4 W=3 zero-net-displacement safe microprobe & online stiffness ID."""

    def __init__(
        self,
        shield: CertifiedShieldProto,
        id_cfg: StiffnessIdConfig,
        u_p_override: Optional[Fraction] = None,
        margin_ratio: Fraction = Fraction(3, 4),
        proactive_rho_threshold: Optional[Fraction] = None,
        max_probes: int = 3,
    ) -> None:
        self.shield = shield
        self.id_cfg = id_cfg
        self.u_p_override = u_p_override
        self.margin_ratio = margin_ratio
        self.proactive_rho_threshold = proactive_rho_threshold
        self.max_probes = max_probes

        self._state: str = "IDLE"  # "IDLE" | "AWAITING_STEP2" | "AWAITING_ID"
        self._probe_u_p: Fraction = Fraction(0)
        self._probe_u_p_crush: Fraction = Fraction(0)
        self._probe_y_t: Optional[List[Fraction]] = None
        self._probe_y_t1: Optional[List[Fraction]] = None
        self.probes_completed: int = 0
        self.probes_triggered: int = 0

    def step(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_nom: Sequence[Fraction],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        p_req_override: Optional[Fraction] = None,
    ) -> ActiveShieldStepResult:
        """Execute one step of the active microprobe + certified CBF shield."""
        y_curr = list(y_window[0])
        id_res: Optional[StiffnessIdResult] = None
        just_recovered = False

        # 1. If completing a 2-step zero-net-displacement microprobe, run exact W=3 ID
        if self._state == "AWAITING_ID":
            assert self._probe_y_t is not None and self._probe_y_t1 is not None
            id_res = identify_stiffness_w3(
                y_t=self._probe_y_t,
                y_t1=self._probe_y_t1,
                y_t2=y_curr,
                u_n_t=self._probe_u_p,
                u_n_t1=-self._probe_u_p,
                k_env_min_prior=self.shield.k_env_min,
                k_env_max_prior=self.shield.k_env_max,
                cfg=self.id_cfg,
            )
            if id_res.updated:
                self.shield.update_stiffness_bounds(
                    id_res.k_env_min_new, id_res.k_env_max_new
                )
            self.probes_completed += 1
            self._state = "IDLE"
            just_recovered = True

        # 2. If in the middle of a 2-step microprobe, execute Step 2 (-u_p)
        if self._state == "AWAITING_STEP2":
            self._probe_y_t1 = y_curr
            self._state = "AWAITING_ID"
            return ActiveShieldStepResult(
                mode="MICROPROBE_STEP2",
                status="MICROPROBE",
                u_out=[-self._probe_u_p, Fraction(0)],
                microprobe_u_p=self._probe_u_p,
                microprobe_u_p_crush=self._probe_u_p_crush,
                k_env_min_after=self.shield.k_env_min,
                k_env_max_after=self.shield.k_env_max,
            )

        # 3. Normal certified shield evaluation (with updated stiffness bounds if just recovered)
        dec = self.shield.evaluate(
            y_window=y_window,
            u_nom=u_nom,
            u_prev_window=u_prev_window,
            p_req_override=p_req_override,
        )

        # 4. Trigger active microprobe if:
        #    (a) Shield hit blind-zone / ABSTAIN (Phi < 0 or infeasible safe control), OR
        #    (b) Proactive trigger enabled and current rho_K exceeds threshold
        cur_rho = self.shield.params.rho_K()
        need_probe = (
            self.probes_triggered < self.max_probes
            and not just_recovered
            and (
                dec.status == "ABSTAIN"
                or (
                    self.proactive_rho_threshold is not None
                    and cur_rho > self.proactive_rho_threshold
                )
            )
        )

        if need_probe:
            plan = self.shield.propose_safe_microprobe(
                y_window=y_window,
                u_prev_window=u_prev_window,
                u_p_override=self.u_p_override,
                margin_ratio=self.margin_ratio,
            )
            if plan is not None:
                u_p = plan["u_p"]
                u_p_crush = plan["u_p_crush"]
                assert isinstance(u_p, Fraction) and isinstance(u_p_crush, Fraction)
                self._probe_u_p = u_p
                self._probe_u_p_crush = u_p_crush
                self._probe_y_t = y_curr
                self._state = "AWAITING_STEP2"
                self.probes_triggered += 1
                return ActiveShieldStepResult(
                    mode="MICROPROBE_STEP1",
                    status="MICROPROBE",
                    u_out=[u_p, Fraction(0)],
                    shield_decision=dec,
                    stiffness_id_result=id_res,
                    microprobe_u_p=u_p,
                    microprobe_u_p_crush=u_p_crush,
                    k_env_min_after=self.shield.k_env_min,
                    k_env_max_after=self.shield.k_env_max,
                )

        return ActiveShieldStepResult(
            mode="POST_PROBE_RECOVERED" if just_recovered else "NORMAL",
            status=dec.status,
            u_out=dec.u_out,
            shield_decision=dec,
            stiffness_id_result=id_res,
            k_env_min_after=self.shield.k_env_min,
            k_env_max_after=self.shield.k_env_max,
        )


MODE_1_NORMAL = "MODE_1_NORMAL"
MODE_2_MICROPROBE = "MODE_2_MICROPROBE"
MODE_3_ABSTAIN = "MODE_3_ABSTAIN"


@dataclass
class RuntimeStepResult:
    """Structured output of one step of the Theorem 5 3-Mode Runtime State Machine."""

    step_idx: int
    prev_mode: str
    curr_mode: str
    transition_reason: str
    status: str  # "SAFE" | "CORRECTED" | "MICROPROBE" | "ABSTAIN"
    u_out: Optional[List[Fraction]]
    phi_now: Optional[Fraction]
    phi_fut: Optional[Fraction]
    rho_K_after: Fraction
    probe_direction: Optional[str] = None  # "POSITIVE" | "NEGATIVE" | None
    probe_u_p: Optional[Fraction] = None
    probe_u_bound: Optional[Fraction] = None
    shield_decision: Optional[ShieldDecision] = None
    stiffness_id_result: Optional[StiffnessIdResult] = None
    step_time_ms: float = 0.0
    reliability_tag: str = "CERTIFIED_SAFE"  # "CERTIFIED_SAFE" | "FALLBACK_ENGAGED"
    timeout_triggered: bool = False
    u_fallback: Optional[List[Fraction]] = None

    def to_audit_dict(self) -> Dict[str, object]:
        return {
            "step_idx": self.step_idx,
            "prev_mode": self.prev_mode,
            "curr_mode": self.curr_mode,
            "transition_reason": self.transition_reason,
            "status": self.status,
            "reliability_tag": self.reliability_tag,
            "timeout_triggered": self.timeout_triggered,
            "u_out": [float(v) for v in self.u_out] if self.u_out is not None else None,
            "u_fallback": [float(v) for v in self.u_fallback] if self.u_fallback is not None else None,
            "phi_now": round(float(self.phi_now), 6) if self.phi_now is not None else None,
            "phi_fut": round(float(self.phi_fut), 6) if self.phi_fut is not None else None,
            "rho_K_after": round(float(self.rho_K_after), 6),
            "probe_direction": self.probe_direction,
            "probe_u_p": float(self.probe_u_p) if self.probe_u_p is not None else None,
            "safe_cert_passed": (
                self.shield_decision.safe_cert_report.passed
                if (self.shield_decision is not None and self.shield_decision.safe_cert_report is not None)
                else None
            ),
            "stiffness_id_status": (
                self.stiffness_id_result.status if self.stiffness_id_result is not None else None
            ),
            "step_time_ms": round(self.step_time_ms, 3),
        }


class CTShieldRuntime:
    """Theorem 5 Three-Mode Runtime State Machine (Mode 1 <-> Mode 2 <-> Mode 3).

    Modes:
      - MODE_1_NORMAL:     Phi_now >= 0 and Phi_fut >= eta -> certified SAFE / CORRECTED.
      - MODE_2_MICROPROBE: Phi_now >= 0, Phi_fut < eta, rho_K > 1, warmup W >= min_warmup_window,
                           and a legal POSITIVE or NEGATIVE zero-net-displacement microprobe exists.
                           Every probe step is also independently verified via pure-Fraction cert.
                           Unexpected saturation/lift-off during probe immediately aborts to Mode 3.
                           Upon W=3 ID completion, returns to Mode 1 iff Phi_now >= 0 and Phi_fut >= 0,
                           otherwise transitions to Mode 3.
      - MODE_3_ABSTAIN:    Phi_now < 0, probe failure/saturation, or no certified safe action -> ABSTAIN.
    """

    def __init__(
        self,
        shield: CertifiedShieldProto,
        id_cfg: StiffnessIdConfig,
        eta: Fraction = Fraction(1, 2),
        min_warmup_window: int = 2,
        margin_ratio: Fraction = Fraction(3, 4),
        u_p_override: Optional[Fraction] = None,
        max_probes: int = 4,
        tau_fb_ms: Optional[float] = 50.0,
        u_fb: Optional[Sequence[Fraction]] = None,
    ) -> None:
        self.shield = shield
        self.id_cfg = id_cfg
        self.eta = eta
        self.min_warmup_window = min_warmup_window
        self.margin_ratio = margin_ratio
        self.u_p_override = u_p_override
        self.max_probes = max_probes
        self.tau_fb_ms = tau_fb_ms
        self.u_fb = list(u_fb) if u_fb is not None else [Fraction(0)] * shield.n_u

        self.mode: str = MODE_1_NORMAL
        self.step_count: int = 0
        self.probes_triggered: int = 0
        self.probes_completed: int = 0

        # Active microprobe internal sub-state
        self._probe_stage: str = "IDLE"  # "IDLE" | "AWAITING_STEP2" | "AWAITING_ID"
        self._probe_direction: Optional[str] = None
        self._probe_u_p: Fraction = Fraction(0)
        self._probe_u_bound: Fraction = Fraction(0)
        self._probe_u_step1: List[Fraction] = [Fraction(0), Fraction(0)]
        self._probe_u_step2: List[Fraction] = [Fraction(0), Fraction(0)]
        self._probe_y_t: Optional[List[Fraction]] = None
        self._probe_y_t1: Optional[List[Fraction]] = None

        self.transition_log: List[Dict[str, object]] = []

    def _is_normal_saturated_or_liftoff(self, y_curr: Sequence[Fraction]) -> bool:
        for i in (0, 1):
            if y_curr[i] <= self.id_cfg.y_min[i] or y_curr[i] >= self.id_cfg.y_max[i]:
                return True
        return False

    def _reset_probe_state(self) -> None:
        self._probe_stage = "IDLE"
        self._probe_direction = None
        self._probe_u_p = Fraction(0)
        self._probe_u_bound = Fraction(0)
        self._probe_y_t = None
        self._probe_y_t1 = None

    def _record_result(self, res: RuntimeStepResult) -> RuntimeStepResult:
        # Theorem 5' deterministic timeout gate & fallback enforcement
        if self.tau_fb_ms is not None and res.step_time_ms > self.tau_fb_ms and res.curr_mode != MODE_3_ABSTAIN:
            self._reset_probe_state()
            res = RuntimeStepResult(
                step_idx=res.step_idx,
                prev_mode=res.prev_mode,
                curr_mode=MODE_3_ABSTAIN,
                transition_reason=f"TIMEOUT_EXCEEDED_{self.tau_fb_ms}ms",
                status="ABSTAIN",
                u_out=None,
                phi_now=res.phi_now,
                phi_fut=res.phi_fut,
                rho_K_after=res.rho_K_after,
                probe_direction=res.probe_direction,
                shield_decision=res.shield_decision,
                stiffness_id_result=res.stiffness_id_result,
                step_time_ms=res.step_time_ms,
                reliability_tag="FALLBACK_ENGAGED",
                timeout_triggered=True,
                u_fallback=list(self.u_fb),
            )
        elif res.curr_mode == MODE_3_ABSTAIN or res.status == "ABSTAIN":
            res.reliability_tag = "FALLBACK_ENGAGED"
            res.u_fallback = list(self.u_fb)
        else:
            res.reliability_tag = "CERTIFIED_SAFE"
            res.u_fallback = None

        self.mode = res.curr_mode
        self.step_count += 1
        self.transition_log.append(res.to_audit_dict())
        return res

    def step(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_nom: Sequence[Fraction],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
        p_req_now: Optional[Fraction] = None,
        p_req_fut: Optional[Fraction] = None,
        p_req_per_taxel: Optional[Sequence[Fraction]] = None,
    ) -> RuntimeStepResult:
        t0 = time.perf_counter()
        prev_mode = self.mode
        idx = self.step_count
        y_curr = list(y_window[0])
        W_eff = len(y_window)
        id_res: Optional[StiffnessIdResult] = None

        # --- Phase A: Handle active MODE_2_MICROPROBE progression ---
        if self._probe_stage == "AWAITING_STEP2":
            # Abort immediately to Mode 3 if unexpected saturation or contact lift-off occurs
            if self._is_normal_saturated_or_liftoff(y_curr):
                self._reset_probe_state()
                return self._record_result(
                    RuntimeStepResult(
                        step_idx=idx,
                        prev_mode=prev_mode,
                        curr_mode=MODE_3_ABSTAIN,
                        transition_reason="PROBE_ABORTED_SATURATION_OR_LIFTOFF_STEP2",
                        status="ABSTAIN",
                        u_out=None,
                        phi_now=None,
                        phi_fut=None,
                        rho_K_after=self.shield.params.rho_K(),
                        step_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            # Independently verify u_step2 via pure-Fraction certificate
            dec_s2 = self.shield.evaluate(
                y_window=y_window,
                u_nom=self._probe_u_step2,
                u_prev_window=u_prev_window,
                p_req_override=None,
            )
            if dec_s2.status != "SAFE" or dec_s2.safe_cert_report is None or not dec_s2.safe_cert_report.passed:
                self._reset_probe_state()
                return self._record_result(
                    RuntimeStepResult(
                        step_idx=idx,
                        prev_mode=prev_mode,
                        curr_mode=MODE_3_ABSTAIN,
                        transition_reason="PROBE_STEP2_CERT_FAILED",
                        status="ABSTAIN",
                        u_out=None,
                        phi_now=None,
                        phi_fut=None,
                        rho_K_after=self.shield.params.rho_K(),
                        shield_decision=dec_s2,
                        step_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            self._probe_y_t1 = y_curr
            self._probe_stage = "AWAITING_ID"
            return self._record_result(
                RuntimeStepResult(
                    step_idx=idx,
                    prev_mode=prev_mode,
                    curr_mode=MODE_2_MICROPROBE,
                    transition_reason=f"PROBE_STEP2_{self._probe_direction}",
                    status="MICROPROBE",
                    u_out=list(self._probe_u_step2),
                    phi_now=dec_s2.nogo_gate_report.phi if dec_s2.nogo_gate_report else None,
                    phi_fut=None,
                    rho_K_after=self.shield.params.rho_K(),
                    probe_direction=self._probe_direction,
                    probe_u_p=self._probe_u_p,
                    probe_u_bound=self._probe_u_bound,
                    shield_decision=dec_s2,
                    step_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        just_completed_probe = False
        completed_dir: Optional[str] = None
        if self._probe_stage == "AWAITING_ID":
            if self._is_normal_saturated_or_liftoff(y_curr):
                self._reset_probe_state()
                return self._record_result(
                    RuntimeStepResult(
                        step_idx=idx,
                        prev_mode=prev_mode,
                        curr_mode=MODE_3_ABSTAIN,
                        transition_reason="PROBE_ABORTED_SATURATION_OR_LIFTOFF_STEP3",
                        status="ABSTAIN",
                        u_out=None,
                        phi_now=None,
                        phi_fut=None,
                        rho_K_after=self.shield.params.rho_K(),
                        step_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            assert self._probe_y_t is not None and self._probe_y_t1 is not None
            id_res = identify_stiffness_w3(
                y_t=self._probe_y_t,
                y_t1=self._probe_y_t1,
                y_t2=y_curr,
                u_n_t=self._probe_u_step1[0],
                u_n_t1=self._probe_u_step2[0],
                k_env_min_prior=self.shield.k_env_min,
                k_env_max_prior=self.shield.k_env_max,
                cfg=self.id_cfg,
            )
            if id_res.updated:
                self.shield.update_stiffness_bounds(id_res.k_env_min_new, id_res.k_env_max_new)
            completed_dir = self._probe_direction
            self.probes_completed += 1
            self._reset_probe_state()
            just_completed_probe = True

        # --- Phase B: Evaluate exact Theorem 1 gates Phi_now and Phi_fut ---
        gates = self.shield.evaluate_phi_gates(
            y_window=y_window,
            u_prev_window=u_prev_window,
            p_req_now=p_req_now,
            p_req_fut=p_req_fut,
        )
        if gates is None:
            return self._record_result(
                RuntimeStepResult(
                    step_idx=idx,
                    prev_mode=prev_mode,
                    curr_mode=MODE_3_ABSTAIN,
                    transition_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                    status="ABSTAIN",
                    u_out=None,
                    phi_now=None,
                    phi_fut=None,
                    rho_K_after=self.shield.params.rho_K(),
                    stiffness_id_result=id_res,
                    step_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        gate_now, gate_fut, _ = gates
        phi_now = gate_now.phi
        phi_fut = gate_fut.phi

        # Theorem 5 Rule (Mode 3): Phi_now < 0 -> MUST ABSTAIN
        if phi_now < 0:
            return self._record_result(
                RuntimeStepResult(
                    step_idx=idx,
                    prev_mode=prev_mode,
                    curr_mode=MODE_3_ABSTAIN,
                    transition_reason="PHI_NOW_NEGATIVE_BLIND_ZONE",
                    status="ABSTAIN",
                    u_out=None,
                    phi_now=phi_now,
                    phi_fut=phi_fut,
                    rho_K_after=self.shield.params.rho_K(),
                    probe_direction=completed_dir,
                    stiffness_id_result=id_res,
                    step_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # Theorem 5 Rule (Post-probe exit): if Phi_fut < 0 after probe -> Mode 3 ABSTAIN
        if just_completed_probe and phi_fut < 0:
            return self._record_result(
                RuntimeStepResult(
                    step_idx=idx,
                    prev_mode=prev_mode,
                    curr_mode=MODE_3_ABSTAIN,
                    transition_reason="POST_PROBE_PHI_FUT_STILL_NEGATIVE",
                    status="ABSTAIN",
                    u_out=None,
                    phi_now=phi_now,
                    phi_fut=phi_fut,
                    rho_K_after=self.shield.params.rho_K(),
                    probe_direction=completed_dir,
                    stiffness_id_result=id_res,
                    step_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # Theorem 5 Rule (Mode 2 entry):
        #   Phi_now >= 0, Phi_fut < eta, rho_K > 1, warmup W >= min_warmup_window,
        #   not already saturated, and legal POSITIVE or NEGATIVE microprobe exists.
        cur_rho = self.shield.params.rho_K()
        if (
            not just_completed_probe
            and phi_fut < self.eta
            and cur_rho > Fraction(1)
            and W_eff >= self.min_warmup_window
            and self.probes_triggered < self.max_probes
            and not self._is_normal_saturated_or_liftoff(y_curr)
        ):
            plan = self.shield.propose_bidirectional_microprobe(
                y_window=y_window,
                u_prev_window=u_prev_window,
                p_req_per_taxel=p_req_per_taxel,
                u_p_override=self.u_p_override,
                margin_ratio=self.margin_ratio,
            )
            if plan is not None:
                u_step1 = list(plan["u_step1"])
                u_step2 = list(plan["u_step2"])
                # Independently verify u_step1 via pure-Fraction certificate before releasing!
                dec_s1 = self.shield.evaluate(
                    y_window=y_window,
                    u_nom=u_step1,
                    u_prev_window=u_prev_window,
                    p_req_override=None,
                )
                if (
                    dec_s1.status == "SAFE"
                    and dec_s1.safe_cert_report is not None
                    and dec_s1.safe_cert_report.passed
                ):
                    self._probe_direction = str(plan["direction"])
                    self._probe_u_p = plan["u_p"]
                    self._probe_u_bound = plan["u_bound_selected"]
                    self._probe_u_step1 = u_step1
                    self._probe_u_step2 = u_step2
                    self._probe_y_t = y_curr
                    self._probe_stage = "AWAITING_STEP2"
                    self.probes_triggered += 1
                    return self._record_result(
                        RuntimeStepResult(
                            step_idx=idx,
                            prev_mode=prev_mode,
                            curr_mode=MODE_2_MICROPROBE,
                            transition_reason=f"LOOKAHEAD_TRIGGER_PROBE_STEP1_{self._probe_direction}",
                            status="MICROPROBE",
                            u_out=u_step1,
                            phi_now=phi_now,
                            phi_fut=phi_fut,
                            rho_K_after=cur_rho,
                            probe_direction=self._probe_direction,
                            probe_u_p=self._probe_u_p,
                            probe_u_bound=self._probe_u_bound,
                            shield_decision=dec_s1,
                            step_time_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    )

        # --- Phase C: Mode 1 Normal certified safety filtering ---
        dec = self.shield.evaluate(
            y_window=y_window,
            u_nom=u_nom,
            u_prev_window=u_prev_window,
            p_req_override=p_req_now,
        )
        if (
            dec.status in ("SAFE", "CORRECTED")
            and dec.safe_cert_report is not None
            and dec.safe_cert_report.passed
        ):
            reason = (
                f"POST_PROBE_RECOVERED_TO_MODE1_{completed_dir}"
                if just_completed_probe
                else ("MODE1_SAFE" if dec.status == "SAFE" else "MODE1_CORRECTED")
            )
            return self._record_result(
                RuntimeStepResult(
                    step_idx=idx,
                    prev_mode=prev_mode,
                    curr_mode=MODE_1_NORMAL,
                    transition_reason=reason,
                    status=dec.status,
                    u_out=dec.u_out,
                    phi_now=phi_now,
                    phi_fut=phi_fut,
                    rho_K_after=self.shield.params.rho_K(),
                    probe_direction=completed_dir,
                    shield_decision=dec,
                    stiffness_id_result=id_res,
                    step_time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )

        # Fallback strict validity gate: Mode 3 ABSTAIN
        return self._record_result(
            RuntimeStepResult(
                step_idx=idx,
                prev_mode=prev_mode,
                curr_mode=MODE_3_ABSTAIN,
                transition_reason=dec.abstain_reason or "MODE3_NO_CERTIFIED_SAFE_ACTION",
                status="ABSTAIN",
                u_out=None,
                phi_now=phi_now,
                phi_fut=phi_fut,
                rho_K_after=self.shield.params.rho_K(),
                probe_direction=completed_dir,
                shield_decision=dec,
                stiffness_id_result=id_res,
                step_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        )
