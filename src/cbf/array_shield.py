"""4N-dimensional coupled tactile array certified shield (Theorem 6, Prop. 1, Theorem 5').

Supports:
  - Arbitrary N-taxel coupled arrays (4N states, 3D tangential force, non-diagonal K, K_cross).
  - M-sided pure-Fraction conservative 3D friction cone inner polygons (M = 8, 16).
  - Sparse SciPy HiGHS LP + Neumaier-Shcherbina exact rational dual repair + sparse
    pure-stdlib Fraction verification (``verify_safe_certificate_sparse``).
  - Theorem 6 eq. (6.1) Farkas dual infeasibility certificate extraction & verification.
  - Theorem 5' deterministic timeout gate tau_fb_ms (e.g., 50 ms) with deterministic
    fallback control u_fb, explicitly tagging CERTIFIED_SAFE vs FALLBACK_ENGAGED.
  - Optional ``dual_mode="box_shared_dual"`` lightweight acceleration (reduces LP count
    from 1 + N + N*M to 1 + 5*N by synthesizing cone duals as exact non-negative linear
    combinations of axis/normal dual certificates).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix

try:
    import highspy  # type: ignore

    HAS_HIGHSPY = True
except ImportError:  # pragma: no cover
    highspy = None
    HAS_HIGHSPY = False

from src.cbf.friction_cone import RationalFrictionPolygon, build_rational_friction_polygon
from src.models.coupled_array import CoupledArrayParams
from src.verifier.exact_cert import (
    FarkasInfeasibilityReport,
    SafeCertReport,
    verify_farkas_infeasibility_exact,
    verify_safe_certificate_hierarchical,
    verify_safe_certificate_sparse,
)


@dataclass
class SparsePolytope:
    window_size: int
    n_x: int
    n_xi: int
    H_sparse: List[List[Tuple[int, Fraction]]]
    b: List[Fraction]
    H_csc: csc_matrix
    b_np: np.ndarray
    n_saturated_channels: int
    # Direct single-entry observation row indices for unsaturated t=0 tangential states:
    # maps (state_idx, +1 or -1) -> row_idx in H_sparse
    direct_tau_rows: Dict[Tuple[int, int], int]


def build_array_polytope(
    params: CoupledArrayParams,
    y_window: Sequence[Sequence[Fraction]],
    u_prev_window: Sequence[Sequence[Fraction]] = (),
) -> SparsePolytope:
    """Build exact sparse rational polytope P = {xi in Q^(4NW) | H xi <= b}."""
    W = len(y_window)
    N = params.N
    n_x = params.n_x
    n_y = params.n_y
    n_xi = n_x * W

    x_lo = params.get_x_lo()
    x_hi = params.get_x_hi()
    y_min = params.get_y_min()
    y_max = params.get_y_max()
    eps = params.get_noise_bound()
    d_max = params.get_d_max()
    k_lo = params.get_k_env_min()
    k_hi = params.get_k_env_max()

    A = params.matrix_A()
    C = params.matrix_C()
    # Pre-extract sparse rows of A and C
    A_sp = [[(j, A[i][j]) for j in range(n_x) if A[i][j] != 0] for i in range(n_x)]
    C_sp = [[(j, C[i][j]) for j in range(n_x) if C[i][j] != 0] for i in range(n_y)]

    H_sparse: List[List[Tuple[int, Fraction]]] = []
    b: List[Fraction] = []
    one = Fraction(1)
    neg_one = Fraction(-1)

    # 1. Prior box upper bounds: rows 0 .. n_xi-1 -> +xi_j <= x_hi[j]
    for t in range(W):
        off = t * n_x
        for j in range(n_x):
            H_sparse.append([(off + j, one)])
            b.append(x_hi[j])

    # 2. Prior box lower bounds: rows n_xi .. 2*n_xi-1 -> -xi_j <= -x_lo[j]
    for t in range(W):
        off = t * n_x
        for j in range(n_x):
            H_sparse.append([(off + j, neg_one)])
            b.append(-x_lo[j])

    # 3. Hard-saturated degraded sensor observations
    n_sat = 0
    direct_tau_rows: Dict[Tuple[int, int], int] = {}
    for t in range(W):
        y_t = y_window[t]
        off = t * n_x
        for j in range(n_y):
            yj = y_t[j]
            row_pos = [(off + col, val) for col, val in C_sp[j]]
            row_neg = [(off + col, -val) for col, val in C_sp[j]]
            if yj >= y_max[j]:
                n_sat += 1
                H_sparse.append(row_neg)
                b.append(-(y_max[j] - eps[j]))
            elif yj <= y_min[j]:
                n_sat += 1
                H_sparse.append(row_pos)
                b.append(y_min[j] + eps[j])
            else:
                r_pos = len(H_sparse)
                H_sparse.append(row_pos)
                b.append(yj + eps[j])
                r_neg = len(H_sparse)
                H_sparse.append(row_neg)
                b.append(-(yj - eps[j]))
                # Record direct single-entry t=0 tangential bounds (+1 / -1)
                if t == 0 and j >= N and len(row_pos) == 1 and row_pos[0][1] == one:
                    col_idx = row_pos[0][0]
                    direct_tau_rows[(col_idx, 1)] = r_pos
                    direct_tau_rows[(col_idx, -1)] = r_neg

    # 4. Exact dynamics coupling across window steps (W >= 2)
    for t in range(W - 1):
        u_t = u_prev_window[t]
        u_n, u_tx, u_ty = u_t[0], u_t[1], u_t[2]
        off_curr = t * n_x
        off_prev = (t + 1) * n_x
        for i in range(n_x):
            if i < N:
                v1, v2 = k_lo[i] * u_n, k_hi[i] * u_n
                bu_lo = v1 if v1 <= v2 else v2
                bu_hi = v2 if v1 <= v2 else v1
            elif i < 3 * N:
                bu = params.beta_tau * (u_tx if (i - N) % 2 == 0 else u_ty)
                bu_lo, bu_hi = bu, bu
            else:
                bu_lo, bu_hi = Fraction(0), Fraction(0)

            row_hi = [(off_curr + i, one)] + [(off_prev + col, -val) for col, val in A_sp[i]]
            row_lo = [(off_curr + i, neg_one)] + [(off_prev + col, val) for col, val in A_sp[i]]
            H_sparse.append(row_hi)
            b.append(bu_hi + d_max[i])
            H_sparse.append(row_lo)
            b.append(-bu_lo + d_max[i])

    # Build SciPy CSC sparse matrix
    data: List[float] = []
    rows_idx: List[int] = []
    cols_idx: List[int] = []
    for r_i, sp_row in enumerate(H_sparse):
        for c_i, val in sp_row:
            rows_idx.append(r_i)
            cols_idx.append(c_i)
            data.append(float(val))
    H_csc = csc_matrix((data, (rows_idx, cols_idx)), shape=(len(H_sparse), n_xi))
    b_np = np.array([float(v) for v in b], dtype=np.float64)

    return SparsePolytope(
        window_size=W,
        n_x=n_x,
        n_xi=n_xi,
        H_sparse=H_sparse,
        b=b,
        H_csc=H_csc,
        b_np=b_np,
        n_saturated_channels=n_sat,
        direct_tau_rows=direct_tau_rows,
    )


def _repair_dual_sparse_exact(
    H_sparse: Sequence[Sequence[Tuple[int, Fraction]]],
    c_target_sparse: Sequence[Tuple[int, Fraction]],
    lam_float: np.ndarray,
    n_xi: int,
    max_denom: int = 10**7,
) -> List[Tuple[int, Fraction]]:
    """Neumaier-Shcherbina exact rational dual repair in sparse representation."""
    lam_dict: Dict[int, Fraction] = {}
    ht_lam: Dict[int, Fraction] = {}

    # Convert only strictly positive floating-point multipliers
    nz_indices = np.flatnonzero(lam_float > 1e-15)
    for r_idx in nz_indices:
        r = int(r_idx)
        lv = Fraction(float(lam_float[r])).limit_denominator(max_denom)
        if lv <= 0:
            continue
        lam_dict[r] = lv
        for col, hval in H_sparse[r]:
            ht_lam[col] = ht_lam.get(col, Fraction(0)) + hval * lv

    target_dict = {col: val for col, val in c_target_sparse if val != 0}
    touched_cols = set(ht_lam.keys()) | set(target_dict.keys())
    for col in touched_cols:
        resid = target_dict.get(col, Fraction(0)) - ht_lam.get(col, Fraction(0))
        if resid > 0:
            # Row `col` is +xi_col <= x_hi
            lam_dict[col] = lam_dict.get(col, Fraction(0)) + resid
        elif resid < 0:
            # Row `n_xi + col` is -xi_col <= -x_lo
            lam_dict[n_xi + col] = lam_dict.get(n_xi + col, Fraction(0)) + (-resid)

    return [(r, v) for r, v in sorted(lam_dict.items()) if v != 0]


def check_polytope_infeasibility_farkas(
    poly: SparsePolytope,
) -> Tuple[bool, Optional[FarkasInfeasibilityReport]]:
    """Theorem 6 eq. (6.1): Check feasibility of P={xi | H xi <= b}.
    If infeasible, extract and verify an exact pure-Fraction Farkas dual certificate
    proving lambda >= 0, H^T lambda == 0, lambda^T b < 0."""
    n_rows = len(poly.H_sparse)
    n_xi = poly.n_xi

    # Phase-I LP: min s  s.t. H xi - s * 1 <= b, s >= 0
    # Add column of -1s for s
    s_col = csc_matrix(np.full((n_rows, 1), -1.0))
    from scipy.sparse import hstack

    A_ub = hstack([poly.H_csc, s_col], format="csc")
    c = np.zeros(n_xi + 1)
    c[-1] = 1.0
    bounds = [(None, None)] * n_xi + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=poly.b_np, bounds=bounds, method="highs")
    if not res.success:
        return False, None

    s_opt = float(res.x[-1])
    if s_opt <= 1e-10:
        return True, None  # Feasible!

    # Infeasible: res.ineqlin.marginals gives dual lambda >= 0 with H^T lambda = 0 and lambda^T b = -s_opt < 0
    lam_float = np.maximum(0.0, -res.ineqlin.marginals)
    # Repair H^T lambda == 0 onto prior box rows 0..2*n_xi-1
    lam_sparse = _repair_dual_sparse_exact(poly.H_sparse, [], lam_float, n_xi, max_denom=10**8)
    report = verify_farkas_infeasibility_exact(poly.H_sparse, poly.b, n_xi, lam_sparse)
    return False, report


@dataclass
class ArrayShieldDecision:
    status: str  # "SAFE" | "CORRECTED" | "ABSTAIN"
    reliability_tag: str  # "CERTIFIED_SAFE" | "FALLBACK_ENGAGED"
    timeout_triggered: bool
    N: int
    W: int
    M: int
    dual_mode: str
    u_out: Optional[List[Fraction]]
    u_fallback: Optional[List[Fraction]]
    lp_solve_time_ms: float
    qp_solve_time_ms: float
    verify_time_ms: float
    total_time_ms: float
    n_lp_solved: int
    n_poly_rows: int
    n_xi: int
    intervention_l2: float
    safe_cert_report: Optional[SafeCertReport] = None
    abstain_reason: str = ""


class _WarmStartHighsSolver:
    """Single-build persistent HiGHS LP solver reusing simplex basis across objectives."""

    def __init__(self, poly: SparsePolytope) -> None:
        if not HAS_HIGHSPY:
            raise RuntimeError("highspy is not installed")
        self.poly = poly
        self.n_xi = poly.n_xi
        self.n_rows = len(poly.H_sparse)

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("presolve", "off")
        h.setOptionValue("simplex_strategy", 4)  # Primal simplex: stays feasible across cost changes

        lp = highspy.HighsLp()
        lp.num_col_ = self.n_xi
        lp.num_row_ = self.n_rows
        lp.col_cost_ = np.zeros(self.n_xi, dtype=np.float64)
        lp.col_lower_ = np.full(self.n_xi, -highspy.kHighsInf, dtype=np.float64)
        lp.col_upper_ = np.full(self.n_xi, highspy.kHighsInf, dtype=np.float64)
        lp.row_lower_ = np.full(self.n_rows, -highspy.kHighsInf, dtype=np.float64)
        lp.row_upper_ = poly.b_np.astype(np.float64, copy=False)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = poly.H_csc.indptr.astype(np.int32, copy=False)
        lp.a_matrix_.index_ = poly.H_csc.indices.astype(np.int32, copy=False)
        lp.a_matrix_.value_ = poly.H_csc.data.astype(np.float64, copy=False)

        h.passModel(lp)
        self.h = h
        self._prev_cols: List[int] = []

    def solve_support_dual(
        self, c_target_sp: Sequence[Tuple[int, Fraction]]
    ) -> Optional[Tuple[List[Tuple[int, Fraction]], Fraction]]:
        # Reset previously set objective entries to 0
        for col in self._prev_cols:
            self.h.changeColCost(col, 0.0)
        new_cols: List[int] = []
        for col, val in c_target_sp:
            self.h.changeColCost(col, -float(val))
            new_cols.append(col)
        self._prev_cols = new_cols

        self.h.run()
        if self.h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return None
        row_dual = np.asarray(self.h.getSolution().row_dual, dtype=np.float64)
        lam_float = np.maximum(0.0, -row_dual)
        lam_sp = _repair_dual_sparse_exact(self.poly.H_sparse, c_target_sp, lam_float, self.n_xi)
        ub = sum((v * self.poly.b[r] for r, v in lam_sp), Fraction(0))
        return lam_sp, ub


class CoupledArrayShield:
    """High-dimensional 4N certified safety shield with 3D friction cone and timeout gate."""

    def __init__(
        self,
        params: CoupledArrayParams,
        dual_mode: str = "full_lp",  # "full_lp" | "box_shared_dual" | "warmstart_hierarchical"
        tau_fb_ms: float = 50.0,
        u_fb: Optional[Sequence[Fraction]] = None,
    ) -> None:
        self.params = params
        self.dual_mode = dual_mode
        self.tau_fb_ms = tau_fb_ms
        self.u_fb = list(u_fb) if u_fb is not None else [Fraction(0), Fraction(0), Fraction(0)]

        self.N = params.N
        self.n_x = params.n_x
        self.n_u = params.n_u
        self.k_env_min = params.get_k_env_min()
        self.k_env_max = params.get_k_env_max()
        self.d_max = params.get_d_max()

        self.A = params.matrix_A()
        self.B_nom = params.matrix_B_for_k(self.k_env_min)
        self.G, self.g, self.constraint_names, self.polygon = params.safety_constraints()
        self.n_cons = len(self.G)

        # Precompute sparse representations for fast exact verification
        self.G_sparse: List[List[Tuple[int, Fraction]]] = [
            [(j, self.G[m][j]) for j in range(self.n_x) if self.G[m][j] != 0]
            for m in range(self.n_cons)
        ]
        # Since A is identity on p_n and p_tau (indices 0..3N-1), and G only touches 0..3N-1,
        # G_m A == G_m! Still compute generally to support arbitrary A.
        self.GA_sparse: List[List[Tuple[int, Fraction]]] = []
        for m in range(self.n_cons):
            ga_dict: Dict[int, Fraction] = {}
            for i, g_val in self.G_sparse[m]:
                for j in range(self.n_x):
                    if self.A[i][j] != 0:
                        ga_dict[j] = ga_dict.get(j, Fraction(0)) + g_val * self.A[i][j]
            self.GA_sparse.append([(j, v) for j, v in sorted(ga_dict.items()) if v != 0])

        self.B_cols_for_u: List[List[Tuple[int, Fraction]]] = [
            [(u_j, self.B_nom[i][u_j]) for u_j in range(self.n_u) if self.B_nom[i][u_j] != 0]
            for i in range(self.n_x)
        ]

        # Precompute sign-split control rows GB_pos / GB_neg and disturbance padding
        self.GB_pos: List[List[Fraction]] = []
        self.GB_neg: List[List[Fraction]] = []
        self.dist_pads: List[Fraction] = []
        for m in range(self.n_cons):
            gb_n_pos = Fraction(0)
            gb_n_neg = Fraction(0)
            gb_tx = Fraction(0)
            gb_ty = Fraction(0)
            dpad = Fraction(0)
            for idx, g_val in self.G_sparse[m]:
                if self.d_max[idx] != 0:
                    dpad += abs(g_val) * self.d_max[idx]
                if idx < self.N:
                    v_lo = g_val * self.k_env_min[idx]
                    v_hi = g_val * self.k_env_max[idx]
                    gb_n_pos += v_lo if v_lo >= v_hi else v_hi
                    gb_n_neg += v_lo if v_lo <= v_hi else v_hi
                elif idx < 3 * self.N:
                    if (idx - self.N) % 2 == 0:
                        gb_tx += g_val * params.beta_tau
                    else:
                        gb_ty += g_val * params.beta_tau
            self.GB_pos.append([gb_n_pos, gb_tx, gb_ty])
            self.GB_neg.append([gb_n_neg, gb_tx, gb_ty])
            self.dist_pads.append(dpad)

    def _solve_support_dual(
        self, poly: SparsePolytope, c_target_sp: Sequence[Tuple[int, Fraction]]
    ) -> Optional[Tuple[List[Tuple[int, Fraction]], Fraction]]:
        c_np = np.zeros(poly.n_xi, dtype=np.float64)
        for col, val in c_target_sp:
            c_np[col] = -float(val)  # minimize -c^T xi
        res = linprog(c_np, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
        if not res.success or res.ineqlin is None or res.ineqlin.marginals is None:
            return None
        lam_float = np.maximum(0.0, -res.ineqlin.marginals)
        lam_sp = _repair_dual_sparse_exact(poly.H_sparse, c_target_sp, lam_float, poly.n_xi)
        ub = sum((v * poly.b[r] for r, v in lam_sp), Fraction(0))
        return lam_sp, ub

    def _solve_branch_qp(
        self,
        u_nom: Sequence[Fraction],
        GB_branch: Sequence[Sequence[Fraction]],
        rhs_u_exact: Sequence[Fraction],
        u_n_lo: Fraction,
        u_n_hi: Fraction,
    ) -> Optional[Tuple[List[Fraction], float]]:
        if u_n_lo > u_n_hi:
            return None
        A_u = np.array([[float(v) for v in row] for row in GB_branch], dtype=np.float64)
        b_u = np.array([float(v) for v in rhs_u_exact], dtype=np.float64)
        u_lo_np = np.array([float(u_n_lo), float(self.params.u_lo[1]), float(self.params.u_lo[2])])
        u_hi_np = np.array([float(u_n_hi), float(self.params.u_hi[1]), float(self.params.u_hi[2])])
        u_nom_np = np.array([float(v) for v in u_nom])

        # Feasibility LP with max slack s
        A_cheb = np.hstack([A_u, np.ones((self.n_cons, 1))])
        c_cheb = np.array([0.0, 0.0, 0.0, -1.0])
        bounds_cheb = [(u_lo_np[j], u_hi_np[j]) for j in range(3)] + [(None, None)]
        res_feas = linprog(c_cheb, A_ub=A_cheb, b_ub=b_u, bounds=bounds_cheb, method="highs")
        if not res_feas.success or float(res_feas.x[-1]) < 0.0:
            return None

        max_slack = float(res_feas.x[-1])
        u_cheb_np = res_feas.x[:3]
        pad = min(1e-5, max_slack * 0.25) if max_slack > 0.0 else 0.0
        b_u_pad = b_u - pad

        def obj(u_vec: np.ndarray) -> float:
            d = u_vec - u_nom_np
            return 0.5 * float(np.dot(d, d))

        def jac(u_vec: np.ndarray) -> np.ndarray:
            return u_vec - u_nom_np

        constraints = {"type": "ineq", "fun": lambda u_vec: b_u_pad - A_u @ u_vec, "jac": lambda u_vec: -A_u}
        bounds_u = [(u_lo_np[j], u_hi_np[j]) for j in range(3)]
        res_qp = minimize(obj, x0=u_cheb_np, jac=jac, method="SLSQP", bounds=bounds_u, constraints=constraints, options={"ftol": 1e-10, "maxiter": 100})

        cands = []
        if res_qp.success:
            cands.append(res_qp.x)
            for alpha in (1e-5, 1e-3, 1e-2):
                cands.append((1.0 - alpha) * res_qp.x + alpha * u_cheb_np)
        cands.append(u_cheb_np)

        for cand in cands:
            u_f = [
                Fraction(float(np.clip(cand[j], u_lo_np[j], u_hi_np[j]))).limit_denominator(10**6)
                for j in range(3)
            ]
            if not (u_n_lo <= u_f[0] <= u_n_hi):
                continue
            ok = all(
                sum(GB_branch[m][j] * u_f[j] for j in range(3)) <= rhs_u_exact[m]
                for m in range(self.n_cons)
            )
            if ok:
                cost = float(np.linalg.norm(np.array([float(v) for v in u_f]) - u_nom_np))
                return u_f, cost
        return None

    def evaluate(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_nom: Sequence[Fraction],
        u_prev_window: Sequence[Sequence[Fraction]] = (),
    ) -> ArrayShieldDecision:
        t_start = time.perf_counter()
        poly = build_array_polytope(self.params, y_window, u_prev_window)
        N = self.N
        M = self.polygon.M
        n_lp = 0

        t_lp0 = time.perf_counter()
        lambdas_sparse: List[List[Tuple[int, Fraction]]] = []
        rhs_u_exact: List[Fraction] = []
        hier_basis: Optional[Dict[str, object]] = None

        if self.dual_mode == "warmstart_hierarchical":
            ws_solver = _WarmStartHighsSolver(poly)
            n_lp += 1
            res_tot = ws_solver.solve_support_dual(self.GA_sparse[0])
            if res_tot is None:
                tot = (time.perf_counter() - t_start) * 1000.0
                return ArrayShieldDecision(
                    status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=tot > self.tau_fb_ms,
                    N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                    u_out=None, u_fallback=list(self.u_fb),
                    lp_solve_time_ms=(time.perf_counter() - t_lp0) * 1000.0,
                    qp_solve_time_ms=0.0, verify_time_ms=0.0, total_time_ms=tot,
                    n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                    intervention_l2=0.0, abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                )
            lam_tot, ub_tot = res_tot
            rhs_u_exact.append(self.g[0] - (ub_tot + self.dist_pads[0]))

            lam_pn_min: List[List[Tuple[int, Fraction]]] = []
            ub_pn_min: List[Fraction] = []
            for i in range(N):
                n_lp += 1
                res_i = ws_solver.solve_support_dual([(i, Fraction(-1))])
                if res_i is None:
                    tot = (time.perf_counter() - t_start) * 1000.0
                    return ArrayShieldDecision(
                        status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=tot > self.tau_fb_ms,
                        N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                        u_out=None, u_fallback=list(self.u_fb),
                        lp_solve_time_ms=(time.perf_counter() - t_lp0) * 1000.0,
                        qp_solve_time_ms=0.0, verify_time_ms=0.0, total_time_ms=tot,
                        n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                        intervention_l2=0.0, abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                    )
                lam_pn_min.append(res_i[0])
                ub_pn_min.append(res_i[1])
                rhs_u_exact.append(self.g[1 + i] - (res_i[1] + self.dist_pads[1 + i]))

            lam_txp: List[List[Tuple[int, Fraction]]] = []
            lam_txn: List[List[Tuple[int, Fraction]]] = []
            lam_typ: List[List[Tuple[int, Fraction]]] = []
            lam_tyn: List[List[Tuple[int, Fraction]]] = []
            ub_txp: List[Fraction] = []
            ub_txn: List[Fraction] = []
            ub_typ: List[Fraction] = []
            ub_tyn: List[Fraction] = []
            for i in range(N):
                for lstore, ustore, col_idx, sgn_int in (
                    (lam_txp, ub_txp, N + 2 * i, 1),
                    (lam_txn, ub_txn, N + 2 * i, -1),
                    (lam_typ, ub_typ, N + 2 * i + 1, 1),
                    (lam_tyn, ub_tyn, N + 2 * i + 1, -1),
                ):
                    direct_r = poly.direct_tau_rows.get((col_idx, sgn_int))
                    if direct_r is not None:
                        # O(1) exact single-row dual certificate (still verified in Tier 1!)
                        lstore.append([(direct_r, Fraction(1))])
                        ustore.append(poly.b[direct_r])
                    else:
                        n_lp += 1
                        r = ws_solver.solve_support_dual([(col_idx, Fraction(sgn_int))])
                        assert r is not None
                        lstore.append(r[0])
                        ustore.append(r[1])

            # Scalar O(NM) RHS computation without expanding dual vectors!
            c_mu = self.polygon.c_M * self.params.mu_min
            cons_idx = 1 + N
            for i in range(N):
                base_pn = c_mu * ub_pn_min[i]
                for a_m, b_m in self.polygon.normals:
                    ub_m = base_pn
                    if a_m > 0:
                        ub_m += a_m * ub_txp[i]
                    elif a_m < 0:
                        ub_m += (-a_m) * ub_txn[i]
                    if b_m > 0:
                        ub_m += b_m * ub_typ[i]
                    elif b_m < 0:
                        ub_m += (-b_m) * ub_tyn[i]
                    rhs_u_exact.append(self.g[cons_idx] - (ub_m + self.dist_pads[cons_idx]))
                    cons_idx += 1

            hier_basis = {
                "lam_total": lam_tot,
                "lam_pn_min": lam_pn_min,
                "lam_tx_pos": lam_txp,
                "lam_tx_neg": lam_txn,
                "lam_ty_pos": lam_typ,
                "lam_ty_neg": lam_tyn,
            }

        elif self.dual_mode == "full_lp":
            for m in range(self.n_cons):
                n_lp += 1
                res_m = self._solve_support_dual(poly, self.GA_sparse[m])
                if res_m is None:
                    tot = (time.perf_counter() - t_start) * 1000.0
                    return ArrayShieldDecision(
                        status="ABSTAIN",
                        reliability_tag="FALLBACK_ENGAGED",
                        timeout_triggered=tot > self.tau_fb_ms,
                        N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                        u_out=None, u_fallback=list(self.u_fb),
                        lp_solve_time_ms=(time.perf_counter() - t_lp0) * 1000.0,
                        qp_solve_time_ms=0.0, verify_time_ms=0.0, total_time_ms=tot,
                        n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                        intervention_l2=0.0, abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                    )
                lam_sp, ub = res_m
                lambdas_sparse.append(lam_sp)
                rhs_u_exact.append(self.g[m] - (ub + self.dist_pads[m]))
        else:
            # Lightweight acceleration ("box_shared_dual"):
            # Solve only 1 (total force) + N (pn_min) + 4N (tx/ty min & max) = 1 + 5N LPs,
            # then synthesize all N*M friction cone duals as exact non-negative linear combinations!
            # 0: total normal force ceiling
            n_lp += 1
            res_tot = self._solve_support_dual(poly, self.GA_sparse[0])
            if res_tot is None:
                tot = (time.perf_counter() - t_start) * 1000.0
                return ArrayShieldDecision(
                    status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=tot > self.tau_fb_ms,
                    N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                    u_out=None, u_fallback=list(self.u_fb),
                    lp_solve_time_ms=(time.perf_counter() - t_lp0) * 1000.0,
                    qp_solve_time_ms=0.0, verify_time_ms=0.0, total_time_ms=tot,
                    n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                    intervention_l2=0.0, abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                )
            lambdas_sparse.append(res_tot[0])
            rhs_u_exact.append(self.g[0] - (res_tot[1] + self.dist_pads[0]))

            # 1..N: per-taxel normal min (-p_ni)
            pn_min_duals: List[Tuple[List[Tuple[int, Fraction]], Fraction]] = []
            for i in range(N):
                n_lp += 1
                res_i = self._solve_support_dual(poly, [(i, Fraction(-1))])
                if res_i is None:
                    tot = (time.perf_counter() - t_start) * 1000.0
                    return ArrayShieldDecision(
                        status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=tot > self.tau_fb_ms,
                        N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                        u_out=None, u_fallback=list(self.u_fb),
                        lp_solve_time_ms=(time.perf_counter() - t_lp0) * 1000.0,
                        qp_solve_time_ms=0.0, verify_time_ms=0.0, total_time_ms=tot,
                        n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                        intervention_l2=0.0, abstain_reason="INFEASIBLE_OBSERVER_POLYTOPE",
                    )
                pn_min_duals.append(res_i)
                lambdas_sparse.append(res_i[0])
                rhs_u_exact.append(self.g[1 + i] - (res_i[1] + self.dist_pads[1 + i]))

            # Solve 4N tangential axis bounds (+tx, -tx, +ty, -ty)
            tx_pos: List[Tuple[List[Tuple[int, Fraction]], Fraction]] = []
            tx_neg: List[Tuple[List[Tuple[int, Fraction]], Fraction]] = []
            ty_pos: List[Tuple[List[Tuple[int, Fraction]], Fraction]] = []
            ty_neg: List[Tuple[List[Tuple[int, Fraction]], Fraction]] = []
            for i in range(N):
                for store, col_idx, sgn in (
                    (tx_pos, N + 2 * i, Fraction(1)),
                    (tx_neg, N + 2 * i, Fraction(-1)),
                    (ty_pos, N + 2 * i + 1, Fraction(1)),
                    (ty_neg, N + 2 * i + 1, Fraction(-1)),
                ):
                    n_lp += 1
                    r = self._solve_support_dual(poly, [(col_idx, sgn)])
                    assert r is not None
                    store.append(r)

            # Synthesize all N*M friction cone duals via exact non-negative linear combination
            c_mu = self.polygon.c_M * self.params.mu_min
            cons_idx = 1 + N
            for i in range(N):
                lam_pn, ub_pn = pn_min_duals[i]
                lam_txp, ub_txp = tx_pos[i]
                lam_txn, ub_txn = tx_neg[i]
                lam_typ, ub_typ = ty_pos[i]
                lam_tyn, ub_tyn = ty_neg[i]
                for a_m, b_m in self.polygon.normals:
                    comb: Dict[int, Fraction] = {}
                    ub_m = c_mu * ub_pn
                    for r, v in lam_pn:
                        comb[r] = comb.get(r, Fraction(0)) + c_mu * v
                    if a_m > 0:
                        ub_m += a_m * ub_txp
                        for r, v in lam_txp:
                            comb[r] = comb.get(r, Fraction(0)) + a_m * v
                    elif a_m < 0:
                        ub_m += (-a_m) * ub_txn
                        for r, v in lam_txn:
                            comb[r] = comb.get(r, Fraction(0)) + (-a_m) * v
                    if b_m > 0:
                        ub_m += b_m * ub_typ
                        for r, v in lam_typ:
                            comb[r] = comb.get(r, Fraction(0)) + b_m * v
                    elif b_m < 0:
                        ub_m += (-b_m) * ub_tyn
                        for r, v in lam_tyn:
                            comb[r] = comb.get(r, Fraction(0)) + (-b_m) * v
                    lambdas_sparse.append([(r, v) for r, v in sorted(comb.items()) if v != 0])
                    rhs_u_exact.append(self.g[cons_idx] - (ub_m + self.dist_pads[cons_idx]))
                    cons_idx += 1

        lp_ms = (time.perf_counter() - t_lp0) * 1000.0

        def _run_exact_verify(u_cand: Sequence[Fraction]) -> SafeCertReport:
            if hier_basis is not None:
                return verify_safe_certificate_hierarchical(
                    H_sparse=poly.H_sparse,
                    b=poly.b,
                    N=N,
                    f_max_total=self.params.get_f_max_total(),
                    f_min_taxel=self.params.f_min_taxel,
                    mu_min=self.params.mu_min,
                    c_M=self.polygon.c_M,
                    cone_normals=self.polygon.normals,
                    beta_tau=self.params.beta_tau,
                    d_max=self.d_max,
                    u_lo=self.params.u_lo,
                    u_hi=self.params.u_hi,
                    u=u_cand,
                    k_env_min=self.k_env_min,
                    k_env_max=self.k_env_max,
                    lam_total=hier_basis["lam_total"],  # type: ignore[arg-type]
                    lam_pn_min=hier_basis["lam_pn_min"],  # type: ignore[arg-type]
                    lam_tx_pos=hier_basis["lam_tx_pos"],  # type: ignore[arg-type]
                    lam_tx_neg=hier_basis["lam_tx_neg"],  # type: ignore[arg-type]
                    lam_ty_pos=hier_basis["lam_ty_pos"],  # type: ignore[arg-type]
                    lam_ty_neg=hier_basis["lam_ty_neg"],  # type: ignore[arg-type]
                )
            return verify_safe_certificate_sparse(
                H_sparse=poly.H_sparse, b=poly.b, n_xi=poly.n_xi, n_x=self.n_x,
                G_sparse=self.G_sparse, g=self.g, constraint_names=self.constraint_names,
                c_targets_sparse=self.GA_sparse, B_cols_for_u=self.B_cols_for_u,
                d_max=self.d_max, u_lo=self.params.u_lo, u_hi=self.params.u_hi,
                u=u_cand, lambdas_sparse=lambdas_sparse,
                k_env_min=self.k_env_min, k_env_max=self.k_env_max,
            )

        # Check nominal action u_nom first via pure-Fraction verifier
        t_v0 = time.perf_counter()
        nom_cert = _run_exact_verify(u_nom)
        ver_ms = (time.perf_counter() - t_v0) * 1000.0
        qp_ms = 0.0

        if nom_cert.passed:
            tot_ms = (time.perf_counter() - t_start) * 1000.0
            timed_out = tot_ms > self.tau_fb_ms
            return ArrayShieldDecision(
                status="ABSTAIN" if timed_out else "SAFE",
                reliability_tag="FALLBACK_ENGAGED" if timed_out else "CERTIFIED_SAFE",
                timeout_triggered=timed_out,
                N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                u_out=None if timed_out else list(u_nom),
                u_fallback=list(self.u_fb) if timed_out else None,
                lp_solve_time_ms=lp_ms, qp_solve_time_ms=0.0, verify_time_ms=ver_ms, total_time_ms=tot_ms,
                n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                intervention_l2=0.0, safe_cert_report=nom_cert,
                abstain_reason=f"TIMEOUT_EXCEEDED_{self.tau_fb_ms}ms" if timed_out else "",
            )

        # Solve sign-split minimal-intervention QP
        t_q0 = time.perf_counter()
        zero = Fraction(0)
        sols = []
        r_pos = self._solve_branch_qp(u_nom, self.GB_pos, rhs_u_exact, max(zero, self.params.u_lo[0]), self.params.u_hi[0])
        if r_pos is not None:
            sols.append(r_pos)
        r_neg = self._solve_branch_qp(u_nom, self.GB_neg, rhs_u_exact, self.params.u_lo[0], min(zero, self.params.u_hi[0]))
        if r_neg is not None:
            sols.append(r_neg)
        qp_ms = (time.perf_counter() - t_q0) * 1000.0

        if not sols:
            tot_ms = (time.perf_counter() - t_start) * 1000.0
            return ArrayShieldDecision(
                status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=tot_ms > self.tau_fb_ms,
                N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                u_out=None, u_fallback=list(self.u_fb),
                lp_solve_time_ms=lp_ms, qp_solve_time_ms=qp_ms, verify_time_ms=ver_ms, total_time_ms=tot_ms,
                n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                intervention_l2=0.0, abstain_reason="INFEASIBLE_SAFE_CONTROL",
            )

        sols.sort(key=lambda item: item[1])
        u_safe, interv = sols[0]

        t_v1 = time.perf_counter()
        safe_cert = _run_exact_verify(u_safe)
        ver_ms += (time.perf_counter() - t_v1) * 1000.0
        tot_ms = (time.perf_counter() - t_start) * 1000.0
        timed_out = tot_ms > self.tau_fb_ms

        if not safe_cert.passed or timed_out:
            return ArrayShieldDecision(
                status="ABSTAIN", reliability_tag="FALLBACK_ENGAGED", timeout_triggered=timed_out,
                N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
                u_out=None, u_fallback=list(self.u_fb),
                lp_solve_time_ms=lp_ms, qp_solve_time_ms=qp_ms, verify_time_ms=ver_ms, total_time_ms=tot_ms,
                n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
                intervention_l2=0.0, safe_cert_report=safe_cert,
                abstain_reason=f"TIMEOUT_EXCEEDED_{self.tau_fb_ms}ms" if timed_out else "CERT_VERIFICATION_FAILED",
            )

        return ArrayShieldDecision(
            status="CORRECTED", reliability_tag="CERTIFIED_SAFE", timeout_triggered=False,
            N=N, W=poly.window_size, M=M, dual_mode=self.dual_mode,
            u_out=u_safe, u_fallback=None,
            lp_solve_time_ms=lp_ms, qp_solve_time_ms=qp_ms, verify_time_ms=ver_ms, total_time_ms=tot_ms,
            n_lp_solved=n_lp, n_poly_rows=len(poly.H_sparse), n_xi=poly.n_xi,
            intervention_l2=interv, safe_cert_report=safe_cert,
        )
