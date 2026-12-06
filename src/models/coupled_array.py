"""4N-dimensional coupled tactile array forward model & Theorem 6 exact rational bounds.

PURE PYTHON STDLIB ONLY (fractions.Fraction, ZERO numpy/scipy imports).

State vector x in Q^(4N):
    x = [p_n (N), p_tau (2N: tx_0, ty_0, ..., tx_{N-1}, ty_{N-1}), z (N)]^T
Control input u in Q^3:
    u = [u_n, u_tx, u_ty]^T
Observation y in Q^(3N):
    y_n   = clip(K * p_n + K_cross * p_tau + C_z * z + nu_n, y_n_min, y_n_max)
    y_tau = clip(p_tau + nu_tau, y_tau_min, y_tau_max)

Includes exact pure-Fraction Gauss-Jordan inversion K^{-1} and Theorem 6 eq. (6.2)
analytical compatible-set total width upper bound:
    Width_total <= N * (2 * ||K^{-1}||_inf * delta
                        + ||K^{-1} K_cross||_inf * Delta_tau
                        + ||K^{-1} C_z||_inf * Delta_z).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from src.cbf.friction_cone import RationalFrictionPolygon, build_rational_friction_polygon


def clip_frac(val: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def matmul_frac(
    A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]
) -> List[List[Fraction]]:
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    out = [[Fraction(0)] * n for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        for r in range(k):
            air = Ai[r]
            if air == 0:
                continue
            Br = B[r]
            for j in range(n):
                if Br[j] != 0:
                    out[i][j] += air * Br[j]
    return out


def mat_inf_norm_frac(M: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact matrix infinity norm ||M||_inf = max_i sum_j |M_{ij}|."""
    best = Fraction(0)
    for row in M:
        s = sum((abs(v) for v in row), Fraction(0))
        if s > best:
            best = s
    return best


def invert_matrix_frac(M: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Exact Gauss-Jordan matrix inversion in Q (pure Fraction)."""
    n = len(M)
    aug = [
        [M[i][j] for j in range(n)] + [Fraction(1) if i == j else Fraction(0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Coupling matrix K is singular (not invertible in Q)")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        aug[col] = [v / piv_val for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def make_tridiagonal_coupling(N: int, off_diag: Fraction) -> Tuple[Tuple[Fraction, ...], ...]:
    """Construct symmetric tridiagonal coupling matrix K with 1 on diagonal and off_diag on +-1."""
    z = Fraction(0)
    one = Fraction(1)
    rows: List[Tuple[Fraction, ...]] = []
    for i in range(N):
        row = [z] * N
        row[i] = one
        if i - 1 >= 0:
            row[i - 1] = off_diag
        if i + 1 < N:
            row[i + 1] = off_diag
        rows.append(tuple(row))
    return tuple(rows)


def make_shear_crosstalk(N: int, cross_gain: Fraction) -> Tuple[Tuple[Fraction, ...], ...]:
    """Construct N x 2N shear-to-normal crosstalk matrix K_cross."""
    z = Fraction(0)
    rows: List[Tuple[Fraction, ...]] = []
    for i in range(N):
        row = [z] * (2 * N)
        row[2 * i] = cross_gain
        row[2 * i + 1] = cross_gain / Fraction(2)
        rows.append(tuple(row))
    return tuple(rows)


@dataclass(frozen=True)
class CoupledArrayParams:
    """Exact rational specification of a 4N-dimensional coupled 3D tactile array."""

    N: int
    K_coupling: Tuple[Tuple[Fraction, ...], ...]   # N x N invertible normal coupling matrix K
    K_cross: Tuple[Tuple[Fraction, ...], ...]      # N x 2N shear crosstalk matrix K_cross
    alpha_z: Fraction = Fraction(1, 2)
    beta_z: Fraction = Fraction(1, 4)
    c_z: Fraction = Fraction(1, 5)                 # C_z = c_z * I_N

    k_env_min: Tuple[Fraction, ...] = ()
    k_env_max: Tuple[Fraction, ...] = ()
    k_env_true: Tuple[Fraction, ...] = ()
    beta_tau: Fraction = Fraction(1, 2)            # tangential control gain per taxel

    delta_n: Fraction = Fraction(1, 20)            # normal observation noise bound (0.05 N)
    delta_tau: Fraction = Fraction(1, 50)          # tangential observation noise bound (0.02 N)
    d_max_n: Fraction = Fraction(0)
    d_max_tau: Fraction = Fraction(0)
    d_max_z: Fraction = Fraction(0)

    y_n_min: Fraction = Fraction(0)
    y_n_max: Fraction = Fraction(9)
    y_tau_min: Fraction = Fraction(-5)
    y_tau_max: Fraction = Fraction(5)

    p_n_prior_lo: Fraction = Fraction(0)
    p_n_prior_hi: Fraction = Fraction(10)
    p_tau_prior_lo: Fraction = Fraction(-5)
    p_tau_prior_hi: Fraction = Fraction(5)
    z_prior_lo: Fraction = Fraction(0)
    z_prior_hi: Fraction = Fraction(6)

    u_lo: Tuple[Fraction, Fraction, Fraction] = (Fraction(-1, 50), Fraction(-2), Fraction(-2))
    u_hi: Tuple[Fraction, Fraction, Fraction] = (Fraction(1, 50), Fraction(2), Fraction(2))

    f_max_total: Fraction = Fraction(0)            # if 0, defaults to 5 * N
    f_min_taxel: Fraction = Fraction(1, 2)
    mu_min: Fraction = Fraction(1, 2)
    cone_M: int = 8                                # 8 or 16 for 3D friction cone inner polygon

    @property
    def n_x(self) -> int:
        return 4 * self.N

    @property
    def n_u(self) -> int:
        return 3

    @property
    def n_y(self) -> int:
        return 3 * self.N

    def get_f_max_total(self) -> Fraction:
        return self.f_max_total if self.f_max_total > 0 else Fraction(5 * self.N)

    def get_k_env_min(self) -> Tuple[Fraction, ...]:
        return self.k_env_min if self.k_env_min else tuple([Fraction(150)] * self.N)

    def get_k_env_max(self) -> Tuple[Fraction, ...]:
        return self.k_env_max if self.k_env_max else tuple([Fraction(250)] * self.N)

    def get_k_env_true(self) -> Tuple[Fraction, ...]:
        if self.k_env_true:
            return self.k_env_true
        k_lo = self.get_k_env_min()
        k_hi = self.get_k_env_max()
        return tuple((a + b) / 2 for a, b in zip(k_lo, k_hi))

    def get_x_lo(self) -> List[Fraction]:
        return (
            [self.p_n_prior_lo] * self.N
            + [self.p_tau_prior_lo] * (2 * self.N)
            + [self.z_prior_lo] * self.N
        )

    def get_x_hi(self) -> List[Fraction]:
        return (
            [self.p_n_prior_hi] * self.N
            + [self.p_tau_prior_hi] * (2 * self.N)
            + [self.z_prior_hi] * self.N
        )

    def get_d_max(self) -> List[Fraction]:
        return (
            [self.d_max_n] * self.N
            + [self.d_max_tau] * (2 * self.N)
            + [self.d_max_z] * self.N
        )

    def get_y_min(self) -> List[Fraction]:
        return [self.y_n_min] * self.N + [self.y_tau_min] * (2 * self.N)

    def get_y_max(self) -> List[Fraction]:
        return [self.y_n_max] * self.N + [self.y_tau_max] * (2 * self.N)

    def get_noise_bound(self) -> List[Fraction]:
        return [self.delta_n] * self.N + [self.delta_tau] * (2 * self.N)

    def matrix_A(self) -> List[List[Fraction]]:
        """Exact 4N x 4N state transition matrix A."""
        N = self.N
        nx = 4 * N
        z = Fraction(0)
        one = Fraction(1)
        A = [[z] * nx for _ in range(nx)]
        for i in range(N):
            A[i][i] = one
        for i in range(2 * N):
            A[N + i][N + i] = one
        for i in range(N):
            A[3 * N + i][i] = self.beta_z
            A[3 * N + i][3 * N + i] = self.alpha_z
        return A

    def matrix_B_for_k(self, k_n: Sequence[Fraction]) -> List[List[Fraction]]:
        """Exact 4N x 3 control matrix B(k_n) for u = [u_n, u_tx, u_ty]^T."""
        N = self.N
        nx = 4 * N
        z = Fraction(0)
        B = [[z] * 3 for _ in range(nx)]
        for i in range(N):
            B[i][0] = k_n[i]
            B[N + 2 * i][1] = self.beta_tau
            B[N + 2 * i + 1][2] = self.beta_tau
        return B

    def matrix_C(self) -> List[List[Fraction]]:
        """Exact 3N x 4N pre-saturation observation matrix C:
           y_n   = K * p_n + K_cross * p_tau + c_z * I_N * z
           y_tau = p_tau
        """
        N = self.N
        nx = 4 * N
        ny = 3 * N
        z = Fraction(0)
        one = Fraction(1)
        C = [[z] * nx for _ in range(ny)]
        for i in range(N):
            for j in range(N):
                C[i][j] = self.K_coupling[i][j]
            for j in range(2 * N):
                C[i][N + j] = self.K_cross[i][j]
            C[i][3 * N + i] = self.c_z
        for j in range(2 * N):
            C[N + j][N + j] = one
        return C

    def safety_constraints(
        self, polygon: Optional[RationalFrictionPolygon] = None
    ) -> Tuple[List[List[Fraction]], List[Fraction], List[str], RationalFrictionPolygon]:
        """Return exact (G, g, names, polygon) for 4N system with M-sided 3D friction cone."""
        poly = polygon or build_rational_friction_polygon(self.cone_M)
        N = self.N
        nx = 4 * N
        z = Fraction(0)
        one = Fraction(1)
        neg_one = Fraction(-1)
        c_mu = poly.c_M * self.mu_min

        G: List[List[Fraction]] = []
        g: List[Fraction] = []
        names: List[str] = []

        # 1. Total normal force ceiling: sum_i p_ni <= F_max_total
        row_tot = [one] * N + [z] * (3 * N)
        G.append(row_tot)
        g.append(self.get_f_max_total())
        names.append("total_normal_force_max")

        # 2. Per-taxel minimum contact force: -p_ni <= -f_min
        for i in range(N):
            row_min = [z] * nx
            row_min[i] = neg_one
            G.append(row_min)
            g.append(-self.f_min_taxel)
            names.append(f"taxel{i}_normal_min")

        # 3. Per-taxel M-sided 3D friction cone inner polygon:
        #    a_m * f_tx_i + b_m * f_ty_i - (c_M * mu_min) * p_ni <= 0
        for i in range(N):
            for m_idx, (a_m, b_m) in enumerate(poly.normals):
                row_fc = [z] * nx
                row_fc[i] = -c_mu
                row_fc[N + 2 * i] = a_m
                row_fc[N + 2 * i + 1] = b_m
                G.append(row_fc)
                g.append(z)
                names.append(f"taxel{i}_cone_m{m_idx}")

        return G, g, names, poly


def compute_theorem6_width_bound(
    params: CoupledArrayParams,
    delta_tau_width: Fraction,
    delta_z_width: Fraction,
) -> Dict[str, object]:
    """Exact pure-Fraction evaluation of Theorem 6 eq. (6.2):
        Width_total <= N * (2 * ||K^{-1}||_inf * delta_n
                            + ||K^{-1} K_cross||_inf * Delta_tau
                            + ||K^{-1} C_z||_inf * Delta_z).
    """
    N = params.N
    K_mat = [list(row) for row in params.K_coupling]
    K_inv = invert_matrix_frac(K_mat)
    K_norm_inf = mat_inf_norm_frac(K_mat)
    K_inv_norm_inf = mat_inf_norm_frac(K_inv)
    kappa_inf = K_norm_inf * K_inv_norm_inf

    K_cross_mat = [list(row) for row in params.K_cross]
    K_inv_K_cross = matmul_frac(K_inv, K_cross_mat)
    norm_cross = mat_inf_norm_frac(K_inv_K_cross)

    # C_z = c_z * I_N => ||K^{-1} C_z||_inf = |c_z| * ||K^{-1}||_inf
    norm_cz = abs(params.c_z) * K_inv_norm_inf

    per_taxel_bound = (
        Fraction(2) * K_inv_norm_inf * params.delta_n
        + norm_cross * delta_tau_width
        + norm_cz * delta_z_width
    )
    total_width_bound = Fraction(N) * per_taxel_bound

    return {
        "N": N,
        "kappa_inf_exact": f"{kappa_inf.numerator}/{kappa_inf.denominator}",
        "kappa_inf_float": float(kappa_inf),
        "K_inv_norm_inf_float": float(K_inv_norm_inf),
        "K_inv_K_cross_norm_inf_float": float(norm_cross),
        "K_inv_Cz_norm_inf_float": float(norm_cz),
        "per_taxel_bound_exact": per_taxel_bound,
        "total_width_bound_exact": total_width_bound,
        "total_width_bound_float": float(total_width_bound),
    }


class CoupledArrayModel:
    """Exact forward simulator for the 4N-dimensional coupled 3D tactile array."""

    def __init__(self, params: CoupledArrayParams) -> None:
        self.params = params
        self.A = params.matrix_A()
        self.B = params.matrix_B_for_k(params.get_k_env_true())
        self.C = params.matrix_C()
        self.y_min = params.get_y_min()
        self.y_max = params.get_y_max()

    def step(
        self,
        x: Sequence[Fraction],
        u: Sequence[Fraction],
        d: Sequence[Fraction] | None = None,
    ) -> List[Fraction]:
        nx = self.params.n_x
        if d is None:
            d = [Fraction(0)] * nx
        out = [Fraction(0)] * nx
        for i in range(nx):
            val = d[i]
            Ai = self.A[i]
            for j in range(nx):
                if Ai[j] != 0 and x[j] != 0:
                    val += Ai[j] * x[j]
            Bi = self.B[i]
            for j in range(3):
                if Bi[j] != 0 and u[j] != 0:
                    val += Bi[j] * u[j]
            out[i] = val
        return out

    def observe(
        self, x: Sequence[Fraction], noise: Sequence[Fraction] | None = None
    ) -> Tuple[List[Fraction], List[str]]:
        ny = self.params.n_y
        nx = self.params.n_x
        if noise is None:
            noise = [Fraction(0)] * ny
        y: List[Fraction] = []
        flags: List[str] = []
        for i in range(ny):
            val = noise[i]
            Ci = self.C[i]
            for j in range(nx):
                if Ci[j] != 0 and x[j] != 0:
                    val += Ci[j] * x[j]
            clipped = clip_frac(val, self.y_min[i], self.y_max[i])
            y.append(clipped)
            if clipped >= self.y_max[i]:
                flags.append("SAT_HIGH")
            elif clipped <= self.y_min[i]:
                flags.append("SAT_LOW")
            else:
                flags.append("NORMAL")
        return y, flags

    def check_exact_3d_safety(self, x: Sequence[Fraction]) -> Tuple[bool, bool, bool]:
        """Return (all_safe, crushed, slipped_or_dropped) using EXACT Euclidean 3D friction cone."""
        N = self.params.N
        crushed = sum(x[:N], Fraction(0)) > self.params.get_f_max_total()
        slipped = False
        mu_sq = self.params.mu_min * self.params.mu_min
        for i in range(N):
            pn = x[i]
            ftx = x[N + 2 * i]
            fty = x[N + 2 * i + 1]
            if pn < self.params.f_min_taxel:
                slipped = True
                break
            if ftx * ftx + fty * fty > mu_sq * pn * pn:
                slipped = True
                break
        return (not crushed and not slipped), crushed, slipped
