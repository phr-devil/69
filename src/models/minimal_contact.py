"""Minimal 2-taxel tactile contact dynamics and degraded sensor forward model.

All physical parameters are represented as exact Python standard-library
``fractions.Fraction`` values (Single Source of Truth) so that the floating-point
solver and the independent exact verifier share identical mathematical definitions.

State vector x in Q^6:
    x = [f_n1, f_n2, f_t1, f_t2, h_1, h_2]^T
Control input u in Q^2:
    u = [u_n, u_t]^T  (global normal and tangential command increments)
Observation y in Q^4:
    y = [y_n1, y_n2, y_t1, y_t2]^T  (hysteresis-corrupted, bounded-noise, hard-saturated)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple


def to_frac(val: int | float | str | Fraction) -> Fraction:
    """Convert a scalar cleanly to an exact Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, str):
        return Fraction(val)
    # Use decimal string representation for floats when defining config parameters
    return Fraction(str(val))


def clip_frac(val: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    """Exact hard-saturation clipping in Q."""
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@dataclass(frozen=True)
class MinimalContactParams:
    """Exact rational specification of the 2-taxel contact dynamics & sensor."""

    # Dynamics parameters
    alpha_n: Fraction = Fraction(1, 20)   # 0.05 normal relaxation
    gamma_h: Fraction = Fraction(1, 20)   # 0.05 hysteresis coupling back to normal force
    alpha_t: Fraction = Fraction(1, 20)   # 0.05 tangential relaxation
    alpha_h: Fraction = Fraction(1, 4)    # 0.25 first-order hysteresis tracking rate
    beta_n1: Fraction = Fraction(1, 2)    # 0.50 control gain to taxel 1 normal force
    beta_n2: Fraction = Fraction(1, 2)    # 0.50 control gain to taxel 2 normal force
    beta_t1: Fraction = Fraction(1, 2)    # 0.50 control gain to taxel 1 tangential force
    beta_t2: Fraction = Fraction(1, 2)    # 0.50 control gain to taxel 2 tangential force

    # Sensor degradation parameters
    c_h: Fraction = Fraction(3, 10)       # 0.30 hysteresis mixing in normal channel
    noise_bound: Tuple[Fraction, ...] = (
        Fraction(2, 25),   # 0.08 N on y_n1
        Fraction(2, 25),   # 0.08 N on y_n2
        Fraction(3, 50),   # 0.06 N on y_t1
        Fraction(3, 50),   # 0.06 N on y_t2
    )
    y_min: Tuple[Fraction, ...] = (
        Fraction(0),
        Fraction(0),
        Fraction(-4),
        Fraction(-4),
    )
    y_max: Tuple[Fraction, ...] = (
        Fraction(11, 2),   # 5.5 N normal hard saturation ceiling
        Fraction(11, 2),   # 5.5 N normal hard saturation ceiling
        Fraction(4),
        Fraction(4),
    )

    # Bounded additive process disturbance d_k in [-d_max, d_max]
    d_max: Tuple[Fraction, ...] = (
        Fraction(1, 50),   # 0.02
        Fraction(1, 50),   # 0.02
        Fraction(1, 50),   # 0.02
        Fraction(1, 50),   # 0.02
        Fraction(1, 50),   # 0.02
        Fraction(1, 50),   # 0.02
    )

    # Physical prior state box x in [x_lo, x_hi]
    x_lo: Tuple[Fraction, ...] = (
        Fraction(0),
        Fraction(0),
        Fraction(-8),
        Fraction(-8),
        Fraction(0),
        Fraction(0),
    )
    x_hi: Tuple[Fraction, ...] = (
        Fraction(12),
        Fraction(12),
        Fraction(8),
        Fraction(8),
        Fraction(12),
        Fraction(12),
    )

    # Control input box u in [u_lo, u_hi]
    u_lo: Tuple[Fraction, ...] = (Fraction(-4), Fraction(-4))
    u_hi: Tuple[Fraction, ...] = (Fraction(4), Fraction(4))

    # Safety constraints: total force limit, minimum contact force, Coulomb friction cone
    f_max_total: Fraction = Fraction(10)       # f_n1 + f_n2 <= 10.0 N
    f_min_taxel: Fraction = Fraction(1, 2)     # f_ni >= 0.5 N
    mu: Fraction = Fraction(3, 5)              # |f_ti| <= 0.6 * f_ni

    # CBF decay rate gamma in (0, 1]; gamma = 1 corresponds to 1-step safety
    cbf_gamma: Fraction = Fraction(1)

    # Multiplicative interval contact stiffness k_ni in [k_env_min[i], k_env_max[i]].
    # When None, defaults to exact (beta_n1, beta_n2) for Run 01 backward compatibility.
    k_env_min: Optional[Tuple[Fraction, Fraction]] = None
    k_env_max: Optional[Tuple[Fraction, Fraction]] = None
    k_env_true: Optional[Tuple[Fraction, Fraction]] = None

    # Optional T-S3 additive hysteresis overrides:
    #   z_{t+1} = hyst_alpha_z * z_t + hyst_beta_z * p_t
    #   y_n     = obs_p_scale * p_t + c_h * z_t + nu
    # When None, defaults to Run 01/02 convex mixing:
    #   hyst_alpha_z = 1 - alpha_h, hyst_beta_z = alpha_h, obs_p_scale = 1 - c_h.
    hyst_alpha_z: Optional[Fraction] = None
    hyst_beta_z: Optional[Fraction] = None
    obs_p_scale: Optional[Fraction] = None

    @property
    def n_x(self) -> int:
        return 6

    @property
    def n_u(self) -> int:
        return 2

    @property
    def n_y(self) -> int:
        return 4

    def get_k_env_min(self) -> Tuple[Fraction, Fraction]:
        return self.k_env_min if self.k_env_min is not None else (self.beta_n1, self.beta_n2)

    def get_k_env_max(self) -> Tuple[Fraction, Fraction]:
        return self.k_env_max if self.k_env_max is not None else (self.beta_n1, self.beta_n2)

    def get_k_env_true(self) -> Tuple[Fraction, Fraction]:
        if self.k_env_true is not None:
            return self.k_env_true
        k_lo = self.get_k_env_min()
        k_hi = self.get_k_env_max()
        return ((k_lo[0] + k_hi[0]) / 2, (k_lo[1] + k_hi[1]) / 2)

    def rho_K(self) -> Fraction:
        """Exact stiffness uncertainty ratio max_i (k_env_max[i] / k_env_min[i]) >= 1."""
        k_lo = self.get_k_env_min()
        k_hi = self.get_k_env_max()
        r0 = k_hi[0] / k_lo[0]
        r1 = k_hi[1] / k_lo[1]
        return r0 if r0 >= r1 else r1

    def matrix_B_for_k(self, k_n: Sequence[Fraction]) -> List[List[Fraction]]:
        """Return exact 6x2 control matrix B for a given normal stiffness pair (k_n1, k_n2)."""
        z = Fraction(0)
        return [
            [k_n[0], z],
            [k_n[1], z],
            [z, self.beta_t1],
            [z, self.beta_t2],
            [z, z],
            [z, z],
        ]

    def matrix_A(self) -> List[List[Fraction]]:
        """Return exact 6x6 state transition matrix A."""
        z = Fraction(0)
        one = Fraction(1)
        az = self.hyst_alpha_z if self.hyst_alpha_z is not None else (one - self.alpha_h)
        bz = self.hyst_beta_z if self.hyst_beta_z is not None else self.alpha_h
        return [
            [one - self.alpha_n, z, z, z, self.gamma_h, z],
            [z, one - self.alpha_n, z, z, z, self.gamma_h],
            [z, z, one - self.alpha_t, z, z, z],
            [z, z, z, one - self.alpha_t, z, z],
            [bz, z, z, z, az, z],
            [z, bz, z, z, z, az],
        ]

    def matrix_B(self) -> List[List[Fraction]]:
        """Return exact 6x2 control input matrix B."""
        z = Fraction(0)
        return [
            [self.beta_n1, z],
            [self.beta_n2, z],
            [z, self.beta_t1],
            [z, self.beta_t2],
            [z, z],
            [z, z],
        ]

    def matrix_C(self) -> List[List[Fraction]]:
        """Return exact 4x6 pre-saturation sensor observation matrix C."""
        z = Fraction(0)
        one = Fraction(1)
        sp = self.obs_p_scale if self.obs_p_scale is not None else (one - self.c_h)
        return [
            [sp, z, z, z, self.c_h, z],
            [z, sp, z, z, z, self.c_h],
            [z, z, one, z, z, z],
            [z, z, z, one, z, z],
        ]

    def safety_constraints(self) -> Tuple[List[List[Fraction]], List[Fraction], List[str]]:
        """Return exact (G, g, names) such that safe set S = {x | G x <= g}."""
        z = Fraction(0)
        one = Fraction(1)
        neg_one = Fraction(-1)
        neg_mu = -self.mu

        G = [
            # Total normal force ceiling: f_n1 + f_n2 <= F_max
            [one, one, z, z, z, z],
            # Minimum normal force per taxel: -f_n1 <= -f_min, -f_n2 <= -f_min
            [neg_one, z, z, z, z, z],
            [z, neg_one, z, z, z, z],
            # Coulomb friction cone taxel 1: +f_t1 - mu*f_n1 <= 0, -f_t1 - mu*f_n1 <= 0
            [neg_mu, z, one, z, z, z],
            [neg_mu, z, neg_one, z, z, z],
            # Coulomb friction cone taxel 2: +f_t2 - mu*f_n2 <= 0, -f_t2 - mu*f_n2 <= 0
            [z, neg_mu, z, one, z, z],
            [z, neg_mu, z, neg_one, z, z],
        ]
        g = [
            self.f_max_total,
            -self.f_min_taxel,
            -self.f_min_taxel,
            z,
            z,
            z,
            z,
        ]
        names = [
            "total_normal_force_max",
            "taxel1_normal_force_min",
            "taxel2_normal_force_min",
            "taxel1_friction_pos",
            "taxel1_friction_neg",
            "taxel2_friction_pos",
            "taxel2_friction_neg",
        ]
        return G, g, names

    def to_config_dict(self) -> dict:
        """Serialize parameters as exact rational strings for frozen run configs."""
        def _fmt(v):
            if isinstance(v, Fraction):
                return f"{v.numerator}/{v.denominator}"
            if isinstance(v, (tuple, list)):
                return [_fmt(item) for item in v]
            return v

        return {
            "alpha_n": _fmt(self.alpha_n),
            "gamma_h": _fmt(self.gamma_h),
            "alpha_t": _fmt(self.alpha_t),
            "alpha_h": _fmt(self.alpha_h),
            "beta_n1": _fmt(self.beta_n1),
            "beta_n2": _fmt(self.beta_n2),
            "beta_t1": _fmt(self.beta_t1),
            "beta_t2": _fmt(self.beta_t2),
            "c_h": _fmt(self.c_h),
            "noise_bound": _fmt(self.noise_bound),
            "y_min": _fmt(self.y_min),
            "y_max": _fmt(self.y_max),
            "d_max": _fmt(self.d_max),
            "x_lo": _fmt(self.x_lo),
            "x_hi": _fmt(self.x_hi),
            "u_lo": _fmt(self.u_lo),
            "u_hi": _fmt(self.u_hi),
            "f_max_total": _fmt(self.f_max_total),
            "f_min_taxel": _fmt(self.f_min_taxel),
            "mu": _fmt(self.mu),
            "cbf_gamma": _fmt(self.cbf_gamma),
            "k_env_min": _fmt(self.get_k_env_min()),
            "k_env_max": _fmt(self.get_k_env_max()),
            "k_env_true": _fmt(self.get_k_env_true()),
            "rho_K": _fmt(self.rho_K()),
        }


class MinimalContactModel:
    """Exact forward simulator for the 2-taxel tactile contact system."""

    def __init__(self, params: MinimalContactParams | None = None) -> None:
        self.params = params or MinimalContactParams()
        self.A = self.params.matrix_A()
        self.B = self.params.matrix_B_for_k(self.params.get_k_env_true())
        self.C = self.params.matrix_C()
        self.G, self.g, self.constraint_names = self.params.safety_constraints()

    def step(
        self,
        x: Sequence[Fraction],
        u: Sequence[Fraction],
        d: Sequence[Fraction] | None = None,
        k_env_override: Sequence[Fraction] | None = None,
        clamp_normal_nonneg: bool = False,
    ) -> List[Fraction]:
        """Compute exact next state x_{k+1} = A x_k + B(k_env) u_k + d_k.

        When ``clamp_normal_nonneg`` is True, applies physical unilateral contact
        clamping p_{ni,t+1} = max(0, ...) on normal force components (indices 0, 1).
        """
        if d is None:
            d = [Fraction(0)] * self.params.n_x
        B_use = (
            self.params.matrix_B_for_k(k_env_override)
            if k_env_override is not None
            else self.B
        )
        x_next: List[Fraction] = []
        for i in range(self.params.n_x):
            val = d[i]
            for j in range(self.params.n_x):
                val += self.A[i][j] * x[j]
            for j in range(self.params.n_u):
                val += B_use[i][j] * u[j]
            if clamp_normal_nonneg and i in (0, 1) and val < 0:
                val = Fraction(0)
            x_next.append(val)
        return x_next

    def observe(
        self,
        x: Sequence[Fraction],
        noise: Sequence[Fraction] | None = None,
    ) -> Tuple[List[Fraction], List[str]]:
        """Compute exact degraded observation y_k = clip(C x_k + nu_k, y_min, y_max).

        Returns:
            (y, saturation_flags) where each flag is one of 'NORMAL', 'SAT_HIGH', 'SAT_LOW'.
        """
        if noise is None:
            noise = [Fraction(0)] * self.params.n_y
        y: List[Fraction] = []
        flags: List[str] = []
        for i in range(self.params.n_y):
            raw = noise[i]
            for j in range(self.params.n_x):
                raw += self.C[i][j] * x[j]
            lo = self.params.y_min[i]
            hi = self.params.y_max[i]
            clipped = clip_frac(raw, lo, hi)
            y.append(clipped)
            if clipped >= hi:
                flags.append("SAT_HIGH")
            elif clipped <= lo:
                flags.append("SAT_LOW")
            else:
                flags.append("NORMAL")
        return y, flags

    def check_safety(self, x: Sequence[Fraction]) -> Tuple[bool, List[Tuple[str, Fraction]]]:
        """Evaluate exact safety margins g_m - (G x)_m >= 0."""
        margins: List[Tuple[str, Fraction]] = []
        all_safe = True
        for row, rhs, name in zip(self.G, self.g, self.constraint_names):
            lhs = sum(row[j] * x[j] for j in range(self.params.n_x))
            margin = rhs - lhs
            if margin < 0:
                all_safe = False
            margins.append((name, margin))
        return all_safe, margins
