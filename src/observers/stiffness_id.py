"""Exact rational W=3 online contact stiffness identification (Theorem 4, CT-T T-S3).

PURE PYTHON STDLIB ONLY (fractions.Fraction, ZERO numpy/scipy imports) so both
the online observer and independent exact verifier can invoke or audit it directly.

Implements Theorem 4 exact 3-step identification equations (strictly unsaturated,
sustained contact):
    Delta_2 y_i = y_{i,t+2} - (1 + alpha_z) * y_{i,t+1} + alpha_z * y_{i,t}
    Psi_u       = s_p * u_{n,t+1} + (c_z * beta_z - s_p * alpha_z) * u_{n,t}
    eps_k       = (2 * (1 + alpha_z) * delta + proc_pad) / |Psi_u|
    K_id        = [K_env_min, K_env_max] intersect [Delta_2 y_i / Psi_u - eps_k,
                                                    Delta_2 y_i / Psi_u + eps_k]

where s_p = 1 by default (standard T-S3 observation y = p + c_z * z + nu).
Includes:
  - Hysteresis blind-probe nullspace singularity gate: rejects update whenever
    |Psi_u| < 1e-12 (i.e., u_{n,t+1} = (alpha_z - c_z * beta_z) * u_{n,t}).
  - Strict unsaturation gate across all 3 steps (t, t+1, t+2).
  - Zero-net-displacement safe microprobe upper bound:
      u_{p,crush} = (F_max - P_{n,max}(y_t)) / (2 * K_env_max).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple


DEFAULT_SINGULARITY_TOL = Fraction(1, 10**12)  # exact 1e-12


@dataclass(frozen=True)
class StiffnessIdConfig:
    """Exact rational parameters for Theorem 4 W=3 stiffness identification."""

    alpha_z: Fraction
    beta_z: Fraction
    c_z: Fraction
    delta: Fraction  # measurement noise bound |nu| <= delta
    y_min: Tuple[Fraction, Fraction]
    y_max: Tuple[Fraction, Fraction]
    obs_p_scale: Fraction = Fraction(1)  # s_p = 1 for y = p + c_z z + nu
    d_p_max: Fraction = Fraction(0)      # optional process disturbance bound on p_n
    d_z_max: Fraction = Fraction(0)      # optional process disturbance bound on z
    psi_singularity_tol: Fraction = DEFAULT_SINGULARITY_TOL


@dataclass(frozen=True)
class StiffnessIdResult:
    """Exact rational output of a W=3 stiffness identification attempt."""

    updated: bool
    status: str  # "UPDATED" | "SINGULAR_BLIND_PROBE" | "SATURATED_REJECTED" | "EMPTY_INTERSECTION_REJECTED"
    psi_u: Fraction
    eps_k: Fraction
    delta2_y: Tuple[Fraction, Fraction]
    k_env_min_new: Tuple[Fraction, Fraction]
    k_env_max_new: Tuple[Fraction, Fraction]
    rho_K_new: Fraction
    reason: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        def _fmt(v: Fraction) -> str:
            return f"{v.numerator}/{v.denominator}"

        return {
            "updated": self.updated,
            "status": self.status,
            "psi_u_exact": _fmt(self.psi_u),
            "psi_u_float": float(self.psi_u),
            "eps_k_exact": _fmt(self.eps_k),
            "eps_k_float": float(self.eps_k),
            "delta2_y_exact": [_fmt(v) for v in self.delta2_y],
            "k_env_min_new": [_fmt(v) for v in self.k_env_min_new],
            "k_env_max_new": [_fmt(v) for v in self.k_env_max_new],
            "k_env_min_float": [float(v) for v in self.k_env_min_new],
            "k_env_max_float": [float(v) for v in self.k_env_max_new],
            "rho_K_new_exact": _fmt(self.rho_K_new),
            "rho_K_new_float": float(self.rho_K_new),
            "reason": self.reason,
        }


def compute_safe_microprobe_bound(
    f_max_total: Fraction,
    p_n_max: Fraction,
    k_env_max: Sequence[Fraction],
) -> Fraction:
    """Exact Theorem 4 zero-net-displacement positive microprobe crush bound:
        u_{p,crush} = (F_max - P_{n,max}(y_t)) / (k_max_1 + k_max_2)
    which equals (F_max - P_{n,max}(y_t)) / (2 * K_env_max) when both taxels share K_env_max.
    """
    headroom = f_max_total - p_n_max
    if headroom <= 0:
        return Fraction(0)
    k_sum_max = k_env_max[0] + k_env_max[1]
    if k_sum_max <= 0:
        raise ValueError("Sum of k_env_max must be strictly positive")
    return headroom / k_sum_max


def compute_negative_microprobe_bound(
    p_n_min_per_taxel: Sequence[Fraction],
    p_req_per_taxel: Sequence[Fraction],
    k_env_max: Sequence[Fraction],
) -> Fraction:
    """Exact Theorem 5 negative zero-net-displacement microprobe anti-slip bound:
        u_{p,slip} = min_{i=1,2} (p_{ni,min}(Omega_t) - p_{ni,req}) / K_{max,i}.
    Returns 0 if either taxel lacks strictly positive anti-slip margin.
    """
    bounds: List[Fraction] = []
    for i in (0, 1):
        if k_env_max[i] <= 0:
            raise ValueError(f"k_env_max[{i}] must be strictly positive")
        margin = p_n_min_per_taxel[i] - p_req_per_taxel[i]
        if margin <= 0:
            return Fraction(0)
        bounds.append(margin / k_env_max[i])
    return bounds[0] if bounds[0] <= bounds[1] else bounds[1]


def compute_positive_sat_bound(
    y_pred_max_per_taxel: Sequence[Fraction],
    y_max: Sequence[Fraction],
    delta: Fraction,
    k_env_max: Sequence[Fraction],
    obs_p_scale: Fraction = Fraction(1),
) -> Fraction:
    """Exact positive microprobe anti-saturation upper bound:
        u_{p,sat} = min_{i=1,2} max(0, (S_{sat,i} - delta - y_{pred,max,i}) / (s_p * K_{max,i})).
    Guarantees that applying +u_p does not saturate either normal taxel channel.
    """
    if obs_p_scale <= 0:
        raise ValueError("obs_p_scale must be strictly positive")
    bounds: List[Fraction] = []
    for i in (0, 1):
        if k_env_max[i] <= 0:
            raise ValueError(f"k_env_max[{i}] must be strictly positive")
        headroom = y_max[i] - delta - y_pred_max_per_taxel[i]
        if headroom <= 0:
            return Fraction(0)
        bounds.append(headroom / (obs_p_scale * k_env_max[i]))
    return bounds[0] if bounds[0] <= bounds[1] else bounds[1]


def select_microprobe_direction(
    u_p_crush: Fraction,
    u_p_sat: Fraction,
    u_p_slip: Fraction,
    p_req_per_taxel: Sequence[Fraction],
    u_actuator_cap: Fraction,
    margin_ratio: Fraction = Fraction(3, 4),
    u_p_override: Fraction | None = None,
) -> Dict[str, object] | None:
    """Pure-Fraction automatic POSITIVE vs NEGATIVE microprobe routing (Theorem 5).

    Positive feasible bound: u_{p,pos} = min(u_{p,crush}, u_{p,sat}, u_actuator_cap).
    Negative feasible bound: u_{p,neg} = min(u_{p,slip}, u_actuator_cap).
    When near saturation (u_{p,pos} <= 0 or u_{p,neg} > u_{p,pos}), selects NEGATIVE
    unloading probe (-u_p, +u_p); otherwise selects POSITIVE probe (+u_p, -u_p).
    When p_{ni,req} == 0, enforces strict inequality u_p < u_{p,slip} to prevent lift-off.
    """
    u_pos_max = min(u_p_crush, u_p_sat, u_actuator_cap)
    u_neg_max = min(u_p_slip, u_actuator_cap)

    if u_pos_max <= 0 and u_neg_max <= 0:
        return None

    # Prefer NEGATIVE when positive probe would saturate/crush or has strictly smaller headroom
    if u_pos_max <= 0 or (u_neg_max > 0 and u_neg_max > u_pos_max):
        direction = "NEGATIVE"
        u_bound = u_neg_max
        needs_strict_lt = any(r == 0 for r in p_req_per_taxel)
    else:
        direction = "POSITIVE"
        u_bound = u_pos_max
        needs_strict_lt = False

    if u_p_override is not None:
        if u_p_override <= 0:
            return None
        if needs_strict_lt and u_p_override >= u_bound:
            return None
        if not needs_strict_lt and u_p_override > u_bound:
            return None
        u_p = u_p_override
    else:
        # margin_ratio < 1 automatically enforces strict inequality when needs_strict_lt is True
        eff_ratio = margin_ratio if margin_ratio < Fraction(1) else Fraction(3, 4)
        u_p = u_bound * eff_ratio
        if u_p <= 0:
            return None

    u_step1 = [-u_p, Fraction(0)] if direction == "NEGATIVE" else [u_p, Fraction(0)]
    u_step2 = [u_p, Fraction(0)] if direction == "NEGATIVE" else [-u_p, Fraction(0)]
    return {
        "direction": direction,
        "u_p": u_p,
        "u_p_crush": u_p_crush,
        "u_p_sat": u_p_sat,
        "u_p_slip": u_p_slip,
        "u_bound_selected": u_bound,
        "u_step1": u_step1,
        "u_step2": u_step2,
    }


def compute_rho_K(k_min: Sequence[Fraction], k_max: Sequence[Fraction]) -> Fraction:
    r0 = k_max[0] / k_min[0]
    r1 = k_max[1] / k_min[1]
    return r0 if r0 >= r1 else r1


def identify_stiffness_w3(
    y_t: Sequence[Fraction],
    y_t1: Sequence[Fraction],
    y_t2: Sequence[Fraction],
    u_n_t: Fraction,
    u_n_t1: Fraction,
    k_env_min_prior: Tuple[Fraction, Fraction],
    k_env_max_prior: Tuple[Fraction, Fraction],
    cfg: StiffnessIdConfig,
) -> StiffnessIdResult:
    """Perform exact rational W=3 stiffness interval contraction (Theorem 4).

    Args:
        y_t, y_t1, y_t2: Normal channel observations at steps t, t+1, t+2 (length >= 2;
                         first 2 entries are taxel 1 & 2 normal readings).
        u_n_t, u_n_t1: Normal control inputs applied at steps t and t+1.
        k_env_min_prior, k_env_max_prior: Current certified stiffness bounds per taxel.
        cfg: Exact rational identification parameters.
    """
    prior_rho = compute_rho_K(k_env_min_prior, k_env_max_prior)
    s_p = cfg.obs_p_scale
    az = cfg.alpha_z
    bz = cfg.beta_z
    cz = cfg.c_z

    # Effective probe excitation Psi_u = s_p * u_{n,t+1} + (c_z * beta_z - s_p * alpha_z) * u_{n,t}
    psi_u = s_p * u_n_t1 + (cz * bz - s_p * az) * u_n_t

    # Second-order weighted observation difference per normal taxel
    d2_0 = y_t2[0] - (Fraction(1) + az) * y_t1[0] + az * y_t[0]
    d2_1 = y_t2[1] - (Fraction(1) + az) * y_t1[1] + az * y_t[1]
    delta2_y = (d2_0, d2_1)

    # Gate 1: Hysteresis blind-probe nullspace singularity gate (|Psi_u| < 1e-12)
    if abs(psi_u) < cfg.psi_singularity_tol:
        return StiffnessIdResult(
            updated=False,
            status="SINGULAR_BLIND_PROBE",
            psi_u=psi_u,
            eps_k=Fraction(0),
            delta2_y=delta2_y,
            k_env_min_new=k_env_min_prior,
            k_env_max_new=k_env_max_prior,
            rho_K_new=prior_rho,
            reason=(
                f"Blind-probe nullspace triggered: |Psi_u| = {abs(psi_u)} < {cfg.psi_singularity_tol}. "
                "Refusing stiffness update; keeping prior interval."
            ),
        )

    # Gate 2: Strict unsaturation check across all 3 steps (t, t+1, t+2)
    for step_idx, y_step in enumerate((y_t, y_t1, y_t2)):
        for i in (0, 1):
            if y_step[i] <= cfg.y_min[i] or y_step[i] >= cfg.y_max[i]:
                return StiffnessIdResult(
                    updated=False,
                    status="SATURATED_REJECTED",
                    psi_u=psi_u,
                    eps_k=Fraction(0),
                    delta2_y=delta2_y,
                    k_env_min_new=k_env_min_prior,
                    k_env_max_new=k_env_max_prior,
                    rho_K_new=prior_rho,
                    reason=(
                        f"Observation at t+{step_idx} taxel {i} is saturated "
                        f"(y={y_step[i]} not strictly inside ({cfg.y_min[i]}, {cfg.y_max[i]}))."
                    ),
                )

    # Exact noise + optional process-disturbance error radius eps_k
    # When d_p_max == d_z_max == 0: numerator == 2 * (1 + alpha_z) * delta (Theorem 4 exact)
    noise_num = Fraction(2) * (Fraction(1) + az) * cfg.delta
    proc_num = (
        abs(s_p * (Fraction(1) + az) + cz * bz) * cfg.d_p_max
        + Fraction(2) * abs(cz) * cfg.d_z_max
    )
    eps_k = (noise_num + proc_num) / abs(psi_u)

    new_lo: List[Fraction] = []
    new_hi: List[Fraction] = []
    for i in (0, 1):
        k_hat = delta2_y[i] / psi_u
        id_lo = k_hat - eps_k
        id_hi = k_hat + eps_k

        lo_i = k_env_min_prior[i] if k_env_min_prior[i] >= id_lo else id_lo
        hi_i = k_env_max_prior[i] if k_env_max_prior[i] <= id_hi else id_hi

        if lo_i > hi_i:
            return StiffnessIdResult(
                updated=False,
                status="EMPTY_INTERSECTION_REJECTED",
                psi_u=psi_u,
                eps_k=eps_k,
                delta2_y=delta2_y,
                k_env_min_new=k_env_min_prior,
                k_env_max_new=k_env_max_prior,
                rho_K_new=prior_rho,
                reason=(
                    f"Empty stiffness intersection on taxel {i}: "
                    f"prior=[{k_env_min_prior[i]}, {k_env_max_prior[i]}], id=[{id_lo}, {id_hi}]."
                ),
            )
        new_lo.append(lo_i)
        new_hi.append(hi_i)

    k_min_t = (new_lo[0], new_lo[1])
    k_max_t = (new_hi[0], new_hi[1])
    return StiffnessIdResult(
        updated=True,
        status="UPDATED",
        psi_u=psi_u,
        eps_k=eps_k,
        delta2_y=delta2_y,
        k_env_min_new=k_min_t,
        k_env_max_new=k_max_t,
        rho_K_new=compute_rho_K(k_min_t, k_max_t),
        reason="W=3 stiffness interval contracted via Theorem 4.",
    )
