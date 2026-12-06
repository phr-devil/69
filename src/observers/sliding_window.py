"""Sliding-window set-valued observer polytope builder (W=1 and W=2).

Constructs the exact rational polytope P = {xi in Q^(n_x * W) | H xi <= b}
consistent with:
  1. Physical prior box constraints x_lo <= x_t <= x_hi (placed first in H so
     that dual-repair projection has exact box support for every coordinate).
  2. Hard-saturated degraded sensor observations y_t = clip(C x_t + nu_t, y_min, y_max)
     with |nu_t| <= noise_bound:
       - NORMAL:   (C x_t)_j <= y_t[j] + eps_j  AND  -(C x_t)_j <= -(y_t[j] - eps_j)
       - SAT_HIGH: -(C x_t)_j <= -(y_max[j] - eps_j)   (upper bound lost!)
       - SAT_LOW:  +(C x_t)_j <=  (y_min[j] + eps_j)   (lower bound lost!)
  3. Exact discrete-time dynamics coupling across adjacent steps (for W >= 2):
       -d_max <= x_t - A x_{t+1} - B u_t <= d_max.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Sequence

from src.models.minimal_contact import MinimalContactParams


@dataclass(frozen=True)
class ObserverPolytope:
    """Exact rational H-representation of the sliding-window feasible state set."""

    window_size: int
    n_x: int
    n_xi: int
    H: List[List[Fraction]]
    b: List[Fraction]
    row_labels: List[str]
    saturation_flags: List[List[str]]

    @property
    def n_saturated_channels(self) -> int:
        return sum(1 for step_flags in self.saturation_flags for f in step_flags if f != "NORMAL")


def build_window_polytope(
    params: MinimalContactParams,
    y_window: Sequence[Sequence[Fraction]],
    u_prev_window: Sequence[Sequence[Fraction]] = (),
) -> ObserverPolytope:
    """Build exact rational polytope P = {xi | H xi <= b} for window W = len(y_window).

    Ordering convention:
        xi = [x_k, x_{k-1}, ..., x_{k-W+1}]
        y_window[0] = y_k (latest), y_window[1] = y_{k-1}, ...
        u_prev_window[0] = u_{k-1} (maps x_{k-1} -> x_k), ...
    """
    W = len(y_window)
    if W < 1:
        raise ValueError("y_window must contain at least one observation (W >= 1)")
    if W >= 2 and len(u_prev_window) < W - 1:
        raise ValueError(f"Window W={W} requires at least {W - 1} previous controls")

    n_x = params.n_x
    n_y = params.n_y
    n_xi = n_x * W
    A = params.matrix_A()
    B = params.matrix_B()
    C = params.matrix_C()

    H: List[List[Fraction]] = []
    b: List[Fraction] = []
    labels: List[str] = []

    zero = Fraction(0)
    one = Fraction(1)
    neg_one = Fraction(-1)

    # 1. Prior box upper bounds: rows 0 .. n_xi-1 -> +xi_j <= xi_hi[j]
    for t in range(W):
        for j in range(n_x):
            row = [zero] * n_xi
            row[t * n_x + j] = one
            H.append(row)
            b.append(params.x_hi[j])
            labels.append(f"prior_hi_t{t}_x{j}")

    # 2. Prior box lower bounds: rows n_xi .. 2*n_xi-1 -> -xi_j <= -xi_lo[j]
    for t in range(W):
        for j in range(n_x):
            row = [zero] * n_xi
            row[t * n_x + j] = neg_one
            H.append(row)
            b.append(-params.x_lo[j])
            labels.append(f"prior_lo_t{t}_x{j}")

    # 3. Degraded hard-saturated sensor observation inequalities
    sat_flags_all: List[List[str]] = []
    for t in range(W):
        y_t = y_window[t]
        step_flags: List[str] = []
        offset = t * n_x
        for j in range(n_y):
            yj = y_t[j]
            eps = params.noise_bound[j]
            ymin = params.y_min[j]
            ymax = params.y_max[j]

            if yj >= ymax:
                # Upper saturation: C_j x_t + nu_j >= y_max => -(C_j x_t) <= -(y_max - eps)
                step_flags.append("SAT_HIGH")
                row = [zero] * n_xi
                for col in range(n_x):
                    row[offset + col] = -C[j][col]
                H.append(row)
                b.append(-(ymax - eps))
                labels.append(f"obs_sat_hi_lo_t{t}_y{j}")
            elif yj <= ymin:
                # Lower saturation: C_j x_t + nu_j <= y_min => +(C_j x_t) <= y_min + eps
                step_flags.append("SAT_LOW")
                row = [zero] * n_xi
                for col in range(n_x):
                    row[offset + col] = C[j][col]
                H.append(row)
                b.append(ymin + eps)
                labels.append(f"obs_sat_lo_hi_t{t}_y{j}")
            else:
                # Interior reading: yj - eps <= C_j x_t <= yj + eps
                step_flags.append("NORMAL")
                row_hi = [zero] * n_xi
                row_lo = [zero] * n_xi
                for col in range(n_x):
                    row_hi[offset + col] = C[j][col]
                    row_lo[offset + col] = -C[j][col]
                H.append(row_hi)
                b.append(yj + eps)
                labels.append(f"obs_hi_t{t}_y{j}")

                H.append(row_lo)
                b.append(-(yj - eps))
                labels.append(f"obs_lo_t{t}_y{j}")
        sat_flags_all.append(step_flags)

    # 4. Dynamics coupling between x_t and x_{t+1} for W >= 2:
    #    x_t - A x_{t+1} - B(k) u_t in [-d_max, d_max] for some k in [k_env_min, k_env_max].
    k_lo = params.get_k_env_min()
    k_hi = params.get_k_env_max()
    for t in range(W - 1):
        u_t = u_prev_window[t]
        u_tn = u_t[0]
        u_tt = u_t[1]
        # Exact interval [Bu_lo[i], Bu_hi[i]] for (B(k) u_t)[i]
        Bu_lo: List[Fraction] = []
        Bu_hi: List[Fraction] = []
        for i in range(n_x):
            if i == 0:
                v1, v2 = k_lo[0] * u_tn, k_hi[0] * u_tn
                Bu_lo.append(v1 if v1 <= v2 else v2)
                Bu_hi.append(v2 if v1 <= v2 else v1)
            elif i == 1:
                v1, v2 = k_lo[1] * u_tn, k_hi[1] * u_tn
                Bu_lo.append(v1 if v1 <= v2 else v2)
                Bu_hi.append(v2 if v1 <= v2 else v1)
            else:
                val = B[i][0] * u_tn + B[i][1] * u_tt
                Bu_lo.append(val)
                Bu_hi.append(val)

        off_curr = t * n_x
        off_prev = (t + 1) * n_x
        for i in range(n_x):
            # +x_t[i] - (A x_{t+1})[i] <= Bu_hi[i] + d_max[i]
            row_hi = [zero] * n_xi
            row_hi[off_curr + i] = one
            for col in range(n_x):
                if A[i][col] != 0:
                    row_hi[off_prev + col] = -A[i][col]
            H.append(row_hi)
            b.append(Bu_hi[i] + params.d_max[i])
            labels.append(f"dyn_hi_t{t}_x{i}")

            # -x_t[i] + (A x_{t+1})[i] <= -Bu_lo[i] + d_max[i]
            row_lo = [zero] * n_xi
            row_lo[off_curr + i] = neg_one
            for col in range(n_x):
                if A[i][col] != 0:
                    row_lo[off_prev + col] = A[i][col]
            H.append(row_lo)
            b.append(-Bu_lo[i] + params.d_max[i])
            labels.append(f"dyn_lo_t{t}_x{i}")

    return ObserverPolytope(
        window_size=W,
        n_x=n_x,
        n_xi=n_xi,
        H=H,
        b=b,
        row_labels=labels,
        saturation_flags=sat_flags_all,
    )
