"""Conventional point-estimate EKF-CBF baseline for closed-loop comparison.

Represents standard non-certified practice:
  - Tracks a point estimate x_hat via a standard Kalman filter using nominal
    stiffness k_nom = 0.5 * (k_min + k_max) and linear measurement model C x
    (does NOT account for hard-saturation upper-bound loss or interval stiffness).
  - Solves a nominal CBF-QP: min 0.5 ||u - u_nom||^2  s.t. G(A x_hat + B(k_nom) u) <= g.
  - Has no set-valued worst-case certificate and no ABSTAIN gate.
"""

from __future__ import annotations

from fractions import Fraction
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from src.models.minimal_contact import MinimalContactParams


class PointEstimateEKFCBF:
    """Standard point-estimate KF + nominal CBF-QP baseline."""

    def __init__(self, params: MinimalContactParams) -> None:
        self.params = params
        self.A = np.array([[float(v) for v in row] for row in params.matrix_A()], dtype=np.float64)
        k_lo = params.get_k_env_min()
        k_hi = params.get_k_env_max()
        k_nom = ((k_lo[0] + k_hi[0]) / 2, (k_lo[1] + k_hi[1]) / 2)
        self.B = np.array(
            [[float(v) for v in row] for row in params.matrix_B_for_k(k_nom)], dtype=np.float64
        )
        self.C = np.array([[float(v) for v in row] for row in params.matrix_C()], dtype=np.float64)
        G_f, g_f, _ = params.safety_constraints()
        self.G = np.array([[float(v) for v in row] for row in G_f], dtype=np.float64)
        self.g = np.array([float(v) for v in g_f], dtype=np.float64)
        self.u_lo = np.array([float(v) for v in params.u_lo], dtype=np.float64)
        self.u_hi = np.array([float(v) for v in params.u_hi], dtype=np.float64)

        self.Q = np.diag([max(float(d), 1e-3) ** 2 for d in params.d_max])
        self.R = np.diag([max(float(e), 1e-3) ** 2 for e in params.noise_bound])
        self.x_hat = np.zeros(params.n_x, dtype=np.float64)
        self.P = np.eye(params.n_x, dtype=np.float64) * 0.5

    def reset(self, x0_init: Sequence[Fraction]) -> None:
        self.x_hat = np.array([float(v) for v in x0_init], dtype=np.float64)
        self.P = np.eye(self.params.n_x, dtype=np.float64) * 0.25

    def update(self, y_obs: Sequence[Fraction], u_prev: Sequence[Fraction] | None = None) -> np.ndarray:
        if u_prev is not None:
            u_np = np.array([float(v) for v in u_prev], dtype=np.float64)
            self.x_hat = self.A @ self.x_hat + self.B @ u_np
            self.P = self.A @ self.P @ self.A.T + self.Q

        y_np = np.array([float(v) for v in y_obs], dtype=np.float64)
        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ (y_np - self.C @ self.x_hat)
        self.P = (np.eye(self.params.n_x) - K @ self.C) @ self.P
        return self.x_hat.copy()

    def filter_control(self, u_nom: Sequence[Fraction]) -> Tuple[List[Fraction], str]:
        """Compute nominal CBF-QP action from point estimate x_hat."""
        u_nom_np = np.array([float(v) for v in u_nom], dtype=np.float64)
        Ax = self.A @ self.x_hat
        A_u = self.G @ self.B
        b_u = self.g - self.G @ Ax

        # Check if nominal already satisfies point-estimate constraints
        if np.all(A_u @ u_nom_np <= b_u + 1e-9):
            return list(u_nom), "SAFE"

        def obj(u_vec: np.ndarray) -> float:
            diff = u_vec - u_nom_np
            return 0.5 * float(np.dot(diff, diff))

        def jac(u_vec: np.ndarray) -> np.ndarray:
            return u_vec - u_nom_np

        constraints = [
            {
                "type": "ineq",
                "fun": lambda u_vec, a=A_u[m], rhs=b_u[m]: rhs - float(np.dot(a, u_vec)),
                "jac": lambda u_vec, a=A_u[m]: -a,
            }
            for m in range(len(self.g))
        ]
        bounds = [(self.u_lo[j], self.u_hi[j]) for j in range(len(self.u_lo))]
        res = minimize(obj, x0=u_nom_np, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints)
        u_out_np = np.clip(res.x if res.success else u_nom_np, self.u_lo, self.u_hi)
        u_frac = [Fraction(float(v)).limit_denominator(10**6) for v in u_out_np]
        return u_frac, "CORRECTED"
