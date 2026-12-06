"""Independent nonlinear Hertzian contact & model-mismatch simulator for Run 06 audit.

Completely decoupled from the certified linear/interval shield model:
  - Nonlinear Hertzian normal force: F_{n,i} = kappa_i * max(0, indent_i)^(3/2)
  - Dynamic tangent stiffness:       k_{tan,i} = 1.5 * kappa_i * sqrt(max(0, indent_i))
  - Viscoelastic hysteresis:         z_{t+1} = alpha_z * z_t + beta_z * F_{n,t}
  - Non-diagonal mechanical coupling K, shear crosstalk K_cross, slow zero-point drift
  - Hard-saturated degraded sensor observations
  - OOD tangential shock window at t = 18..22 controlled by ``shock_scale``:
      * shock_scale = 1.0 -> stays inside shield model envelope (in_model_envelope == True)
      * shock_scale = 1.6 -> deliberately breaches shield envelope (in_model_envelope == False)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.models.coupled_array import CoupledArrayParams


@dataclass
class HertzStepTelemetry:
    step: int
    fn: np.ndarray            # (N,) true Hertzian normal forces
    ftau: np.ndarray          # (2N,) true 3D tangential forces
    z: np.ndarray             # (N,) true viscoelastic hysteresis
    k_tan: np.ndarray         # (N,) dynamic tangent stiffness 1.5 * kappa * sqrt(indent)
    y_obs_frac: List[Fraction]
    sat_flags: List[str]
    crushed: bool
    slipped: bool
    in_model_envelope: bool
    envelope_breach_reason: str
    shock_active: bool


class NonlinearHertzEnv:
    """Independent nonlinear Hertzian tactile contact environment."""

    def __init__(
        self,
        params: CoupledArrayParams,
        seed: int = 42,
        shock_scale: float = 1.0,
    ) -> None:
        self.params = params
        self.N = params.N
        self.seed = seed
        self.shock_scale = shock_scale
        self.rng = np.random.default_rng(seed)

        # Convert coupling matrices to float64 for independent physical simulation
        self.K = np.array([[float(v) for v in row] for row in params.K_coupling], dtype=np.float64)
        self.K_cross = np.array([[float(v) for v in row] for row in params.K_cross], dtype=np.float64)
        self.alpha_z = float(params.alpha_z)
        self.beta_z = float(params.beta_z)
        self.c_z = float(params.c_z)
        self.beta_tau = float(params.beta_tau)
        self.mu_min = float(params.mu_min)
        self.f_max_total = float(params.get_f_max_total())
        self.f_min_taxel = float(params.f_min_taxel)

        self.y_n_min = float(params.y_n_min)
        self.y_n_max = float(params.y_n_max)
        self.y_tau_min = float(params.y_tau_min)
        self.y_tau_max = float(params.y_tau_max)
        self.delta_n = float(params.delta_n)
        self.delta_tau = float(params.delta_tau)
        self.k_env_min = np.array([float(v) for v in params.get_k_env_min()], dtype=np.float64)
        self.k_env_max = np.array([float(v) for v in params.get_k_env_max()], dtype=np.float64)
        self.d_max_tau = float(params.d_max_tau)
        self.d_max_n = float(params.d_max_n)

        # Calibrate Hertzian kappa_i so that at nominal indent ~ 0.025 m:
        #   F_n = kappa * (0.025)^1.5 ~ 3.0 N  =>  kappa ~ 760 N/m^(3/2)
        #   k_tan = 1.5 * kappa * sqrt(0.025) ~ 180 N/m (inside [140, 260] when shock_scale=1.0)
        # Add slight per-taxel heterogeneity seeded by rng
        self.kappa = self.rng.uniform(740.0, 860.0, size=self.N)

        # State variables
        self.indent = np.zeros(self.N, dtype=np.float64)
        self.ftau = np.zeros(2 * self.N, dtype=np.float64)
        self.z = np.zeros(self.N, dtype=np.float64)
        self.drift_n = np.zeros(self.N, dtype=np.float64)
        self.t = 0
        self.reset()

    def reset(self) -> HertzStepTelemetry:
        self.t = 0
        # Initial indentation ~ 0.023..0.026 m -> F_n ~ 2.7..3.3 N/taxel
        self.indent = self.rng.uniform(0.023, 0.026, size=self.N)
        fn = self._hertz_force(self.indent)
        self.ftau = self.rng.uniform(-0.25, 0.25, size=2 * self.N)
        # Steady-state viscoelastic hysteresis z_ss = (beta_z / (1 - alpha_z)) * F_n = 0.5 * F_n
        self.z = (self.beta_z / (1.0 - self.alpha_z)) * fn
        self.drift_n = np.zeros(self.N, dtype=np.float64)
        return self._make_telemetry(shock_active=False, extra_tau_dist=np.zeros(2 * self.N), extra_n_err=np.zeros(self.N))

    def _hertz_force(self, indent: np.ndarray) -> np.ndarray:
        return self.kappa * np.power(np.maximum(0.0, indent), 1.5)

    def _tangent_stiffness(self, indent: np.ndarray) -> np.ndarray:
        return 1.5 * self.kappa * np.sqrt(np.maximum(0.0, indent))

    def _make_telemetry(
        self,
        shock_active: bool,
        extra_tau_dist: np.ndarray,
        extra_n_err: np.ndarray,
    ) -> HertzStepTelemetry:
        fn = self._hertz_force(self.indent)
        k_tan = self._tangent_stiffness(self.indent)

        # Bounded base measurement noise
        nu_n = self.rng.uniform(-0.55 * self.delta_n, 0.55 * self.delta_n, size=self.N)
        nu_tau = self.rng.uniform(-0.6 * self.delta_tau, 0.6 * self.delta_tau, size=2 * self.N)

        eff_obs_err_n = self.drift_n + nu_n
        y_n_raw = self.K @ fn + self.K_cross @ self.ftau + self.c_z * self.z + eff_obs_err_n
        y_tau_raw = self.ftau + nu_tau

        y_n = np.clip(y_n_raw, self.y_n_min, self.y_n_max)
        y_tau = np.clip(y_tau_raw, self.y_tau_min, self.y_tau_max)

        sat_flags: List[str] = []
        y_frac: List[Fraction] = []
        for val in y_n:
            fval = Fraction(float(val)).limit_denominator(10**5)
            y_frac.append(fval)
            if val >= self.y_n_max - 1e-12:
                sat_flags.append("SAT_HIGH")
            elif val <= self.y_n_min + 1e-12:
                sat_flags.append("SAT_LOW")
            else:
                sat_flags.append("NORMAL")
        for val in y_tau:
            fval = Fraction(float(val)).limit_denominator(10**5)
            y_frac.append(fval)
            if val >= self.y_tau_max - 1e-12:
                sat_flags.append("SAT_HIGH")
            elif val <= self.y_tau_min + 1e-12:
                sat_flags.append("SAT_LOW")
            else:
                sat_flags.append("NORMAL")

        # True 3D physical safety check (exact Euclidean friction cone)
        crushed = bool(np.sum(fn) > self.f_max_total)
        slipped = False
        for i in range(self.N):
            ft_norm = float(np.hypot(self.ftau[2 * i], self.ftau[2 * i + 1]))
            if fn[i] < self.f_min_taxel or ft_norm > self.mu_min * fn[i]:
                slipped = True
                break

        # Explicit model-envelope audit: checks whether true nonlinear dynamics & drift
        # remain inside the shield's assumed [k_min, k_max], delta_n, and d_max bounds.
        breach_reasons: List[str] = []
        if np.any(k_tan < self.k_env_min) or np.any(k_tan > self.k_env_max):
            breach_reasons.append("k_tan_out_of_interval")
        if np.any(np.abs(eff_obs_err_n) > self.delta_n):
            breach_reasons.append("drift_plus_noise_exceeds_delta_n")
        if np.any(np.abs(extra_tau_dist) > self.d_max_tau + 1e-12):
            breach_reasons.append("tangential_shock_exceeds_d_max_tau")
        if np.any(np.abs(extra_n_err) > self.d_max_n + 1e-12):
            breach_reasons.append("hertz_nonlinearity_exceeds_d_max_n")

        return HertzStepTelemetry(
            step=self.t,
            fn=fn.copy(),
            ftau=self.ftau.copy(),
            z=self.z.copy(),
            k_tan=k_tan.copy(),
            y_obs_frac=y_frac,
            sat_flags=sat_flags,
            crushed=crushed,
            slipped=slipped,
            in_model_envelope=(len(breach_reasons) == 0),
            envelope_breach_reason=";".join(breach_reasons),
            shock_active=shock_active,
        )

    def step(self, u: Sequence[Fraction | float]) -> HertzStepTelemetry:
        """Advance true nonlinear Hertzian physics by one step under control u = [u_n, u_tx, u_ty]."""
        u_n = float(u[0])
        u_tx = float(u[1])
        u_ty = float(u[2])

        fn_prev = self._hertz_force(self.indent)
        k_tan_prev = self._tangent_stiffness(self.indent)

        # 1. Update indentation and nonlinear Hertz force
        indent_next = np.maximum(0.0, self.indent + u_n)
        fn_next = self._hertz_force(indent_next)
        # Measure actual nonlinear residual vs linear interval prediction
        lin_lo = fn_prev + np.minimum(self.k_env_min * u_n, self.k_env_max * u_n)
        lin_hi = fn_prev + np.maximum(self.k_env_min * u_n, self.k_env_max * u_n)
        extra_n_err = np.maximum(0.0, fn_next - lin_hi) + np.maximum(0.0, lin_lo - fn_next)

        # 2. Update tangential force + OOD tangential shock at t = 18..22
        shock_active = 18 <= self.t <= 22
        extra_tau_dist = np.zeros(2 * self.N, dtype=np.float64)
        if shock_active:
            # Base shock magnitude calibrated to 0.90 * d_max_tau at shock_scale = 1.0 (in-envelope),
            # so shock_scale = 1.6 injects 1.44 * d_max_tau (deliberate OOD envelope breach!).
            base_shock = 0.90 * self.d_max_tau * self.shock_scale
            # Coherent diagonal impulse across array with slight per-taxel variation
            for i in range(self.N):
                extra_tau_dist[2 * i] = base_shock * (0.95 + 0.1 * ((i + self.seed) % 2))
                extra_tau_dist[2 * i + 1] = 0.5 * base_shock
            # Under shock_scale > 1.0, also inject slight extra drift pushing beyond delta_n
            if self.shock_scale > 1.0:
                self.drift_n += 0.008 * (self.shock_scale - 1.0)
        else:
            # Slow zero-point drift (stays well within 0.35 * delta_n over 30 steps at scale=1.0)
            self.drift_n += 0.0005 * self.shock_scale

        ftau_next = self.ftau.copy()
        for i in range(self.N):
            ftau_next[2 * i] += self.beta_tau * u_tx + extra_tau_dist[2 * i]
            ftau_next[2 * i + 1] += self.beta_tau * u_ty + extra_tau_dist[2 * i + 1]

        # 3. Viscoelastic hysteresis update
        z_next = self.alpha_z * self.z + self.beta_z * fn_prev

        self.indent = indent_next
        self.ftau = ftau_next
        self.z = z_next
        self.t += 1
        return self._make_telemetry(
            shock_active=shock_active,
            extra_tau_dist=extra_tau_dist,
            extra_n_err=extra_n_err,
        )
