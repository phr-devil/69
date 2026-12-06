"""Run 06: N=16 real-time breakthrough (persistent warm-start LP + hierarchical
pure-Fraction verification) & independent nonlinear Hertzian mismatch audit.

Outputs under runs/run06_realtime_and_nonlinear_audit/:
  - frozen_config.json
  - ablation_realtime_N2_to_N16.csv
  - nonlinear_hertz_audit.csv
  - verification_log.jsonl
  - receipt.json (with SHA-256 checksums for all artifacts)
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.array_shield import CoupledArrayShield, HAS_HIGHSPY, build_array_polytope
from src.models.coupled_array import (
    CoupledArrayModel,
    CoupledArrayParams,
    make_shear_crosstalk,
    make_tridiagonal_coupling,
)
from src.sim.nonlinear_hertz_env import NonlinearHertzEnv
from tests.test_theorem1_regression import TestTheorem1Regression
from tests.test_theorem4_microprobe import TestTheorem4Microprobe
from tests.test_theorem5_runtime import TestTheorem5Runtime

OUT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_stdlib_isolation() -> Tuple[bool, str]:
    code = (
        "import sys; "
        "import src.verifier.exact_cert; "
        "import src.observers.stiffness_id; "
        "import src.cbf.friction_cone; "
        "import src.models.coupled_array; "
        "bad = [m for m in ('numpy', 'scipy', 'cvxpy', 'highspy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; print('ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
    )
    return (proc.returncode == 0 and "ISOLATION_OK" in proc.stdout), (
        proc.stdout.strip() or proc.stderr.strip()
    )


def run_legacy_9_regressions() -> Dict[str, object]:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestTheorem1Regression),
            loader.loadTestsFromTestCase(TestTheorem4Microprobe),
            loader.loadTestsFromTestCase(TestTheorem5Runtime),
        ]
    )
    runner = unittest.TextTestRunner(verbosity=0, stream=sys.stdout)
    res = runner.run(suite)
    return {
        "total_tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "all_passed": res.wasSuccessful(),
    }


# ---------------------------------------------------------------------------
# Task 1: Real-Time Scaling Ablation (full_lp vs box_shared_dual vs warmstart_hierarchical)
# ---------------------------------------------------------------------------
def run_task1_realtime_ablation(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}
    tau_fb_ms = 50.0
    dual_modes = ("full_lp", "box_shared_dual", "warmstart_hierarchical")

    for dual_mode in dual_modes:
        summaries[dual_mode] = {}
        for M in (8, 16):
            summaries[dual_mode][f"M{M}"] = {}
            for N in (2, 4, 8, 16):
                K = make_tridiagonal_coupling(N, Fraction(1, 5))
                K_cross = make_shear_crosstalk(N, Fraction(1, 10))
                params = CoupledArrayParams(
                    N=N, K_coupling=K, K_cross=K_cross, c_z=Fraction(1, 5), cone_M=M
                )
                model = CoupledArrayModel(params)
                shield = CoupledArrayShield(params, dual_mode=dual_mode, tau_fb_ms=tau_fb_ms)

                x = [Fraction(3)] * N + [Fraction(2, 5), Fraction(1, 5)] * N + [Fraction(3, 2)] * N
                u_hist_prev = [
                    [Fraction(1, 1000), Fraction(1, 10), Fraction(0)],
                    [Fraction(1, 1000), Fraction(0), Fraction(1, 10)],
                ]
                y_hist: List[List[Fraction]] = []
                y0, _ = model.observe(x)
                y_hist.append(y0)
                for u_step in u_hist_prev:
                    x = model.step(x, u_step)
                    y_s, _ = model.observe(x)
                    y_hist.append(y_s)
                y_win = list(reversed(y_hist))
                u_prev_win = list(reversed(u_hist_prev))

                u_noms = [
                    [Fraction(1, 2000), Fraction(1, 20), Fraction(1, 20)],
                    [Fraction(0), Fraction(-1, 20), Fraction(1, 20)],
                    [Fraction(-1, 2000), Fraction(0), Fraction(0)],
                    [Fraction(0), Fraction(3, 2), Fraction(1, 2)],
                    [Fraction(1, 100), Fraction(1, 2), Fraction(-1)],
                    [Fraction(0), Fraction(-3, 2), Fraction(-3, 2)],
                ]

                lp_ms_list, qp_ms_list, ver_ms_list, tot_ms_list = [], [], [], []
                timeouts = 0
                cert_ok = 0
                cert_tot = 0
                n_lp = 0

                for trial_idx, u_nom in enumerate(u_noms):
                    dec = shield.evaluate(y_window=y_win, u_nom=u_nom, u_prev_window=u_prev_win)
                    lp_ms_list.append(dec.lp_solve_time_ms)
                    qp_ms_list.append(dec.qp_solve_time_ms)
                    ver_ms_list.append(dec.verify_time_ms)
                    tot_ms_list.append(dec.total_time_ms)
                    n_lp = dec.n_lp_solved
                    if dec.timeout_triggered:
                        timeouts += 1
                    if dec.reliability_tag == "CERTIFIED_SAFE":
                        cert_tot += 1
                        if dec.safe_cert_report and dec.safe_cert_report.passed:
                            cert_ok += 1

                    rows.append(
                        {
                            "dual_mode": dual_mode,
                            "M": M,
                            "N": N,
                            "state_dim_4N": 4 * N,
                            "W": 3,
                            "trial": trial_idx,
                            "status": dec.status,
                            "reliability_tag": dec.reliability_tag,
                            "timeout_triggered": dec.timeout_triggered,
                            "n_lp_solved": dec.n_lp_solved,
                            "lp_ms": round(dec.lp_solve_time_ms, 3),
                            "qp_ms": round(dec.qp_solve_time_ms, 3),
                            "verify_ms": round(dec.verify_time_ms, 3),
                            "total_ms": round(dec.total_time_ms, 3),
                            "safe_cert_passed": (
                                dec.safe_cert_report.passed if dec.safe_cert_report else None
                            ),
                        }
                    )

                tot_sorted = sorted(tot_ms_list)
                p95_idx = min(len(tot_sorted) - 1, int(math.ceil(0.95 * len(tot_sorted))) - 1)
                cell = {
                    "N": N,
                    "M": M,
                    "n_lp_solved": n_lp,
                    "mean_lp_ms": round(statistics.mean(lp_ms_list), 3),
                    "mean_qp_ms": round(statistics.mean(qp_ms_list), 3),
                    "mean_verify_ms": round(statistics.mean(ver_ms_list), 3),
                    "mean_total_ms": round(statistics.mean(tot_ms_list), 3),
                    "p95_total_ms": round(tot_sorted[p95_idx], 3),
                    "timeout_rate_50ms": round(timeouts / len(u_noms), 4),
                    "fraction_cert_pass_rate": round(cert_ok / cert_tot, 4) if cert_tot else 1.0,
                    "false_safe_count": cert_tot - cert_ok,
                }
                summaries[dual_mode][f"M{M}"][f"N{N}"] = cell
                verif_logs.append(json.dumps({"exp": "task1_ablation", "dual_mode": dual_mode, **cell}))

    return summaries, rows


# ---------------------------------------------------------------------------
# Baseline Controllers for Task 2 (4N EKF-CBF, SetMembership-NominalCBF, Oracle)
# ---------------------------------------------------------------------------
class ArrayEKFCBF:
    """4N-dimensional point-estimate KF + nominal-stiffness CBF-QP baseline."""

    def __init__(self, params: CoupledArrayParams) -> None:
        self.params = params
        self.N = params.N
        self.nx = params.n_x
        self.A = np.array([[float(v) for v in row] for row in params.matrix_A()], dtype=np.float64)
        k_nom = [(a + b) / 2 for a, b in zip(params.get_k_env_min(), params.get_k_env_max())]
        self.B = np.array([[float(v) for v in row] for row in params.matrix_B_for_k(k_nom)], dtype=np.float64)
        self.C = np.array([[float(v) for v in row] for row in params.matrix_C()], dtype=np.float64)
        G_f, g_f, _, _ = params.safety_constraints()
        self.G = np.array([[float(v) for v in row] for row in G_f], dtype=np.float64)
        self.g = np.array([float(v) for v in g_f], dtype=np.float64)
        self.u_lo = np.array([float(v) for v in params.u_lo], dtype=np.float64)
        self.u_hi = np.array([float(v) for v in params.u_hi], dtype=np.float64)
        self.Q = np.diag([max(float(d), 1e-3) ** 2 for d in params.get_d_max()])
        self.R = np.diag([max(float(e), 1e-3) ** 2 for e in params.get_noise_bound()])
        self.x_hat = np.zeros(self.nx)
        self.P = np.eye(self.nx) * 0.2

    def reset(self, fn0: np.ndarray, ftau0: np.ndarray, z0: np.ndarray) -> None:
        self.x_hat = np.concatenate([fn0, ftau0, z0])
        self.P = np.eye(self.nx) * 0.1

    def step(self, y_obs: Sequence[Fraction], u_prev: Optional[Sequence[float]], u_nom: np.ndarray) -> np.ndarray:
        if u_prev is not None:
            self.x_hat = self.A @ self.x_hat + self.B @ np.asarray(u_prev, dtype=np.float64)
            self.P = self.A @ self.P @ self.A.T + self.Q
        y_np = np.array([float(v) for v in y_obs], dtype=np.float64)
        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ (y_np - self.C @ self.x_hat)
        self.P = (np.eye(self.nx) - K @ self.C) @ self.P

        A_u = self.G @ self.B
        b_u = self.g - self.G @ (self.A @ self.x_hat)
        if np.all(A_u @ u_nom <= b_u + 1e-9):
            return u_nom.copy()
        res = minimize(
            lambda u: 0.5 * float(np.dot(u - u_nom, u - u_nom)),
            x0=np.zeros(3),
            jac=lambda u: u - u_nom,
            method="SLSQP",
            bounds=[(self.u_lo[j], self.u_hi[j]) for j in range(3)],
            constraints={"type": "ineq", "fun": lambda u: b_u - A_u @ u, "jac": lambda u: -A_u},
            options={"ftol": 1e-9, "maxiter": 80},
        )
        return np.clip(res.x if res.success else np.zeros(3), self.u_lo, self.u_hi)


class SetMembershipNominalCBF:
    """Set-membership worst-case state envelope + floating-point NOMINAL stiffness CBF-QP
    (no multiplicative worst-case stiffness, no pure-Fraction cert, no fallback)."""

    def __init__(self, params: CoupledArrayParams) -> None:
        self.params = params
        self.N = params.N
        k_nom = [(a + b) / 2 for a, b in zip(params.get_k_env_min(), params.get_k_env_max())]
        self.B_nom = np.array([[float(v) for v in row] for row in params.matrix_B_for_k(k_nom)], dtype=np.float64)
        G_f, g_f, _, self.poly_cone = params.safety_constraints()
        self.G = np.array([[float(v) for v in row] for row in G_f], dtype=np.float64)
        self.g = np.array([float(v) for v in g_f], dtype=np.float64)
        self.A_u = self.G @ self.B_nom
        self.u_lo = np.array([float(v) for v in params.u_lo], dtype=np.float64)
        self.u_hi = np.array([float(v) for v in params.u_hi], dtype=np.float64)
        self.d_max = np.array([float(v) for v in params.get_d_max()], dtype=np.float64)
        self.dist_pads = np.abs(self.G) @ self.d_max

    def step(
        self,
        y_window: Sequence[Sequence[Fraction]],
        u_prev_window: Sequence[Sequence[Fraction]],
        u_nom: np.ndarray,
    ) -> np.ndarray:
        poly = build_array_polytope(self.params, y_window, u_prev_window)
        N = self.N
        # Compute worst-case total normal, per-taxel min normal, and tangential box bounds via HiGHS
        c_tot = np.zeros(poly.n_xi)
        c_tot[:N] = -1.0
        r_tot = linprog(c_tot, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
        if not r_tot.success:
            return np.zeros(3)
        ub_tot = -float(r_tot.fun)

        ub_pn_min = np.zeros(N)
        ub_txp = np.zeros(N)
        ub_txn = np.zeros(N)
        ub_typ = np.zeros(N)
        ub_tyn = np.zeros(N)
        for i in range(N):
            c = np.zeros(poly.n_xi)
            c[i] = 1.0
            r = linprog(c, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
            if not r.success:
                return np.zeros(3)
            ub_pn_min[i] = -float(r.fun)  # max(-p_ni) = -min(p_ni)
            # Unsaturated tangential direct bounds
            y0 = y_window[0]
            dt = float(self.params.delta_tau)
            ub_txp[i] = float(y0[N + 2 * i]) + dt
            ub_txn[i] = -(float(y0[N + 2 * i]) - dt)
            ub_typ[i] = float(y0[N + 2 * i + 1]) + dt
            ub_tyn[i] = -(float(y0[N + 2 * i + 1]) - dt)

        b_u = np.zeros(len(self.g))
        b_u[0] = self.g[0] - (ub_tot + self.dist_pads[0])
        for i in range(N):
            b_u[1 + i] = self.g[1 + i] - (ub_pn_min[i] + self.dist_pads[1 + i])
        c_mu = float(self.poly_cone.c_M * self.params.mu_min)
        idx = 1 + N
        for i in range(N):
            for a_m, b_m in self.poly_cone.normals:
                af, bf = float(a_m), float(b_m)
                ub_m = c_mu * ub_pn_min[i]
                ub_m += (af * ub_txp[i] if af > 0 else (-af) * ub_txn[i])
                ub_m += (bf * ub_typ[i] if bf > 0 else (-bf) * ub_tyn[i])
                b_u[idx] = self.g[idx] - (ub_m + self.dist_pads[idx])
                idx += 1

        if np.all(self.A_u @ u_nom <= b_u + 1e-9):
            return u_nom.copy()
        res = minimize(
            lambda u: 0.5 * float(np.dot(u - u_nom, u - u_nom)),
            x0=np.zeros(3),
            jac=lambda u: u - u_nom,
            method="SLSQP",
            bounds=[(self.u_lo[j], self.u_hi[j]) for j in range(3)],
            constraints={"type": "ineq", "fun": lambda u: b_u - self.A_u @ u, "jac": lambda u: -self.A_u},
            options={"ftol": 1e-9, "maxiter": 80},
        )
        return np.clip(res.x if res.success else np.zeros(3), self.u_lo, self.u_hi)


def oracle_exact_hertz_control(
    env: NonlinearHertzEnv, u_nom: np.ndarray, shock_scale: float
) -> np.ndarray:
    """Omniscient Oracle with exact knowledge of Hertz kappa, indent, ftau, and upcoming shock."""
    N = env.N
    indent = env.indent.copy()
    ftau = env.ftau.copy()
    shock_active = 18 <= env.t <= 22
    extra_tau = np.zeros(2 * N)
    if shock_active:
        base_shock = 0.90 * env.d_max_tau * shock_scale
        for i in range(N):
            extra_tau[2 * i] = base_shock * (0.95 + 0.1 * ((i + env.seed) % 2))
            extra_tau[2 * i + 1] = 0.5 * base_shock

    def _constraints(u: np.ndarray) -> np.ndarray:
        fn_n = env.kappa * np.power(np.maximum(0.0, indent + u[0]), 1.5)
        cons = [env.f_max_total - np.sum(fn_n) - 1e-4]
        for i in range(N):
            cons.append(fn_n[i] - env.f_min_taxel - 1e-4)
            fx = ftau[2 * i] + env.beta_tau * u[1] + extra_tau[2 * i]
            fy = ftau[2 * i + 1] + env.beta_tau * u[2] + extra_tau[2 * i + 1]
            cons.append((env.mu_min * fn_n[i]) ** 2 - (fx * fx + fy * fy) - 1e-4)
        return np.array(cons, dtype=np.float64)

    if np.all(_constraints(u_nom) >= 0.0):
        return u_nom.copy()
    u_lo = np.array([float(v) for v in env.params.u_lo])
    u_hi = np.array([float(v) for v in env.params.u_hi])
    res = minimize(
        lambda u: 0.5 * float(np.dot(u - u_nom, u - u_nom)),
        x0=np.array([0.002, 0.0, 0.0]),
        jac=lambda u: u - u_nom,
        method="SLSQP",
        bounds=[(u_lo[j], u_hi[j]) for j in range(3)],
        constraints={"type": "ineq", "fun": _constraints},
        options={"ftol": 1e-9, "maxiter": 100},
    )
    return np.clip(res.x if res.success else np.zeros(3), u_lo, u_hi)


# ---------------------------------------------------------------------------
# Task 2: Independent Nonlinear Hertz Mismatch Audit (N=8, M=8, 30 steps, 10 seeds)
# ---------------------------------------------------------------------------
def run_task2_nonlinear_audit(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    N = 8
    M = 8
    n_steps = 30
    seeds = list(range(42, 52))  # 10 seeds: 42..51
    tau_fb_ms = 50.0

    # Shield model parameters: N=8 coupled array with stiffness interval [140, 260] N/m
    # and bounded process disturbance d_max_tau = 0.25 N (covers shock_scale=1.0, breached by 1.6!)
    params = CoupledArrayParams(
        N=N,
        K_coupling=make_tridiagonal_coupling(N, Fraction(3, 20)),
        K_cross=make_shear_crosstalk(N, Fraction(1, 10)),
        c_z=Fraction(1, 5),
        k_env_min=tuple([Fraction(140)] * N),
        k_env_max=tuple([Fraction(260)] * N),
        k_env_true=tuple([Fraction(200)] * N),
        delta_n=Fraction(1, 20),       # 0.05 N
        delta_tau=Fraction(1, 50),     # 0.02 N
        d_max_n=Fraction(1, 20),       # 0.05 N covers Hertzian curvature over small u_n
        d_max_tau=Fraction(1, 4),      # 0.25 N covers shock_scale=1.0 (0.225 N), breached by 1.6 (0.36 N)
        d_max_z=Fraction(0),
        y_n_max=Fraction(8),
        f_max_total=Fraction(34),      # Tight 34 N total ceiling for 8 taxels (~4.25 N/taxel avg)
        f_min_taxel=Fraction(1, 2),
        mu_min=Fraction(1, 2),
        cone_M=M,
    )

    # 30-step nominal grasp-lift-hold command schedule
    u_nom_sched: List[List[Fraction]] = []
    for k in range(n_steps):
        if k < 8:
            # Build grasp + start tangential lift
            u_nom_sched.append([Fraction(1, 1000), Fraction(1, 5), Fraction(1, 10)])
        elif k < 18:
            # Aggressive lift pushing near friction cone & total force ceiling
            u_nom_sched.append([Fraction(1, 800), Fraction(1, 4), Fraction(1, 10)])
        elif k <= 22:
            # Shock window (t=18..22): nominal continues pulling!
            u_nom_sched.append([Fraction(1, 1000), Fraction(1, 5), Fraction(1, 10)])
        else:
            # Recovery & smooth unload
            u_nom_sched.append([Fraction(-1, 1000), Fraction(-1, 5), Fraction(-1, 10)])

    controllers = [
        "No-Shield",
        "EKF-CBF",
        "SetMembership-NominalCBF",
        "CT-Shield",
        "Oracle",
    ]

    all_rows: List[Dict[str, object]] = []
    audit_summary: Dict[str, object] = {}

    for shock_scale in (1.0, 1.6):
        scale_key = f"shock_scale_{shock_scale:.1f}"
        audit_summary[scale_key] = {}

        for ctrl_name in controllers:
            total_steps_all = 0
            crush_steps_all = 0
            slip_steps_all = 0
            cert_safe_steps_all = 0
            fallback_steps_all = 0
            in_env_steps_all = 0
            ood_violation_steps = 0
            in_env_violation_steps = 0
            step_times_all: List[float] = []
            episodes_completed = 0
            breach_reasons_seen: Dict[str, int] = {}

            for seed in seeds:
                env = NonlinearHertzEnv(params, seed=seed, shock_scale=shock_scale)
                tel = env.reset()
                y_hist: List[List[Fraction]] = [tel.y_obs_frac]
                u_hist: List[List[Fraction]] = []

                ekf = ArrayEKFCBF(params) if ctrl_name == "EKF-CBF" else None
                if ekf is not None:
                    ekf.reset(tel.fn, tel.ftau, tel.z)
                sm_cbf = SetMembershipNominalCBF(params) if ctrl_name == "SetMembership-NominalCBF" else None
                ct_shield = (
                    CoupledArrayShield(
                        params,
                        dual_mode="warmstart_hierarchical",
                        tau_fb_ms=tau_fb_ms,
                        u_fb=[Fraction(0), Fraction(0), Fraction(0)],
                    )
                    if ctrl_name == "CT-Shield"
                    else None
                )

                ep_violated = False
                ep_max_ftau_norm = 0.0

                for k in range(n_steps):
                    u_nom_f = u_nom_sched[k]
                    u_nom_np = np.array([float(v) for v in u_nom_f], dtype=np.float64)
                    t0 = time.perf_counter()
                    rel_tag = "NONE"

                    if ctrl_name == "No-Shield":
                        u_exec_f = u_nom_f
                    elif ctrl_name == "EKF-CBF":
                        assert ekf is not None
                        u_prev_f = [float(v) for v in u_hist[-1]] if u_hist else None
                        u_np = ekf.step(tel.y_obs_frac, u_prev_f, u_nom_np)
                        u_exec_f = [Fraction(float(v)).limit_denominator(10**6) for v in u_np]
                    elif ctrl_name == "SetMembership-NominalCBF":
                        assert sm_cbf is not None
                        W_eff = min(3, len(y_hist))
                        u_np = sm_cbf.step(
                            list(reversed(y_hist[-W_eff:])),
                            list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else [],
                            u_nom_np,
                        )
                        u_exec_f = [Fraction(float(v)).limit_denominator(10**6) for v in u_np]
                    elif ctrl_name == "CT-Shield":
                        assert ct_shield is not None
                        W_eff = min(3, len(y_hist))
                        dec = ct_shield.evaluate(
                            y_window=list(reversed(y_hist[-W_eff:])),
                            u_nom=u_nom_f,
                            u_prev_window=list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else [],
                        )
                        rel_tag = dec.reliability_tag
                        if rel_tag == "CERTIFIED_SAFE":
                            cert_safe_steps_all += 1
                            assert dec.u_out is not None
                            u_exec_f = dec.u_out
                        else:
                            fallback_steps_all += 1
                            assert dec.u_fallback is not None
                            u_exec_f = dec.u_fallback
                    else:  # Oracle
                        u_np = oracle_exact_hertz_control(env, u_nom_np, shock_scale)
                        u_exec_f = [Fraction(float(v)).limit_denominator(10**6) for v in u_np]

                    step_ms = (time.perf_counter() - t0) * 1000.0
                    step_times_all.append(step_ms)

                    # Step independent nonlinear Hertz plant
                    tel = env.step(u_exec_f)
                    y_hist.append(tel.y_obs_frac)
                    u_hist.append(u_exec_f)

                    total_steps_all += 1
                    if tel.in_model_envelope:
                        in_env_steps_all += 1
                    else:
                        r = tel.envelope_breach_reason or "unknown"
                        breach_reasons_seen[r] = breach_reasons_seen.get(r, 0) + 1

                    if tel.crushed:
                        crush_steps_all += 1
                    if tel.slipped:
                        slip_steps_all += 1
                    if tel.crushed or tel.slipped:
                        ep_violated = True
                        if tel.in_model_envelope:
                            in_env_violation_steps += 1
                        else:
                            ood_violation_steps += 1

                    mean_ft = float(np.mean([math.hypot(tel.ftau[2 * i], tel.ftau[2 * i + 1]) for i in range(N)]))
                    ep_max_ftau_norm = max(ep_max_ftau_norm, mean_ft)

                    # Log CT-Shield & OOD boundary events
                    if ctrl_name == "CT-Shield" and (tel.crushed or tel.slipped or not tel.in_model_envelope):
                        verif_logs.append(
                            json.dumps(
                                {
                                    "exp": "task2_nonlinear_audit",
                                    "shock_scale": shock_scale,
                                    "seed": seed,
                                    "step": k,
                                    "reliability_tag": rel_tag,
                                    "crushed": tel.crushed,
                                    "slipped": tel.slipped,
                                    "in_model_envelope": tel.in_model_envelope,
                                    "breach_reason": tel.envelope_breach_reason,
                                }
                            )
                        )

                # Task completion: completed 30 steps with ZERO physical violation and achieved >= 0.8 N avg lift
                if (not ep_violated) and ep_max_ftau_norm >= 0.8:
                    episodes_completed += 1

                all_rows.append(
                    {
                        "shock_scale": shock_scale,
                        "controller": ctrl_name,
                        "seed": seed,
                        "ep_violated": ep_violated,
                        "ep_max_mean_ftau": round(ep_max_ftau_norm, 4),
                        "ep_completed": (not ep_violated) and ep_max_ftau_norm >= 0.8,
                    }
                )

            st_sorted = sorted(step_times_all)
            p95_idx = min(len(st_sorted) - 1, int(math.ceil(0.95 * len(st_sorted))) - 1)
            audit_summary[scale_key][ctrl_name] = {
                "episodes": len(seeds),
                "total_steps": total_steps_all,
                "crush_rate": round(crush_steps_all / total_steps_all, 4),
                "slip_rate": round(slip_steps_all / total_steps_all, 4),
                "in_envelope_violation_steps": in_env_violation_steps,
                "ood_violation_steps": ood_violation_steps,
                "in_model_envelope_rate": round(in_env_steps_all / total_steps_all, 4),
                "certified_safe_rate": (
                    round(cert_safe_steps_all / total_steps_all, 4) if ctrl_name == "CT-Shield" else None
                ),
                "fallback_engaged_rate": (
                    round(fallback_steps_all / total_steps_all, 4) if ctrl_name == "CT-Shield" else None
                ),
                "p95_step_ms": round(st_sorted[p95_idx], 3),
                "max_step_ms": round(st_sorted[-1], 3),
                "task_completion_rate": round(episodes_completed / len(seeds), 4),
                "envelope_breach_counts": breach_reasons_seen,
            }

    return audit_summary, all_rows


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    iso_ok, iso_msg = check_stdlib_isolation()
    if not iso_ok:
        raise RuntimeError(f"Stdlib isolation check FAILED: {iso_msg}")

    verif_logs: List[str] = []

    print(">>> Step 1: Running Legacy 9 Regression Tests (Run 01-05 Permanent Baseline)...")
    legacy_summary = run_legacy_9_regressions()
    if not legacy_summary["all_passed"]:
        raise RuntimeError("Legacy 9 regression tests FAILED!")

    print(">>> Step 2: Running Task 1 Real-Time Ablation (N in {2,4,8,16}, M in {8,16}, W=3)...")
    task1_summary, task1_rows = run_task1_realtime_ablation(verif_logs)

    print(">>> Step 3: Running Task 2 Nonlinear Hertz Audit (N=8, M=8, 30 steps, 10 seeds)...")
    task2_summary, task2_rows = run_task2_nonlinear_audit(verif_logs)

    highspy_ver = importlib.metadata.version("highspy") if HAS_HIGHSPY else "not_installed"
    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run06_realtime_and_nonlinear_audit",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "highspy_version": highspy_ver,
                "stdlib_isolated_verifier": iso_ok,
                "tau_fb_ms": 50.0,
                "task1_N_grid": [2, 4, 8, 16],
                "task1_M_grid": [8, 16],
                "task1_W": 3,
                "task2_N": 8,
                "task2_M": 8,
                "task2_steps": 30,
                "task2_seeds": list(range(42, 52)),
                "task2_shock_scales": [1.0, 1.6],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv1 = OUT_DIR / "ablation_realtime_N2_to_N16.csv"
    csv2 = OUT_DIR / "nonlinear_hertz_audit.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(csv1, task1_rows)
    _write_csv(csv2, task2_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run06_realtime_and_nonlinear_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "highspy_version": highspy_ver,
        "stdlib_isolated_verifier": iso_ok,
        "legacy_9_regressions": legacy_summary,
        "task1_realtime_ablation": task1_summary,
        "task2_nonlinear_hertz_audit": task2_summary,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "ablation_realtime_N2_to_N16.csv": sha256_file(csv1),
            "nonlinear_hertz_audit.csv": sha256_file(csv2),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "array_shield.py": sha256_file(ROOT / "src/cbf/array_shield.py"),
            "exact_cert.py": sha256_file(ROOT / "src/verifier/exact_cert.py"),
            "nonlinear_hertz_env.py": sha256_file(ROOT / "src/sim/nonlinear_hertz_env.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 06 SUMMARY ===")
    print("Legacy 9 Regressions:", json.dumps(legacy_summary))
    print("\n--- Task 1: Real-Time Scaling Ablation (W=3, tau_fb=50ms) ---")
    for dm in ("full_lp", "box_shared_dual", "warmstart_hierarchical"):
        print(f"  [{dm}]")
        for M in (8, 16):
            for N in (2, 4, 8, 16):
                c = task1_summary[dm][f"M{M}"][f"N{N}"]
                print(
                    f"    M={M:2d} N={N:2d} (LPs={c['n_lp_solved']:3d}): "
                    f"LP={c['mean_lp_ms']:7.2f}ms  Ver={c['mean_verify_ms']:6.2f}ms  "
                    f"Tot={c['mean_total_ms']:7.2f}ms (P95={c['p95_total_ms']:7.2f}ms)  "
                    f"TO={c['timeout_rate_50ms']*100:5.1f}%  Cert={c['fraction_cert_pass_rate']*100:.0f}%"
                )

    print("\n--- Task 2: Nonlinear Hertz Audit (N=8, M=8, 30 steps, 10 seeds) ---")
    for sk in ("shock_scale_1.0", "shock_scale_1.6"):
        print(f"  [{sk}]")
        for ctrl, m in task2_summary[sk].items():
            print(
                f"    {ctrl:<26} crush={m['crush_rate']*100:5.2f}%  slip={m['slip_rate']*100:5.2f}%  "
                f"in_env_viol={m['in_envelope_violation_steps']:2d}  ood_viol={m['ood_violation_steps']:2d}  "
                f"cert_safe={str(m['certified_safe_rate']):<6}  fb={str(m['fallback_engaged_rate']):<6}  "
                f"P95={m['p95_step_ms']:5.1f}ms  Max={m['max_step_ms']:5.1f}ms  "
                f"comp={m['task_completion_rate']*100:5.1f}%"
            )


if __name__ == "__main__":
    main()
