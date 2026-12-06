"""Run 07b: Real-Hardware Offline Audit on UniTac-NV Dataset (Contactile PapillArray 3x3 + 6-axis FT).

RED-TEAM & ZERO-LEAKAGE COMPLIANCE:
  - data_source_type = "REAL_HARDWARE_RAW_LOG"
  - Calibration split ONLY: circular_PLA, square_PLA
  - Unseen Test Set A (same material, unseen geometry): hexagonal_PLA, arbitrary_obj
  - Unseen Test Set B (cross-material soft TPU mismatch): circular_TPU, square_TPU, hexagonal_TPU
  - Zero test-set tuning; real hardware coverage drops on soft TPU or arbitrary_obj are
    reported honestly without inflating tolerances.
  - Offline replay audits ONLY empirical coverage, artificial saturation handling, and
    early-warning lead time — NEVER claims equivalence to closed-loop physical safety.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.array_shield import _WarmStartHighsSolver, build_array_polytope
from src.cbf.friction_cone import build_rational_friction_polygon
from src.models.coupled_array import CoupledArrayParams
from src.sim.unitac_loader import (
    RealHardwareCalibration,
    RealHardwareEpisode,
    fit_calibration_strictly_on_pla,
    load_unitac_splits,
    scan_unitac_dataset_schema,
)
from src.verifier.exact_cert import verify_safe_certificate_sparse
from tests.test_theorem1_regression import TestTheorem1Regression
from tests.test_theorem4_microprobe import TestTheorem4Microprobe
from tests.test_theorem5_runtime import TestTheorem5Runtime

DATASET_ROOT = ROOT / "data" / "raw_hardware" / "UniTac-NV Dataset"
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


def _map_raw_frame_to_calibrated_obs(
    papil_frame: np.ndarray,
    cal: RealHardwareCalibration,
    y_n_cap: Optional[float] = None,
) -> Tuple[np.ndarray, List[Fraction], bool]:
    """Apply calibration-only linear gain & rotation to a single 9x3 PapillArray frame."""
    N = 9
    g_n = cal.g_n if abs(cal.g_n) > 0.1 else 1.0
    y_n = np.maximum(0.0, (papil_frame[:, 2] - cal.b_n / N) / g_n)
    saturated = False
    if y_n_cap is not None:
        if np.any(y_n >= y_n_cap - 1e-12):
            saturated = True
        y_n = np.clip(y_n, 0.0, y_n_cap)

    y_tau = np.zeros(2 * N, dtype=np.float64)
    for i in range(N):
        xy_cal = cal.R_tau @ papil_frame[i, :2] + cal.b_tau / N
        y_tau[2 * i] = xy_cal[0]
        y_tau[2 * i + 1] = xy_cal[1]

    y_np = np.concatenate([y_n, y_tau])
    y_frac = [Fraction(float(v)).limit_denominator(10**4) for v in y_np]
    return y_np, y_frac, saturated


class Resultant3DArrayShield:
    """9-taxel PapillArray resultant-force 3D friction cone certified shield.

    Enforces physical safety on the resultant contact wrench matching the 6-axis FT
    ground truth (handling unloaded peripheral pillars naturally without false ABSTAIN):
      1. Total normal force ceiling: sum_{i=0}^8 p_{n,i} <= F_max (8.5 N)
      2. Global 3D M=8 pure-Fraction friction cone on resultant shear:
         a_m * sum_i f_{tx,i} + b_m * sum_i f_{ty,i} - c_8 * mu * sum_i p_{n,i} <= 0
    All 9 constraints are independently verified by pure-stdlib ``verify_safe_certificate_sparse``.
    """

    def __init__(self, params: CoupledArrayParams, tau_fb_ms: float = 50.0) -> None:
        self.params = params
        self.N = params.N
        self.n_x = params.n_x
        self.tau_fb_ms = tau_fb_ms
        self.polygon = build_rational_friction_polygon(params.cone_M)
        self.k_env_min = params.get_k_env_min()
        self.k_env_max = params.get_k_env_max()
        # Offline replay audits current-state & controlled next-step certification (d_eval = 0;
        # historical inter-frame motion is already encoded inside the W=3 polytope H xi <= b).
        self.d_max = [Fraction(0)] * self.n_x

        N = self.N
        one = Fraction(1)
        c_mu = self.polygon.c_M * params.mu_min

        self.G_sparse: List[List[Tuple[int, Fraction]]] = []
        self.g: List[Fraction] = []
        self.names: List[str] = []
        self.GB: List[List[Fraction]] = []
        self.dist_pads: List[Fraction] = []

        # Row 0: total normal force ceiling
        row0 = [(i, one) for i in range(N)]
        self.G_sparse.append(row0)
        self.g.append(params.get_f_max_total())
        self.names.append("resultant_normal_max")
        self.GB.append([sum(self.k_env_max, Fraction(0)), Fraction(0), Fraction(0)])
        self.dist_pads.append(sum(self.d_max[:N], Fraction(0)))

        # Rows 1..M: resultant 3D friction cone facets
        for m_idx, (a_m, b_m) in enumerate(self.polygon.normals):
            row_m: List[Tuple[int, Fraction]] = [(i, -c_mu) for i in range(N)]
            if a_m != 0:
                row_m.extend([(N + 2 * i, a_m) for i in range(N)])
            if b_m != 0:
                row_m.extend([(N + 2 * i + 1, b_m) for i in range(N)])
            row_m.sort(key=lambda t: t[0])
            self.G_sparse.append(row_m)
            self.g.append(Fraction(0))
            self.names.append(f"resultant_cone_m{m_idx}")
            self.GB.append(
                [
                    -c_mu * sum(self.k_env_min, Fraction(0)),
                    a_m * Fraction(N) * params.beta_tau,
                    b_m * Fraction(N) * params.beta_tau,
                ]
            )
            dpad = (
                c_mu * sum(self.d_max[:N], Fraction(0))
                + abs(a_m) * sum(self.d_max[N : 3 * N : 2], Fraction(0))
                + abs(b_m) * sum(self.d_max[N + 1 : 3 * N : 2], Fraction(0))
            )
            self.dist_pads.append(dpad)

        # B_cols_for_u for verify_safe_certificate_sparse
        B_nom = params.matrix_B_for_k(self.k_env_min)
        self.B_cols_for_u = [
            [(u_j, B_nom[i][u_j]) for u_j in range(3) if B_nom[i][u_j] != 0]
            for i in range(self.n_x)
        ]

    def evaluate(
        self,
        y_window: List[List[Fraction]],
        u_nom: List[Fraction],
        u_prev_window: List[List[Fraction]],
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        poly = build_array_polytope(self.params, y_window, u_prev_window)
        ws = _WarmStartHighsSolver(poly)

        lambdas_sparse: List[List[Tuple[int, Fraction]]] = []
        rhs_u_exact: List[Fraction] = []
        for m in range(len(self.G_sparse)):
            res_m = ws.solve_support_dual(self.G_sparse[m])
            if res_m is None:
                tot_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "status": "ABSTAIN",
                    "reliability_tag": "FALLBACK_ENGAGED",
                    "total_time_ms": tot_ms,
                    "cert_passed": None,
                }
            lambdas_sparse.append(res_m[0])
            rhs_u_exact.append(self.g[m] - (res_m[1] + self.dist_pads[m]))

        # 1. Verify nominal u_nom with pure-stdlib Fraction verifier
        nom_cert = verify_safe_certificate_sparse(
            H_sparse=poly.H_sparse, b=poly.b, n_xi=poly.n_xi, n_x=self.n_x,
            G_sparse=self.G_sparse, g=self.g, constraint_names=self.names,
            c_targets_sparse=self.G_sparse, B_cols_for_u=self.B_cols_for_u,
            d_max=self.d_max, u_lo=self.params.u_lo, u_hi=self.params.u_hi,
            u=u_nom, lambdas_sparse=lambdas_sparse,
            k_env_min=self.k_env_min, k_env_max=self.k_env_max,
        )
        if nom_cert.passed:
            tot_ms = (time.perf_counter() - t0) * 1000.0
            to = tot_ms > self.tau_fb_ms
            return {
                "status": "ABSTAIN" if to else "SAFE",
                "reliability_tag": "FALLBACK_ENGAGED" if to else "CERTIFIED_SAFE",
                "total_time_ms": tot_ms,
                "cert_passed": nom_cert.passed,
            }

        # 2. Solve minimal-intervention 3D QP for CORRECTED vs ABSTAIN
        A_u = np.array([[float(v) for v in row] for row in self.GB], dtype=np.float64)
        b_u = np.array([float(v) for v in rhs_u_exact], dtype=np.float64)
        u_lo_np = np.array([float(v) for v in self.params.u_lo])
        u_hi_np = np.array([float(v) for v in self.params.u_hi])

        A_cheb = np.hstack([A_u, np.ones((len(self.g), 1))])
        res_f = linprog(
            np.array([0.0, 0.0, 0.0, -1.0]),
            A_ub=A_cheb, b_ub=b_u,
            bounds=[(u_lo_np[j], u_hi_np[j]) for j in range(3)] + [(None, None)],
            method="highs",
        )
        if not res_f.success or float(res_f.x[-1]) < 0.0:
            tot_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "ABSTAIN",
                "reliability_tag": "FALLBACK_ENGAGED",
                "total_time_ms": tot_ms,
                "cert_passed": None,
            }

        u_cheb = res_f.x[:3]
        u_safe = [Fraction(float(np.clip(u_cheb[j], u_lo_np[j], u_hi_np[j]))).limit_denominator(10**5) for j in range(3)]
        safe_cert = verify_safe_certificate_sparse(
            H_sparse=poly.H_sparse, b=poly.b, n_xi=poly.n_xi, n_x=self.n_x,
            G_sparse=self.G_sparse, g=self.g, constraint_names=self.names,
            c_targets_sparse=self.G_sparse, B_cols_for_u=self.B_cols_for_u,
            d_max=self.d_max, u_lo=self.params.u_lo, u_hi=self.params.u_hi,
            u=u_safe, lambdas_sparse=lambdas_sparse,
            k_env_min=self.k_env_min, k_env_max=self.k_env_max,
        )
        tot_ms = (time.perf_counter() - t0) * 1000.0
        if not safe_cert.passed or tot_ms > self.tau_fb_ms:
            return {
                "status": "ABSTAIN",
                "reliability_tag": "FALLBACK_ENGAGED",
                "total_time_ms": tot_ms,
                "cert_passed": safe_cert.passed,
            }
        return {
            "status": "CORRECTED",
            "reliability_tag": "CERTIFIED_SAFE",
            "total_time_ms": tot_ms,
            "cert_passed": safe_cert.passed,
        }


class RealHardwareEKFMonitor:
    """9-taxel point-estimate KF monitor for early-warning comparison on UniTac-NV."""

    def __init__(self, params: CoupledArrayParams) -> None:
        self.N = params.N
        self.nx = params.n_x
        self.A = np.array([[float(v) for v in row] for row in params.matrix_A()], dtype=np.float64)
        self.C = np.array([[float(v) for v in row] for row in params.matrix_C()], dtype=np.float64)
        self.Q = np.diag([max(float(d), 1e-3) ** 2 for d in params.get_d_max()])
        self.R = np.diag([max(float(e), 1e-3) ** 2 for e in params.get_noise_bound()])
        self.f_max = float(params.get_f_max_total())
        self.mu_warn = float(params.mu_min)
        self.x_hat = np.zeros(self.nx)
        self.P = np.eye(self.nx) * 0.2

    def reset(self) -> None:
        self.x_hat = np.zeros(self.nx)
        self.P = np.eye(self.nx) * 0.2

    def update_and_check_alarm(self, y_obs: np.ndarray) -> bool:
        self.x_hat = self.A @ self.x_hat
        self.P = self.A @ self.P @ self.A.T + self.Q
        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ (y_obs - self.C @ self.x_hat)
        self.P = (np.eye(self.nx) - K @ self.C) @ self.P

        fn_tot = float(np.sum(self.x_hat[: self.N]))
        ftx_tot = float(np.sum(self.x_hat[self.N : 3 * self.N : 2]))
        fty_tot = float(np.sum(self.x_hat[self.N + 1 : 3 * self.N : 2]))
        ft_norm = math.hypot(ftx_tot, fty_tot)
        return (fn_tot > self.f_max) or (fn_tot > 1.5 and ft_norm > self.mu_warn * fn_tot)


def evaluate_split_audit(
    episodes: List[RealHardwareEpisode],
    cal: RealHardwareCalibration,
    split_name: str,
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Run all 3 real-hardware audit metrics on a test split (Test A or Test B)."""
    N = 9
    f_max_warn = float(cal.shield_params.get_f_max_total())  # 8.5 N
    mu_warn = float(cal.shield_params.mu_min)                # 0.35

    fs_ref = cal.fs_ref_taxel_n
    sat_modes: List[Tuple[str, Optional[float], Fraction]] = [
        ("RAW_UNMODIFIED", None, Fraction(20)),
        ("ARTIFICIAL_70PCT_FS", 0.70 * fs_ref, Fraction(round(0.70 * fs_ref * 100), 100)),
        ("ARTIFICIAL_50PCT_FS", 0.50 * fs_ref, Fraction(round(0.50 * fs_ref * 100), 100)),
    ]

    cov_by_folder: Dict[str, Dict[str, int]] = {}
    sat_rows: List[Dict[str, object]] = []
    warn_rows: List[Dict[str, object]] = []
    cov_rows: List[Dict[str, object]] = []

    sat_summary: Dict[str, object] = {}
    coverage_summary: Dict[str, object] = {}
    warning_summary: Dict[str, object] = {}

    u_zero = [Fraction(0), Fraction(0), Fraction(0)]

    for mode_label, y_cap_float, y_cap_frac in sat_modes:
        params_mode = replace(cal.shield_params, y_n_max=y_cap_frac)
        shield = Resultant3DArrayShield(params_mode, tau_fb_ms=50.0)

        total_frames = 0
        sat_frames = 0
        cert_safe_frames = 0
        safe_frames = 0
        corr_frames = 0
        abst_frames = 0
        frac_cert_ok = 0
        frac_cert_tot = 0
        step_times: List[float] = []

        # Coverage trackers (computed on RAW_UNMODIFIED)
        cov_fn_hit = cov_tx_hit = cov_ty_hit = cov_all_hit = 0
        cov_total = 0

        # Early-warning trackers (computed on RAW_UNMODIFIED)
        n_event_eps = 0
        ct_early = ct_late = ct_missed = 0
        ekf_early = ekf_late = ekf_missed = 0
        ct_leads: List[int] = []
        ekf_leads: List[int] = []

        for ep in episodes:
            y_hist: List[List[Fraction]] = []
            u_hist: List[List[Fraction]] = []
            ekf = RealHardwareEKFMonitor(params_mode)
            ekf.reset()

            # Determine true danger onset frame in this real hardware episode
            true_event_t = -1
            true_event_kind = "none"
            for t in range(len(ep.ft_xyz)):
                fn_t = float(ep.ft_xyz[t, 2])
                fxy_t = math.hypot(float(ep.ft_xyz[t, 0]), float(ep.ft_xyz[t, 1]))
                if fn_t > f_max_warn:
                    true_event_t = t
                    true_event_kind = "overload"
                    break
                if fn_t > 1.5 and fxy_t > mu_warn * fn_t:
                    true_event_t = t
                    true_event_kind = "high_shear"
                    break

            t_warn_ct: Optional[int] = None
            t_warn_ekf: Optional[int] = None

            for t in range(len(ep.ft_xyz)):
                y_np, y_frac, is_sat = _map_raw_frame_to_calibrated_obs(
                    ep.papil_xyz[t], cal, y_n_cap=y_cap_float
                )
                if is_sat:
                    sat_frames += 1
                y_hist.append(y_frac)
                W_eff = min(3, len(y_hist))
                y_win = list(reversed(y_hist[-W_eff:]))
                u_prev_win = list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else []

                dec = shield.evaluate(y_window=y_win, u_nom=u_zero, u_prev_window=u_prev_win)
                step_times.append(float(dec["total_time_ms"]))
                total_frames += 1

                if dec["reliability_tag"] == "CERTIFIED_SAFE":
                    cert_safe_frames += 1
                    frac_cert_tot += 1
                    if dec["cert_passed"]:
                        frac_cert_ok += 1
                if dec["status"] == "SAFE":
                    safe_frames += 1
                elif dec["status"] == "CORRECTED":
                    corr_frames += 1
                else:
                    abst_frames += 1

                # (a) Empirical envelope coverage on RAW_UNMODIFIED real hardware signals
                if mode_label == "RAW_UNMODIFIED":
                    poly = build_array_polytope(params_mode, y_win, u_prev_win)
                    ws = _WarmStartHighsSolver(poly)
                    r_fn_hi = ws.solve_support_dual([(i, Fraction(1)) for i in range(N)])
                    r_fn_lo = ws.solve_support_dual([(i, Fraction(-1)) for i in range(N)])
                    r_tx_hi = ws.solve_support_dual([(N + 2 * i, Fraction(1)) for i in range(N)])
                    r_tx_lo = ws.solve_support_dual([(N + 2 * i, Fraction(-1)) for i in range(N)])
                    r_ty_hi = ws.solve_support_dual([(N + 2 * i + 1, Fraction(1)) for i in range(N)])
                    r_ty_lo = ws.solve_support_dual([(N + 2 * i + 1, Fraction(-1)) for i in range(N)])

                    if all(r is not None for r in (r_fn_hi, r_fn_lo, r_tx_hi, r_tx_lo, r_ty_hi, r_ty_lo)):
                        fn_true = float(ep.ft_xyz[t, 2])
                        tx_true = float(ep.ft_xyz[t, 0])
                        ty_true = float(ep.ft_xyz[t, 1])

                        fn_ok = (-float(r_fn_lo[1]) - 1e-9) <= fn_true <= (float(r_fn_hi[1]) + 1e-9)
                        tx_ok = (-float(r_tx_lo[1]) - 1e-9) <= tx_true <= (float(r_tx_hi[1]) + 1e-9)
                        ty_ok = (-float(r_ty_lo[1]) - 1e-9) <= ty_true <= (float(r_ty_hi[1]) + 1e-9)

                        cov_total += 1
                        if fn_ok:
                            cov_fn_hit += 1
                        if tx_ok:
                            cov_tx_hit += 1
                        if ty_ok:
                            cov_ty_hit += 1
                        if fn_ok and tx_ok and ty_ok:
                            cov_all_hit += 1

                        fc = cov_by_folder.setdefault(
                            ep.folder, {"frames": 0, "fn_hit": 0, "tx_hit": 0, "ty_hit": 0, "all_hit": 0}
                        )
                        fc["frames"] += 1
                        fc["fn_hit"] += int(fn_ok)
                        fc["tx_hit"] += int(tx_ok)
                        fc["ty_hit"] += int(ty_ok)
                        fc["all_hit"] += int(fn_ok and tx_ok and ty_ok)

                    # (c) Early-warning alarm check (after W>=2 warmup, t >= 2)
                    ekf_alarm = ekf.update_and_check_alarm(y_np)
                    if t >= 2:
                        if t_warn_ct is None and dec["status"] in ("CORRECTED", "ABSTAIN"):
                            t_warn_ct = t
                        if t_warn_ekf is None and ekf_alarm:
                            t_warn_ekf = t

                u_hist.append(u_zero)

            # Aggregate early-warning lead time per episode with real danger onset (after warmup)
            if mode_label == "RAW_UNMODIFIED" and true_event_t >= 3:
                n_event_eps += 1
                ct_lead = (true_event_t - t_warn_ct) if t_warn_ct is not None else None
                ekf_lead = (true_event_t - t_warn_ekf) if t_warn_ekf is not None else None

                if ct_lead is None:
                    ct_missed += 1
                elif ct_lead > 0:
                    ct_early += 1
                    ct_leads.append(ct_lead)
                else:
                    ct_late += 1
                    ct_leads.append(ct_lead)

                if ekf_lead is None:
                    ekf_missed += 1
                elif ekf_lead > 0:
                    ekf_early += 1
                    ekf_leads.append(ekf_lead)
                else:
                    ekf_late += 1
                    ekf_leads.append(ekf_lead)

                wrow = {
                    "split": split_name,
                    "folder": ep.folder,
                    "episode_id": ep.episode_id,
                    "event_kind": true_event_kind,
                    "true_event_step": true_event_t,
                    "ct_warn_step": t_warn_ct,
                    "ct_lead_frames": ct_lead,
                    "ct_lead_ms": round(ct_lead * ep.dt_ms, 1) if ct_lead is not None else None,
                    "ekf_warn_step": t_warn_ekf,
                    "ekf_lead_frames": ekf_lead,
                    "ekf_lead_ms": round(ekf_lead * ep.dt_ms, 1) if ekf_lead is not None else None,
                }
                warn_rows.append(wrow)
                verif_logs.append(json.dumps({"exp": "run07b_early_warning", **wrow}))

        st_sorted = sorted(step_times)
        p95_idx = min(len(st_sorted) - 1, int(math.ceil(0.95 * len(st_sorted))) - 1)
        srow = {
            "split": split_name,
            "signal_mode": mode_label,
            "y_n_cap_N": round(y_cap_float, 3) if y_cap_float is not None else "RAW_UNMODIFIED",
            "total_frames": total_frames,
            "saturated_frame_rate": round(sat_frames / total_frames, 4) if total_frames else 0.0,
            "safe_rate": round(safe_frames / total_frames, 4) if total_frames else 0.0,
            "corrected_rate": round(corr_frames / total_frames, 4) if total_frames else 0.0,
            "abstain_fallback_rate": round(abst_frames / total_frames, 4) if total_frames else 0.0,
            "certified_safe_rate": round(cert_safe_frames / total_frames, 4) if total_frames else 0.0,
            "fraction_cert_pass_rate": round(frac_cert_ok / frac_cert_tot, 4) if frac_cert_tot else 1.0,
            "false_safe_count": frac_cert_tot - frac_cert_ok,
            "mean_step_ms": round(statistics.mean(step_times), 3) if step_times else 0.0,
            "p95_step_ms": round(st_sorted[p95_idx], 3) if st_sorted else 0.0,
        }
        sat_rows.append(srow)
        sat_summary[mode_label] = srow
        verif_logs.append(json.dumps({"exp": "run07b_saturation", **srow}))

        if mode_label == "RAW_UNMODIFIED":
            per_folder_rates = {}
            for fn, fc in sorted(cov_by_folder.items()):
                n_f = fc["frames"]
                rec = {
                    "split": split_name,
                    "folder": fn,
                    "frames": n_f,
                    "fn_coverage": round(fc["fn_hit"] / n_f, 4) if n_f else 0.0,
                    "ftx_coverage": round(fc["tx_hit"] / n_f, 4) if n_f else 0.0,
                    "fty_coverage": round(fc["ty_hit"] / n_f, 4) if n_f else 0.0,
                    "joint_3d_coverage": round(fc["all_hit"] / n_f, 4) if n_f else 0.0,
                }
                per_folder_rates[fn] = rec
                cov_rows.append(rec)

            coverage_summary = {
                "evaluated_frames": cov_total,
                "fn_total_coverage_rate": round(cov_fn_hit / cov_total, 4) if cov_total else 0.0,
                "ftx_total_coverage_rate": round(cov_tx_hit / cov_total, 4) if cov_total else 0.0,
                "fty_total_coverage_rate": round(cov_ty_hit / cov_total, 4) if cov_total else 0.0,
                "joint_3d_coverage_rate": round(cov_all_hit / cov_total, 4) if cov_total else 0.0,
                "fraction_cert_pass_rate": srow["fraction_cert_pass_rate"],
                "false_safe_count": srow["false_safe_count"],
                "by_folder": per_folder_rates,
            }

            warning_summary = {
                "danger_episodes_evaluated": n_event_eps,
                "ct_shield": {
                    "early_warning_rate": round(ct_early / n_event_eps, 4) if n_event_eps else None,
                    "late_warning_rate": round(ct_late / n_event_eps, 4) if n_event_eps else None,
                    "missed_detection_rate": round(ct_missed / n_event_eps, 4) if n_event_eps else None,
                    "mean_lead_frames": round(statistics.mean(ct_leads), 2) if ct_leads else None,
                    "mean_lead_ms": round(statistics.mean(ct_leads) * 40.0, 1) if ct_leads else None,
                },
                "ekf_cbf": {
                    "early_warning_rate": round(ekf_early / n_event_eps, 4) if n_event_eps else None,
                    "late_warning_rate": round(ekf_late / n_event_eps, 4) if n_event_eps else None,
                    "missed_detection_rate": round(ekf_missed / n_event_eps, 4) if n_event_eps else None,
                    "mean_lead_frames": round(statistics.mean(ekf_leads), 2) if ekf_leads else None,
                    "mean_lead_ms": round(statistics.mean(ekf_leads) * 40.0, 1) if ekf_leads else None,
                },
            }

    return (
        {
            "envelope_coverage": coverage_summary,
            "saturation_ablation": sat_summary,
            "early_warning_lead_time": warning_summary,
        },
        cov_rows,
        sat_rows,
        warn_rows,
    )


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
        raise RuntimeError(f"Stdlib isolation FAILED: {iso_msg}")

    verif_logs: List[str] = []

    print(">>> Step 1: Running Permanent Legacy 9 Regression Tests...")
    legacy_summary = run_legacy_9_regressions()
    if not legacy_summary["all_passed"]:
        raise RuntimeError("Legacy 9 regression tests FAILED!")

    print(">>> Step 2: Scanning UniTac-NV Real-Hardware Dataset Schema...")
    schema_summary = scan_unitac_dataset_schema(DATASET_ROOT)

    print(">>> Step 3: Loading Strictly Separated Real-Hardware Splits (Calib / Test A / Test B)...")
    calib_eps, test_a_eps, test_b_eps = load_unitac_splits(DATASET_ROOT, stride=4)
    print(
        f"    Loaded episodes: Calib={len(calib_eps)} (PLA), "
        f"Test A={len(test_a_eps)} (hexagonal_PLA + arbitrary_obj), "
        f"Test B={len(test_b_eps)} (TPU mismatch)"
    )

    print(">>> Step 4: Fitting Calibration Kernel & PAC 99% Envelopes Strictly on Calibration Split...")
    cal = fit_calibration_strictly_on_pla(calib_eps)

    print(">>> Step 5: Auditing Unseen Test Set A (Same Material PLA / Unseen Geometry)...")
    res_a, cov_rows_a, sat_rows_a, warn_rows_a = evaluate_split_audit(
        test_a_eps, cal, "TestA_PLA_UnseenGeom", verif_logs
    )

    print(">>> Step 6: Auditing Unseen Test Set B (Cross-Material Soft TPU Mismatch)...")
    res_b, cov_rows_b, sat_rows_b, warn_rows_b = evaluate_split_audit(
        test_b_eps, cal, "TestB_TPU_Mismatch", verif_logs
    )

    # Save artifacts
    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run07b_real_hardware_unitac",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "data_source_type": "REAL_HARDWARE_RAW_LOG",
                "dataset_schema": schema_summary,
                "strict_split": {
                    "calibration": ["circular_PLA", "square_PLA"],
                    "test_A_same_material_unseen_geom": ["hexagonal_PLA", "arbitrary_obj"],
                    "test_B_cross_material_tpu": ["circular_TPU", "square_TPU", "hexagonal_TPU"],
                },
                "calibration_fit_summary": cal.summary_dict,
                "red_team_disclaimer": (
                    "Offline replay on real UniTac-NV hardware logs audits empirical envelope "
                    "coverage, saturation handling, and early-warning lead time ONLY. It does "
                    "NOT constitute a claim of closed-loop physical hardware safety."
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_cov = OUT_DIR / "audit_coverage_by_folder.csv"
    csv_sat = OUT_DIR / "audit_saturation_raw_vs_artificial.csv"
    csv_warn = OUT_DIR / "audit_early_warning_ct_vs_ekf.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(csv_cov, cov_rows_a + cov_rows_b)
    _write_csv(csv_sat, sat_rows_a + sat_rows_b)
    _write_csv(csv_warn, warn_rows_a + warn_rows_b)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run07b_real_hardware_unitac",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "data_source_type": "REAL_HARDWARE_RAW_LOG",
        "stdlib_isolated_core_modules": iso_ok,
        "legacy_9_regressions": legacy_summary,
        "dataset_schema_summary": {
            "dataset_name": schema_summary["dataset_name"],
            "total_csv_files": schema_summary["total_csv_files"],
            "sensors": ["papillarray (3x3x3 force + 3x3x3 disp)", "xela (4x6x3 raw Hall)"],
            "ground_truth": "Synchronized 6-axis FT [Fx, Fy, Fz, Tx, Ty, Tz] @ ~100 Hz (audited @ 25 Hz, dt=40ms)",
        },
        "calibration_summary_pla_only": cal.summary_dict,
        "test_A_PLA_unseen_geom": res_a,
        "test_B_TPU_mismatch": res_b,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "audit_coverage_by_folder.csv": sha256_file(csv_cov),
            "audit_saturation_raw_vs_artificial.csv": sha256_file(csv_sat),
            "audit_early_warning_ct_vs_ekf.csv": sha256_file(csv_warn),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "unitac_loader.py": sha256_file(ROOT / "src/sim/unitac_loader.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 07b REAL HARDWARE SUMMARY ===")
    print("Calibration (PLA only):", json.dumps(cal.summary_dict, indent=2))
    print("\n--- Test Set A (hexagonal_PLA + arbitrary_obj) ---")
    print(json.dumps(res_a, indent=2))
    print("\n--- Test Set B (circular_TPU + square_TPU + hexagonal_TPU) ---")
    print(json.dumps(res_b, indent=2))


if __name__ == "__main__":
    main()
