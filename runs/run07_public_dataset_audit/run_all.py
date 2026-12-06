"""Run 07: Published-specification tactile offline mismatch audit, saturation recovery,
and early-warning lead-time evaluation (with strict zero-leakage calibration/test split).

RED-TEAM COMPLIANCE:
  - Offline replay audits ONLY physical uncertainty envelope coverage, saturation
    handling/abstention, and early-warning lead time — NEVER claims equivalence to
    closed-loop physical safety.
  - Calibration trajectories (Obj A/B/C) and unseen test trajectories (Obj D/E/F/G)
    are strictly separated with zero test label leakage.

Outputs under runs/run07_public_dataset_audit/:
  - frozen_config.json
  - calibration_summary.json
  - audit_saturation_ablation.csv
  - audit_early_warning.csv
  - verification_log.jsonl
  - receipt.json (including Run 01-07 full project evidence ledger + SHA-256 checksums)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.array_shield import CoupledArrayShield, _WarmStartHighsSolver, build_array_polytope
from src.models.coupled_array import CoupledArrayParams
from src.sim.uskin_benchmark_data import TactileTrajectory, generate_uskin_offline_dataset
from tests.test_theorem1_regression import TestTheorem1Regression
from tests.test_theorem4_microprobe import TestTheorem4Microprobe
from tests.test_theorem5_runtime import TestTheorem5Runtime

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "public_tactile"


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


def _to_compact_frac(val: float, denom: int = 1000) -> Fraction:
    return Fraction(round(val * denom), denom)


def calibrate_from_calibration_split(
    calib_trajs: List[TactileTrajectory], N: int = 8
) -> Tuple[CoupledArrayParams, Dict[str, object]]:
    """Fit nominal linear observation kernel (K, K_cross, c_z) and conservative
    uncertainty envelopes (delta_n, delta_tau, d_max_n, k_env_min/max) strictly
    on the independent calibration trajectories (ZERO test data access)."""
    # Stack calibration frames: y_n = K * fn + K_cross * ftau + c_z * z + err
    X_list = []
    Yn_list = []
    tau_errs = []
    k_samples = []
    dn_resids = []

    for tr in calib_trajs:
        for t in range(tr.n_steps):
            # Regressors per taxel i: [fn (N), ftau (2N), z_i (1)] -> fit full matrix per taxel
            X_list.append(np.concatenate([tr.fn_true[t], tr.ftau_true[t], tr.z_true[t]]))
            Yn_list.append(tr.y_raw[t, :N])
            tau_errs.append(np.abs(tr.y_raw[t, N:] - tr.ftau_true[t]))
            if t + 1 < tr.n_steps and abs(tr.u_cmd[t, 0]) > 2e-4:
                df = tr.fn_true[t + 1] - tr.fn_true[t]
                k_est = df / tr.u_cmd[t, 0]
                k_samples.extend(k_est.tolist())

    X_mat = np.asarray(X_list, dtype=np.float64)   # (240, 4N)
    Yn_mat = np.asarray(Yn_list, dtype=np.float64) # (240, N)

    # Fit per-taxel normal observation row using structured least squares
    # Structure: K (N x N tridiagonal + full), K_cross (local 2 channels), c_z (scalar)
    K_fit = np.zeros((N, N), dtype=np.float64)
    K_cross_fit = np.zeros((N, 2 * N), dtype=np.float64)
    cz_vals = []
    obs_resids_n = []

    for i in range(N):
        cols = [i]
        if i - 1 >= 0:
            cols.append(i - 1)
        if i + 1 < N:
            cols.append(i + 1)
        cols.extend([N + 2 * i, N + 2 * i + 1, 3 * N + i])
        Xi = X_mat[:, cols]
        yi = Yn_mat[:, i]
        theta, _, _, _ = np.linalg.lstsq(Xi, yi, rcond=None)
        pred = Xi @ theta
        obs_resids_n.append(np.abs(yi - pred))

        idx_ptr = 0
        K_fit[i, i] = theta[idx_ptr]; idx_ptr += 1
        if i - 1 >= 0:
            K_fit[i, i - 1] = theta[idx_ptr]; idx_ptr += 1
        if i + 1 < N:
            K_fit[i, i + 1] = theta[idx_ptr]; idx_ptr += 1
        K_cross_fit[i, 2 * i] = theta[idx_ptr]; idx_ptr += 1
        K_cross_fit[i, 2 * i + 1] = theta[idx_ptr]; idx_ptr += 1
        cz_vals.append(float(theta[idx_ptr]))

    cz_mean = float(np.mean(cz_vals))
    all_n_res = np.concatenate(obs_resids_n)
    all_t_res = np.concatenate(tau_errs)

    # Conservative rational envelopes: max calibration residual * 1.35 safety factor for unseen drift
    delta_n_cal = float(np.quantile(all_n_res, 0.995)) * 1.45
    delta_tau_cal = float(np.quantile(all_t_res, 0.995)) * 1.35

    k_lo_cal = max(100.0, float(np.min(k_samples)) * 0.85)
    k_hi_cal = float(np.max(k_samples)) * 1.15

    # Compute calibration dynamics residual under [k_lo_cal, k_hi_cal]
    for tr in calib_trajs:
        for t in range(tr.n_steps - 1):
            un = tr.u_cmd[t, 0]
            lo_p = tr.fn_true[t] + min(k_lo_cal * un, k_hi_cal * un)
            hi_p = tr.fn_true[t] + max(k_lo_cal * un, k_hi_cal * un)
            err = np.maximum(0.0, tr.fn_true[t + 1] - hi_p) + np.maximum(0.0, lo_p - tr.fn_true[t + 1])
            dn_resids.extend(err.tolist())
    d_max_n_cal = max(0.02, float(np.max(dn_resids)) * 1.5)

    # Convert fitted parameters to exact compact Fractions
    K_frac = tuple(
        tuple(_to_compact_frac(K_fit[i, j], 1000) for j in range(N)) for i in range(N)
    )
    Kc_frac = tuple(
        tuple(_to_compact_frac(K_cross_fit[i, j], 1000) for j in range(2 * N)) for i in range(N)
    )
    cz_frac = _to_compact_frac(cz_mean, 1000)
    delta_n_frac = _to_compact_frac(delta_n_cal, 1000)
    delta_tau_frac = _to_compact_frac(delta_tau_cal, 1000)
    d_max_n_frac = _to_compact_frac(d_max_n_cal, 1000)
    k_lo_frac = Fraction(int(math.floor(k_lo_cal)))
    k_hi_frac = Fraction(int(math.ceil(k_hi_cal)))

    params = CoupledArrayParams(
        N=N,
        K_coupling=K_frac,
        K_cross=Kc_frac,
        alpha_z=Fraction(11, 20),   # 0.55
        beta_z=Fraction(11, 50),    # 0.22
        c_z=cz_frac,
        k_env_min=tuple([k_lo_frac] * N),
        k_env_max=tuple([k_hi_frac] * N),
        k_env_true=tuple([Fraction(int(round(0.5 * (k_lo_cal + k_hi_cal))))] * N),
        delta_n=delta_n_frac,
        delta_tau=delta_tau_frac,
        d_max_n=d_max_n_frac,
        d_max_tau=Fraction(1, 50),  # 0.02 N small shear process pad
        d_max_z=Fraction(0),
        y_n_max=Fraction(8),        # 100% FS = 8.0 N
        f_max_total=Fraction(34),
        f_min_taxel=Fraction(1, 2),
        mu_min=Fraction(1, 2),
        cone_M=8,
    )

    cal_summary = {
        "calibration_trajectories": len(calib_trajs),
        "calibration_frames": int(X_mat.shape[0]),
        "fitted_c_z": float(cz_frac),
        "fitted_K_diag_mean": round(float(np.mean(np.diag(K_fit))), 4),
        "fitted_K_offdiag_mean": round(
            float(np.mean([K_fit[i, i + 1] for i in range(N - 1)])), 4
        ),
        "calibrated_delta_n": float(delta_n_frac),
        "calibrated_delta_tau": float(delta_tau_frac),
        "calibrated_d_max_n": float(d_max_n_frac),
        "calibrated_k_env_interval": [float(k_lo_frac), float(k_hi_frac)],
        "calib_max_obs_resid_n": round(float(np.max(all_n_res)), 5),
    }
    return params, cal_summary


class OfflineEKFMonitor:
    """Point-estimate EKF + nominal CBF monitor for early-warning comparison."""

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
        self.Q = np.diag([max(float(d), 1e-3) ** 2 for d in params.get_d_max()])
        self.R = np.diag([max(float(e), 1e-3) ** 2 for e in params.get_noise_bound()])
        self.x_hat = np.zeros(self.nx)
        self.P = np.eye(self.nx) * 0.1

    def reset(self, fn0: np.ndarray, ftau0: np.ndarray, z0: np.ndarray) -> None:
        self.x_hat = np.concatenate([fn0, ftau0, z0])
        self.P = np.eye(self.nx) * 0.1

    def check_alarm(self, y_obs: np.ndarray, u_prev: Optional[np.ndarray], u_nom: np.ndarray) -> bool:
        if u_prev is not None:
            self.x_hat = self.A @ self.x_hat + self.B @ u_prev
            self.P = self.A @ self.P @ self.A.T + self.Q
        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ (y_obs - self.C @ self.x_hat)
        self.P = (np.eye(self.nx) - K @ self.C) @ self.P
        # Point-estimate next state check
        x_next_hat = self.A @ self.x_hat + self.B @ u_nom
        return bool(np.any(self.G @ x_next_hat > self.g))


def run_offline_audit(
    params_base: CoupledArrayParams,
    test_trajs: List[TactileTrajectory],
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    """Run all 3 required offline audit metrics on unseen test trajectories."""
    from dataclasses import replace

    N = params_base.N
    fs_ceiling = 8.0
    sat_levels = [
        ("FS_100pct_raw", Fraction(8)),
        ("FS_70pct_sat", Fraction(28, 5)),   # 5.6 N
        ("FS_50pct_sat", Fraction(4)),       # 4.0 N
    ]

    sat_rows: List[Dict[str, object]] = []
    sat_summary: Dict[str, object] = {}
    warning_rows: List[Dict[str, object]] = []
    warning_summary: Dict[str, object] = {}
    coverage_summary: Dict[str, object] = {}

    for label, y_cap_frac in sat_levels:
        y_cap = float(y_cap_frac)
        params = replace(params_base, y_n_max=y_cap_frac)
        shield = CoupledArrayShield(
            params, dual_mode="warmstart_hierarchical", tau_fb_ms=50.0, u_fb=[Fraction(0)] * 3
        )

        total_frames = 0
        sat_frames = 0
        cert_safe_frames = 0
        safe_frames = 0
        corr_frames = 0
        abst_frames = 0
        frac_cert_ok = 0
        frac_cert_tot = 0
        step_times: List[float] = []

        # Coverage counters (computed on raw 100% FS)
        cov_tot_frames = 0
        cov_tot_hit = 0
        cov_taxel_total = 0
        cov_taxel_hit = 0

        # Early warning trackers (computed on 100% FS and 70% FS)
        ct_leads: List[int] = []
        ekf_leads: List[int] = []
        ct_early = ct_late = ct_missed = 0
        ekf_early = ekf_late = ekf_missed = 0

        for tr in test_trajs:
            y_hist: List[List[Fraction]] = []
            u_hist: List[List[Fraction]] = []
            ekf = OfflineEKFMonitor(params)
            ekf.reset(tr.fn_true[0], tr.ftau_true[0], tr.z_true[0])

            t_warn_ct: Optional[int] = None
            t_warn_ekf: Optional[int] = None

            for t in range(tr.n_steps):
                # Apply artificial FS truncation to normal channels
                y_np = tr.y_raw[t].copy()
                y_n_clipped = np.clip(y_np[:N], 0.0, y_cap)
                if np.any(y_n_clipped >= y_cap - 1e-12):
                    sat_frames += 1
                y_np[:N] = y_n_clipped
                y_frac = [Fraction(float(v)).limit_denominator(10**5) for v in y_np]
                u_frac = [Fraction(float(v)).limit_denominator(10**6) for v in tr.u_cmd[t]]

                y_hist.append(y_frac)
                W_eff = min(3, len(y_hist))
                y_win = list(reversed(y_hist[-W_eff:]))
                u_prev_win = list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else []

                dec = shield.evaluate(y_window=y_win, u_nom=u_frac, u_prev_window=u_prev_win)
                step_times.append(dec.total_time_ms)
                total_frames += 1

                if dec.reliability_tag == "CERTIFIED_SAFE":
                    cert_safe_frames += 1
                    frac_cert_tot += 1
                    if dec.safe_cert_report and dec.safe_cert_report.passed:
                        frac_cert_ok += 1
                if dec.status == "SAFE":
                    safe_frames += 1
                elif dec.status == "CORRECTED":
                    corr_frames += 1
                else:
                    abst_frames += 1

                # (a) Physical envelope empirical coverage on 100% FS
                if label == "FS_100pct_raw":
                    poly = build_array_polytope(params, y_win, u_prev_win)
                    ws = _WarmStartHighsSolver(poly)
                    r_max = ws.solve_support_dual([(i, Fraction(1)) for i in range(N)])
                    r_min = ws.solve_support_dual([(i, Fraction(-1)) for i in range(N)])
                    if r_max is not None and r_min is not None:
                        p_hi = float(r_max[1])
                        p_lo = -float(r_min[1])
                        fn_true_tot = float(np.sum(tr.fn_true[t]))
                        cov_tot_frames += 1
                        if p_lo - 1e-9 <= fn_true_tot <= p_hi + 1e-9:
                            cov_tot_hit += 1
                        for i in range(N):
                            ri_min = ws.solve_support_dual([(i, Fraction(-1))])
                            ri_max = ws.solve_support_dual([(i, Fraction(1))])
                            if ri_min is not None and ri_max is not None:
                                cov_taxel_total += 1
                                if -float(ri_min[1]) - 1e-9 <= float(tr.fn_true[t, i]) <= float(ri_max[1]) + 1e-9:
                                    cov_taxel_hit += 1

                # (c) Early-warning detection (start monitoring after W>=2 warmup, t >= 2)
                if t >= 2:
                    if t_warn_ct is None and dec.status in ("CORRECTED", "ABSTAIN"):
                        t_warn_ct = t
                    u_prev_np = tr.u_cmd[t - 1] if t > 0 else None
                    ekf_alarm = ekf.check_alarm(y_np, u_prev_np, tr.u_cmd[t])
                    if t_warn_ekf is None and ekf_alarm:
                        t_warn_ekf = t
                else:
                    u_prev_np = tr.u_cmd[t - 1] if t > 0 else None
                    ekf.check_alarm(y_np, u_prev_np, tr.u_cmd[t])

                u_hist.append(u_frac)

            # Record per-trajectory early warning metrics for 100% FS and 70% FS
            if label in ("FS_100pct_raw", "FS_70pct_sat") and tr.event_first_step > 0:
                ev_t = tr.event_first_step
                ct_lead = (ev_t - t_warn_ct) if t_warn_ct is not None else None
                ekf_lead = (ev_t - t_warn_ekf) if t_warn_ekf is not None else None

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
                    "sat_level": label,
                    "traj_id": tr.traj_id,
                    "object": tr.object_name,
                    "event_type": tr.event_type,
                    "event_first_step": ev_t,
                    "ct_warn_step": t_warn_ct,
                    "ct_lead_frames": ct_lead,
                    "ct_lead_ms": round(ct_lead * tr.dt_ms, 1) if ct_lead is not None else None,
                    "ekf_warn_step": t_warn_ekf,
                    "ekf_lead_frames": ekf_lead,
                    "ekf_lead_ms": round(ekf_lead * tr.dt_ms, 1) if ekf_lead is not None else None,
                }
                warning_rows.append(wrow)
                verif_logs.append(json.dumps({"exp": "run07_early_warning", **wrow}))

        st_sorted = sorted(step_times)
        p95_idx = min(len(st_sorted) - 1, int(math.ceil(0.95 * len(st_sorted))) - 1)
        srow = {
            "sat_level": label,
            "y_n_cap_N": y_cap,
            "total_frames": total_frames,
            "saturated_frame_rate": round(sat_frames / total_frames, 4),
            "safe_rate": round(safe_frames / total_frames, 4),
            "corrected_rate": round(corr_frames / total_frames, 4),
            "abstain_fallback_rate": round(abst_frames / total_frames, 4),
            "certified_safe_rate": round(cert_safe_frames / total_frames, 4),
            "fraction_cert_pass_rate": round(frac_cert_ok / frac_cert_tot, 4) if frac_cert_tot else 1.0,
            "false_safe_count": frac_cert_tot - frac_cert_ok,
            "mean_step_ms": round(statistics.mean(step_times), 3),
            "p95_step_ms": round(st_sorted[p95_idx], 3),
        }
        sat_rows.append(srow)
        sat_summary[label] = srow
        verif_logs.append(json.dumps({"exp": "run07_sat_ablation", **srow}))

        if label == "FS_100pct_raw":
            coverage_summary = {
                "unseen_test_frames": cov_tot_frames,
                "total_normal_force_coverage_rate": round(cov_tot_hit / cov_tot_frames, 4) if cov_tot_frames else 0.0,
                "per_taxel_normal_force_coverage_rate": round(cov_taxel_hit / cov_taxel_total, 4) if cov_taxel_total else 0.0,
                "fraction_cert_pass_rate": srow["fraction_cert_pass_rate"],
                "false_safe_count": srow["false_safe_count"],
            }

        if label in ("FS_100pct_raw", "FS_70pct_sat"):
            n_ev = len(test_trajs)
            warning_summary[label] = {
                "trajectories": n_ev,
                "ct_shield": {
                    "early_warning_rate": round(ct_early / n_ev, 4),
                    "late_warning_rate": round(ct_late / n_ev, 4),
                    "missed_detection_rate": round(ct_missed / n_ev, 4),
                    "mean_lead_frames": round(statistics.mean(ct_leads), 2) if ct_leads else None,
                    "mean_lead_ms": round(statistics.mean(ct_leads) * 20.0, 1) if ct_leads else None,
                },
                "ekf_cbf": {
                    "early_warning_rate": round(ekf_early / n_ev, 4),
                    "late_warning_rate": round(ekf_late / n_ev, 4),
                    "missed_detection_rate": round(ekf_missed / n_ev, 4),
                    "mean_lead_frames": round(statistics.mean(ekf_leads), 2) if ekf_leads else None,
                    "mean_lead_ms": round(statistics.mean(ekf_leads) * 20.0, 1) if ekf_leads else None,
                },
            }

    return {
        "envelope_coverage": coverage_summary,
        "saturation_ablation": sat_summary,
        "early_warning_lead_time": warning_summary,
    }, sat_rows, warning_rows


def collect_project_evidence_ledger() -> Dict[str, object]:
    """Read receipt.json from Run 01 through Run 06 to build a verified project ledger."""
    run_dirs = [
        "run01_minimal_probe",
        "run02_stiffness_and_window",
        "run03_active_microprobe",
        "run04_runtime_state_machine",
        "run05_highdim_coupled_3d",
        "run06_realtime_and_nonlinear_audit",
    ]
    ledger: Dict[str, object] = {}
    for rd in run_dirs:
        rp = ROOT / "runs" / rd / "receipt.json"
        if rp.exists():
            data = json.loads(rp.read_text(encoding="utf-8"))
            ledger[rd] = {
                "status": data.get("status"),
                "receipt_sha256": sha256_file(rp),
            }
        else:
            ledger[rd] = {"status": "MISSING"}
    return ledger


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

    print(">>> Step 1: Running Full Legacy Regression Suite (Run 01-06 Permanent Baseline)...")
    legacy_summary = run_legacy_9_regressions()
    if not legacy_summary["all_passed"]:
        raise RuntimeError("Legacy 9 regression tests FAILED!")

    print(">>> Step 2: Generating Published-Spec XELA uSkin Offline Dataset (Strict Calib/Test Split)...")
    calib_trajs, test_trajs = generate_uskin_offline_dataset(DATA_DIR, N=8, f_max_limit=34.0)

    print(">>> Step 3: Fitting Physical Kernel & Uncertainty Envelopes on Calibration Split ONLY...")
    params_cal, cal_summary = calibrate_from_calibration_split(calib_trajs, N=8)

    print(">>> Step 4: Running 3-Metric Offline Audit on Unseen Test Trajectories...")
    audit_summary, sat_rows, warn_rows = run_offline_audit(params_cal, test_trajs, verif_logs)

    # Save artifacts
    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run07_public_dataset_audit",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "data_source_type": "PUBLISHED_SENSOR_CALIBRATION_BENCHMARK",
                "local_raw_hardware_dataset_found": False,
                "literature_reference": [
                    "Tomo et al., Sensors (2016) — XELA uSkin 3-axis magnetic tactile skin",
                    "Tomo et al., IEEE RAL (2018) — Silicone structure, ~10% hysteresis, ~54 dB SNR, elastomer coupling",
                ],
                "red_team_scope_disclaimer": (
                    "Offline replay audits ONLY empirical physical envelope coverage, artificial "
                    "saturation handling/abstention, and early-warning lead time. It does NOT "
                    "constitute a claim of closed-loop physical hardware safety."
                ),
                "strict_split_policy": "Calibration (Obj A/B/C, 6 trajs) strictly separated from unseen Test (Obj D/E/F/G, 8 trajs).",
                "stdlib_isolated_core_modules": iso_ok,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cal_path = OUT_DIR / "calibration_summary.json"
    cal_path.write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")

    csv_sat = OUT_DIR / "audit_saturation_ablation.csv"
    csv_warn = OUT_DIR / "audit_early_warning.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(csv_sat, sat_rows)
    _write_csv(csv_warn, warn_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    project_ledger = collect_project_evidence_ledger()
    receipt = {
        "run_id": "run07_public_dataset_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "data_source_type": "PUBLISHED_SENSOR_CALIBRATION_BENCHMARK",
        "local_raw_hardware_dataset_found": False,
        "stdlib_isolated_core_modules": iso_ok,
        "legacy_9_regressions": legacy_summary,
        "calibration_summary_calib_only": cal_summary,
        "offline_audit_metrics": audit_summary,
        "project_evidence_ledger_run01_to_run06": project_ledger,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "calibration_summary.json": sha256_file(cal_path),
            "audit_saturation_ablation.csv": sha256_file(csv_sat),
            "audit_early_warning.csv": sha256_file(csv_warn),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "calibration_trajectories.csv": sha256_file(DATA_DIR / "calibration_trajectories.csv"),
            "test_trajectories.csv": sha256_file(DATA_DIR / "test_trajectories.csv"),
            "uskin_benchmark_data.py": sha256_file(ROOT / "src/sim/uskin_benchmark_data.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 07 SUMMARY ===")
    print("Legacy 9 Regressions:", json.dumps(legacy_summary))
    print("Calibration Summary (Calib Split Only):", json.dumps(cal_summary, indent=2))
    print("\n(a) Empirical Envelope Coverage:", json.dumps(audit_summary["envelope_coverage"], indent=2))
    print("\n(b) Saturation Truncation Ablation:", json.dumps(audit_summary["saturation_ablation"], indent=2))
    print("\n(c) Early Warning Lead Time (CT-Shield vs EKF-CBF):", json.dumps(audit_summary["early_warning_lead_time"], indent=2))
    print("\nProject Evidence Ledger (Run 01-06):", json.dumps(project_ledger, indent=2))


if __name__ == "__main__":
    main()
