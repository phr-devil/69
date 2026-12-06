"""Run 05: High-dimensional 4N coupled array, 3D pure-Fraction friction cone (M=8/16),
Theorem 5' timeout gate (tau_fb=50ms), and N in {2, 4, 8, 16} real-time scaling benchmark.

Outputs under runs/run05_highdim_coupled_3d/:
  - frozen_config.json
  - bench_A_theorem6_coupling.csv
  - bench_B_3d_friction_cone.csv
  - scaling_latency_N2_to_N16.csv
  - verification_log.jsonl
  - receipt.json (with SHA-256 checksums for all artifacts)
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
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.array_shield import (
    CoupledArrayShield,
    build_array_polytope,
    check_polytope_infeasibility_farkas,
)
from src.cbf.friction_cone import build_rational_friction_polygon, verify_inner_cone_soundness
from src.models.coupled_array import (
    CoupledArrayModel,
    CoupledArrayParams,
    compute_theorem6_width_bound,
    make_shear_crosstalk,
    make_tridiagonal_coupling,
)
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
        "bad = [m for m in ('numpy', 'scipy', 'cvxpy') if m in sys.modules]; "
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
# Benchmark A: High-Dim Coupling & Theorem 6 (6.1) + (6.2) Verification
# ---------------------------------------------------------------------------
def run_benchmark_A_theorem6(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Verify Theorem 6 eq. (6.2) width upper bound and eq. (6.1) Farkas dual
    infeasibility across N in {4, 8, 16}, varying kappa_inf(K) and K_cross."""
    rows: List[Dict[str, object]] = []
    width_checks = 0
    width_passed = 0
    farkas_checks = 0
    farkas_passed = 0

    configs = [
        (Fraction(0), Fraction(0)),
        (Fraction(3, 20), Fraction(1, 10)),
        (Fraction(3, 10), Fraction(1, 5)),
        (Fraction(2, 5), Fraction(1, 4)),
    ]

    for N in (4, 8, 16):
        for off_diag, cross_gain in configs:
            K = make_tridiagonal_coupling(N, off_diag)
            K_cross = make_shear_crosstalk(N, cross_gain)
            params = CoupledArrayParams(
                N=N,
                K_coupling=K,
                K_cross=K_cross,
                c_z=Fraction(1, 5),
                z_prior_lo=Fraction(1),
                z_prior_hi=Fraction(2),  # Delta_z = 1.0 N
            )
            model = CoupledArrayModel(params)
            # Construct a clean unsaturated state inside prior box
            x0 = (
                [Fraction(3)] * N
                + [Fraction(1, 2), Fraction(-1, 4)] * N
                + [Fraction(3, 2)] * N
            )
            y0, flags0 = model.observe(x0)
            assert all(f == "NORMAL" for f in flags0), f"Unexpected saturation in Bench A N={N}"

            poly = build_array_polytope(params, [y0])

            # 1. Exact LP computation of empirical compatible-set total width & per-taxel width sum
            c_tot = np.zeros(poly.n_xi)
            c_tot[:N] = 1.0
            res_min = linprog(c_tot, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
            res_max = linprog(-c_tot, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
            assert res_min.success and res_max.success
            emp_total_width = float(-res_max.fun - res_min.fun)

            # Also compute sum of individual taxel widths
            sum_taxel_width = 0.0
            for i in range(N):
                ci = np.zeros(poly.n_xi)
                ci[i] = 1.0
                r_lo = linprog(ci, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
                r_hi = linprog(-ci, A_ub=poly.H_csc, b_ub=poly.b_np, bounds=(None, None), method="highs")
                sum_taxel_width += float(-r_hi.fun - r_lo.fun)

            # Analytical Theorem 6 eq. (6.2) bound:
            # Delta_tau = 2 * delta_tau (from direct unsaturated tangential obs), Delta_z = z_hi - z_lo
            delta_tau_w = Fraction(2) * params.delta_tau
            delta_z_w = params.z_prior_hi - params.z_prior_lo
            t6 = compute_theorem6_width_bound(params, delta_tau_w, delta_z_w)
            bound_val = t6["total_width_bound_float"]

            width_ok = (emp_total_width <= bound_val + 1e-9) and (sum_taxel_width <= bound_val + 1e-9)
            width_checks += 1
            if width_ok:
                width_passed += 1

            # 2. Theorem 6 eq. (6.1) Farkas dual infeasibility test:
            #    (a) Feasible y0 must report feasible=True
            feas_ok, _ = check_polytope_infeasibility_farkas(poly)
            #    (b) Construct contradictory observation y_bad (beyond physical prior max)
            #        => LP infeasible AND exact pure-Fraction Farkas certificate MUST PASS!
            y_bad = list(y0)
            y_bad[0] = Fraction(89, 10)  # 8.9 N unsaturated reading
            # Force contradiction by coupling with a conflicting second step (u=0, huge jump)
            y_bad2 = list(y0)
            y_bad2[0] = Fraction(1, 2)   # 0.5 N impossible jump with u=0, d_max=0!
            poly_infeas = build_array_polytope(
                params, [y_bad, y_bad2], u_prev_window=[[Fraction(0), Fraction(0), Fraction(0)]]
            )
            infeas_flag, farkas_rep = check_polytope_infeasibility_farkas(poly_infeas)
            farkas_ok = feas_ok and (not infeas_flag) and (farkas_rep is not None) and farkas_rep.passed
            farkas_checks += 1
            if farkas_ok:
                farkas_passed += 1

            row = {
                "N": N,
                "off_diag": float(off_diag),
                "cross_gain": float(cross_gain),
                "kappa_inf": round(t6["kappa_inf_float"], 4),
                "K_inv_inf": round(t6["K_inv_norm_inf_float"], 4),
                "K_inv_Kcross_inf": round(t6["K_inv_K_cross_norm_inf_float"], 4),
                "emp_total_width": round(emp_total_width, 4),
                "emp_sum_taxel_width": round(sum_taxel_width, 4),
                "theorem6_bound_6_2": round(bound_val, 4),
                "width_bound_holds": width_ok,
                "farkas_6_1_consistent": farkas_ok,
                "farkas_dual_obj": round(float(farkas_rep.dual_obj), 6) if farkas_rep else None,
            }
            rows.append(row)
            verif_logs.append(json.dumps({"exp": "bench_A_theorem6", **row}))

    summary = {
        "total_cases": width_checks,
        "width_bound_6_2_pass_rate": round(width_passed / width_checks, 4),
        "farkas_dual_6_1_consistency_rate": round(farkas_passed / farkas_checks, 4),
        "all_passed": (width_passed == width_checks) and (farkas_passed == farkas_checks),
    }
    return summary, rows


# ---------------------------------------------------------------------------
# Benchmark B: 3D Friction Cone Pure-Fraction Inner Polygon (M=8 vs M=16)
# ---------------------------------------------------------------------------
def run_benchmark_B_3d_cone(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Verify Proposition 1: 0% False-Safe under 360-degree rotating 3D tangential load,
    and measure conservatism loss vs theoretical 1 - cos(pi/M) (7.61% vs 1.92%)."""
    mu_min = Fraction(1, 2)
    p_n = Fraction(4)
    r_exact = mu_min * p_n  # exact cone radius = 2.0 N

    rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}

    for M in (8, 16):
        poly = build_rational_friction_polygon(M)
        sound_ok, sound_msg = verify_inner_cone_soundness(poly)
        assert sound_ok, sound_msg

        false_safe_count = 0
        tested_points = 0
        min_admissible_ratio = 1.0
        max_admissible_ratio = 0.0

        # Sweep 360 angles around the 3D friction cone
        for deg in range(360):
            theta = math.radians(deg)
            ux = Fraction(math.cos(theta)).limit_denominator(10**6)
            uy = Fraction(math.sin(theta)).limit_denominator(10**6)
            # Exact max scaling factor s along ray (ux, uy) inside polygon:
            # s * (a_j ux + b_j uy) <= c_M * r_exact  =>  s_max = min_{dot > 0} (c_M * r_exact / dot)
            s_max = None
            for a_j, b_j in poly.normals:
                dot = a_j * ux + b_j * uy
                if dot > 0:
                    cand = (poly.c_M * r_exact) / dot
                    if s_max is None or cand < s_max:
                        s_max = cand
            assert s_max is not None
            # Boundary point inside polygon
            ftx_in = s_max * ux
            fty_in = s_max * uy
            # Check both exact membership in polygon and exact 3D Euclidean cone
            in_poly = poly.check_point_in_polygon(ftx_in, fty_in, p_n, mu_min)
            in_cone = poly.check_point_in_exact_cone(ftx_in, fty_in, p_n, mu_min)
            tested_points += 1
            if in_poly and not in_cone:
                false_safe_count += 1

            # Also test point strictly outside true cone (r = 1.001 * r_exact) -> MUST NOT be in polygon
            r_out = Fraction(1001, 1000) * r_exact
            norm_u = math.hypot(float(ux), float(uy))
            ftx_out = Fraction(float(r_out) * float(ux) / norm_u).limit_denominator(10**6)
            fty_out = Fraction(float(r_out) * float(uy) / norm_u).limit_denominator(10**6)
            tested_points += 1
            if poly.check_point_in_polygon(ftx_out, fty_out, p_n, mu_min) and not poly.check_point_in_exact_cone(ftx_out, fty_out, p_n, mu_min):
                false_safe_count += 1

            actual_r = math.hypot(float(ftx_in), float(fty_in))
            ratio = actual_r / float(r_exact)
            min_admissible_ratio = min(min_admissible_ratio, ratio)
            max_admissible_ratio = max(max_admissible_ratio, ratio)

        empirical_loss_pct = (1.0 - min_admissible_ratio) * 100.0
        theoretical_loss_pct = poly.theoretical_loss * 100.0
        row = {
            "M": M,
            "c_M_exact": f"{poly.c_M.numerator}/{poly.c_M.denominator}",
            "c_M_float": float(poly.c_M),
            "soundness_proof_passed": sound_ok,
            "tested_points": tested_points,
            "false_safe_count": false_safe_count,
            "empirical_conservatism_loss_pct": round(empirical_loss_pct, 4),
            "theoretical_loss_pct": round(theoretical_loss_pct, 4),
            "loss_gap_pct": round(abs(empirical_loss_pct - theoretical_loss_pct), 4),
            "max_normal_denominator": max(max(a.denominator, b.denominator) for a, b in poly.normals),
        }
        rows.append(row)
        summaries[f"M{M}"] = row
        verif_logs.append(json.dumps({"exp": "bench_B_3d_cone", **row}))

    return summaries, rows


# ---------------------------------------------------------------------------
# Benchmark C: N in {2, 4, 8, 16} Real-Time Scaling (W=3, M=8/16, tau_fb=50ms)
# ---------------------------------------------------------------------------
def run_benchmark_C_scaling(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Benchmark LP/QP solve time, pure-Fraction verification time, total time (mean & P95),
    and timeout trigger rate (tau_fb = 50ms) across N in {2, 4, 8, 16}, M in {8, 16},
    comparing baseline ``full_lp`` vs lightweight ``box_shared_dual`` acceleration."""
    rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}
    tau_fb_ms = 50.0
    n_trials = 6  # 3 safe + 3 boundary-intercepted trials per (N, M, dual_mode)

    for dual_mode in ("full_lp", "box_shared_dual"):
        summaries[dual_mode] = {}
        for M in (8, 16):
            summaries[dual_mode][f"M{M}"] = {}
            for N in (2, 4, 8, 16):
                K = make_tridiagonal_coupling(N, Fraction(1, 5))
                K_cross = make_shear_crosstalk(N, Fraction(1, 10))
                params = CoupledArrayParams(
                    N=N,
                    K_coupling=K,
                    K_cross=K_cross,
                    c_z=Fraction(1, 5),
                    cone_M=M,
                )
                model = CoupledArrayModel(params)
                shield = CoupledArrayShield(params, dual_mode=dual_mode, tau_fb_ms=tau_fb_ms)

                # Build a clean 3-step (W=3) history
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

                # 6 probe nominal commands (3 nominal safe + 3 aggressive slip/force boundary)
                u_noms = [
                    [Fraction(1, 2000), Fraction(1, 20), Fraction(1, 20)],
                    [Fraction(0), Fraction(-1, 20), Fraction(1, 20)],
                    [Fraction(-1, 2000), Fraction(0), Fraction(0)],
                    [Fraction(0), Fraction(3, 2), Fraction(1, 2)],     # triggers friction cone correction
                    [Fraction(1, 100), Fraction(1, 2), Fraction(-1)],  # triggers total force + cone correction
                    [Fraction(0), Fraction(-3, 2), Fraction(-3, 2)],   # triggers 3D diagonal cone correction
                ]

                lp_times: List[float] = []
                qp_times: List[float] = []
                ver_times: List[float] = []
                tot_times: List[float] = []
                timeouts = 0
                cert_ok = 0
                cert_total = 0
                safe_cnt = 0
                corr_cnt = 0
                abst_cnt = 0
                n_lp = 0
                n_rows = 0
                n_xi = 0

                for trial_idx, u_nom in enumerate(u_noms):
                    dec = shield.evaluate(y_window=y_win, u_nom=u_nom, u_prev_window=u_prev_win)
                    lp_times.append(dec.lp_solve_time_ms)
                    qp_times.append(dec.qp_solve_time_ms)
                    ver_times.append(dec.verify_time_ms)
                    tot_times.append(dec.total_time_ms)
                    n_lp = dec.n_lp_solved
                    n_rows = dec.n_poly_rows
                    n_xi = dec.n_xi

                    if dec.timeout_triggered:
                        timeouts += 1
                    if dec.status == "SAFE":
                        safe_cnt += 1
                    elif dec.status == "CORRECTED":
                        corr_cnt += 1
                    else:
                        abst_cnt += 1

                    if dec.reliability_tag == "CERTIFIED_SAFE":
                        cert_total += 1
                        if dec.safe_cert_report and dec.safe_cert_report.passed:
                            cert_ok += 1

                    rows.append(
                        {
                            "dual_mode": dual_mode,
                            "N": N,
                            "state_dim_4N": 4 * N,
                            "W": 3,
                            "M": M,
                            "trial": trial_idx,
                            "status": dec.status,
                            "reliability_tag": dec.reliability_tag,
                            "timeout_triggered": dec.timeout_triggered,
                            "n_lp_solved": dec.n_lp_solved,
                            "n_poly_rows": dec.n_poly_rows,
                            "n_xi": dec.n_xi,
                            "lp_solve_ms": round(dec.lp_solve_time_ms, 3),
                            "qp_solve_ms": round(dec.qp_solve_time_ms, 3),
                            "verify_ms": round(dec.verify_time_ms, 3),
                            "total_ms": round(dec.total_time_ms, 3),
                            "intervention_l2": round(dec.intervention_l2, 4),
                            "safe_cert_passed": (
                                dec.safe_cert_report.passed if dec.safe_cert_report else None
                            ),
                        }
                    )

                tot_sorted = sorted(tot_times)
                p95_idx = min(len(tot_sorted) - 1, int(math.ceil(0.95 * len(tot_sorted))) - 1)
                cell = {
                    "N": N,
                    "state_dim_4N": 4 * N,
                    "n_xi": n_xi,
                    "n_poly_rows": n_rows,
                    "n_lp_solved": n_lp,
                    "mean_lp_ms": round(statistics.mean(lp_times), 3),
                    "mean_qp_ms": round(statistics.mean(qp_times), 3),
                    "mean_verify_ms": round(statistics.mean(ver_times), 3),
                    "mean_total_ms": round(statistics.mean(tot_times), 3),
                    "p95_total_ms": round(tot_sorted[p95_idx], 3),
                    "timeout_rate_50ms": round(timeouts / n_trials, 4),
                    "counts": {"SAFE": safe_cnt, "CORRECTED": corr_cnt, "ABSTAIN": abst_cnt},
                    "fraction_cert_pass_rate": round(cert_ok / cert_total, 4) if cert_total else 1.0,
                    "false_safe_count": cert_total - cert_ok,
                }
                summaries[dual_mode][f"M{M}"][f"N{N}"] = cell
                verif_logs.append(json.dumps({"exp": "bench_C_scaling", "dual_mode": dual_mode, "M": M, **cell}))

    return summaries, rows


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

    print(">>> Step 1: Running Legacy 9 Regression Tests (Run 01-04 Permanent Baseline)...")
    legacy_summary = run_legacy_9_regressions()
    if not legacy_summary["all_passed"]:
        raise RuntimeError("Legacy 9 regression tests FAILED!")

    print(">>> Step 2: Running Benchmark A (High-Dim Coupling & Theorem 6 Verification)...")
    bench_a_summary, bench_a_rows = run_benchmark_A_theorem6(verif_logs)

    print(">>> Step 3: Running Benchmark B (3D Friction Cone M=8 vs M=16 Pure-Fraction)...")
    bench_b_summary, bench_b_rows = run_benchmark_B_3d_cone(verif_logs)

    print(">>> Step 4: Running Benchmark C (N in {2,4,8,16}, W=3, M=8/16 Real-Time Scaling)...")
    bench_c_summary, bench_c_rows = run_benchmark_C_scaling(verif_logs)

    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run05_highdim_coupled_3d",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "stdlib_isolated_core_modules": iso_ok,
                "tau_fb_ms": 50.0,
                "N_grid": [2, 4, 8, 16],
                "W": 3,
                "M_grid": [8, 16],
                "dual_modes": ["full_lp", "box_shared_dual"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_a = OUT_DIR / "bench_A_theorem6_coupling.csv"
    csv_b = OUT_DIR / "bench_B_3d_friction_cone.csv"
    csv_c = OUT_DIR / "scaling_latency_N2_to_N16.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(csv_a, bench_a_rows)
    _write_csv(csv_b, bench_b_rows)
    _write_csv(csv_c, bench_c_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run05_highdim_coupled_3d",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "stdlib_isolated_core_modules": iso_ok,
        "legacy_9_regressions": legacy_summary,
        "bench_A_theorem6_coupling": bench_a_summary,
        "bench_B_3d_friction_cone": bench_b_summary,
        "bench_C_scaling_N2_to_N16": bench_c_summary,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "bench_A_theorem6_coupling.csv": sha256_file(csv_a),
            "bench_B_3d_friction_cone.csv": sha256_file(csv_b),
            "scaling_latency_N2_to_N16.csv": sha256_file(csv_c),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "friction_cone.py": sha256_file(ROOT / "src/cbf/friction_cone.py"),
            "coupled_array.py": sha256_file(ROOT / "src/models/coupled_array.py"),
            "array_shield.py": sha256_file(ROOT / "src/cbf/array_shield.py"),
            "exact_cert.py": sha256_file(ROOT / "src/verifier/exact_cert.py"),
            "shield_proto.py": sha256_file(ROOT / "src/cbf/shield_proto.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 05 SUMMARY ===")
    print("Legacy 9 Regressions:", json.dumps(legacy_summary))
    print("Bench A (Theorem 6):", json.dumps(bench_a_summary))
    print("Bench B (3D Cone M=8 vs M=16):", json.dumps(bench_b_summary, indent=2))
    print("\nBench C (Real-Time Scaling W=3, tau_fb=50ms):")
    for dm in ("full_lp", "box_shared_dual"):
        print(f"  -- Dual Mode: {dm} --")
        for M in (8, 16):
            for N in (2, 4, 8, 16):
                c = bench_c_summary[dm][f"M{M}"][f"N{N}"]
                print(
                    f"    M={M:2d} N={N:2d} (4N={4*N:2d}, xi={c['n_xi']:3d}, LPs={c['n_lp_solved']:3d}): "
                    f"LP={c['mean_lp_ms']:6.2f}ms  QP={c['mean_qp_ms']:5.2f}ms  "
                    f"Ver={c['mean_verify_ms']:6.2f}ms  Tot={c['mean_total_ms']:6.2f}ms "
                    f"(P95={c['p95_total_ms']:6.2f}ms)  TO={c['timeout_rate_50ms']*100:5.1f}%  "
                    f"Cert={c['fraction_cert_pass_rate']*100:.0f}%"
                )


if __name__ == "__main__":
    main()
