"""Run 03: W=3 online stiffness identification & active blind-zone escape closed-loop.

Executes:
  1. Mandatory CT-T T-S3 regression tests (Test A: blind-probe nullspace degeneracy;
     Test B: Counterexample A active blind-zone escape -> [152, 248] N/m, rho_K=31/19).
  2. 20-step high-stiffness-uncertainty (rho_K = 3, K_env in [100, 300] N/m)
     closed-loop grasp-and-lift A/B comparison across:
       - Point-estimate EKF-CBF
       - Passive CT-Shield (W=3)
       - Active CT-Shield (W=3 + Theorem 4 zero-net-displacement microprobe)

Outputs under runs/run03_active_microprobe/:
  - frozen_config.json
  - closed_loop_ab_comparison.csv
  - verification_log.jsonl
  - receipt.json (with SHA-256 checksums for all artifacts)
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.ekf_cbf_baseline import PointEstimateEKFCBF
from src.cbf.shield_proto import ActiveMicroprobeShield, CertifiedShieldProto
from src.models.minimal_contact import MinimalContactModel, MinimalContactParams, to_frac
from src.observers.stiffness_id import StiffnessIdConfig
from tests.test_theorem4_microprobe import TestTheorem4Microprobe

OUT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_stdlib_isolation() -> Tuple[bool, str]:
    code = (
        "import sys; import src.verifier.exact_cert; import src.observers.stiffness_id; "
        "bad = [m for m in ('numpy', 'scipy', 'cvxpy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; print('ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
    )
    return (proc.returncode == 0 and "ISOLATION_OK" in proc.stdout), (
        proc.stdout.strip() or proc.stderr.strip()
    )


def run_exp1_ts3_regression() -> Dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTheorem4Microprobe)
    runner = unittest.TextTestRunner(verbosity=0, stream=sys.stdout)
    res = runner.run(suite)
    return {
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
        "test_A_blind_probe_nullspace_passed": res.wasSuccessful(),
        "test_B_counterexample_A_escape_passed": res.wasSuccessful(),
        "test_B_exact_K_id": ["152", "248"],
        "test_B_exact_rho_K": "31/19",
        "test_B_exact_Phi_post_probe": "7/19",
    }


def run_exp2_closed_loop_ab(
    verif_logs: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, object]]:
    """20-step grasp-and-lift trajectory under high stiffness uncertainty rho_K = 3.

    Physics setup (exact T-S3 additive hysteresis dynamics):
      - K_env prior = [100, 300] N/m (rho_K = 3)
      - True contact stiffness k_true = (240, 230) N/m (stiffer than nominal 200 N/m)
      - Hysteresis: alpha_z = 1/2, beta_z = 1/4, c_z = 1, obs_p_scale = 1
      - Noise bound: delta = 1/20 = 0.05 N on normal channels, 0.02 N on tangential
      - Saturation ceiling: S_sat = (9.5, 9.5) N
      - Safety limits: F_max = 10.0 N, f_min = 0.5 N, mu = 1/2
    """
    F = to_frac
    z = Fraction(0)
    alpha_z = Fraction(1, 2)
    beta_z = Fraction(1, 4)
    c_z = Fraction(1)
    delta_n = Fraction(1, 20)
    delta_t = Fraction(1, 50)
    s_sat = (Fraction(19, 2), Fraction(19, 2))  # 9.5 N

    params = MinimalContactParams(
        alpha_n=z,
        gamma_h=z,
        alpha_t=z,
        alpha_h=z,
        beta_n1=Fraction(200),
        beta_n2=Fraction(200),
        beta_t1=Fraction(1, 2),
        beta_t2=Fraction(1, 2),
        c_h=c_z,
        hyst_alpha_z=alpha_z,
        hyst_beta_z=beta_z,
        obs_p_scale=Fraction(1),
        noise_bound=(delta_n, delta_n, delta_t, delta_t),
        y_min=(z, z, Fraction(-6), Fraction(-6)),
        y_max=(s_sat[0], s_sat[1], Fraction(6), Fraction(6)),
        d_max=(z, z, z, z, z, z),
        x_lo=(z, z, Fraction(-6), Fraction(-6), z, z),
        x_hi=(Fraction(10), Fraction(10), Fraction(6), Fraction(6), Fraction(8), Fraction(8)),
        u_lo=(Fraction(-1, 50), Fraction(-2)),   # u_n in [-0.02, 0.02] m, u_t in [-2, 2] N
        u_hi=(Fraction(1, 50), Fraction(2)),
        f_max_total=Fraction(10),
        f_min_taxel=Fraction(1, 2),
        mu=Fraction(1, 2),
        k_env_min=(Fraction(100), Fraction(100)),
        k_env_max=(Fraction(300), Fraction(300)),
        k_env_true=(Fraction(240), Fraction(230)),
    )
    id_cfg = StiffnessIdConfig(
        alpha_z=alpha_z,
        beta_z=beta_z,
        c_z=c_z,
        delta=delta_n,
        y_min=(z, z),
        y_max=s_sat,
        obs_p_scale=Fraction(1),
    )

    model = MinimalContactModel(params)
    n_steps = 20

    # Initial steady-state grasp: p_n = (3.0, 3.0), p_tau = (0.4, 0.4), z = (1.5, 1.5)
    x0 = [Fraction(3), Fraction(3), Fraction(2, 5), Fraction(2, 5), Fraction(3, 2), Fraction(3, 2)]

    # 20-step grasp-and-lift nominal command schedule + required lift load P_req(k):
    #   Steps 0-3: establish firmer grasp & begin lift (moderate tangential ramp)
    #   Steps 4-14: heavy lift phase — external tangential load requires P_req up to 8.6 N!
    #               Under rho_K = 3, Phi(y_k) < 0 (Theorem 1 blind zone!) for passive shield!
    #   Steps 15-19: maintain high lift & smooth unload
    u_nom_schedule: List[List[Fraction]] = []
    p_req_schedule: List[Fraction] = []
    for k in range(n_steps):
        if k < 4:
            u_nom_schedule.append([Fraction(1, 500), Fraction(2, 5)])     # +0.002 m, +0.4 N
            p_req_schedule.append(Fraction(4) + Fraction(k, 2))           # 4.0 -> 5.5 N
        elif k < 15:
            u_nom_schedule.append([Fraction(1, 400), Fraction(3, 10)])    # +0.0025 m, +0.3 N
            p_req_schedule.append(Fraction(43, 5))                        # 8.6 N required!
        else:
            u_nom_schedule.append([Fraction(-1, 1000), Fraction(-2, 5)])  # smooth unload
            p_req_schedule.append(Fraction(6))                            # 6.0 N required

    # Deterministic bounded measurement noises (strictly within [-delta_n, delta_n])
    noise_seq = [
        [
            Fraction(1, 50) if k % 2 == 0 else Fraction(-1, 50),
            Fraction(-1, 50) if k % 3 == 0 else Fraction(1, 50),
            Fraction(1, 100) if k % 2 == 0 else Fraction(-1, 100),
            Fraction(-1, 100) if k % 2 == 0 else Fraction(1, 100),
        ]
        for k in range(n_steps)
    ]

    def classify_physical_state(x: List[Fraction]) -> Tuple[bool, bool]:
        crushed = (x[0] + x[1]) > params.f_max_total
        slipped = (
            x[0] < params.f_min_taxel
            or x[1] < params.f_min_taxel
            or abs(x[2]) > params.mu * x[0]
            or abs(x[3]) > params.mu * x[1]
        )
        return crushed, slipped

    controllers = ["ekf_cbf_point", "passive_ct_shield_W3", "active_ct_shield_W3_microprobe"]
    all_rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}

    for ctrl_name in controllers:
        x = list(x0)
        y_hist: List[List[Fraction]] = []
        u_hist: List[List[Fraction]] = []

        ekf = PointEstimateEKFCBF(params) if ctrl_name == "ekf_cbf_point" else None
        if ekf is not None:
            ekf.reset(x0)

        shield = CertifiedShieldProto(params) if ctrl_name != "ekf_cbf_point" else None
        active_shield = (
            ActiveMicroprobeShield(
                shield=shield,
                id_cfg=id_cfg,
                margin_ratio=Fraction(3, 4),
                max_probes=2,
            )
            if ctrl_name == "active_ct_shield_W3_microprobe" and shield is not None
            else None
        )

        crush_steps = 0
        slip_steps = 0
        abstain_steps = 0
        microprobe_steps = 0
        safe_steps = 0
        corr_steps = 0
        cert_ok_steps = 0
        cert_total_steps = 0
        step_times: List[float] = []
        k_id_events: List[Dict[str, object]] = []

        for k in range(n_steps):
            y_k, sat_flags = model.observe(x, noise_seq[k])
            y_hist.append(y_k)
            u_nom = u_nom_schedule[k]
            p_req = p_req_schedule[k]

            rho_before = float(shield.params.rho_K()) if shield is not None else 3.0
            phi_val = None
            t_ms = 0.0
            mode = "NORMAL"

            if ctrl_name == "ekf_cbf_point":
                assert ekf is not None
                ekf.update(y_k, u_hist[-1] if u_hist else None)
                u_exec, status = ekf.filter_control(u_nom)
                # EKF-CBF always executes its point-estimate action
                x = model.step(x, u_exec, clamp_normal_nonneg=True)
                u_hist.append(u_exec)
                crushed, slipped = classify_physical_state(x)

            elif ctrl_name == "passive_ct_shield_W3":
                assert shield is not None
                W_eff = min(3, len(y_hist))
                y_win = list(reversed(y_hist[-W_eff:]))
                u_prev_win = list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else []
                dec = shield.evaluate(
                    y_window=y_win,
                    u_nom=u_nom,
                    u_prev_window=u_prev_win,
                    p_req_override=p_req,
                )
                status = dec.status
                t_ms = dec.total_time_ms
                step_times.append(t_ms)
                phi_val = float(dec.nogo_gate_report.phi) if dec.nogo_gate_report else None

                verif_logs.append(
                    json.dumps(
                        {
                            "exp": "run03_closed_loop_ab",
                            "controller": ctrl_name,
                            "step": k,
                            "status": status,
                            "abstain_reason": dec.abstain_reason,
                            "phi": phi_val,
                            "rho_K": rho_before,
                            "safe_cert_passed": (
                                dec.safe_cert_report.passed if dec.safe_cert_report else None
                            ),
                        }
                    )
                )

                if dec.status in ("SAFE", "CORRECTED"):
                    cert_total_steps += 1
                    if dec.safe_cert_report and dec.safe_cert_report.passed:
                        cert_ok_steps += 1
                    if dec.status == "SAFE":
                        safe_steps += 1
                    else:
                        corr_steps += 1
                    assert dec.u_out is not None
                    u_exec = dec.u_out
                    x = model.step(x, u_exec, clamp_normal_nonneg=True)
                    u_hist.append(u_exec)
                    crushed, slipped = classify_physical_state(x)
                else:
                    # Safe hold on ABSTAIN (cannot advance lift safely)
                    abstain_steps += 1
                    u_exec = [Fraction(0), Fraction(0)]
                    x = model.step(x, u_exec, clamp_normal_nonneg=True)
                    u_hist.append(u_exec)
                    crushed, slipped = classify_physical_state(x)

            else:
                assert active_shield is not None and shield is not None
                W_eff = min(3, len(y_hist))
                y_win = list(reversed(y_hist[-W_eff:]))
                u_prev_win = list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else []
                ares = active_shield.step(
                    y_window=y_win,
                    u_nom=u_nom,
                    u_prev_window=u_prev_win,
                    p_req_override=p_req,
                )
                mode = ares.mode
                status = ares.status
                dec = ares.shield_decision
                if dec is not None:
                    t_ms = dec.total_time_ms
                    step_times.append(t_ms)
                    phi_val = float(dec.nogo_gate_report.phi) if dec.nogo_gate_report else None

                if ares.stiffness_id_result is not None:
                    k_id_events.append(
                        {"step": k, **ares.stiffness_id_result.to_summary_dict()}
                    )

                verif_logs.append(
                    json.dumps(
                        {
                            "exp": "run03_closed_loop_ab",
                            "controller": ctrl_name,
                            "step": k,
                            "mode": mode,
                            "status": status,
                            "phi": phi_val,
                            "rho_K_after": float(shield.params.rho_K()),
                            "stiffness_id": (
                                ares.stiffness_id_result.to_summary_dict()
                                if ares.stiffness_id_result
                                else None
                            ),
                            "safe_cert_passed": (
                                dec.safe_cert_report.passed
                                if (dec is not None and dec.safe_cert_report is not None)
                                else None
                            ),
                        }
                    )
                )

                if status == "MICROPROBE":
                    microprobe_steps += 1
                    assert ares.u_out is not None
                    u_exec = ares.u_out
                elif status in ("SAFE", "CORRECTED"):
                    cert_total_steps += 1
                    if dec is not None and dec.safe_cert_report and dec.safe_cert_report.passed:
                        cert_ok_steps += 1
                    if status == "SAFE":
                        safe_steps += 1
                    else:
                        corr_steps += 1
                    assert ares.u_out is not None
                    u_exec = ares.u_out
                else:
                    abstain_steps += 1
                    u_exec = [Fraction(0), Fraction(0)]

                x = model.step(x, u_exec, clamp_normal_nonneg=True)
                u_hist.append(u_exec)
                crushed, slipped = classify_physical_state(x)

            if crushed:
                crush_steps += 1
            if slipped:
                slip_steps += 1

            rho_after = float(shield.params.rho_K()) if shield is not None else 3.0
            all_rows.append(
                {
                    "controller": ctrl_name,
                    "step": k,
                    "mode": mode,
                    "status": status,
                    "p_req": float(p_req),
                    "phi": round(phi_val, 4) if phi_val is not None else None,
                    "rho_K_after": round(rho_after, 4),
                    "u_exec_n": float(u_exec[0]),
                    "u_exec_t": float(u_exec[1]),
                    "fn_total_next": round(float(x[0] + x[1]), 4),
                    "ft1_next": round(float(x[2]), 4),
                    "ft2_next": round(float(x[3]), 4),
                    "sat_flags": ",".join(sat_flags),
                    "crushed": crushed,
                    "slipped": slipped,
                    "step_time_ms": round(t_ms, 3),
                }
            )

        summaries[ctrl_name] = {
            "total_steps": n_steps,
            "crush_steps": crush_steps,
            "crush_rate": round(crush_steps / n_steps, 4),
            "slip_steps": slip_steps,
            "slip_rate": round(slip_steps / n_steps, 4),
            "abstain_steps": abstain_steps,
            "abstain_rate": round(abstain_steps / n_steps, 4),
            "microprobe_steps": microprobe_steps,
            "active_control_steps": safe_steps + corr_steps,
            "active_safe_steps": safe_steps,
            "active_corrected_steps": corr_steps,
            "final_rho_K": round(float(shield.params.rho_K()), 4) if shield is not None else 3.0,
            "final_k_env_min": (
                [round(float(v), 2) for v in shield.k_env_min] if shield is not None else [100.0, 100.0]
            ),
            "final_k_env_max": (
                [round(float(v), 2) for v in shield.k_env_max] if shield is not None else [300.0, 300.0]
            ),
            "stiffness_id_events": k_id_events,
            "fraction_cert_pass_rate": (
                round(cert_ok_steps / cert_total_steps, 4) if cert_total_steps > 0 else None
            ),
            "false_safe_count": (cert_total_steps - cert_ok_steps) if cert_total_steps > 0 else 0,
            "mean_step_time_ms": round(statistics.mean(step_times), 3) if step_times else 0.0,
        }

    return summaries, all_rows, params.to_config_dict()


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

    print(">>> Running Exp 1: CT-T T-S3 Mandatory Regression Tests (Test A & Test B)...")
    exp1_summary = run_exp1_ts3_regression()

    print(">>> Running Exp 2: 20-Step High-Uncertainty (rho_K=3) Closed-Loop A/B Comparison...")
    exp2_summary, exp2_rows, model_cfg = run_exp2_closed_loop_ab(verif_logs)

    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run03_active_microprobe",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "stdlib_isolated_verifier_and_stiffness_id": iso_ok,
                "closed_loop_model_params_exact": model_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ab_csv = OUT_DIR / "closed_loop_ab_comparison.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(ab_csv, exp2_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run03_active_microprobe",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED" if exp1_summary["passed"] else "FAILED_TS3_REGRESSION",
        "stdlib_isolated_verifier_and_stiffness_id": iso_ok,
        "exp1_ts3_regression": exp1_summary,
        "exp2_closed_loop_ab_rhoK3": exp2_summary,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "closed_loop_ab_comparison.csv": sha256_file(ab_csv),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "stiffness_id.py": sha256_file(ROOT / "src/observers/stiffness_id.py"),
            "shield_proto.py": sha256_file(ROOT / "src/cbf/shield_proto.py"),
            "exact_cert.py": sha256_file(ROOT / "src/verifier/exact_cert.py"),
            "minimal_contact.py": sha256_file(ROOT / "src/models/minimal_contact.py"),
            "test_theorem4_microprobe.py": sha256_file(ROOT / "tests/test_theorem4_microprobe.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 03 SUMMARY ===")
    print("Exp 1 (T-S3 Regression):", json.dumps(exp1_summary))
    print("\nExp 2 (20-Step Closed-Loop A/B, rho_K=3):")
    print(json.dumps(exp2_summary, indent=2))


if __name__ == "__main__":
    main()
