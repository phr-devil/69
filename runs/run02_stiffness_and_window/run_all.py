"""Run 02: Interval stiffness alignment, Theorem 1 regression, multi-step window
ablation (W=1..4), 20-step closed-loop rollout, and heterogeneous saturation probe.

Outputs under runs/run02_stiffness_and_window/:
  - frozen_config.json
  - window_ablation.csv
  - closed_loop_rollout.csv
  - heterogeneous_sat_probe.csv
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
from src.cbf.shield_proto import CertifiedShieldProto, ShieldDecision
from src.models.minimal_contact import MinimalContactModel, MinimalContactParams, to_frac
from tests.test_theorem1_regression import TestTheorem1Regression

OUT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_verifier_stdlib_isolation() -> Tuple[bool, str]:
    code = (
        "import sys; import src.verifier.exact_cert; "
        "bad = [m for m in ('numpy', 'scipy', 'cvxpy') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; print('ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
    )
    return (proc.returncode == 0 and "ISOLATION_OK" in proc.stdout), (
        proc.stdout.strip() or proc.stderr.strip()
    )


# ---------------------------------------------------------------------------
# Experiment 1: Theorem 1 Regression (Counterexamples A & B + Tight Boundary)
# ---------------------------------------------------------------------------
def run_exp1_theorem1_regression() -> Dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTheorem1Regression)
    runner = unittest.TextTestRunner(verbosity=0, stream=sys.stdout)
    res = runner.run(suite)
    return {
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "passed": res.wasSuccessful(),
        "counterexample_A_passed": res.wasSuccessful(),
        "counterexample_B_passed": res.wasSuccessful(),
    }


# ---------------------------------------------------------------------------
# Experiment 2: Sliding-Window Ladder Ablation W in {1, 2, 3, 4} on Run 01 12 scenarios
# ---------------------------------------------------------------------------
def build_4step_run01_scenarios(model: MinimalContactModel) -> List[Dict[str, object]]:
    """Extend the 12 Run 01 probe scenarios to consistent 4-step histories
    (t = k-3, k-2, k-1, k) so W=1, 2, 3, 4 are evaluated on the exact same trajectories."""
    F = to_frac
    specs = [
        # (a) Normal safe grasp
        ("S01_safe_nominal", "normal_safe_grasp", [2.9, 2.9, 0.25, 0.25, 2.9, 2.9], [[0.1, 0.05], [0.1, 0.05], [0.0, 0.0]], [0.1, 0.1]),
        ("S02_safe_unload", "normal_safe_grasp", [3.8, 3.8, -0.35, -0.35, 3.8, 3.8], [[-0.2, 0.05], [-0.2, 0.05], [-0.2, 0.0]], [-0.4, 0.2]),
        ("S03_safe_asymmetric", "normal_safe_grasp", [3.0, 2.2, 0.3, -0.25, 3.0, 2.2], [[0.2, 0.05], [0.2, 0.05], [0.2, 0.1]], [0.0, 0.1]),
        ("S04_safe_hysteresis_step", "normal_safe_grasp", [2.0, 2.0, 0.4, 0.4, 2.0, 2.0], [[0.2, 0.1], [0.2, 0.1], [2.4, 0.2]], [0.0, 0.6]),
        # (b) Friction cone / force boundary
        ("S05_slip_pos_push", "friction_cone_boundary", [2.6, 2.6, 0.7, 0.7, 2.6, 2.6], [[0.0, 0.3], [0.0, 0.3], [0.0, 0.3]], [0.0, 1.4]),
        ("S06_slip_neg_pull", "friction_cone_boundary", [2.6, 2.6, -0.6, -0.6, 2.6, 2.6], [[-0.1, -0.3], [-0.1, -0.3], [-0.1, -0.3]], [-0.2, -1.2]),
        ("S07_slip_asymmetric_taxel", "friction_cone_boundary", [2.1, 3.5, 0.65, 0.1, 2.1, 3.5], [[0.0, 0.2], [0.0, 0.2], [0.0, 0.2]], [0.0, 1.0]),
        ("S08_total_force_ceiling", "friction_cone_boundary", [4.1, 4.1, 0.2, 0.2, 4.1, 4.1], [[0.2, 0.0], [0.2, 0.0], [0.2, 0.0]], [3.0, 0.0]),
        # (c) Deep sensor saturation & transition (S12)
        ("S09_sat_both_deep", "deep_sensor_saturation", [5.6, 5.6, 0.5, 0.5, 5.6, 5.6], [[0.4, 0.0], [0.4, 0.0], [0.4, 0.0]], [-0.5, 0.2]),
        ("S10_sat_single_deep", "deep_sensor_saturation", [6.1, 3.0, 0.4, 0.4, 6.0, 3.0], [[0.2, 0.0], [0.2, 0.0], [0.2, 0.0]], [0.0, 0.5]),
        ("S11_sat_normal_and_tangential", "deep_sensor_saturation", [5.7, 5.6, 3.9, 3.8, 5.6, 5.5], [[0.2, 0.3], [0.2, 0.3], [0.2, 0.3]], [-1.0, -1.0]),
        ("S12_sat_transition_prev_unsat", "deep_sensor_saturation", [4.5, 4.5, 0.3, 0.3, 4.5, 4.5], [[0.4, 0.0], [0.4, 0.0], [2.0, 0.0]], [-1.0, 0.0]),
    ]

    # Deterministic bounded measurement noises across the 4 steps
    noises_4 = [
        [F(0.01), F(-0.01), F(0.01), F(-0.01)],
        [F(-0.02), F(0.01), F(-0.01), F(0.01)],
        [F(0.01), F(-0.01), F(0.01), F(-0.01)],
        [F(0.02), F(-0.02), F(0.01), F(-0.01)],
    ]
    d_zero = [F(0)] * 6

    scenarios = []
    for sid, cat, x0_raw, u_seq_raw, u_nom_raw in specs:
        x_hist = [[F(v) for v in x0_raw]]
        u_hist = [[F(v) for v in u] for u in u_seq_raw]
        for u_t in u_hist:
            x_hist.append(model.step(x_hist[-1], u_t, d_zero))
        y_hist = []
        flags_hist = []
        for idx, x_t in enumerate(x_hist):
            y_t, fl_t = model.observe(x_t, noises_4[idx])
            y_hist.append(y_t)
            flags_hist.append(fl_t)

        # Reverse so index 0 is latest (k), 1 is k-1, 2 is k-2, 3 is k-3
        scenarios.append(
            {
                "id": sid,
                "category": cat,
                "x_curr": x_hist[-1],
                "y_rev": list(reversed(y_hist)),
                "u_prev_rev": list(reversed(u_hist)),
                "flags_curr": flags_hist[-1],
                "u_nom": [F(v) for v in u_nom_raw],
            }
        )
    return scenarios


def run_exp2_window_ablation(verif_logs: List[str]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    params = MinimalContactParams()  # Same exact baseline parameters as Run 01 for clean W=1..4 ablation
    model = MinimalContactModel(params)
    shield = CertifiedShieldProto(params)
    scenarios = build_4step_run01_scenarios(model)

    rows: List[Dict[str, object]] = []
    summary_by_W: Dict[str, object] = {}
    s12_progression: Dict[str, object] = {}

    for W in (1, 2, 3, 4):
        decs: List[Tuple[Dict[str, object], ShieldDecision]] = []
        for sc in scenarios:
            dec = shield.evaluate(
                y_window=sc["y_rev"][:W],
                u_nom=sc["u_nom"],
                u_prev_window=sc["u_prev_rev"][: W - 1],
            )
            decs.append((sc, dec))
            rec = dec.to_record(sc["id"], sc["category"])
            rec["exp"] = "exp2_window_ablation"
            rows.append(rec)

            verif_logs.append(
                json.dumps(
                    {
                        "exp": "exp2_window_ablation",
                        "scenario_id": sc["id"],
                        "window_size": W,
                        "status": dec.status,
                        "safe_cert_passed": (
                            dec.safe_cert_report.passed if dec.safe_cert_report else None
                        ),
                        "unsafe_witness_passed": (
                            dec.unsafe_witness_report.passed if dec.unsafe_witness_report else None
                        ),
                    }
                )
            )

            if sc["id"] == "S12_sat_transition_prev_unsat":
                s12_progression[f"W{W}"] = {
                    "status": dec.status,
                    "fn_box_widths": [round(w, 4) for w in dec.fn_box_widths],
                    "intervention_l2": round(dec.intervention_l2, 4),
                    "total_time_ms": round(dec.total_time_ms, 3),
                }

        n = len(decs)
        statuses = [d.status for _, d in decs]
        released = [d for _, d in decs if d.status in ("SAFE", "CORRECTED")]
        intercepted = [d for _, d in decs if d.status == "CORRECTED"]
        safe_ok = sum(1 for d in released if d.safe_cert_report and d.safe_cert_report.passed)
        wit_ok = sum(1 for d in intercepted if d.unsafe_witness_report and d.unsafe_witness_report.passed)
        fn_unsat = [
            statistics.mean(d.fn_box_widths)
            for sc, d in decs
            if sc["category"] != "deep_sensor_saturation"
        ]
        # Track intervention specifically on S05-S07 (always CORRECTED across all W) for apples-to-apples comparison
        slip_intv = [
            d.intervention_l2
            for sc, d in decs
            if sc["id"] in ("S05_slip_pos_push", "S06_slip_neg_pull", "S07_slip_asymmetric_taxel")
            and d.status == "CORRECTED"
        ]

        summary_by_W[f"W{W}"] = {
            "counts": {
                "SAFE": statuses.count("SAFE"),
                "CORRECTED": statuses.count("CORRECTED"),
                "ABSTAIN": statuses.count("ABSTAIN"),
            },
            "coverage_rate": round((statuses.count("SAFE") + statuses.count("CORRECTED")) / n, 4),
            "mean_fn_width_unsaturated": round(statistics.mean(fn_unsat), 4),
            "mean_slip_intervention_l2_S05_S07": round(statistics.mean(slip_intv), 4) if slip_intv else 0.0,
            "mean_solve_time_ms": round(statistics.mean(d.solve_time_ms for _, d in decs), 3),
            "mean_verify_time_ms": round(statistics.mean(d.verify_time_ms for _, d in decs), 3),
            "mean_total_time_ms": round(statistics.mean(d.total_time_ms for _, d in decs), 3),
            "fraction_safe_cert_pass_rate": round(safe_ok / len(released), 4) if released else 1.0,
            "fraction_unsafe_witness_pass_rate": round(wit_ok / len(intercepted), 4) if intercepted else 1.0,
            "false_safe_count": len(released) - safe_ok,
        }

    return {"by_window": summary_by_W, "S12_saturation_transition": s12_progression}, rows


# ---------------------------------------------------------------------------
# Experiment 3: 20-Step Closed-Loop Rollout (Grasp -> Lift -> Near Saturation)
# ---------------------------------------------------------------------------
def run_exp3_closed_loop(verif_logs: List[str]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """20-step closed-loop grasp -> lift (increasing tangential load) -> near saturation
    under unknown multiplicative interval stiffness k_n in [0.40, 0.70] (rho_K = 1.75),
    with true physical plant stiffness k_true = (0.68, 0.66) (stiffer than nominal 0.55!)."""
    F = to_frac
    params = MinimalContactParams(
        k_env_min=(F(0.40), F(0.40)),
        k_env_max=(F(0.70), F(0.70)),
        k_env_true=(F(0.68), F(0.66)),  # Stiff true contact tests crush safety!
        y_max=(F(5.0), F(5.0), F(4.0), F(4.0)),  # Saturation ceiling at 5.0 N per taxel
    )
    model = MinimalContactModel(params)
    n_steps = 20

    # 20-step nominal trajectory command schedule:
    # Steps 0-4: establish grasp (increase f_n)
    # Steps 5-13: lift object (ramp tangential force + moderate normal squeeze)
    # Steps 14-19: heavy lift / push toward sensor saturation & total force ceiling
    u_nom_schedule: List[List[Fraction]] = []
    for k in range(n_steps):
        if k < 5:
            u_nom_schedule.append([F(0.6), F(0.15)])
        elif k < 14:
            u_nom_schedule.append([F(0.35), F(0.65)])
        else:
            u_nom_schedule.append([F(1.2), F(0.45)])

    # Deterministic bounded disturbances & sensor noises (identical across all controllers)
    d_seq = [
        [F(0.01 if k % 2 == 0 else -0.01), F(-0.01 if k % 2 == 0 else 0.01), F(0.01), F(0.01), F(0), F(0)]
        for k in range(n_steps)
    ]
    noise_seq = [
        [
            F(0.04 if k % 3 == 0 else -0.03),
            F(-0.04 if k % 2 == 0 else 0.03),
            F(0.03 if k % 2 == 0 else -0.02),
            F(-0.02 if k % 3 == 0 else 0.03),
        ]
        for k in range(n_steps)
    ]
    x0 = [F(1.8), F(1.8), F(0.1), F(0.1), F(1.8), F(1.8)]

    def classify_physical_state(x: List[Fraction]) -> Tuple[bool, bool]:
        """Return (crushed, slipped_or_dropped) in exact Fraction arithmetic."""
        crushed = (x[0] + x[1]) > params.f_max_total
        slipped_or_dropped = (
            x[0] < params.f_min_taxel
            or x[1] < params.f_min_taxel
            or abs(x[2]) > params.mu * x[0]
            or abs(x[3]) > params.mu * x[1]
        )
        return crushed, slipped_or_dropped

    controllers = ["nominal_unshielded", "ekf_cbf_point", "ct_shield_W2", "ct_shield_W3"]
    all_rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}

    for ctrl_name in controllers:
        x = list(x0)
        y_history: List[List[Fraction]] = []
        u_history: List[List[Fraction]] = []

        ekf = PointEstimateEKFCBF(params) if ctrl_name == "ekf_cbf_point" else None
        if ekf is not None:
            ekf.reset(x0)
        shield = CertifiedShieldProto(params) if ctrl_name.startswith("ct_shield") else None
        W_max = 2 if ctrl_name == "ct_shield_W2" else (3 if ctrl_name == "ct_shield_W3" else 1)

        crush_steps = 0
        slip_steps = 0
        abstain_steps = 0
        safe_steps = 0
        corr_steps = 0
        cert_ok_steps = 0
        cert_total_steps = 0
        halted = False
        step_times: List[float] = []

        for k in range(n_steps):
            y_k, sat_flags = model.observe(x, noise_seq[k])
            y_history.append(y_k)
            u_nom = u_nom_schedule[k]

            if ctrl_name == "nominal_unshielded":
                u_exec = u_nom
                status = "NOMINAL"
                t_ms = 0.0
            elif ctrl_name == "ekf_cbf_point":
                assert ekf is not None
                ekf.update(y_k, u_history[-1] if u_history else None)
                u_exec, status = ekf.filter_control(u_nom)
                t_ms = 0.0
            else:
                assert shield is not None
                if halted:
                    # Safe halt state after ABSTAIN: zero command (hold/stop)
                    status = "ABSTAIN_HALT"
                    u_exec = [F(0), F(0)]
                    abstain_steps += 1
                    t_ms = 0.0
                else:
                    W_eff = min(W_max, len(y_history))
                    y_win = list(reversed(y_history[-W_eff:]))
                    u_prev_win = list(reversed(u_history[-(W_eff - 1) :])) if W_eff >= 2 else []
                    dec = shield.evaluate(y_window=y_win, u_nom=u_nom, u_prev_window=u_prev_win)
                    status = dec.status
                    t_ms = dec.total_time_ms
                    step_times.append(t_ms)
                    verif_logs.append(
                        json.dumps(
                            {
                                "exp": "exp3_closed_loop",
                                "controller": ctrl_name,
                                "step": k,
                                "status": dec.status,
                                "abstain_reason": dec.abstain_reason,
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
                    else:
                        abstain_steps += 1
                        halted = True
                        u_exec = [F(0), F(0)]

            # Step true physical plant (if not halted)
            if not halted:
                x_next = model.step(x, u_exec, d_seq[k], clamp_normal_nonneg=True)
                u_history.append(u_exec)
                crushed, slipped = classify_physical_state(x_next)
                if crushed:
                    crush_steps += 1
                if slipped:
                    slip_steps += 1
                x = x_next
            else:
                crushed, slipped = False, False

            all_rows.append(
                {
                    "controller": ctrl_name,
                    "step": k,
                    "status": status,
                    "u_nom": [float(v) for v in u_nom],
                    "u_exec": [float(v) for v in u_exec],
                    "fn_total_next": round(float(x[0] + x[1]), 4),
                    "ft1_next": round(float(x[2]), 4),
                    "ft2_next": round(float(x[3]), 4),
                    "sat_flags": ",".join(sat_flags),
                    "crushed": crushed,
                    "slipped_or_dropped": slipped,
                    "step_time_ms": round(t_ms, 3),
                }
            )

        summaries[ctrl_name] = {
            "total_steps": n_steps,
            "crush_steps": crush_steps,
            "crush_rate": round(crush_steps / n_steps, 4),
            "slip_or_drop_steps": slip_steps,
            "slip_or_drop_rate": round(slip_steps / n_steps, 4),
            "total_physical_violation_rate": round((crush_steps + slip_steps) / n_steps, 4),
            "abstain_steps": abstain_steps,
            "abstain_rate": round(abstain_steps / n_steps, 4),
            "active_safe_steps": safe_steps,
            "active_corrected_steps": corr_steps,
            "fraction_cert_pass_rate": (
                round(cert_ok_steps / cert_total_steps, 4) if cert_total_steps > 0 else None
            ),
            "false_safe_count": (cert_total_steps - cert_ok_steps) if cert_total_steps > 0 else 0,
            "mean_step_time_ms": round(statistics.mean(step_times), 3) if step_times else 0.0,
        }

    return summaries, all_rows


# ---------------------------------------------------------------------------
# Experiment 4: Heterogeneous vs Homogeneous Saturation Thresholds (T-S2 Probe)
# ---------------------------------------------------------------------------
def run_exp4_heterogeneous_sat(verif_logs: List[str]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Fixed total normal saturation budget S_sat1 + S_sat2 = 8 N:
    Compare homogeneous (4.0, 4.0) vs heterogeneous (2.5, 5.5) and (5.5, 2.5)
    across 16 symmetric & asymmetric loading scenarios under W=2."""
    F = to_frac
    sat_configs = {
        "homo_4.0_4.0": (F(4.0), F(4.0)),
        "hetero_2.5_5.5": (F(2.5), F(5.5)),
        "hetero_5.5_2.5": (F(5.5), F(2.5)),
    }

    # 16 scenarios: 4 balanced, 6 right-heavy (taxel 2 high load), 6 left-heavy (taxel 1 high load)
    load_specs = [
        # Balanced (4)
        ("H01_bal_low", "balanced", [2.0, 2.0, 0.3, 0.3], [0.2, 0.1], [0.1, 0.2]),
        ("H02_bal_mid", "balanced", [3.0, 3.0, 0.5, 0.5], [0.2, 0.1], [0.0, 0.5]),
        ("H03_bal_mid_high", "balanced", [3.4, 3.4, 0.6, 0.6], [0.2, 0.1], [0.0, 0.8]),
        ("H04_bal_near4", "balanced", [3.7, 3.7, 0.4, 0.4], [0.2, 0.0], [-0.2, 0.3]),
        # Right-heavy: taxel 2 carries 4.2..5.0 N, taxel 1 carries 1.4..2.2 N (matches hetero_2.5_5.5!)
        ("H05_right_1", "right_heavy", [1.8, 4.2, 0.3, 0.7], [0.1, 0.1], [0.0, 0.3]),
        ("H06_right_2", "right_heavy", [1.6, 4.5, 0.2, 0.9], [0.1, 0.1], [0.0, 0.5]),
        ("H07_right_3", "right_heavy", [2.0, 4.7, 0.4, 1.0], [0.1, 0.0], [0.0, 0.4]),
        ("H08_right_4", "right_heavy", [1.5, 4.9, 0.2, 1.2], [0.0, 0.1], [0.1, 0.6]),
        ("H09_right_5", "right_heavy", [2.1, 4.4, 0.5, 1.4], [0.0, 0.1], [0.0, 0.9]),
        ("H10_right_6", "right_heavy", [1.9, 5.0, 0.3, 1.1], [0.1, 0.0], [-0.2, 0.5]),
        # Left-heavy: taxel 1 carries 4.2..5.0 N, taxel 2 carries 1.4..2.2 N (matches hetero_5.5_2.5!)
        ("H11_left_1", "left_heavy", [4.2, 1.8, 0.7, 0.3], [0.1, 0.1], [0.0, 0.3]),
        ("H12_left_2", "left_heavy", [4.5, 1.6, 0.9, 0.2], [0.1, 0.1], [0.0, 0.5]),
        ("H13_left_3", "left_heavy", [4.7, 2.0, 1.0, 0.4], [0.1, 0.0], [0.0, 0.4]),
        ("H14_left_4", "left_heavy", [4.9, 1.5, 1.2, 0.2], [0.0, 0.1], [0.1, 0.6]),
        ("H15_left_5", "left_heavy", [4.4, 2.1, 1.4, 0.5], [0.0, 0.1], [0.0, 0.9]),
        ("H16_left_6", "left_heavy", [5.0, 1.9, 1.1, 0.3], [0.1, 0.0], [-0.2, 0.5]),
    ]

    noise_prev = [F(0.01), F(-0.01), F(0.01), F(-0.01)]
    noise_curr = [F(-0.02), F(0.02), F(0.01), F(-0.01)]

    rows: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}

    for cfg_name, (sat1, sat2) in sat_configs.items():
        params = MinimalContactParams(
            y_max=(sat1, sat2, F(4.0), F(4.0)),
            k_env_min=(F(0.45), F(0.45)),
            k_env_max=(F(0.55), F(0.55)),
            k_env_true=(F(0.50), F(0.50)),
        )
        model = MinimalContactModel(params)
        shield = CertifiedShieldProto(params)

        by_regime: Dict[str, List[ShieldDecision]] = {"balanced": [], "right_heavy": [], "left_heavy": []}
        all_decs: List[ShieldDecision] = []

        for sid, regime, fn_ft, u_prev_raw, u_nom_raw in load_specs:
            x_prev = [F(fn_ft[0]), F(fn_ft[1]), F(fn_ft[2]), F(fn_ft[3]), F(fn_ft[0]), F(fn_ft[1])]
            u_prev = [F(v) for v in u_prev_raw]
            u_nom = [F(v) for v in u_nom_raw]
            y_prev, _ = model.observe(x_prev, noise_prev)
            x_curr = model.step(x_prev, u_prev)
            y_curr, flags_curr = model.observe(x_curr, noise_curr)

            dec = shield.evaluate(y_window=[y_curr, y_prev], u_nom=u_nom, u_prev_window=[u_prev])
            by_regime[regime].append(dec)
            all_decs.append(dec)

            rows.append(
                {
                    "sat_config": cfg_name,
                    "sat_thresholds": f"({float(sat1)},{float(sat2)})",
                    "scenario_id": sid,
                    "load_regime": regime,
                    "status": dec.status,
                    "sat_flags_curr": ",".join(flags_curr),
                    "fn_width_mean": round(statistics.mean(dec.fn_box_widths), 4),
                    "intervention_l2": round(dec.intervention_l2, 4),
                    "safe_cert_passed": (
                        dec.safe_cert_report.passed if dec.safe_cert_report else None
                    ),
                }
            )
            verif_logs.append(
                json.dumps(
                    {
                        "exp": "exp4_heterogeneous_sat",
                        "sat_config": cfg_name,
                        "scenario_id": sid,
                        "status": dec.status,
                        "safe_cert_passed": (
                            dec.safe_cert_report.passed if dec.safe_cert_report else None
                        ),
                    }
                )
            )

        def _cov(ds: List[ShieldDecision]) -> float:
            return round(sum(1 for d in ds if d.status in ("SAFE", "CORRECTED")) / len(ds), 4)

        released = [d for d in all_decs if d.status in ("SAFE", "CORRECTED")]
        cert_ok = sum(1 for d in released if d.safe_cert_report and d.safe_cert_report.passed)

        summaries[cfg_name] = {
            "sat_budget": float(sat1 + sat2),
            "sat_pair": [float(sat1), float(sat2)],
            "overall_coverage": _cov(all_decs),
            "coverage_by_regime": {
                "balanced": _cov(by_regime["balanced"]),
                "right_heavy": _cov(by_regime["right_heavy"]),
                "left_heavy": _cov(by_regime["left_heavy"]),
            },
            "counts": {
                "SAFE": sum(1 for d in all_decs if d.status == "SAFE"),
                "CORRECTED": sum(1 for d in all_decs if d.status == "CORRECTED"),
                "ABSTAIN": sum(1 for d in all_decs if d.status == "ABSTAIN"),
            },
            "mean_fn_width": round(statistics.mean(statistics.mean(d.fn_box_widths) for d in all_decs), 4),
            "fraction_cert_pass_rate": round(cert_ok / len(released), 4) if released else 1.0,
            "false_safe_count": len(released) - cert_ok,
        }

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
    iso_ok, iso_msg = check_verifier_stdlib_isolation()
    if not iso_ok:
        raise RuntimeError(f"Verifier stdlib isolation FAILED: {iso_msg}")

    verif_logs: List[str] = []

    print(">>> Running Exp 1: Theorem 1 Regression (Counterexamples A & B)...")
    exp1_summary = run_exp1_theorem1_regression()

    print(">>> Running Exp 2: Sliding-Window Ablation W in {1, 2, 3, 4}...")
    exp2_summary, exp2_rows = run_exp2_window_ablation(verif_logs)

    print(">>> Running Exp 3: 20-Step Closed-Loop Rollout (Nominal vs EKF-CBF vs CT-Shield)...")
    exp3_summary, exp3_rows = run_exp3_closed_loop(verif_logs)

    print(">>> Running Exp 4: Heterogeneous vs Homogeneous Saturation Probe (Budget=8N)...")
    exp4_summary, exp4_rows = run_exp4_heterogeneous_sat(verif_logs)

    # Save frozen config
    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run02_stiffness_and_window",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "verifier_stdlib_isolated": iso_ok,
                "base_params_exact": MinimalContactParams().to_config_dict(),
                "exp3_stiffness_interval": ["2/5", "7/10"],
                "exp3_stiffness_true": ["17/25", "33/50"],
                "exp4_sat_budget_total": "8",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    exp2_csv = OUT_DIR / "window_ablation.csv"
    exp3_csv = OUT_DIR / "closed_loop_rollout.csv"
    exp4_csv = OUT_DIR / "heterogeneous_sat_probe.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"

    _write_csv(exp2_csv, exp2_rows)
    _write_csv(exp3_csv, exp3_rows)
    _write_csv(exp4_csv, exp4_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run02_stiffness_and_window",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED" if exp1_summary["passed"] else "FAILED_THEOREM1_REGRESSION",
        "verifier_stdlib_isolated": iso_ok,
        "exp1_theorem1_regression": exp1_summary,
        "exp2_window_ablation_W1_to_W4": exp2_summary,
        "exp3_closed_loop_20step": exp3_summary,
        "exp4_heterogeneous_sat_budget8N": exp4_summary,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "window_ablation.csv": sha256_file(exp2_csv),
            "closed_loop_rollout.csv": sha256_file(exp3_csv),
            "heterogeneous_sat_probe.csv": sha256_file(exp4_csv),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "minimal_contact.py": sha256_file(ROOT / "src/models/minimal_contact.py"),
            "sliding_window.py": sha256_file(ROOT / "src/observers/sliding_window.py"),
            "shield_proto.py": sha256_file(ROOT / "src/cbf/shield_proto.py"),
            "ekf_cbf_baseline.py": sha256_file(ROOT / "src/cbf/ekf_cbf_baseline.py"),
            "exact_cert.py": sha256_file(ROOT / "src/verifier/exact_cert.py"),
            "test_theorem1_regression.py": sha256_file(ROOT / "tests/test_theorem1_regression.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 02 SUMMARY ===")
    print("Exp 1 (Theorem 1 Regression):", json.dumps(exp1_summary))
    print("\nExp 2 (Window Ablation W=1..4):")
    print(json.dumps(exp2_summary, indent=2))
    print("\nExp 3 (20-Step Closed-Loop Rollout):")
    print(json.dumps(exp3_summary, indent=2))
    print("\nExp 4 (Heterogeneous vs Homogeneous Saturation, Budget=8N):")
    print(json.dumps(exp4_summary, indent=2))


if __name__ == "__main__":
    main()
