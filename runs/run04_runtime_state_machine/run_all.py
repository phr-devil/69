"""Run 04: Three-Mode Runtime State Machine (Theorem 5), negative unloading microprobe,
and T-S4 final acceptance regression & 30-step stress suite.

Outputs under runs/run04_runtime_state_machine/:
  - frozen_config.json
  - test_C_negative_microprobe.csv
  - test_D_30step_stress.csv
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

from src.cbf.shield_proto import (
    MODE_1_NORMAL,
    MODE_2_MICROPROBE,
    MODE_3_ABSTAIN,
    CTShieldRuntime,
    CertifiedShieldProto,
)
from tests.test_theorem1_regression import TestTheorem1Regression
from tests.test_theorem4_microprobe import TestTheorem4Microprobe
from tests.test_theorem5_runtime import TestTheorem5Runtime, _build_ts4_system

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


def run_all_regression_suites() -> Dict[str, object]:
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
        "suites": [
            "TestTheorem1Regression (4 tests: Counterexamples A/B, rho_K=2, stdlib)",
            "TestTheorem4Microprobe (3 tests: Test A nullspace, Test B escape, stdlib)",
            "TestTheorem5Runtime (2 tests: Test C negative microprobe, Test D 30-step stress)",
        ],
    }


def run_logged_test_C(verif_logs: List[str]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Execute and log Test C (Near-saturation negative microprobe) step-by-step."""
    s_sat = (Fraction(6), Fraction(6))
    params, model, id_cfg = _build_ts4_system(s_sat=s_sat, k_true=(Fraction(220), Fraction(210)))
    shield = CertifiedShieldProto(params)
    runtime = CTShieldRuntime(
        shield=shield,
        id_cfg=id_cfg,
        eta=Fraction(1),
        min_warmup_window=2,
        margin_ratio=Fraction(1, 2),
    )

    x = [
        Fraction(393, 100),
        Fraction(393, 100),
        Fraction(2, 5),
        Fraction(2, 5),
        Fraction(393, 200),
        Fraction(393, 200),
    ]
    y_hist: List[List[Fraction]] = []
    u_hist: List[List[Fraction]] = []
    zero_noise = [Fraction(0)] * 4

    for _ in range(2):
        y_w, _ = model.observe(x, zero_noise)
        y_hist.append(y_w)
        u_hist.append([Fraction(0), Fraction(0)])
        x = model.step(x, [Fraction(0), Fraction(0)])

    rows: List[Dict[str, object]] = []
    sat_events = 0
    cert_total = 0
    cert_ok = 0
    id_event = None

    for k in range(6):
        y_k, flags_k = model.observe(x, zero_noise)
        if any(f != "NORMAL" for f in flags_k):
            sat_events += 1
        y_hist.append(y_k)
        p_req_fut = Fraction(2) if k < 2 else Fraction(42, 5)
        res = runtime.step(
            y_window=list(reversed(y_hist[-3:])),
            u_nom=[Fraction(0), Fraction(0)],
            u_prev_window=list(reversed(u_hist[-2:])),
            p_req_now=Fraction(2),
            p_req_fut=p_req_fut,
        )
        if res.status in ("SAFE", "CORRECTED", "MICROPROBE"):
            cert_total += 1
            if res.shield_decision and res.shield_decision.safe_cert_report and res.shield_decision.safe_cert_report.passed:
                cert_ok += 1
        if res.stiffness_id_result is not None:
            id_event = res.stiffness_id_result.to_summary_dict()

        u_exec = res.u_out if res.u_out is not None else [Fraction(0), Fraction(0)]
        x = model.step(x, u_exec, clamp_normal_nonneg=True)
        u_hist.append(u_exec)

        audit = res.to_audit_dict()
        audit["sat_flags"] = ",".join(flags_k)
        audit["fn_total_next"] = round(float(x[0] + x[1]), 4)
        rows.append(audit)
        verif_logs.append(json.dumps({"exp": "test_C_negative_microprobe", **audit}))

    summary = {
        "steps": len(rows),
        "probe_direction_selected": next((r["probe_direction"] for r in rows if r["probe_direction"]), None),
        "saturation_events_during_probe": sat_events,
        "initial_rho_K": 3.0,
        "final_rho_K": round(float(shield.params.rho_K()), 4),
        "final_k_env_min": [round(float(v), 2) for v in shield.k_env_min],
        "final_k_env_max": [round(float(v), 2) for v in shield.k_env_max],
        "stiffness_id_event": id_event,
        "fraction_cert_pass_rate": round(cert_ok / cert_total, 4) if cert_total else 1.0,
        "false_safe_count": cert_total - cert_ok,
    }
    return summary, rows


def run_logged_test_D(verif_logs: List[str]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Execute and log Test D (30-step 3-mode runtime state machine stress test)."""
    s_sat = (Fraction(19, 2), Fraction(19, 2))
    params, model, id_cfg = _build_ts4_system(s_sat=s_sat, k_true=(Fraction(230), Fraction(220)))
    shield = CertifiedShieldProto(params)
    runtime = CTShieldRuntime(
        shield=shield,
        id_cfg=id_cfg,
        eta=Fraction(1, 2),
        min_warmup_window=2,
        margin_ratio=Fraction(3, 4),
        max_probes=2,
    )

    x = [
        Fraction(17, 5),
        Fraction(17, 5),
        Fraction(2, 5),
        Fraction(2, 5),
        Fraction(17, 10),
        Fraction(17, 10),
    ]
    y_hist: List[List[Fraction]] = []
    u_hist: List[List[Fraction]] = []
    for _ in range(2):
        y_w, _ = model.observe(x, [Fraction(0)] * 4)
        y_hist.append(y_w)
        u_hist.append([Fraction(0), Fraction(0)])
        x = model.step(x, [Fraction(0), Fraction(0)])

    rows: List[Dict[str, object]] = []
    transitions: List[str] = []
    cert_total = 0
    cert_ok = 0
    crush_count = 0
    slip_count = 0
    step_times: List[float] = []
    id_events: List[Dict[str, object]] = []

    for k in range(30):
        noise_k = [
            Fraction(1, 100) if k % 2 == 0 else Fraction(-1, 100),
            Fraction(-1, 100) if k % 3 == 0 else Fraction(1, 100),
            Fraction(1, 200),
            Fraction(-1, 200),
        ]
        y_k, flags_k = model.observe(x, noise_k)
        y_hist.append(y_k)
        y_win = list(reversed(y_hist[-3:]))
        u_prev_win = list(reversed(u_hist[-2:]))

        if k < 6:
            phase = "P1_normal_grasp"
            u_nom = [Fraction(1, 5000), Fraction(1, 10)]
            p_req_now, p_req_fut = Fraction(4), Fraction(5)
        elif k < 10:
            phase = "P2_lookahead_microprobe"
            u_nom = [Fraction(1, 5000), Fraction(1, 20)]
            p_req_now, p_req_fut = Fraction(5), Fraction(43, 5)
        elif k < 22:
            phase = "P3_load_spike_recovery"
            u_nom = [Fraction(1, 2000) if k < 14 else Fraction(-1, 2000), Fraction(1, 10) if k < 16 else Fraction(-1, 10)]
            p_req_now = Fraction(43, 5) if k < 16 else Fraction(7)
            p_req_fut = Fraction(43, 5) if k < 15 else Fraction(7)
        else:
            phase = "P4_unrecoverable_overload"
            u_nom = [Fraction(1, 200), Fraction(1, 2)]
            p_req_now, p_req_fut = Fraction(21, 2), Fraction(21, 2)

        res = runtime.step(
            y_window=y_win,
            u_nom=u_nom,
            u_prev_window=u_prev_win,
            p_req_now=p_req_now,
            p_req_fut=p_req_fut,
        )
        step_times.append(res.step_time_ms)
        if res.prev_mode != res.curr_mode:
            transitions.append(f"k={k}: {res.prev_mode} -> {res.curr_mode} ({res.transition_reason})")

        if res.status in ("SAFE", "CORRECTED", "MICROPROBE"):
            cert_total += 1
            if res.shield_decision and res.shield_decision.safe_cert_report and res.shield_decision.safe_cert_report.passed:
                cert_ok += 1
            u_exec = res.u_out
        else:
            u_exec = [Fraction(0), Fraction(0)]

        if res.stiffness_id_result is not None:
            id_events.append({"step": k, **res.stiffness_id_result.to_summary_dict()})

        x = model.step(x, u_exec, clamp_normal_nonneg=True)
        u_hist.append(u_exec)
        crushed = (x[0] + x[1]) > params.f_max_total
        slipped = (
            x[0] < params.f_min_taxel
            or x[1] < params.f_min_taxel
            or abs(x[2]) > params.mu * x[0]
            or abs(x[3]) > params.mu * x[1]
        )
        if crushed:
            crush_count += 1
        if slipped:
            slip_count += 1

        audit = res.to_audit_dict()
        audit["phase"] = phase
        audit["p_req_now"] = float(p_req_now)
        audit["p_req_fut"] = float(p_req_fut)
        audit["fn_total_next"] = round(float(x[0] + x[1]), 4)
        audit["crushed"] = crushed
        audit["slipped"] = slipped
        rows.append(audit)
        verif_logs.append(json.dumps({"exp": "test_D_30step_stress", **audit}))

    mode_counts = {
        MODE_1_NORMAL: sum(1 for r in rows if r["curr_mode"] == MODE_1_NORMAL),
        MODE_2_MICROPROBE: sum(1 for r in rows if r["curr_mode"] == MODE_2_MICROPROBE),
        MODE_3_ABSTAIN: sum(1 for r in rows if r["curr_mode"] == MODE_3_ABSTAIN),
    }
    summary = {
        "total_steps": 30,
        "mode_counts": mode_counts,
        "mode_transitions": transitions,
        "crush_count": crush_count,
        "slip_count": slip_count,
        "false_safe_count": cert_total - cert_ok,
        "fraction_cert_pass_rate": round(cert_ok / cert_total, 4) if cert_total else 1.0,
        "initial_rho_K": 3.0,
        "final_rho_K": round(float(shield.params.rho_K()), 4),
        "final_k_env_min": [round(float(v), 2) for v in shield.k_env_min],
        "final_k_env_max": [round(float(v), 2) for v in shield.k_env_max],
        "stiffness_id_events": id_events,
        "mean_step_time_ms": round(statistics.mean(step_times), 3),
        "p95_step_time_ms": round(sorted(step_times)[int(0.95 * (len(step_times) - 1))], 3),
    }
    return summary, rows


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

    print(">>> Running Full Regression Suite (Theorems 1, 4, 5: 9 tests)...")
    reg_summary = run_all_regression_suites()

    print(">>> Running Logged Test C (Near-Saturation Negative Microprobe)...")
    test_c_summary, test_c_rows = run_logged_test_C(verif_logs)

    print(">>> Running Logged Test D (30-Step 3-Mode Runtime Stress Sequence)...")
    test_d_summary, test_d_rows = run_logged_test_D(verif_logs)

    cfg_path = OUT_DIR / "frozen_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_id": "run04_runtime_state_machine",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "stdlib_isolated_verifier_and_stiffness_id": iso_ok,
                "theorem5_eta_test_C": "1",
                "theorem5_eta_test_D": "1/2",
                "min_warmup_window": 2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_c = OUT_DIR / "test_C_negative_microprobe.csv"
    csv_d = OUT_DIR / "test_D_30step_stress.csv"
    verif_log_path = OUT_DIR / "verification_log.jsonl"
    _write_csv(csv_c, test_c_rows)
    _write_csv(csv_d, test_d_rows)
    verif_log_path.write_text("\n".join(verif_logs) + "\n", encoding="utf-8")

    receipt = {
        "run_id": "run04_runtime_state_machine",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED" if reg_summary["all_passed"] else "FAILED_REGRESSION",
        "stdlib_isolated_verifier_and_stiffness_id": iso_ok,
        "full_regression_summary": reg_summary,
        "test_C_negative_microprobe": test_c_summary,
        "test_D_30step_three_mode_stress": test_d_summary,
        "artifacts_sha256": {
            "frozen_config.json": sha256_file(cfg_path),
            "test_C_negative_microprobe.csv": sha256_file(csv_c),
            "test_D_30step_stress.csv": sha256_file(csv_d),
            "verification_log.jsonl": sha256_file(verif_log_path),
            "stiffness_id.py": sha256_file(ROOT / "src/observers/stiffness_id.py"),
            "shield_proto.py": sha256_file(ROOT / "src/cbf/shield_proto.py"),
            "exact_cert.py": sha256_file(ROOT / "src/verifier/exact_cert.py"),
            "minimal_contact.py": sha256_file(ROOT / "src/models/minimal_contact.py"),
            "test_theorem5_runtime.py": sha256_file(ROOT / "tests/test_theorem5_runtime.py"),
        },
    }
    receipt_path = OUT_DIR / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RUN 04 SUMMARY ===")
    print("Full Regression:", json.dumps(reg_summary))
    print("\nTest C (Near-Saturation Negative Microprobe):")
    print(json.dumps(test_c_summary, indent=2))
    print("\nTest D (30-Step 3-Mode Stress Sequence):")
    print(json.dumps(test_d_summary, indent=2))


if __name__ == "__main__":
    main()
