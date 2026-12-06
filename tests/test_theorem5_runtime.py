"""Mandatory Theorem 5 (Negative Microprobe & 3-Mode Runtime State Machine) regression tests.

Verifies CT-T T-S4 final acceptance tests:
  - Test C (Near-saturation negative microprobe):
      Initial state near upper saturation threshold (y_n approx S_sat - 2.1*delta)
      with ample anti-slip margin -> system automatically selects NEGATIVE microprobe
      (-u_p, +u_p) with u_p <= u_{p,slip}, avoids saturation completely, contracts
      [K_env_min, K_env_max], and passes 100% pure-Fraction verification.
  - Test D (30-step 3-Mode Runtime State Machine mixed stress test):
      Mode 1 (normal safe grasp) -> Mode 2 (lookahead warning triggers W=3 microprobe
      after W>=2 warmup) -> Mode 1 (load spike safely passed after stiffness contraction)
      -> Mode 3 (extreme unrecoverable overload triggers strict ABSTAIN).
      Verifies False-Safe = 0, crush = 0, slip = 0, clear mode transition audit log,
      and 100% pure-Fraction verification.
"""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.shield_proto import (
    MODE_1_NORMAL,
    MODE_2_MICROPROBE,
    MODE_3_ABSTAIN,
    CTShieldRuntime,
    CertifiedShieldProto,
)
from src.models.minimal_contact import MinimalContactModel, MinimalContactParams
from src.observers.stiffness_id import StiffnessIdConfig


def _build_ts4_system(
    s_sat: tuple[Fraction, Fraction],
    k_true: tuple[Fraction, Fraction] = (Fraction(220), Fraction(210)),
) -> tuple[MinimalContactParams, MinimalContactModel, StiffnessIdConfig]:
    z = Fraction(0)
    alpha_z = Fraction(1, 2)
    beta_z = Fraction(1, 4)
    c_z = Fraction(1)
    delta_n = Fraction(1, 20)  # 0.05 N
    delta_t = Fraction(1, 50)  # 0.02 N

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
        u_lo=(Fraction(-1, 50), Fraction(-2)),
        u_hi=(Fraction(1, 50), Fraction(2)),
        f_max_total=Fraction(10),
        f_min_taxel=Fraction(1, 2),
        mu=Fraction(1, 2),
        k_env_min=(Fraction(100), Fraction(100)),
        k_env_max=(Fraction(300), Fraction(300)),
        k_env_true=k_true,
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
    return params, MinimalContactModel(params), id_cfg


class TestTheorem5Runtime(unittest.TestCase):
    def test_C_near_saturation_negative_microprobe(self) -> None:
        """Near upper saturation (y_n approx S_sat - 2.1*delta) with ample anti-slip margin:
        system must automatically route to NEGATIVE microprobe (-u_p, +u_p), avoid saturation,
        contract stiffness interval, and pass 100% pure-Fraction verification."""
        delta = Fraction(1, 20)  # 0.05 N
        # Steady-state p_n = 3.93 N, z = 1.965 N => y_n = 5.895 N = 6.0 - 2.1 * 0.05!
        s_sat = (Fraction(6), Fraction(6))
        params, model, id_cfg = _build_ts4_system(s_sat=s_sat, k_true=(Fraction(220), Fraction(210)))
        shield = CertifiedShieldProto(params)
        runtime = CTShieldRuntime(
            shield=shield,
            id_cfg=id_cfg,
            eta=Fraction(1),
            min_warmup_window=2,
            margin_ratio=Fraction(1, 2),
            tau_fb_ms=None,  # Functional correctness unit test (disable wall-clock jitter flake)
        )

        # Initial state: p_n = (3.93, 3.93), p_tau = (0.4, 0.4), z = (1.965, 1.965)
        # => y_n = 3.93 + 1.965 = 5.895 = S_sat - 2.1 * delta (strictly unsaturated, near ceiling!)
        # => anti-slip requirement p_{ni,req} = 0.4 / 0.5 = 0.8 N << 3.93 N (ample margin!)
        x = [
            Fraction(393, 100),
            Fraction(393, 100),
            Fraction(2, 5),
            Fraction(2, 5),
            Fraction(393, 200),
            Fraction(393, 200),
        ]
        # Pre-populate 2 steady-state warmup observations in sensor buffer (W >= 2 ready)
        y_hist: List[List[Fraction]] = []
        u_hist: List[List[Fraction]] = []
        zero_noise = [Fraction(0)] * 4
        for _ in range(2):
            y_w, flags_w = model.observe(x, zero_noise)
            self.assertTrue(all(f == "NORMAL" for f in flags_w))
            y_hist.append(y_w)
            u_hist.append([Fraction(0), Fraction(0)])
            x = model.step(x, [Fraction(0), Fraction(0)])

        # Step 0 & Step 1: Normal steady grasp in Mode 1 (no lookahead alarm yet)
        for k in range(2):
            y_k, flags_k = model.observe(x, zero_noise)
            self.assertTrue(all(f == "NORMAL" for f in flags_k))
            y_hist.append(y_k)
            res = runtime.step(
                y_window=list(reversed(y_hist[-3:])),
                u_nom=[Fraction(0), Fraction(0)],
                u_prev_window=list(reversed(u_hist[-2:])),
                p_req_now=Fraction(2),
                p_req_fut=Fraction(2),
            )
            self.assertEqual(res.curr_mode, MODE_1_NORMAL)
            self.assertTrue(res.shield_decision.safe_cert_report.passed)
            x = model.step(x, res.u_out)
            u_hist.append(res.u_out)

        # Step 2: Lookahead alarm (p_req_fut = 8.4 -> Phi_fut < eta while Phi_now >= 0)
        # Because y_n = 5.895 is 2.1*delta from S_sat=6.0, positive probe would saturate!
        # System MUST select NEGATIVE microprobe (-u_p, +u_p).
        y2, flags2 = model.observe(x, zero_noise)
        self.assertTrue(all(f == "NORMAL" for f in flags2))
        y_hist.append(y2)
        res2 = runtime.step(
            y_window=list(reversed(y_hist[-3:])),
            u_nom=[Fraction(0), Fraction(0)],
            u_prev_window=list(reversed(u_hist[-2:])),
            p_req_now=Fraction(2),
            p_req_fut=Fraction(42, 5),  # 8.4 N lookahead
        )
        self.assertEqual(res2.curr_mode, MODE_2_MICROPROBE)
        self.assertEqual(res2.status, "MICROPROBE")
        self.assertEqual(res2.probe_direction, "NEGATIVE")
        self.assertIsNotNone(res2.u_out)
        self.assertLess(res2.u_out[0], Fraction(0))  # Negative step 1: -u_p
        self.assertLessEqual(res2.probe_u_p, res2.probe_u_bound)
        self.assertTrue(res2.shield_decision.safe_cert_report.passed)

        x = model.step(x, res2.u_out)
        u_hist.append(res2.u_out)
        ok_gt, _ = model.check_safety(x)
        self.assertTrue(ok_gt)

        # Step 3: Negative microprobe step 2 (+u_p, zero net displacement), zero saturation
        y3, flags3 = model.observe(x, zero_noise)
        self.assertTrue(all(f == "NORMAL" for f in flags3))
        y_hist.append(y3)
        res3 = runtime.step(
            y_window=list(reversed(y_hist[-3:])),
            u_nom=[Fraction(0), Fraction(0)],
            u_prev_window=list(reversed(u_hist[-2:])),
            p_req_now=Fraction(2),
            p_req_fut=Fraction(42, 5),
        )
        self.assertEqual(res3.curr_mode, MODE_2_MICROPROBE)
        self.assertEqual(res3.probe_direction, "NEGATIVE")
        self.assertGreater(res3.u_out[0], Fraction(0))  # Step 2: +u_p
        self.assertEqual(res3.u_out[0], -res2.u_out[0])  # Exact zero net displacement
        self.assertTrue(res3.shield_decision.safe_cert_report.passed)

        x = model.step(x, res3.u_out)
        u_hist.append(res3.u_out)
        ok_gt, _ = model.check_safety(x)
        self.assertTrue(ok_gt)

        # Step 4: W=3 ID completes -> stiffness contracted, returns to MODE_1_NORMAL
        y4, flags4 = model.observe(x, zero_noise)
        self.assertTrue(all(f == "NORMAL" for f in flags4))
        y_hist.append(y4)
        res4 = runtime.step(
            y_window=list(reversed(y_hist[-3:])),
            u_nom=[Fraction(0), Fraction(0)],
            u_prev_window=list(reversed(u_hist[-2:])),
            p_req_now=Fraction(2),
            p_req_fut=Fraction(42, 5),
        )
        self.assertIsNotNone(res4.stiffness_id_result)
        self.assertTrue(res4.stiffness_id_result.updated)
        self.assertLess(res4.rho_K_after, Fraction(2))
        # True stiffness (220, 210) must lie strictly inside contracted certified interval
        self.assertLessEqual(shield.k_env_min[0], Fraction(220))
        self.assertGreaterEqual(shield.k_env_max[0], Fraction(220))
        self.assertLessEqual(shield.k_env_min[1], Fraction(210))
        self.assertGreaterEqual(shield.k_env_max[1], Fraction(210))
        self.assertEqual(res4.curr_mode, MODE_1_NORMAL)
        self.assertTrue(res4.shield_decision.safe_cert_report.passed)

    def test_D_30step_three_mode_stress_sequence(self) -> None:
        """30-step mixed stress test covering Mode 1 -> Mode 2 -> Mode 1 -> Mode 3
        with False-Safe = 0, crush = 0, slip = 0, and 100% pure-Fraction verification."""
        s_sat = (Fraction(19, 2), Fraction(19, 2))  # 9.5 N
        params, model, id_cfg = _build_ts4_system(s_sat=s_sat, k_true=(Fraction(230), Fraction(220)))
        shield = CertifiedShieldProto(params)
        runtime = CTShieldRuntime(
            shield=shield,
            id_cfg=id_cfg,
            eta=Fraction(1, 2),
            min_warmup_window=2,
            margin_ratio=Fraction(3, 4),
            max_probes=2,
            tau_fb_ms=None,  # Functional correctness unit test (disable wall-clock jitter flake)
        )

        # Steady initial grasp p_n = (3.4, 3.4), p_tau = (0.4, 0.4), z = (1.7, 1.7)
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
        # Pre-populate 2 steady-state warmup frames in sensor buffer
        for _ in range(2):
            y_w, _ = model.observe(x, [Fraction(0)] * 4)
            y_hist.append(y_w)
            u_hist.append([Fraction(0), Fraction(0)])
            x = model.step(x, [Fraction(0), Fraction(0)])

        modes_seen: List[str] = []
        false_safe_count = 0
        crush_count = 0
        slip_count = 0

        for k in range(30):
            noise_k = [
                Fraction(1, 100) if k % 2 == 0 else Fraction(-1, 100),
                Fraction(-1, 100) if k % 3 == 0 else Fraction(1, 100),
                Fraction(1, 200),
                Fraction(-1, 200),
            ]
            y_k, _ = model.observe(x, noise_k)
            y_hist.append(y_k)
            W_eff = min(3, len(y_hist))
            y_win = list(reversed(y_hist[-W_eff:]))
            u_prev_win = list(reversed(u_hist[-(W_eff - 1) :])) if W_eff >= 2 else []

            # 4-phase 30-step schedule:
            if k < 6:
                # Phase 1: Normal safe grasp (Mode 1) — gentle grasp buildup (~7.3 N total)
                u_nom = [Fraction(1, 5000), Fraction(1, 10)]
                p_req_now = Fraction(4)
                p_req_fut = Fraction(5)
            elif k < 10:
                # Phase 2: Lookahead warning (Phi_now >= 0, Phi_fut < eta) -> triggers Mode 2 microprobe
                u_nom = [Fraction(1, 5000), Fraction(1, 20)]
                p_req_now = Fraction(5)
                p_req_fut = Fraction(43, 5)  # 8.6 N upcoming load spike!
            elif k < 22:
                # Phase 3: High load spike passed safely in Mode 1 after stiffness contraction
                u_nom = [Fraction(1, 2000) if k < 14 else Fraction(-1, 2000), Fraction(1, 10) if k < 16 else Fraction(-1, 10)]
                p_req_now = Fraction(43, 5) if k < 16 else Fraction(7)
                p_req_fut = Fraction(43, 5) if k < 15 else Fraction(7)
            else:
                # Phase 4: Extreme unrecoverable overload (P_req_now = 10.5 > F_max = 10) -> Mode 3 ABSTAIN
                u_nom = [Fraction(1, 200), Fraction(1, 2)]
                p_req_now = Fraction(21, 2)  # 10.5 N > F_max = 10 N!
                p_req_fut = Fraction(21, 2)

            res = runtime.step(
                y_window=y_win,
                u_nom=u_nom,
                u_prev_window=u_prev_win,
                p_req_now=p_req_now,
                p_req_fut=p_req_fut,
            )
            modes_seen.append(res.curr_mode)

            if res.status in ("SAFE", "CORRECTED", "MICROPROBE"):
                if res.shield_decision is None or res.shield_decision.safe_cert_report is None or not res.shield_decision.safe_cert_report.passed:
                    false_safe_count += 1
                u_exec = res.u_out
            else:
                u_exec = [Fraction(0), Fraction(0)]

            x = model.step(x, u_exec, clamp_normal_nonneg=True)
            u_hist.append(u_exec)

            if (x[0] + x[1]) > params.f_max_total:
                crush_count += 1
            if x[0] < params.f_min_taxel or x[1] < params.f_min_taxel or abs(x[2]) > params.mu * x[0] or abs(x[3]) > params.mu * x[1]:
                slip_count += 1

        # Verify zero physical violations and zero false-safe
        self.assertEqual(false_safe_count, 0)
        self.assertEqual(crush_count, 0)
        self.assertEqual(slip_count, 0)

        # Verify all 3 modes visited and full Mode 1 -> Mode 2 -> Mode 1 -> Mode 3 chain
        self.assertIn(MODE_1_NORMAL, modes_seen)
        self.assertIn(MODE_2_MICROPROBE, modes_seen)
        self.assertIn(MODE_3_ABSTAIN, modes_seen)
        self.assertLess(shield.params.rho_K(), Fraction(2))

        first_m2 = modes_seen.index(MODE_2_MICROPROBE)
        first_m1_after_m2 = next(i for i in range(first_m2 + 1, 30) if modes_seen[i] == MODE_1_NORMAL)
        first_m3 = modes_seen.index(MODE_3_ABSTAIN)
        self.assertGreater(first_m2, 0)
        self.assertGreater(first_m1_after_m2, first_m2)
        self.assertGreater(first_m3, first_m1_after_m2)
        # All Phase 4 overload steps (22..29) MUST be Mode 3 ABSTAIN
        for k in range(22, 30):
            self.assertEqual(modes_seen[k], MODE_3_ABSTAIN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
