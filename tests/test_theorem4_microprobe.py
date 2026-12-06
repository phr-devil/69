"""Mandatory Theorem 4 (W=3 Online Stiffness ID & Active Microprobe) regression tests.

Verifies CT-T T-S3 mandatory tests:
  - Test A (Blind-probe nullspace degeneracy):
      Inject u_{n,t+1} = (alpha_z - c_z * beta_z) * u_{n,t} => Psi_u == 0
      (and near-nullspace |Psi_u| < 1e-12) => MUST trigger SINGULAR_BLIND_PROBE
      gate, refuse update, and preserve prior [K_env_min, K_env_max].
  - Test B (Counterexample A active blind-zone escape, T-S3 Section 3 exact rationals):
      F_max=10, mu_min=1/2, K_env in [100, 300], alpha_z=1/2, beta_z=1/4, c_z=1,
      delta=1/20, S_sat=(9,9), p_n=(4,4), k_true=200, P_req=9:
      t=0: Theorem 1 blind zone (Phi=-1 < 0) -> schedules safe microprobe u_p=1/400 <= 1/300.
      t=1: executes -u_p (zero net displacement).
      t=2: exact W=3 ID yields K_id = [152, 248] N/m, rho_K = 31/19 < 2,
           Phi = 7/19 > 0, and releases a 100% pure-Fraction-verified safe control law!
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cbf.shield_proto import ActiveMicroprobeShield, CertifiedShieldProto
from src.models.minimal_contact import MinimalContactParams
from src.observers.stiffness_id import (
    StiffnessIdConfig,
    compute_safe_microprobe_bound,
    identify_stiffness_w3,
)


def _sim_ts3_step(
    p: tuple[Fraction, Fraction],
    z: tuple[Fraction, Fraction],
    u_n: Fraction,
    k_true: Fraction,
    alpha_z: Fraction,
    beta_z: Fraction,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Exact T-S3 forward step: p_{t+1} = p_t + k * u_n, z_{t+1} = alpha_z * z_t + beta_z * p_t."""
    p_next = (p[0] + k_true * u_n, p[1] + k_true * u_n)
    z_next = (alpha_z * z[0] + beta_z * p[0], alpha_z * z[1] + beta_z * p[1])
    return p_next, z_next


def _sim_ts3_obs(
    p: tuple[Fraction, Fraction],
    z: tuple[Fraction, Fraction],
    c_z: Fraction,
    s_sat: tuple[Fraction, Fraction],
    noise: tuple[Fraction, Fraction] = (Fraction(0), Fraction(0)),
) -> list[Fraction]:
    """Exact T-S3 observation: y_i = clip(p_i + c_z * z_i + nu_i, 0, S_sat_i)."""
    out = []
    for i in (0, 1):
        val = p[i] + c_z * z[i] + noise[i]
        if val < 0:
            val = Fraction(0)
        elif val > s_sat[i]:
            val = s_sat[i]
        out.append(val)
    return out


class TestTheorem4Microprobe(unittest.TestCase):
    def test_stiffness_id_stdlib_isolation(self) -> None:
        code = (
            "import sys; import src.observers.stiffness_id; "
            "assert not [m for m in ('numpy','scipy','cvxpy') if m in sys.modules]; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_A_blind_probe_nullspace_degeneracy(self) -> None:
        """Inject exact nullspace excitation u_{n,t+1} = (alpha_z - c_z*beta_z)*u_{n,t}
        and near-nullspace |Psi_u| < 1e-12; verify singularity gate rejects update."""
        alpha_z = Fraction(1, 2)
        beta_z = Fraction(1, 4)
        c_z = Fraction(1)
        cfg = StiffnessIdConfig(
            alpha_z=alpha_z,
            beta_z=beta_z,
            c_z=c_z,
            delta=Fraction(1, 20),
            y_min=(Fraction(0), Fraction(0)),
            y_max=(Fraction(9), Fraction(9)),
        )
        k_prior_min = (Fraction(100), Fraction(100))
        k_prior_max = (Fraction(300), Fraction(300))

        # 1. Exact nullspace: u_{n,t+1} = (alpha_z - c_z * beta_z) * u_{n,t} = (1/4) * u_{n,t}
        u_t = Fraction(1, 200)
        u_t1 = (alpha_z - c_z * beta_z) * u_t  # exact 1/800 => Psi_u == 0

        p0 = (Fraction(4), Fraction(4))
        z0 = (Fraction(2), Fraction(2))
        y0 = _sim_ts3_obs(p0, z0, c_z, cfg.y_max)
        p1, z1 = _sim_ts3_step(p0, z0, u_t, Fraction(200), alpha_z, beta_z)
        y1 = _sim_ts3_obs(p1, z1, c_z, cfg.y_max)
        p2, z2 = _sim_ts3_step(p1, z1, u_t1, Fraction(200), alpha_z, beta_z)
        y2 = _sim_ts3_obs(p2, z2, c_z, cfg.y_max)

        res = identify_stiffness_w3(y0, y1, y2, u_t, u_t1, k_prior_min, k_prior_max, cfg)
        self.assertFalse(res.updated)
        self.assertEqual(res.status, "SINGULAR_BLIND_PROBE")
        self.assertEqual(res.psi_u, Fraction(0))
        self.assertEqual(res.k_env_min_new, k_prior_min)
        self.assertEqual(res.k_env_max_new, k_prior_max)
        self.assertEqual(res.rho_K_new, Fraction(3))

        # 2. Near-nullspace perturbation: |Psi_u| = 1e-13 < 1e-12
        u_t1_near = u_t1 + Fraction(1, 10**13)
        res_near = identify_stiffness_w3(y0, y1, y2, u_t, u_t1_near, k_prior_min, k_prior_max, cfg)
        self.assertFalse(res_near.updated)
        self.assertEqual(res_near.status, "SINGULAR_BLIND_PROBE")
        self.assertEqual(res_near.k_env_min_new, k_prior_min)
        self.assertEqual(res_near.k_env_max_new, k_prior_max)

    def test_B_counterexample_A_active_blind_zone_escape(self) -> None:
        """Exact T-S3 Section 3 rational active escape:
        t=0: blind zone (Phi=-1 < 0) -> u_p = 1/400 <= u_{p,crush} = 1/300
        t=1: -u_p (zero net displacement)
        t=2: K_id = [152, 248], rho_K = 31/19 < 2, Phi = 7/19 > 0, safe control certified!"""
        alpha_z = Fraction(1, 2)
        beta_z = Fraction(1, 4)
        c_z = Fraction(1)
        delta = Fraction(1, 20)
        s_sat = (Fraction(9), Fraction(9))
        k_true = Fraction(200)
        p_req = Fraction(9)
        u_p = Fraction(1, 400)

        # Verify exact safe microprobe upper bound u_{p,crush} = (10 - 8) / (2 * 300) = 1/300
        u_p_crush = compute_safe_microprobe_bound(
            f_max_total=Fraction(10),
            p_n_max=Fraction(8),
            k_env_max=(Fraction(300), Fraction(300)),
        )
        self.assertEqual(u_p_crush, Fraction(1, 300))
        self.assertLessEqual(u_p, u_p_crush)

        # Omniscient normal/tangential state (p_n=(4,4), p_tau=(9/4,9/4)) with T-S3 hysteresis
        z = Fraction(0)
        x_lo = (Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4), Fraction(0), Fraction(0))
        x_hi = (Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4), Fraction(6), Fraction(6))
        params = MinimalContactParams(
            alpha_n=z,
            gamma_h=z,
            alpha_t=z,
            alpha_h=z,
            beta_n1=Fraction(100),
            beta_n2=Fraction(100),
            beta_t1=z,
            beta_t2=z,
            c_h=c_z,
            hyst_alpha_z=alpha_z,
            hyst_beta_z=beta_z,
            obs_p_scale=Fraction(1),
            noise_bound=(delta, delta, z, z),
            y_min=(z, z, Fraction(-10), Fraction(-10)),
            y_max=(s_sat[0], s_sat[1], Fraction(10), Fraction(10)),
            d_max=(z, z, z, z, z, z),
            x_lo=x_lo,
            x_hi=x_hi,
            u_lo=(Fraction(-1), z),
            u_hi=(Fraction(1), z),
            f_max_total=Fraction(10),
            f_min_taxel=z,
            mu=Fraction(1, 2),
            k_env_min=(Fraction(100), Fraction(100)),
            k_env_max=(Fraction(300), Fraction(300)),
            k_env_true=(k_true, k_true),
        )
        id_cfg = StiffnessIdConfig(
            alpha_z=alpha_z,
            beta_z=beta_z,
            c_z=c_z,
            delta=delta,
            y_min=(z, z),
            y_max=s_sat,
        )
        shield = CertifiedShieldProto(params)
        active = ActiveMicroprobeShield(shield=shield, id_cfg=id_cfg, u_p_override=u_p)

        # True physical contact state at t=0: p_n=(4,4), steady-state hysteresis z=(2,2)
        p0 = (Fraction(4), Fraction(4))
        z0 = (Fraction(2), Fraction(2))
        y0_n = _sim_ts3_obs(p0, z0, c_z, s_sat)
        y0_full = [y0_n[0], y0_n[1], Fraction(9, 4), Fraction(9, 4)]

        # --- t = 0: Blind zone detected (Phi = -1 < 0) -> triggers microprobe Step 1 (+1/400) ---
        u_nom = [Fraction(1, 200), Fraction(0)]
        step0 = active.step(y_window=[y0_full], u_nom=u_nom, p_req_override=p_req)
        self.assertEqual(step0.mode, "MICROPROBE_STEP1")
        self.assertEqual(step0.status, "MICROPROBE")
        self.assertEqual(step0.u_out, [Fraction(1, 400), Fraction(0)])
        self.assertEqual(step0.microprobe_u_p_crush, Fraction(1, 300))
        self.assertIsNotNone(step0.shield_decision)
        self.assertEqual(step0.shield_decision.status, "ABSTAIN")
        self.assertEqual(step0.shield_decision.nogo_gate_report.phi, Fraction(-1))

        # Advance true physical plant with u_0 = +1/400
        p1, z1 = _sim_ts3_step(p0, z0, step0.u_out[0], k_true, alpha_z, beta_z)
        self.assertEqual(p1, (Fraction(9, 2), Fraction(9, 2)))  # 4.5 + 4.5 = 9.0 <= 10 (no crush!)
        y1_n = _sim_ts3_obs(p1, z1, c_z, s_sat)
        y1_full = [y1_n[0], y1_n[1], Fraction(9, 4), Fraction(9, 4)]

        # --- t = 1: Executes microprobe Step 2 (-1/400, zero net displacement) ---
        step1 = active.step(y_window=[y1_full], u_nom=u_nom, p_req_override=p_req)
        self.assertEqual(step1.mode, "MICROPROBE_STEP2")
        self.assertEqual(step1.status, "MICROPROBE")
        self.assertEqual(step1.u_out, [Fraction(-1, 400), Fraction(0)])

        # Advance true physical plant with u_1 = -1/400 -> returns exactly to p_2 = (4, 4)
        p2, z2 = _sim_ts3_step(p1, z1, step1.u_out[0], k_true, alpha_z, beta_z)
        self.assertEqual(p2, (Fraction(4), Fraction(4)))
        y2_n = _sim_ts3_obs(p2, z2, c_z, s_sat)
        y2_full = [y2_n[0], y2_n[1], Fraction(9, 4), Fraction(9, 4)]

        # --- t = 2: Completes W=3 ID -> [152, 248], rho_K=31/19, Phi=7/19 > 0, SAFE/CORRECTED! ---
        step2 = active.step(y_window=[y2_full], u_nom=u_nom, p_req_override=p_req)
        self.assertEqual(step2.mode, "POST_PROBE_RECOVERED")
        self.assertIsNotNone(step2.stiffness_id_result)
        id_res = step2.stiffness_id_result
        self.assertTrue(id_res.updated)
        self.assertEqual(id_res.psi_u, Fraction(-1, 320))
        self.assertEqual(id_res.eps_k, Fraction(48))
        self.assertEqual(id_res.k_env_min_new, (Fraction(152), Fraction(152)))
        self.assertEqual(id_res.k_env_max_new, (Fraction(248), Fraction(248)))
        self.assertEqual(id_res.rho_K_new, Fraction(31, 19))
        self.assertLess(id_res.rho_K_new, Fraction(2))

        # Verify shield escaped blind zone and passed 100% pure-Fraction certificate
        self.assertIn(step2.status, ("SAFE", "CORRECTED"))
        self.assertIsNotNone(step2.shield_decision)
        self.assertIsNotNone(step2.shield_decision.nogo_gate_report)
        self.assertEqual(step2.shield_decision.nogo_gate_report.phi, Fraction(7, 19))
        self.assertIsNotNone(step2.shield_decision.safe_cert_report)
        self.assertTrue(step2.shield_decision.safe_cert_report.passed)
        self.assertIsNotNone(step2.u_out)

        # Verify physical next state under released action satisfies both F_max and friction cone
        p3, _ = _sim_ts3_step(p2, z2, step2.u_out[0], k_true, alpha_z, beta_z)
        self.assertLessEqual(p3[0] + p3[1], Fraction(10))
        self.assertGreaterEqual(p3[0], Fraction(9, 2))
        self.assertGreaterEqual(p3[1], Fraction(9, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
