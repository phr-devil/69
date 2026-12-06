"""Mandatory Theorem 1 (Safety Control Blind-Zone No-Go) regression tests.

Verifies both exact rational counterexamples from CT-T T-S1:
  - Counterexample A (Omniscient stiffness blind zone):
      F_max=10, mu_min=1/2, K=I_2, S_sat=(4,4), delta=1/2,
      K_env in [100, 300] (rho_K=3), exact p_n=(4,4), p_tau=(9/4, 9/4)
      => P_req = 9, Phi = (10 - 8) - 3*(9 - 8) = -1 < 0 => MUST ABSTAIN.
  - Counterexample B (Saturation-induced blind zone):
      Same params, K_env = 100 (rho_K=1), y_t=(4,4) saturated, P_req = 8
      => P_{n,min} = 7, P_{n,max} = 10, Phi = (10 - 10) - 1*(8 - 7) = -1 < 0 => MUST ABSTAIN.
  - Tight feasibility boundary (rho_K=2 on Counterexample A):
      Phi = (10 - 8) - 2*(9 - 8) = 0 >= 0 => u_n = 1/200 MUST PASS exact Fraction cert.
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

from src.cbf.shield_proto import CertifiedShieldProto
from src.models.minimal_contact import MinimalContactParams
from src.verifier.exact_cert import evaluate_theorem1_gate


def _make_theorem1_params(
    k_lo: Fraction,
    k_hi: Fraction,
    x_lo: tuple[Fraction, ...],
    x_hi: tuple[Fraction, ...],
) -> MinimalContactParams:
    z = Fraction(0)
    return MinimalContactParams(
        alpha_n=z,
        gamma_h=z,
        alpha_t=z,
        alpha_h=z,
        beta_n1=k_lo,
        beta_n2=k_lo,
        beta_t1=z,
        beta_t2=z,
        c_h=z,  # K = I_2 direct normal observation
        noise_bound=(Fraction(1, 2), Fraction(1, 2), z, z),
        y_min=(z, z, Fraction(-10), Fraction(-10)),
        y_max=(Fraction(4), Fraction(4), Fraction(10), Fraction(10)),  # S_sat = (4, 4)
        d_max=(z, z, z, z, z, z),
        x_lo=x_lo,
        x_hi=x_hi,
        u_lo=(Fraction(-1), z),
        u_hi=(Fraction(1), z),
        f_max_total=Fraction(10),
        f_min_taxel=z,
        mu=Fraction(1, 2),
        k_env_min=(k_lo, k_lo),
        k_env_max=(k_hi, k_hi),
        k_env_true=(k_lo, k_lo),
    )


class TestTheorem1Regression(unittest.TestCase):
    def test_verifier_stdlib_isolation(self) -> None:
        code = (
            "import sys; import src.verifier.exact_cert; "
            "assert not [m for m in ('numpy','scipy','cvxpy') if m in sys.modules]; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_counterexample_A_omniscient_stiffness_blind_zone(self) -> None:
        # 1. Exact pure-Fraction Theorem 1 gate check
        gate = evaluate_theorem1_gate(
            f_max_total=Fraction(10),
            p_n_min=Fraction(8),
            p_n_max=Fraction(8),
            p_req=Fraction(9),
            k_env_min=(Fraction(100), Fraction(100)),
            k_env_max=(Fraction(300), Fraction(300)),
        )
        self.assertFalse(gate.feasible)
        self.assertEqual(gate.rho_K, Fraction(3))
        self.assertEqual(gate.phi, Fraction(-1))

        # 2. Full shield check (omniscient exact state p_n=(4,4), p_tau=(9/4, 9/4))
        exact_x = (Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4), Fraction(4), Fraction(4))
        params = _make_theorem1_params(
            k_lo=Fraction(100),
            k_hi=Fraction(300),
            x_lo=exact_x,
            x_hi=exact_x,
        )
        shield = CertifiedShieldProto(params)
        y_obs = [Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4)]

        # 2a. With Pre-Shield Gate active (p_req_override=9)
        dec_gated = shield.evaluate(
            y_window=[y_obs],
            u_nom=[Fraction(1, 200), Fraction(0)],
            p_req_override=Fraction(9),
        )
        self.assertEqual(dec_gated.status, "ABSTAIN")
        self.assertEqual(dec_gated.abstain_reason, "THEOREM1_NOGO_BLIND_ZONE")
        self.assertIsNotNone(dec_gated.nogo_gate_report)
        self.assertEqual(dec_gated.nogo_gate_report.phi, Fraction(-1))

        # 2b. Even WITHOUT Pre-Shield Gate override, underlying interval-stiffness QP MUST ABSTAIN
        dec_qp = shield.evaluate(
            y_window=[y_obs],
            u_nom=[Fraction(1, 200), Fraction(0)],
            p_req_override=None,
        )
        self.assertEqual(dec_qp.status, "ABSTAIN")
        self.assertIsNone(dec_qp.u_out)

    def test_counterexample_B_saturation_induced_blind_zone(self) -> None:
        # 1. Exact pure-Fraction Theorem 1 gate check:
        #    y_t=(4,4) saturated with delta=1/2 => p_ni >= 7/2 => P_{n,min} = 7;
        #    physical safe prior p_ni <= 5 => P_{n,max} = 10; P_req = 8; rho_K = 1
        #    => Phi = (10 - 10) - 1*(8 - 7) = -1 < 0
        gate = evaluate_theorem1_gate(
            f_max_total=Fraction(10),
            p_n_min=Fraction(7),
            p_n_max=Fraction(10),
            p_req=Fraction(8),
            k_env_min=(Fraction(100), Fraction(100)),
            k_env_max=(Fraction(100), Fraction(100)),
        )
        self.assertFalse(gate.feasible)
        self.assertEqual(gate.rho_K, Fraction(1))
        self.assertEqual(gate.phi, Fraction(-1))

        # 2. Full shield check with saturated observation y_t=(4,4) and p_tau=(2,2) (P_req=8)
        params = _make_theorem1_params(
            k_lo=Fraction(100),
            k_hi=Fraction(100),
            x_lo=(Fraction(0), Fraction(0), Fraction(2), Fraction(2), Fraction(0), Fraction(0)),
            x_hi=(Fraction(5), Fraction(5), Fraction(2), Fraction(2), Fraction(5), Fraction(5)),
        )
        shield = CertifiedShieldProto(params)
        y_obs = [Fraction(4), Fraction(4), Fraction(2), Fraction(2)]

        # 2a. With Pre-Shield Gate active (p_req_override=8)
        dec_gated = shield.evaluate(
            y_window=[y_obs],
            u_nom=[Fraction(1, 200), Fraction(0)],
            p_req_override=Fraction(8),
        )
        self.assertEqual(dec_gated.status, "ABSTAIN")
        self.assertEqual(dec_gated.abstain_reason, "THEOREM1_NOGO_BLIND_ZONE")
        self.assertIsNotNone(dec_gated.nogo_gate_report)
        self.assertEqual(dec_gated.nogo_gate_report.phi, Fraction(-1))

        # 2b. Even WITHOUT Pre-Shield Gate override, underlying QP MUST ABSTAIN
        dec_qp = shield.evaluate(
            y_window=[y_obs],
            u_nom=[Fraction(1, 200), Fraction(0)],
            p_req_override=None,
        )
        self.assertEqual(dec_qp.status, "ABSTAIN")
        self.assertIsNone(dec_qp.u_out)

    def test_tight_feasibility_boundary_rho_K_2_passes(self) -> None:
        # At rho_K = 2 (K_env in [100, 200]), Phi = (10-8) - 2*(9-8) = 0 >= 0.
        # u_n = 1/200 gives p_n_next in [4.5, 5.0] per taxel => total in [9, 10] <= 10 and >= 9!
        exact_x = (Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4), Fraction(4), Fraction(4))
        params = _make_theorem1_params(
            k_lo=Fraction(100),
            k_hi=Fraction(200),
            x_lo=exact_x,
            x_hi=exact_x,
        )
        shield = CertifiedShieldProto(params)
        y_obs = [Fraction(4), Fraction(4), Fraction(9, 4), Fraction(9, 4)]
        dec = shield.evaluate(
            y_window=[y_obs],
            u_nom=[Fraction(1, 200), Fraction(0)],
            p_req_override=Fraction(9),
        )
        self.assertEqual(dec.status, "SAFE")
        self.assertIsNotNone(dec.nogo_gate_report)
        self.assertEqual(dec.nogo_gate_report.phi, Fraction(0))
        self.assertIsNotNone(dec.safe_cert_report)
        self.assertTrue(dec.safe_cert_report.passed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
