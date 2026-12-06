"""Pure-Fraction conservative inner polyhedral approximation of the 3D Coulomb friction cone.

PURE PYTHON STDLIB ONLY (fractions.Fraction, ZERO numpy/scipy imports).

Implements Proposition 1 (CT-T T-S5):
  Approximates the exact 3D Euclidean friction cone:
      ||p_tau||_2 <= mu_min * p_n
  using an M-sided inscribed rational polygon (M = 8 or M = 16):
      a_j * f_tx + b_j * f_ty - (c_M * mu_min) * p_n <= 0,  j = 0..M-1.

Mathematical Soundness Guarantee (0% False-Safe in exact Q arithmetic):
  1. Every normal vector (a_j, b_j) is constructed via rational Weierstrass /
     Pythagorean parameterization:
         a(t) = (1 - t^2) / (1 + t^2),  b(t) = 2t / (1 + t^2)
     which satisfies a_j^2 + b_j^2 == Fraction(1) EXACTLY in Q.
  2. The rational contraction factor c_M > 0 is chosen strictly to satisfy:
         2 * c_M^2 <= 1 + (a_j * a_{j+1} + b_j * b_{j+1})  for all j
     which is equivalent to c_M <= cos(Delta_theta_j / 2) for every adjacent edge pair.
  3. Consequently, every vertex of the inscribed polygon satisfies ||v||_2 <= mu_min * p_n
     EXACTLY, proving Polygon subseteq Exact 3D Friction Cone with zero tolerance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class RationalFrictionPolygon:
    """Exact rational M-sided inner approximation of the unit disk / 3D friction cone."""

    M: int
    normals: Tuple[Tuple[Fraction, Fraction], ...]  # exact unit normals (a_j, b_j)
    c_M: Fraction                                    # exact lower bound c_M <= cos(pi/M)
    min_half_angle_cos_sq: Fraction                  # exact min_j (1 + v_j . v_{j+1}) / 2

    @property
    def theoretical_loss(self) -> float:
        return 1.0 - math.cos(math.pi / self.M)

    @property
    def rational_loss(self) -> float:
        return 1.0 - float(self.c_M)

    def check_point_in_polygon(
        self, f_tx: Fraction, f_ty: Fraction, p_n: Fraction, mu_min: Fraction
    ) -> bool:
        """Exact Fraction membership test in the conservative inner polygon."""
        rhs = self.c_M * mu_min * p_n
        return all(a * f_tx + b * f_ty <= rhs for a, b in self.normals)

    def check_point_in_exact_cone(
        self, f_tx: Fraction, f_ty: Fraction, p_n: Fraction, mu_min: Fraction
    ) -> bool:
        """Exact Fraction membership test in the true 3D Euclidean friction cone."""
        if p_n < 0:
            return False
        limit = mu_min * p_n
        return (f_tx * f_tx + f_ty * f_ty) <= (limit * limit)

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "M": self.M,
            "c_M_exact": f"{self.c_M.numerator}/{self.c_M.denominator}",
            "c_M_float": float(self.c_M),
            "rational_conservatism_loss_pct": round(self.rational_loss * 100.0, 4),
            "theoretical_loss_pct": round(self.theoretical_loss * 100.0, 4),
            "max_normal_denominator": max(
                max(a.denominator, b.denominator) for a, b in self.normals
            ),
        }


def _pythagorean_unit(t: Fraction) -> Tuple[Fraction, Fraction]:
    """Return exact rational unit vector (a, b) with a^2 + b^2 == 1."""
    t2 = t * t
    denom = Fraction(1) + t2
    return (Fraction(1) - t2) / denom, (Fraction(2) * t) / denom


def _exact_floor_sqrt_rational(val: Fraction, scale: int = 10000) -> Fraction:
    """Compute the largest k / scale <= sqrt(val) using exact integer arithmetic."""
    if val < 0:
        raise ValueError("Cannot take square root of negative Fraction")
    # Find largest integer k s.t. (k / scale)^2 <= val  <=>  k^2 * val.denominator <= val.numerator * scale^2
    num_scaled = val.numerator * (scale * scale)
    den = val.denominator
    k = math.isqrt(num_scaled // den)
    # Exact verification & adjustment (guards any edge case)
    while Fraction(k + 1, scale) ** 2 <= val:
        k += 1
    while Fraction(k, scale) ** 2 > val:
        k -= 1
    return Fraction(k, scale)


def build_rational_friction_polygon(M: int = 8) -> RationalFrictionPolygon:
    """Construct exact Pythagorean rational inner polygon for M in {8, 16} (or 4)."""
    z = Fraction(0)
    one = Fraction(1)
    neg = Fraction(-1)

    if M == 4:
        normals_list = [(one, z), (z, one), (neg, z), (z, neg)]
    elif M == 8:
        # Compact Pythagorean approximation for 45 deg: t = 12/29 -> (697/985, 696/985)
        a45, b45 = _pythagorean_unit(Fraction(12, 29))
        normals_list = [
            (one, z),
            (a45, b45),
            (z, one),
            (-b45, a45),
            (neg, z),
            (-a45, -b45),
            (z, neg),
            (b45, -a45),
        ]
    elif M == 16:
        # Compact Pythagorean approximations for 22.5, 45, 67.5 deg in first quadrant:
        # tan(pi/16)  ~ 0.198912 -> 19/96 (denom 9577) or 10/50? Better: 19/96 -> 0.19792, 40/201 -> 0.19900
        # tan(pi/8)   ~ 0.414214 -> 12/29
        # tan(3pi/16) ~ 0.668179 -> 2/3 (0.66667 -> denom 13!) or 139/208
        # Let's pick compact rationals with tiny denominators yet <0.02% angle error:
        #   22.5 deg: t = 20/101? tan(11.25 deg) = 0.19891237 -> 20/101 = 0.19802, 21/106 = 0.19811, 39/196 = 0.19898!
        #   Wait: 39/196 has denom 196 => 196^2 + 39^2 = 39937 (compact!).
        #   45.0 deg: t = 12/29 => 29^2 + 12^2 = 985.
        #   67.5 deg: complement of 22.5 deg -> swap (a22, b22) -> (b22, a22) (exact 90 - theta)!
        a22, b22 = _pythagorean_unit(Fraction(39, 196))
        a45, b45 = _pythagorean_unit(Fraction(12, 29))
        a67, b67 = b22, a22  # Exact reflection across 45 deg, still a^2 + b^2 == 1!
        normals_list = [
            (one, z),
            (a22, b22),
            (a45, b45),
            (a67, b67),
            (z, one),
            (-b22, a22),
            (-b45, a45),
            (-b67, a67),
            (neg, z),
            (-a22, -b22),
            (-a45, -b45),
            (-a67, -b67),
            (z, neg),
            (b22, -a22),
            (b45, -a45),
            (b67, -a67),
        ]
    else:
        raise ValueError(f"Unsupported M={M}; supported values are 4, 8, 16.")

    # Verify exact unit length a^2 + b^2 == 1 for every normal
    for a, b in normals_list:
        if a * a + b * b != one:
            raise AssertionError(f"Normal ({a}, {b}) is not an exact rational unit vector!")

    # Compute exact minimum half-angle cosine squared: min_j (1 + v_j . v_{j+1}) / 2
    min_cos_sq: Fraction | None = None
    for j in range(M):
        a1, b1 = normals_list[j]
        a2, b2 = normals_list[(j + 1) % M]
        cos_sq = (one + a1 * a2 + b1 * b2) / Fraction(2)
        if min_cos_sq is None or cos_sq < min_cos_sq:
            min_cos_sq = cos_sq
    assert min_cos_sq is not None

    # Exact conservative rational lower bound c_M <= sqrt(min_cos_sq)
    c_M = _exact_floor_sqrt_rational(min_cos_sq, scale=10000)

    poly = RationalFrictionPolygon(
        M=M,
        normals=tuple(normals_list),
        c_M=c_M,
        min_half_angle_cos_sq=min_cos_sq,
    )
    ok, msg = verify_inner_cone_soundness(poly)
    if not ok:
        raise AssertionError(f"Inner friction cone soundness check failed: {msg}")
    return poly


def verify_inner_cone_soundness(poly: RationalFrictionPolygon) -> Tuple[bool, str]:
    """Pure-Fraction zero-tolerance proof that every polygon vertex lies inside the unit disk."""
    one = Fraction(1)
    M = poly.M
    for j in range(M):
        a1, b1 = poly.normals[j]
        a2, b2 = poly.normals[(j + 1) % M]
        if a1 * a1 + b1 * b1 != one:
            return False, f"Normal {j} not unit length"
        # Intersection of a1 x + b1 y = c_M and a2 x + b2 y = c_M
        det = a1 * b2 - a2 * b1
        if det <= 0:
            return False, f"Adjacent normals {j}, {(j+1)%M} not strictly counter-clockwise (det={det})"
        vx = poly.c_M * (b2 - b1) / det
        vy = poly.c_M * (a1 - a2) / det
        r_sq = vx * vx + vy * vy
        if r_sq > one:
            return False, f"Vertex {j} outside unit disk: r^2 = {float(r_sq)} > 1"
    return True, "ALL_VERTICES_STRICTLY_INSIDE_EXACT_CONE"
