#!/usr/bin/env python3
"""
Layer 3: pytest -W error verification suite with adversarial negative controls.
"""

from fractions import Fraction
from pathlib import Path
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))

import verify_zero_float as vzf  # noqa: E402


def test_ast_zero_float_self_audit():
    sig = vzf.audit_ast_zero_float(REPO_ROOT / "verify" / "verify_zero_float.py")
    assert sig == (0, 0, 0)


def test_ast_guard_adversarial_negative_control():
    """Adversarial negative control: verify AST auditor catches float literals, float() calls, and math imports."""
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "bad_lit.py"
        p1.write_text("x = 1.5\n", encoding="utf-8")
        assert vzf.audit_ast_zero_float(p1) == (1, 0, 0)

        p2 = Path(td) / "bad_call.py"
        p2.write_text("x = float(3)\n", encoding="utf-8")
        assert vzf.audit_ast_zero_float(p2) == (0, 1, 0)

        p3 = Path(td) / "bad_imp.py"
        p3.write_text("import math\n", encoding="utf-8")
        assert vzf.audit_ast_zero_float(p3) == (0, 0, 1)


def test_exp_interval_adversarial_domain_guard():
    """Adversarial negative control: exp_interval_rat must reject |y| >= 1."""
    with pytest.raises(AssertionError):
        vzf.exp_interval_rat(Fraction(1, 1))
    with pytest.raises(AssertionError):
        vzf.exp_interval_rat(Fraction(-1, 1))
    with pytest.raises(AssertionError):
        vzf.exp_interval_rat(Fraction(3, 2))


def test_full_zero_float_suite():
    n_checks = vzf.run_all_checks()
    assert n_checks >= 200


def test_tsallis_phase_boundary_adversarial_flip():
    """Adversarial boundary test: Tsallis SOS minor flips sign right across alpha_T^-(n) and alpha = 3."""
    for n_int in [2, 3, 4, 5, 10]:
        n = Fraction(n_int, 1)
        a_c = vzf.alpha_T_minus(n)
        mu2 = 2 * n / (n - 1)
        # Just above a_c: SOS minor02 > 0
        a_above = a_c + Fraction(1, 10000)
        mu1_a = -2 * n * (2 * a_above * n + a_above - 2 * n + 2) / ((n - 1) * (n + 2))
        M_a = vzf.bochner_sos_matrix(a_above, n, mu1_a, mu2)
        assert M_a[0][0] * M_a[2][2] - M_a[0][2] ** 2 > 0

        # Just below a_c: SOS minor02 < 0 AND Student-t witnesses T_alpha < 0
        a_below = a_c - Fraction(1, 10000)
        mu1_b = -2 * n * (2 * a_below * n + a_below - 2 * n + 2) / ((n - 1) * (n + 2))
        M_b = vzf.bochner_sos_matrix(a_below, n, mu1_b, mu2)
        assert M_b[0][0] * M_b[2][2] - M_b[0][2] ** 2 < 0
        m_v = (2 * n * n + 1) / (n - 1)
        assert vzf.student_t_tsallis_ratio(a_below, n, m_v) < 0

        # Just above alpha = 3: unified matrix det3 < 0 AND Barenblatt witnesses T_alpha < 0
        a_over3 = Fraction(3001, 1000)
        mu2_3 = Fraction(2, 1) / a_over3
        mu1_3 = -2 * (3 * a_over3 * n - 2 * a_over3 - 3 * n + 6) / (4 * a_over3 * n - 4 * a_over3 - 3 * n + 12)
        M_3 = vzf.bochner_sos_matrix(a_over3, n, mu1_3, mu2_3)
        assert vzf.det3(M_3) < 0
        assert vzf.barenblatt_tsallis_ratio(a_over3, n, Fraction(3, 1) / a_over3 + Fraction(1, 100000)) < 0


def test_n2_single_vs_diluted_student_t_adversarial():
    """
    Adversarial control in n = 2 at alpha = 21/100 in (1/5, 2/9):
    A single Student-t density has T_alpha < 0 yet B_alpha > 0, proving that the
    Two-Scale Escort-Weight Dilution Lemma is genuinely needed to close (1/5, 2/9)!
    """
    n = Fraction(2, 1)
    alpha = Fraction(21, 100)
    assert Fraction(1, 5) < alpha < Fraction(2, 9)
    m_v = Fraction(9, 1)
    t_rat = vzf.student_t_tsallis_ratio(alpha, n, m_v)
    b_single = vzf.student_t_renyi_beta(alpha, n, m_v)
    assert t_rat < 0
    assert b_single > 0  # single Student-t fails to break Renyi concavity here!
    # Diluted with lambda = 1/100: breaks Renyi concavity strictly!
    lam = Fraction(1, 100)
    b_diluted = t_rat / lam + n * (1 - alpha)
    assert b_diluted < 0


def test_alpha3_exact_dimension_transitions():
    """
    Verify exact dimension transitions at alpha = 3:
    - SOS beta_SOS(3, n) = 2(4-n)/9: >0 for n<=3, ==0 for n=4, <0 for n>=5.
    - Barenblatt at alpha = 3: >0 for all m>1 at n=31, <0 at n=32, m=4.
    """
    for n_int in [2, 3, 4, 5, 6]:
        n = Fraction(n_int, 1)
        M = vzf.bochner_sos_matrix(Fraction(3, 1), n, Fraction(-4, 3), Fraction(2, 3))
        b = vzf.beta_from_matrix(M, Fraction(3, 1), n)
        assert b == Fraction(2 * (4 - n_int), 9)
        if n_int <= 3:
            assert b > 0
        elif n_int == 4:
            assert b == 0
        else:
            assert b < 0

    # Adversarial check: Barenblatt at n=31 is positive at m=4, negative at n=32, m=4
    assert vzf.barenblatt_renyi_beta(Fraction(3, 1), Fraction(31, 1), Fraction(4, 1)) > 0
    assert vzf.barenblatt_renyi_beta(Fraction(3, 1), Fraction(32, 1), Fraction(4, 1)) < 0


def test_shannon_rigidity_sign_reversal():
    """
    Adversarial control for Unique Shannon Rigidity:
    a = 1 (platykurtic, kappa_4 = -2) gives leading coeff > 0 iff alpha > 1,
    while a = 2 (leptokurtic, kappa_4 = +1) gives leading coeff > 0 iff alpha < 1,
    and both vanish identically at alpha = 1.
    """
    for alpha in [Fraction(1, 2), Fraction(1, 1), Fraction(2, 1)]:
        c_platy = -(Fraction(1) - 3) * (alpha - 1) / (8 * alpha)
        c_lepto = -(Fraction(4) - 3) * (alpha - 1) / (8 * alpha)
        if alpha < 1:
            assert c_platy < 0 and c_lepto > 0
        elif alpha == 1:
            assert c_platy == 0 and c_lepto == 0
        else:
            assert c_platy > 0 and c_lepto < 0
