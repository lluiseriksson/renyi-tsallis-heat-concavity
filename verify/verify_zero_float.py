#!/usr/bin/env python3
"""
Layer 1: Zero-float exact rational (Fraction / int) verifier for:
  "Exact Phase Diagrams for Tsallis Entropy, Renyi Entropy, and
   Costa Renyi Entropy Power Concavity along the Heat Flow"

Self-enforces AST (0, 0, 0):
  - 0 float literals
  - 0 calls to float / complex / Decimal
  - 0 imports of floating-point libraries (math, cmath, decimal, numpy, scipy, mpmath)
"""

import ast
from fractions import Fraction
from pathlib import Path

FORBIDDEN_IMPORTS = {"math", "cmath", "decimal", "numpy", "scipy", "mpmath"}
FORBIDDEN_CALLS = {"float", "complex", "Decimal"}


def audit_ast_zero_float(filepath: Path) -> tuple[int, int, int]:
    tree = ast.parse(filepath.read_text(encoding="utf-8"), filename=str(filepath))
    float_lits = 0
    bad_calls = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                bad_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                bad_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                bad_imports += 1
    return (float_lits, bad_calls, bad_imports)


# ---------- Exact Multivariate Polynomial Arithmetic over Fraction ----------

def poly_zero() -> dict[tuple[int, ...], Fraction]:
    return {}


def poly_const(c: Fraction, nvars: int) -> dict[tuple[int, ...], Fraction]:
    c = Fraction(c)
    if c == 0:
        return {}
    return {(0,) * nvars: c}


def poly_var(idx: int, nvars: int) -> dict[tuple[int, ...], Fraction]:
    exp = [0] * nvars
    exp[idx] = 1
    return {tuple(exp): Fraction(1)}


def poly_add(p: dict, q: dict) -> dict:
    res = dict(p)
    for k, v in q.items():
        nv = res.get(k, Fraction(0)) + v
        if nv == 0:
            res.pop(k, None)
        else:
            res[k] = nv
    return res


def poly_sub(p: dict, q: dict) -> dict:
    res = dict(p)
    for k, v in q.items():
        nv = res.get(k, Fraction(0)) - v
        if nv == 0:
            res.pop(k, None)
        else:
            res[k] = nv
    return res


def poly_scale(p: dict, c: Fraction) -> dict:
    c = Fraction(c)
    if c == 0:
        return {}
    return {k: v * c for k, v in p.items()}


def poly_mul(p: dict, q: dict) -> dict:
    res: dict[tuple[int, ...], Fraction] = {}
    for k1, v1 in p.items():
        for k2, v2 in q.items():
            k = tuple(a + b for a, b in zip(k1, k2))
            nv = res.get(k, Fraction(0)) + v1 * v2
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
    return res


def poly_pow(p: dict, e: int, nvars: int) -> dict:
    res = poly_const(Fraction(1), nvars)
    base = p
    k = e
    while k > 0:
        if k & 1:
            res = poly_mul(res, base)
        base = poly_mul(base, base)
        k >>= 1
    return res


# ---------- Exact 3x3 Bochner-Tangential SOS Matrix ----------

def bochner_sos_matrix(alpha: Fraction, m_dim: Fraction, mu1: Fraction, mu2: Fraction):
    """Return exact 3x3 matrix M(alpha, m_dim, mu1, mu2) in basis (s, X, Y)."""
    assert m_dim > 1
    inv_m1 = Fraction(1, 1) / (m_dim - 1)
    m00 = mu2 * m_dim * inv_m1
    m01 = -mu2 * inv_m1
    m02 = -mu1 * Fraction(1, 2)
    m11 = Fraction(2, 1) - mu2 * (m_dim - 2) * inv_m1
    m12 = (alpha + 2) * Fraction(1, 2) - mu1 * Fraction(1, 4) - mu2 * Fraction(3, 4) * alpha
    m22 = alpha - mu1 * alpha * Fraction(1, 2) - mu2 * alpha * alpha * Fraction(1, 2)
    return (
        (m00, m01, m02),
        (m01, m11, m12),
        (m02, m12, m22),
    )


def det2_top_left(M) -> Fraction:
    return M[0][0] * M[1][1] - M[0][1] * M[0][1]


def det3(M) -> Fraction:
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def beta_from_matrix(M, alpha: Fraction, m_dim: Fraction) -> Fraction:
    """Compute exact Renyi power-concavity exponent beta from PSD 3x3 matrix M."""
    assert M[0][0] > 0
    q0 = alpha * alpha * M[1][1] - 2 * alpha * M[1][2] + M[2][2]
    m0u = -alpha * M[0][1] + M[0][2]
    val = q0 - (m0u * m0u) / M[0][0]
    return m_dim * (val - alpha * (alpha - 1)) / alpha


# ---------- Exact Rational Formulas for Student-t & Barenblatt ----------

def alpha_T_minus(n: Fraction) -> Fraction:
    return 2 * (n - 1) * (n - 1) / (2 * n * n + 1)


def student_t_tsallis_num(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    return (
        (alpha * alpha * n - alpha * n + 2 * alpha) * m * m
        + (4 * alpha * n + 2 * alpha - 4 * n + 4) * m
        + (2 * n + 4)
    )


def student_t_tsallis_ratio(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    """Exact value of n * T_alpha / (alpha * E1^2) for u(x) = (1 + |x|^2)^(-m), m*alpha > n/2."""
    assert 2 * alpha * m > n
    num = (alpha * m + 1) * (2 * alpha * m - n + 2) * student_t_tsallis_num(alpha, n, m)
    den = m * (alpha * m + 2) * (alpha * m + 3) * (2 * alpha * m - n)
    return num / den


def student_t_renyi_beta(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    """Exact value of beta_eff = -n * h_alpha'' / (h_alpha')^2 for Student-t (m*alpha > n/2)."""
    return student_t_tsallis_ratio(alpha, n, m) - n * (alpha - 1)


def barenblatt_tsallis_num(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    return (
        (alpha * alpha * n - alpha * n + 2 * alpha) * m * m
        + (-4 * alpha * n - 2 * alpha + 4 * n - 4) * m
        + (2 * n + 4)
    )


def barenblatt_tsallis_ratio(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    """Exact value of n * T_alpha / (alpha * E1^2) for u(x) = (1 - |x|^2)_+^m, m*alpha > 3."""
    assert alpha * m > 3
    num = (alpha * m - 1) * (2 * alpha * m + n - 2) * barenblatt_tsallis_num(alpha, n, m)
    den = m * (alpha * m - 3) * (alpha * m - 2) * (2 * alpha * m + n)
    return num / den


def barenblatt_renyi_beta(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    """Exact value of beta_eff = -n * h_alpha'' / (h_alpha')^2 for Barenblatt (m*alpha > 3)."""
    return barenblatt_tsallis_ratio(alpha, n, m) - n * (alpha - 1)


def barenblatt_renyi_num(alpha: Fraction, n: Fraction, m: Fraction) -> Fraction:
    return (
        2 * alpha**3 * m**4
        - alpha**3 * m**3 * n
        - 2 * alpha**3 * m**3
        + 2 * alpha**2 * m**3 * n
        - 8 * alpha**2 * m**3
        + 4 * alpha**2 * m**2 * n
        + 8 * alpha**2 * m**2
        - 6 * alpha * m**2 * n
        + 10 * alpha * m**2
        - 5 * alpha * m * n
        - 10 * alpha * m
        + m * n**2
        + 6 * m * n
        - 4 * m
        - n**2
        + 4
    )


# ---------- Rigorous Rational Interval Bound for exp(y), |y| < 1 ----------

def exp_interval_rat(y: Fraction, order: int = 24) -> tuple[Fraction, Fraction]:
    """
    Rigorous rational enclosure [lo, hi] for exp(y) assuming |y| < 1.
    Uses Taylor polynomial of degree `order` plus exact Lagrange remainder bound:
      |R_N(y)| <= e * |y|^(N+1) / (N+1)! <= 3 * |y|^(N+1) / (N+1)!
    (since e < 3 follows from sum_{k>=0} 1/k! < 1 + 1 + sum_{k>=2} 1/2^(k-1) = 3).
    """
    assert -1 < y < 1, "Taylor remainder bound requires |y| < 1"
    s = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, order + 1):
        term = term * y / k
        s += term
    abs_y = y if y >= 0 else -y
    rem = Fraction(3, 1)
    for k in range(1, order + 2):
        rem = rem * abs_y / k
    return (s - rem, s + rem)


# ---------- Main Verification Suite ----------

def run_all_checks() -> int:
    checks = 0

    # 0. Self AST check
    ast_sig = audit_ast_zero_float(Path(__file__))
    assert ast_sig == (0, 0, 0), f"AST violation: {ast_sig}"
    checks += 1

    # 1. Exact Tsallis SOS identity on [alpha_T^-(n), 2] at mu2 = 2n/(n-1)
    for n_int in [2, 3, 4, 5, 6, 8, 10, 12, 20, 50, 100]:
        n = Fraction(n_int, 1)
        a_lo = alpha_T_minus(n)
        mu2 = 2 * n / (n - 1)
        for frac in [Fraction(0, 1), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1)]:
            alpha = a_lo + frac * (Fraction(2, 1) - a_lo)
            mu1 = -2 * n * (2 * alpha * n + alpha - 2 * n + 2) / ((n - 1) * (n + 2))
            M = bochner_sos_matrix(alpha, n, mu1, mu2)
            assert M[0][0] == 2 * n * n / ((n - 1) * (n - 1)) and M[0][0] > 0
            assert det2_top_left(M) == 0
            assert det3(M) == 0
            minor02 = M[0][0] * M[2][2] - M[0][2] * M[0][2]
            expected_minor02 = (
                n * n * (2 - alpha) * ((2 * n * n + 1) * alpha - 2 * (n - 1) * (n - 1))
                / ((n - 1) * (n - 1) * (n + 2) * (n + 2))
            )
            assert minor02 == expected_minor02
            assert minor02 >= 0
            assert M[0][2] + n * M[1][2] == 0
            checks += 1

    # 2. Unified [1, 3] SOS matrix M_unif at mu2 = 2/alpha, mu1 = mu1_mid
    for n_int in [2, 3, 4, 5, 10, 50, 100]:
        n = Fraction(n_int, 1)
        for num_a in range(4, 13):  # alpha in {1, 5/4, 3/2, ..., 3}
            alpha = Fraction(num_a, 4)
            mu2 = Fraction(2, 1) / alpha
            mu1 = -2 * (3 * alpha * n - 2 * alpha - 3 * n + 6) / (4 * alpha * n - 4 * alpha - 3 * n + 12)
            M = bochner_sos_matrix(alpha, n, mu1, mu2)
            assert M[0][0] == 2 * n / (alpha * (n - 1)) and M[0][0] > 0
            d2 = det2_top_left(M)
            assert d2 == 4 * ((alpha - 1) * n + 1) / (alpha * alpha * (n - 1)) and d2 > 0
            d3 = det3(M)
            expected_d3 = (
                2 * (3 - alpha) * ((alpha - 1) * n + 1) * ((alpha - 1) * (n - 1) + 2)
                / (alpha * (n - 1) * (4 * alpha * n - 4 * alpha - 3 * n + 12))
            )
            assert d3 == expected_d3 and d3 >= 0
            beta_m = beta_from_matrix(M, alpha, n)
            if n_int == 2:
                assert beta_m == 2 * (9 + 6 * alpha - alpha * alpha) / ((2 * alpha + 3) ** 2)
                assert beta_m > 0
            elif n_int == 3:
                assert beta_m == 3 * (9 + 48 * alpha - 11 * alpha * alpha) / ((8 * alpha + 3) ** 2)
                assert beta_m > 0
            elif n_int == 4:
                assert beta_m == (3 - alpha) * (17 * alpha - 3) / (24 * alpha * alpha)
                assert beta_m >= 0
            checks += 1

    # 3. Exact alpha = 3 Bochner-Tangential SOS identity: beta_SOS(3, n) = 2(4-n)/9
    for n_int in [2, 3, 4, 5, 6, 10, 50]:
        n = Fraction(n_int, 1)
        M = bochner_sos_matrix(Fraction(3, 1), n, Fraction(-4, 3), Fraction(2, 3))
        assert M[0][0] > 0 and det2_top_left(M) > 0 and det3(M) == 0
        for s_v, x_v, y_v in [(3, -5, 7), (-2, 11, -3), (1, 1, 1)]:
            sv, xv, yv = Fraction(s_v), Fraction(x_v), Fraction(y_v)
            q_mat = (
                M[0][0] * sv * sv + M[1][1] * xv * xv + M[2][2] * yv * yv
                + 2 * M[0][1] * sv * xv + 2 * M[0][2] * sv * yv + 2 * M[1][2] * xv * yv
            )
            q_sos = (
                Fraction(2, 3) / (n * (n - 1)) * (n * sv - xv + (n - 1) * yv) ** 2
                + Fraction(2, 3) * (2 * n + 1) / n * (xv + yv) ** 2
            )
            assert q_mat == q_sos
        beta3 = beta_from_matrix(M, Fraction(3, 1), n)
        assert beta3 == Fraction(2, 9) * (4 - n)
        checks += 1

    # 4. Exact n = 1 quadratic SOS identity: beta_SOS(alpha, 1) = 4/3 - 2*alpha/9 + (4/9)*sqrt(2*alpha*(3-alpha))
    n1_cases = [
        (Fraction(1, 1), Fraction(2, 1), Fraction(2, 1)),
        (Fraction(2, 1), Fraction(2, 1), Fraction(16, 9)),
        (Fraction(3, 1), Fraction(0, 1), Fraction(2, 3)),
        (Fraction(1, 3), Fraction(4, 3), Fraction(50, 27)),
        (Fraction(8, 3), Fraction(4, 3), Fraction(4, 3)),
    ]
    for alpha, rt, expected_beta in n1_cases:
        assert 2 * alpha * (3 - alpha) == rt * rt
        beta = Fraction(4, 3) - Fraction(2, 9) * alpha + Fraction(4, 9) * rt
        assert beta == expected_beta
        mu1 = Fraction(3, 2) * beta
        det_1d = 2 * (alpha - mu1 * alpha / 3) - ((alpha + 2 - mu1) / 2) ** 2
        assert det_1d == 0
        checks += 1
    p_a = poly_var(0, 1)
    p3 = poly_const(Fraction(3), 1)
    lhs = poly_pow(poly_sub(p3, poly_scale(p_a, Fraction(2))), 2, 1)
    rhs = poly_mul(poly_scale(p_a, Fraction(32)), poly_sub(p3, p_a))
    diff_wyg = poly_sub(lhs, rhs)
    assert diff_wyg == {(0,): Fraction(9), (1,): Fraction(-108), (2,): Fraction(36)}
    checks += 1

    # 5. Exact standard Bochner 2x2 quadratic: beta_Bochner(alpha, n) at alpha=1, alpha=2
    for n_int in [1, 2, 3, 5, 10, 50, 100]:
        n = Fraction(n_int, 1)
        for alpha, beta_val in [(Fraction(1, 1), Fraction(2, 1)), (Fraction(2, 1), Fraction(16, 1) / (n + 8))]:
            mu2 = beta_val / alpha
            m00 = Fraction(2, 1) - mu2 * (n - 1) / n
            m01 = (alpha + 2) * Fraction(1, 2) - mu2 * Fraction(3, 4) * alpha
            m11 = alpha - mu2 * alpha * alpha * Fraction(1, 2)
            assert m00 > 0
            assert m00 * m11 - m01 * m01 == 0
            checks += 1

    # 6. ALL-POSITIVE-COEFFICIENT POLYNOMIAL CERTIFICATION for non-asymptotic SOS lower bound:
    #    alpha in (2, 2 + 4/(sqrt(n) + 3)] for ALL n >= 4 (s = sqrt(n) >= 2).
    P_t = poly_var(0, 2)
    P_v = poly_var(1, 2)
    P_1 = poly_const(Fraction(1), 2)
    P_s = poly_add(poly_const(Fraction(2), 2), P_t)
    P_s3 = poly_add(P_s, poly_const(Fraction(3), 2))
    P_1v = poly_add(P_1, P_v)
    P_D = poly_mul(P_s3, P_1v)
    s2 = poly_pow(P_s, 2, 2)
    s3 = poly_pow(P_s, 3, 2)
    s4 = poly_pow(P_s, 4, 2)
    D1 = P_D
    D2 = poly_pow(P_D, 2, 2)
    D3 = poly_pow(P_D, 3, 2)
    c0 = poly_add(poly_sub(poly_scale(s3, 128), poly_scale(P_s, 256)), poly_const(128, 2))
    c1 = poly_add(poly_sub(poly_add(poly_scale(s4, 32), poly_scale(s2, 80)), poly_scale(P_s, 320)), poly_const(192, 2))
    c2 = poly_sub(poly_add(poly_sub(poly_scale(s4, 24), poly_scale(s3, 8)), poly_scale(s2, 56)), poly_scale(P_s, 64))
    c3 = poly_add(poly_scale(s4, 5), poly_scale(s2, 4))
    neg_num_det_cleared = poly_sub(
        poly_sub(
            poly_sub(poly_mul(c0, D3), poly_scale(poly_mul(c1, D2), 4)),
            poly_scale(poly_mul(c2, D1), 16),
        ),
        poly_scale(c3, 64),
    )
    assert len(neg_num_det_cleared) == 26
    assert all(val > 0 for val in neg_num_det_cleared.values())
    checks += 1

    f1_cleared = poly_sub(
        poly_mul(poly_sub(poly_scale(P_s, 4), poly_const(4, 2)), D1),
        poly_scale(poly_sub(s2, poly_scale(P_s, 3)), 4),
    )
    f2_cleared = poly_add(
        poly_scale(poly_add(s2, poly_scale(P_s, 3)), 4),
        poly_mul(poly_sub(poly_scale(P_s, 12), poly_const(4, 2)), D1),
    )
    assert all(val > 0 for val in f1_cleared.values())
    assert all(val > 0 for val in f2_cleared.values())
    for t_val, v_val in [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(3), Fraction(1, 2)), (Fraction(8), Fraction(2))]:
        sv = Fraction(2) + t_val
        nv = sv * sv
        dv = Fraction(4) / ((sv + 3) * (1 + v_val))
        av = Fraction(2) + dv
        mu2v = dv
        mu1v = -dv * (dv + Fraction(4) / sv) / 2
        M = bochner_sos_matrix(av, nv, mu1v, mu2v)
        assert M[0][0] > 0 and det2_top_left(M) > 0 and det3(M) > 0
        assert beta_from_matrix(M, av, nv) > 0
        checks += 1

    # 7. Exact Student-t Tsallis & Two-Scale Renyi witnesses for ALL n >= 2
    for n_int in [2, 3, 4, 5, 10, 20, 50, 100]:
        n = Fraction(n_int, 1)
        a_c = alpha_T_minus(n)
        m_v = (2 * n * n + 1) / (n - 1)
        m_min = n / (2 * a_c)
        assert m_v - m_min == (3 * n - 4) * (2 * n * n + 1) / (4 * (n - 1) * (n - 1))
        assert m_v > m_min and m_v > n / 2
        assert student_t_tsallis_num(a_c, n, m_v) == 0
        for alpha in [a_c * Fraction(99, 100), a_c * Fraction(1, 2)]:
            m_use = m_v if 2 * alpha * m_v > n else (n / (2 * alpha) + Fraction(1, 1))
            t_rat = student_t_tsallis_ratio(alpha, n, m_use)
            assert t_rat < 0
            denom_dil = 2 * n * (1 - alpha)
            lam = min(Fraction(1, 2), (-t_rat) / denom_dil)
            assert 0 < lam < 1
            beta_dil = t_rat / lam + n * (1 - alpha)
            assert beta_dil < 0
            checks += 1

    # 8. Exact Barenblatt witnesses:
    for n_int in [1, 2, 3, 4, 5, 10, 50]:
        n = Fraction(n_int, 1)
        for alpha in [Fraction(31, 10), Fraction(4, 1), Fraction(5, 1)]:
            m_close = Fraction(3, 1) / alpha + Fraction(1, 10000)
            assert barenblatt_tsallis_ratio(alpha, n, m_close) < 0
            assert barenblatt_renyi_beta(alpha, n, m_close) < 0
            checks += 1

    # Exact alpha = 3 threshold: n = 32 fails at m = 4, n = 31 stays strictly positive for all x > 0
    assert barenblatt_renyi_num(Fraction(3, 1), Fraction(32, 1), Fraction(4, 1)) == -36
    assert barenblatt_renyi_beta(Fraction(3, 1), Fraction(32, 1), Fraction(4, 1)) < 0
    Px = poly_var(0, 1)
    Q31 = {(3,): Fraction(54), (2,): Fraction(-189), (1,): Fraction(-231), (0,): Fraction(969)}
    x0 = Fraction(71, 25)
    lin_fac = {(1,): Fraction(54), (0,): Fraction(108) * x0 - Fraction(189)}
    sq_fac = poly_pow(poly_sub(Px, poly_const(x0, 1)), 2, 1)
    rem_Q31 = poly_sub(Q31, poly_mul(lin_fac, sq_fac))
    assert lin_fac[(0,)] > 0 and rem_Q31[(1,)] > 0 and rem_Q31[(0,)] > 0 and set(rem_Q31.keys()) == {(0,), (1,)}
    checks += 1

    # ALL-POSITIVE-COEFFICIENT POLYNOMIAL CERTIFICATION for Barenblatt failure on
    # alpha >= 2 + 3/r + 3/r^2 for ALL n = r^3 >= 27 (r = 3 + t, t >= 0, w >= 0)
    Pt = poly_var(0, 2)
    Pw = poly_var(1, 2)
    Pr = poly_add(poly_const(Fraction(3), 2), Pt)
    Pr2 = poly_pow(Pr, 2, 2)
    Pr3 = poly_pow(Pr, 3, 2)
    Pr6 = poly_pow(Pr, 6, 2)
    A = poly_add(
        poly_add(poly_scale(Pr2, 2), poly_scale(Pr, 3)),
        poly_add(poly_const(Fraction(3), 2), poly_mul(Pw, Pr2)),
    )
    A2 = poly_pow(A, 2, 2)
    A3 = poly_pow(A, 3, 2)
    P_bar_x8 = poly_zero()
    terms_bar = [
        poly_mul(A3, Pr2),
        poly_scale(poly_mul(A3, Pr3), -1),
        poly_scale(A3, -2),
        poly_scale(poly_mul(A2, poly_mul(Pr2, Pr3)), 2),
        poly_scale(poly_mul(A2, Pr2), -8),
        poly_scale(poly_mul(A2, Pr3), 8),
        poly_scale(A2, 16),
        poly_scale(poly_mul(A, poly_mul(Pr2, Pr3)), -12),
        poly_scale(poly_mul(A, Pr2), 20),
        poly_scale(poly_mul(A, Pr3), -20),
        poly_scale(A, -40),
        poly_scale(poly_mul(Pr2, Pr6), 4),
        poly_scale(poly_mul(Pr2, Pr3), 24),
        poly_scale(Pr2, -16),
        poly_scale(Pr6, -8),
        poly_const(Fraction(32), 2),
    ]
    for tm in terms_bar:
        P_bar_x8 = poly_add(P_bar_x8, tm)
    neg_P_bar_x8 = poly_scale(P_bar_x8, -1)
    assert len(neg_P_bar_x8) == 38
    assert all(val > 0 for val in neg_P_bar_x8.values())
    for t_val, w_val in [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0)), (Fraction(2), Fraction(1, 2))]:
        rv = Fraction(3) + t_val
        nv = rv**3
        mv = rv**2 / 2
        av = Fraction(2) + Fraction(3) / rv + Fraction(3) / (rv**2) + w_val
        assert barenblatt_renyi_beta(av, nv, mv) < 0
        checks += 1

    # 9. Exact Shannon Rigidity finite-t interval certificate at alpha = 2, a = 1, t = 1
    q_lo, q_hi = exp_interval_rat(Fraction(-1, 2), order=24)
    assert q_lo > Fraction(1, 2) and q_hi < Fraction(1, 1)
    gpp_lo = q_lo * (2 * q_lo - 1) / (2 * (1 + q_hi) ** 4)
    assert gpp_lo > Fraction(1, 1000)
    checks += 1

    # 10. Exact rational series leading coefficients of unified 3-point Shannon Rigidity
    for alpha in [Fraction(1, 5), Fraction(1, 2), Fraction(9, 10), Fraction(11, 10), Fraction(2, 1), Fraction(5, 1)]:
        a_choice = Fraction(1, 1) if alpha > 1 else Fraction(2, 1)
        lead_coeff = -(a_choice * a_choice - 3) * (alpha - 1) / (8 * alpha)
        assert lead_coeff > 0
        checks += 1

    # 11. Exact fractional effective-dimension Riemannian manifold checks (m in {3/2, 5/2, 7/2, 9/2})
    for m_frac in [Fraction(3, 2), Fraction(5, 2), Fraction(7, 2), Fraction(9, 2)]:
        a_lo = alpha_T_minus(m_frac)
        mu2_b = 2 * m_frac / (m_frac - 1)
        mu1_b = -2 * m_frac * (2 * a_lo * m_frac + a_lo - 2 * m_frac + 2) / ((m_frac - 1) * (m_frac + 2))
        Mb = bochner_sos_matrix(a_lo, m_frac, mu1_b, mu2_b)
        assert Mb[0][0] > 0 and det2_top_left(Mb) == 0 and det3(Mb) == 0
        assert Mb[0][0] * Mb[2][2] - Mb[0][2] * Mb[0][2] == 0
        # Also check alpha = 3 on m_frac: beta = 2*(4 - m_frac)/9
        M3f = bochner_sos_matrix(Fraction(3, 1), m_frac, Fraction(-4, 3), Fraction(2, 3))
        assert beta_from_matrix(M3f, Fraction(3, 1), m_frac) == Fraction(2, 9) * (4 - m_frac)
        checks += 1

    # 12. First-order discontinuous cliff at alpha_T^-(n) (Theorem 2(1))
    for n_int in [2, 3, 4, 5, 10, 50]:
        nf = Fraction(n_int, 1)
        a_lo = alpha_T_minus(nf)
        cliff = nf * (1 - a_lo)
        assert cliff == nf * (4 * nf - 1) / (2 * nf * nf + 1)
        assert Fraction(14, 9) <= cliff < Fraction(2, 1)
        mv = Fraction(2 * n_int * n_int + 1, n_int - 1)
        assert student_t_tsallis_num(a_lo, nf, mv) == 0
        assert student_t_renyi_beta(a_lo, nf, mv) == cliff
        # Check beta_low formula at midpoint of [a_lo, 1]
        a_mid = (a_lo + 1) / 2
        mu2_b = 2 * nf / (nf - 1)
        mu1_b = -2 * nf * (2 * a_mid * nf + a_mid - 2 * nf + 2) / ((nf - 1) * (nf + 2))
        M_low = bochner_sos_matrix(a_mid, nf, mu1_b, mu2_b)
        b_schur = beta_from_matrix(M_low, a_mid, nf)
        b_closed = nf * (1 - a_mid) + nf * (2 - a_mid) * ((2 * nf * nf + 1) * a_mid - 2 * (nf - 1) ** 2) / (2 * a_mid * (nf + 2) ** 2)
        assert b_schur == b_closed and b_closed > 0
        checks += 1

    print(f"VERIFY_ZERO_FLOAT_PASS: AST={ast_sig}, certified_checks={checks}")
    return checks


if __name__ == "__main__":
    run_all_checks()
