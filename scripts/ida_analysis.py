#!/usr/bin/env python3
"""
Asymptotic series analysis routines for bivariate ISAP enumerations:
  1. 85-digit first- and second-order inhomogeneous differential approximants (IDAs)
     for critical fugacity x_c(u) = 1/mu(u) and critical exponent (2 - alpha)
  2. Canonical contact cumulants (K_2, K_3, K_4)
  3. 55-digit Aberth-Ehrlich complex partition-function zeros Z_N(u) = 0 (arg(u_0) ~ N^{-phi})
"""

from decimal import Decimal, getcontext
import json
import math
import cmath

getcontext().prec = 85


def solve_linear_decimal(A, b):
    """Exact 85-digit Gaussian elimination with partial pivoting; returns list[Decimal] or None if singular."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    eps = Decimal("1e-70")

    for col in range(n):
        piv = col
        best = abs(M[col][col])
        for r in range(col + 1, n):
            v = abs(M[r][col])
            if v > best:
                best = v
                piv = r
        if best < eps:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]

        inv_p = Decimal(1) / M[col][col]
        for r in range(col + 1, n):
            factor = M[r][col] * inv_p
            if factor != 0:
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]

    x = [Decimal(0)] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n]
        for c in range(r + 1, n):
            s -= M[r][c] * x[c]
        x[r] = s / M[r][r]
    return x


def find_real_roots_near(poly_coeffs, x_guess: float, tol: float = 1e-13):
    """
    Find positive real root of Q_K(x) = sum_{j=0}^L q[j] x^j closest to x_guess
    using 85-digit Newton-Raphson.
    """
    x = Decimal(str(x_guess))
    for _ in range(40):
        val = Decimal(0)
        der = Decimal(0)
        xp = Decimal(1)
        for j, qj in enumerate(poly_coeffs):
            val += qj * xp
            if j >= 1:
                der += Decimal(j) * qj * (xp / x if x != 0 else Decimal(0))
            xp *= x
        if abs(der) < Decimal("1e-65"):
            return None
        dx = val / der
        x -= dx
        if abs(dx) < Decimal("1e-35"):
            break
    xf = float(x)
    if xf <= 0 or abs(xf - x_guess) > 0.25 * x_guess:
        return None
    return x


def eval_poly_dec(coeffs, x: Decimal) -> Decimal:
    acc = Decimal(0)
    xp = Decimal(1)
    for c in coeffs:
        acc += c * xp
        xp *= x
    return acc


def eval_dpoly_dec(coeffs, x: Decimal) -> Decimal:
    acc = Decimal(0)
    xp = Decimal(1)
    for j in range(1, len(coeffs)):
        acc += Decimal(j) * coeffs[j] * xp
        xp *= x
    return acc


def fit_1st_order_ida(f_series, L0: int, L1: int, M_inhom: int, x_guess: float):
    """
    Fit first-order IDA:
      Q_1(x) * (x dF/dx) + Q_0(x) * F(x) + R(x) = O(x^{N_used + 1})
    with normalization Q_1(0) = 1.
    At a simple root x_c of Q_1(x_c) = 0, singular behavior F(x) ~ (1 - x/x_c)^g
    with g = 2 - alpha satisfies Q_1(x) (x F'(x)) ~ g x_c Q_1'(x_c) (1 - x/x_c)^g,
    giving g = -Q_0(x_c) / (x_c * Q_1'(x_c)).
    """
    # Unknowns:
    #   q1[1 .. L1]   (L1 unknowns; q1[0] = 1)
    #   q0[0 .. L0]   (L0 + 1 unknowns)
    #   r[0 .. M_inhom] (M_inhom + 1 unknowns, or 0 if M_inhom < 0)
    n_r = (M_inhom + 1) if M_inhom >= 0 else 0
    n_unk = L1 + (L0 + 1) + n_r
    if n_unk > len(f_series):
        return None

    F = [Decimal(c) for c in f_series[:n_unk]]
    DF = [Decimal(k) * F[k] for k in range(n_unk)]

    # Equation for x^k, k = 0 .. n_unk - 1:
    #   DF[k] + sum_{j=1}^L1 q1[j] * DF[k - j] + sum_{j=0}^L0 q0[j] * F[k - j] + (r[k] if k <= M_inhom else 0) = 0
    A = [[Decimal(0)] * n_unk for _ in range(n_unk)]
    rhs = [Decimal(0)] * n_unk

    for k in range(n_unk):
        rhs[k] = -DF[k]
        col = 0
        for j in range(1, L1 + 1):
            if k - j >= 0:
                A[k][col] = DF[k - j]
            col += 1
        for j in range(0, L0 + 1):
            if k - j >= 0:
                A[k][col] = F[k - j]
            col += 1
        for j in range(n_r):
            if k == j:
                A[k][col] = Decimal(1)
            col += 1

    sol = solve_linear_decimal(A, rhs)
    if sol is None:
        return None

    q1 = [Decimal(1)] + sol[:L1]
    q0 = sol[L1: L1 + L0 + 1]

    xc = find_real_roots_near(q1, x_guess)
    if xc is None:
        return None
    dq1 = eval_dpoly_dec(q1, xc)
    if abs(dq1) < Decimal("1e-50"):
        return None
    q0_val = eval_poly_dec(q0, xc)
    g_exp = -q0_val / (xc * dq1)
    return float(xc), float(g_exp)


def fit_2nd_order_ida(f_series, L0: int, L1: int, L2: int, M_inhom: int, x_guess: float):
    """
    Fit second-order IDA:
      Q_2(x) * D^2 F + Q_1(x) * D F + Q_0(x) * F + R(x) = O(x^{N_used + 1})
    where D = x d/dx and Q_2(0) = 1.
    At a simple root Q_2(x_c) = 0 for F ~ (1 - x/x_c)^g, matching the leading
    (1 - x/x_c)^{g-1} terms of Q_2(x) D^2 F and Q_1(x) D F gives
      g = 1 - Q_1(x_c) / (x_c * Q_2'(x_c)).
    """
    n_r = (M_inhom + 1) if M_inhom >= 0 else 0
    n_unk = L2 + (L1 + 1) + (L0 + 1) + n_r
    if n_unk > len(f_series):
        return None

    F = [Decimal(c) for c in f_series[:n_unk]]
    DF = [Decimal(k) * F[k] for k in range(n_unk)]
    D2F = [Decimal(k * k) * F[k] for k in range(n_unk)]

    A = [[Decimal(0)] * n_unk for _ in range(n_unk)]
    rhs = [Decimal(0)] * n_unk

    for k in range(n_unk):
        rhs[k] = -D2F[k]
        col = 0
        for j in range(1, L2 + 1):
            if k - j >= 0:
                A[k][col] = D2F[k - j]
            col += 1
        for j in range(0, L1 + 1):
            if k - j >= 0:
                A[k][col] = DF[k - j]
            col += 1
        for j in range(0, L0 + 1):
            if k - j >= 0:
                A[k][col] = F[k - j]
            col += 1
        for j in range(n_r):
            if k == j:
                A[k][col] = Decimal(1)
            col += 1

    sol = solve_linear_decimal(A, rhs)
    if sol is None:
        return None

    q2 = [Decimal(1)] + sol[:L2]
    q1 = sol[L2: L2 + L1 + 1]

    xc = find_real_roots_near(q2, x_guess)
    if xc is None:
        return None
    dq2 = eval_dpoly_dec(q2, xc)
    if abs(dq2) < Decimal("1e-50"):
        return None
    q1_val = eval_poly_dec(q1, xc)
    g_exp = Decimal(1) - q1_val / (xc * dq2)
    return float(xc), float(g_exp)


def analyze_single_variable_series(coeffs_dict, even_only: bool = False, max_n_cap=None, return_approximants: bool = False):
    """
    Given {N: c_N}, compress to dense series (in x^2 if even_only else in x)
    and evaluate balanced first- and second-order IDAs across the top series orders.
    Returns summary dict with mean and sample SD of x_c, mu = 1/x_c, and exponent g = 2 - alpha.
    """
    ns = sorted(int(k) for k in coeffs_dict.keys() if (max_n_cap is None or int(k) <= max_n_cap))
    max_n = max(ns)
    if even_only:
        M = max_n // 2
        f = [Decimal(coeffs_dict.get(2 * k, coeffs_dict.get(str(2 * k), 0))) for k in range(M + 1)]
    else:
        M = max_n
        f = [Decimal(coeffs_dict.get(k, coeffs_dict.get(str(k), 0))) for k in range(M + 1)]

    # Factor out leading zero powers z^{k0} so f_sh[0] > 0
    nz = [k for k in range(len(f)) if f[k] > 0]
    k0 = nz[0]
    f_sh = f[k0:]

    ratios = []
    for i in range(max(1, len(nz) - 6), len(nz)):
        k2, k1 = nz[i], nz[i - 1]
        r = float((f[k2] / f[k1]) ** (Decimal(1) / Decimal(k2 - k1)))
        ratios.append(r)
    z_guess = 1.0 / (sum(ratios) / len(ratios))

    estimates = []
    approx_map = {}
    max_len = len(f_sh)
    for n_use in range(max(8, max_len - 4), max_len + 1):
        sub_f = f_sh[:n_use]
        # Sweep balanced 1st-order IDAs
        for m_inh in (-1, 0, 1, 2, 3):
            rem = n_use - (m_inh + 1 if m_inh >= 0 else 0) - 1
            if rem < 4:
                continue
            for l1 in range(max(2, rem // 2 - 1), min(rem - 1, rem // 2 + 2) + 1):
                l0 = rem - l1
                if abs(l1 - l0) <= 2 and l0 >= 1:
                    out = fit_1st_order_ida(sub_f, l0, l1, m_inh, z_guess)
                    if out is not None and 0.0 < out[1] < 4.0:
                        aid = ("IDA1", n_use, l0, l1, m_inh)
                        estimates.append(("IDA1", n_use, out[0], out[1], aid))
                        xc_i = math.sqrt(out[0]) if even_only else out[0]
                        approx_map[aid] = (1.0 / xc_i, out[1])
        # Sweep balanced 2nd-order IDAs
        for m_inh in (-1, 0, 1, 2):
            rem = n_use - (m_inh + 1 if m_inh >= 0 else 0) - 2
            if rem < 6:
                continue
            l_base = rem // 3
            for dl2 in (-1, 0, 1):
                for dl1 in (-1, 0, 1):
                    l2 = l_base + dl2
                    l1 = l_base + dl1
                    l0 = rem - l2 - l1
                    if l2 >= 2 and l1 >= 1 and l0 >= 1 and max(l2, l1, l0) - min(l2, l1, l0) <= 2:
                        out = fit_2nd_order_ida(sub_f, l0, l1, l2, m_inh, z_guess)
                        if out is not None and 0.0 < out[1] < 4.0:
                            aid = ("IDA2", n_use, l0, l1, l2, m_inh)
                            estimates.append(("IDA2", n_use, out[0], out[1], aid))
                            xc_i = math.sqrt(out[0]) if even_only else out[0]
                            approx_map[aid] = (1.0 / xc_i, out[1])

    if not estimates:
        return {"z_guess": z_guess, "n_approximants": 0}

    # Outlier rejection via median + 3.5 MAD filter for defective Padé poles
    zs = sorted(e[2] for e in estimates)
    gs = sorted(e[3] for e in estimates)
    med_z = zs[len(zs) // 2]
    med_g = gs[len(gs) // 2]
    mad_z = sorted(abs(z - med_z) for z in zs)[len(zs) // 2] + 1e-12
    mad_g = sorted(abs(g - med_g) for g in gs)[len(gs) // 2] + 1e-12

    clean = [
        e for e in estimates
        if abs(e[2] - med_z) <= 3.5 * mad_z and abs(e[3] - med_g) <= 3.5 * mad_g
    ]
    if len(clean) < 3:
        clean = estimates

    mean_z = sum(e[2] for e in clean) / len(clean)
    std_z = math.sqrt(sum((e[2] - mean_z) ** 2 for e in clean) / max(1, len(clean) - 1))
    mean_g = sum(e[3] for e in clean) / len(clean)
    std_g = math.sqrt(sum((e[3] - mean_g) ** 2 for e in clean) / max(1, len(clean) - 1))

    if even_only:
        xc = math.sqrt(mean_z)
        xc_err = 0.5 * std_z / xc
    else:
        xc = mean_z
        xc_err = std_z
    mu = 1.0 / xc
    mu_err = xc_err / (xc * xc)

    out_dict = {
        "n_approximants_total": len(estimates),
        "n_approximants_clean": len(clean),
        "x_c": xc,
        "x_c_err": xc_err,
        "mu": mu,
        "mu_err": mu_err,
        "two_minus_alpha": mean_g,
        "two_minus_alpha_err": std_g,
        "nu_est": 0.5 * mean_g,
        "nu_err": 0.5 * std_g,
    }
    if return_approximants:
        out_dict["approximants"] = approx_map
    return out_dict


def compute_cumulants_at_u(biv_by_n, N: int, u: float):
    """Compute exact Z_N(u), <m>_N, K_2(N, u) = Var(m), K_3(N, u) = <(m - <m>)^3> at fugacity u."""
    terms = biv_by_n.get(N, [])
    if not terms:
        return None
    # Use log-shift to avoid float overflow at large N, u
    log_u = math.log(u)
    max_lw = max(math.log(c) + m * log_u for m, c in terms)
    s0 = 0.0
    s1 = 0.0
    for m, c in terms:
        w = math.exp(math.log(c) + m * log_u - max_lw)
        s0 += w
        s1 += m * w
    mean_m = s1 / s0
    k2 = 0.0
    k3 = 0.0
    k4 = 0.0
    for m, c in terms:
        w = math.exp(math.log(c) + m * log_u - max_lw) / s0
        dm = m - mean_m
        dm2 = dm * dm
        k2 += w * dm2
        k3 += w * dm2 * dm
        k4 += w * dm2 * dm2
    return {
        "lnZ": max_lw + math.log(s0),
        "mean_m_per_N": mean_m / N,
        "c_v": k2 / N,
        "k2": k2,
        "k3": k3,
        "k4_cum": k4 - 3.0 * k2 * k2,
    }


def find_leading_fisher_zero(terms, max_iter: int = 120):
    """
    Find the complex Fisher zero of Z_N(u) = sum_m c_{N, m} u^m = 0 of minimum positive polar angle
    in the right half-plane (Im(u) > 0, Re(u) > 0) using 55-digit Decimal Aberth-Ehrlich iteration.
    Returns (re, im, all_upper_roots_list).
    """
    from decimal import localcontext

    max_m = max(m for m, _ in terms)
    poly_int = [0] * (max_m + 1)
    for m, c in terms:
        poly_int[m] = int(c)
    while len(poly_int) > 1 and poly_int[-1] == 0:
        poly_int.pop()
    if len(poly_int) <= 2:
        return None
    m0 = next(i for i, v in enumerate(poly_int) if v > 0)
    poly_int = poly_int[m0:]
    deg = len(poly_int) - 1
    if deg < 2:
        return None

    with localcontext() as ctx:
        ctx.prec = 55
        # Scale z = u / scale so c_0 ~ c_deg * scale^deg
        scale_f = math.exp((math.log(poly_int[0]) - math.log(poly_int[-1])) / deg)
        scale = Decimal(f"{scale_f:.15e}")
        inv_lead = Decimal(1) / (Decimal(poly_int[-1]) * (scale ** deg))
        p_dec = [Decimal(poly_int[k]) * (scale ** k) * inv_lead for k in range(deg + 1)]
        p_dec[deg] = Decimal(1)

        # Initialize roots on slightly eccentric circle in complex plane
        roots_re = []
        roots_im = []
        for k in range(deg):
            ang = 2.0 * math.pi * k / deg + 0.173205
            rad = 1.04 + 0.05 * math.cos(3 * k)
            roots_re.append(Decimal(str(rad * math.cos(ang))))
            roots_im.append(Decimal(str(rad * math.sin(ang))))

        def c_mul(ar, ai, br, bi):
            return ar * br - ai * bi, ar * bi + ai * br

        def c_div(ar, ai, br, bi):
            d = br * br + bi * bi
            return (ar * br + ai * bi) / d, (ai * br - ar * bi) / d

        tol = Decimal("1e-32")
        tiny = Decimal("1e-48")
        for _ in range(max_iter):
            max_step2 = Decimal(0)
            nxt_re = list(roots_re)
            nxt_im = list(roots_im)
            for i in range(deg):
                zr, zi = roots_re[i], roots_im[i]
                vr, vi = Decimal(1), Decimal(0)
                dr, di = Decimal(0), Decimal(0)
                for k in range(deg - 1, -1, -1):
                    # der = der * z + val
                    dr, di = dr * zr - di * zi + vr, dr * zi + di * zr + vi
                    # val = val * z + p_dec[k]
                    vr, vi = vr * zr - vi * zi + p_dec[k], vr * zi + vi * zr
                if vr * vr + vi * vi < tiny * tiny:
                    continue
                if dr * dr + di * di < tiny * tiny:
                    continue
                rr, ri = c_div(vr, vi, dr, di)
                sr, si = Decimal(0), Decimal(0)
                for j in range(deg):
                    if j != i:
                        dxr = zr - roots_re[j]
                        dxi = zi - roots_im[j]
                        n2 = dxr * dxr + dxi * dxi
                        if n2 > tiny:
                            sr += dxr / n2
                            si -= dxi / n2
                pr, pi = c_mul(rr, ri, sr, si)
                den_r, den_i = Decimal(1) - pr, -pi
                dzr, dzi = c_div(rr, ri, den_r, den_i)
                nxt_re[i] = zr - dzr
                nxt_im[i] = zi - dzi
                s2 = dzr * dzr + dzi * dzi
                if s2 > max_step2:
                    max_step2 = s2
            roots_re, roots_im = nxt_re, nxt_im
            if max_step2 < tol:
                break

        all_u = [(float(roots_re[k] * scale), float(roots_im[k] * scale)) for k in range(deg)]

    upper = [(ur, ui) for (ur, ui) in all_u if ui > 1e-6]
    # Universal minimum-polar-angle rule on physical right-half-plane Fisher branch
    pos_q = [(ur, ui) for (ur, ui) in upper if ur > 0.75 and math.hypot(ur, ui) <= 5.6]
    if not pos_q:
        pos_q = [(ur, ui) for (ur, ui) in upper if ur > 0.5]
    cand = pos_q if pos_q else upper
    if not cand:
        return None
    best = min(cand, key=lambda u: math.atan2(u[1], u[0]))
    return best[0], best[1], all_u


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 ida_analysis.py <result.json>")
        sys.exit(0)
    data = json.load(open(sys.argv[1]))
    even = data["lattice"] in ("square", "honeycomb")
    sap_res = analyze_single_variable_series(data["sap_totals"], even_only=even)
    print(f"[{data['lattice'].upper()} N={data['max_n']} Pure SAP IDA]:", json.dumps(sap_res, indent=2))
