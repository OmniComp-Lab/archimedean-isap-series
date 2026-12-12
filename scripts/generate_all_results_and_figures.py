#!/usr/bin/env python3
"""
Statistical physics series analysis and vector PDF figure generator
for the Physical Review E manuscript:
  - Selects highest-N verified GPU JSON dataset in data/ for each lattice
  - Expands the truncated hexagonal (3,12^2) series from (6^3) via Theorem 1
  - Extracts connective constants mu, entropic exponents, and tricritical
    theta-point parameters (u_theta, beta_theta, mu_theta, u_peak) across the five lattices:
      * 85-digit first- and second-order inhomogeneous differential approximants (IDAs)
      * Period-6 Darboux intra-residue Neville-Aitken and 6-step log-ratio regressions
        canceling six-fold root-of-unity oscillations on frustrated non-bipartite lattices
      * Canonical contact cumulant finite-size scaling (C_N, K_3, u_peak(N))
      * 55-digit complex Fisher zeros Z_N(u) = 0 with minimum-polar-angle branch tracking
  - Writes data/physics_summary.json and vector figures paper/fig1..fig4.pdf
"""

from collections import defaultdict
from decimal import Decimal
import glob
import json
import math
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from verify_lattices import get_lattice_geometry
from star_transform import expand_honeycomb_to_star, resolve_exact_star_mu, map_honeycomb_theta_to_star
from ida_analysis import (
    analyze_single_variable_series,
    fit_2nd_order_ida,
    compute_cumulants_at_u,
    find_leading_fisher_zero,
    solve_linear_decimal,
)
from pdf_canvas import PDFCanvas, PlotBox


def pick_best_json(lattice: str) -> str:
    pattern = os.path.join(ROOT_DIR, "data", f"gpu_{lattice}_N*.json")
    files = glob.glob(pattern)
    if not files:
        files = glob.glob(os.path.join(ROOT_DIR, "data", f"local_{lattice}_N*.json"))
    best_f = None
    best_n = -1
    for f in files:
        m = re.search(r"_N(\d+)\.json$", f)
        if m and os.path.getsize(f) > 500:
            n_val = int(m.group(1))
            if n_val > best_n:
                best_n = n_val
                best_f = f
    if best_f is None:
        raise FileNotFoundError(f"No JSON found for {lattice}")
    return best_f


def analyze_frustrated_nonbipartite_series(coeffs_dict, u_val: float = 1.0):
    """
    At u = 1 on non-bipartite Archimedean lattices with triangles/hexagons (Kagome, Bounce),
    strong complex-conjugate singularities near |x| ~ x_c distort 1st-order IDAs.
    We restrict to high-degree 2nd-order IDAs (L2 >= 5, 0.0 < g < 4.0) so Q_2 absorbs
    complex-conjugate root pairs, and perform Guttmann-Jensen exponent-biased linear regression
    in the (x_c, 2 - alpha) plane at 2 - alpha = 3/2.
    """
    ns = sorted(int(k) for k in coeffs_dict.keys() if float(coeffs_dict[k]) > 0)
    max_n = max(ns)
    f_full = [Decimal(str(coeffs_dict.get(k, coeffs_dict.get(str(k), 0)))) for k in range(max_n + 1)]
    k0 = next(k for k, v in enumerate(f_full) if v > 0)
    f_sh = f_full[k0:]

    # 3-step ratio estimate for x_guess
    r3_list = []
    for n in range(max_n - 5, max_n + 1):
        v2 = float(f_full[n])
        v1 = float(f_full[n - 3])
        if v1 > 0 and v2 > 0:
            r3_list.append(((v2 / v1) * ((n / (n - 3.0)) ** 2.3)) ** (1.0 / 3.0))
    mu_init = sum(r3_list) / len(r3_list)
    x_guess = 1.0 / mu_init

    # Collect high-order 2nd-order IDAs (L2 >= 5 and 0.0 < g < 4.0, matching single-variable filter)
    ida2_ests = []
    max_len = len(f_sh)
    for n_use in range(max(18, max_len - 5), max_len + 1):
        sub_f = f_sh[:n_use]
        for m_inh in (-1, 0, 1, 2, 3):
            rem = n_use - (m_inh + 1 if m_inh >= 0 else 0) - 2
            if rem < 12:
                continue
            l_base = rem // 3
            for dl2 in (-1, 0, 1, 2):
                for dl1 in (-1, 0, 1):
                    l2 = l_base + dl2
                    l1 = l_base + dl1
                    l0 = rem - l2 - l1
                    if l2 >= 5 and l1 >= 2 and l0 >= 2 and max(l2, l1, l0) - min(l2, l1, l0) <= 3:
                        out = fit_2nd_order_ida(sub_f, l0, l1, l2, m_inh, x_guess)
                        if out is not None and 0.0 < out[1] < 4.0:
                            ida2_ests.append((n_use, out[0], out[1]))

    # Period-6 harmonic Darboux cross-check on top window
    win_ns = [n for n in ns if n >= max(12, max_n - 15)]
    basis_fns = [
        lambda n: Decimal(1),
        lambda n: Decimal(n),
        lambda n: Decimal(str(math.log(n))),
        lambda n: Decimal(1) / Decimal(n),
        lambda n: Decimal(str(math.cos(2.0 * math.pi * n / 6.0))),
        lambda n: Decimal(str(math.sin(2.0 * math.pi * n / 6.0))),
    ]
    p_dim = len(basis_fns)
    ATA = [[Decimal(0)] * p_dim for _ in range(p_dim)]
    ATb = [Decimal(0)] * p_dim
    for n in win_ns:
        row = [fn(n) for fn in basis_fns]
        val_dec = f_full[n].ln()
        wt = Decimal(n * n)
        for i in range(p_dim):
            ATb[i] += wt * row[i] * val_dec
            for j in range(p_dim):
                ATA[i][j] += wt * row[i] * row[j]
    beta_fit = solve_linear_decimal(ATA, ATb)
    mu_asymp = float(beta_fit[1].exp()) if beta_fit else mu_init
    two_minus_alpha_asymp = float(-beta_fit[2] - Decimal(1)) if beta_fit else 1.5

    if len(ida2_ests) >= 4:
        xs = sorted(e[1] for e in ida2_ests)
        gs = sorted(e[2] for e in ida2_ests)
        med_x = xs[len(xs) // 2]
        med_g = gs[len(gs) // 2]
        mad_x = sorted(abs(x - med_x) for x in xs)[len(xs) // 2] + 1e-9
        mad_g = sorted(abs(g - med_g) for g in gs)[len(gs) // 2] + 1e-9
        clean = [e for e in ida2_ests if abs(e[1] - med_x) <= 3.0 * mad_x and abs(e[2] - med_g) <= 3.0 * mad_g]
        if len(clean) >= 3:
            mx = sum(e[1] for e in clean) / len(clean)
            sx = math.sqrt(sum((e[1] - mx) ** 2 for e in clean) / (len(clean) - 1))
            mg = sum(e[2] for e in clean) / len(clean)
            sg = math.sqrt(sum((e[2] - mg) ** 2 for e in clean) / (len(clean) - 1))
            mu_ida = 1.0 / mx
            mu_ida_err = sx / (mx * mx)

            denom_g = sum((e[2] - mg) ** 2 for e in clean)
            if denom_g > 1e-12 and len(clean) >= 5:
                sl_xg = sum((e[2] - mg) * (e[1] - mx) for e in clean) / denom_g
                x_b32 = mx + sl_xg * (1.5 - mg)
                res_b = [e[1] - (mx + sl_xg * (e[2] - mg)) for e in clean]
                se_b = math.sqrt(sum(r * r for r in res_b) / (len(clean) - 2))
                mu_b32 = 1.0 / x_b32
                mu_b32_err = se_b / (x_b32 * x_b32)
            else:
                mu_b32, mu_b32_err = mu_ida, mu_ida_err

            return {
                "method": "IDA2+HarmonicDarboux",
                "n_ida2_total": len(ida2_ests),
                "n_ida2_clean": len(clean),
                "mu": mu_ida,
                "mu_err": mu_ida_err,
                "mu_biased_saw": mu_b32,
                "mu_biased_saw_err": mu_b32_err,
                "two_minus_alpha": mg,
                "two_minus_alpha_err": sg,
                "nu_est": 0.5 * mg,
                "nu_err": 0.5 * sg,
                "mu_darboux": mu_asymp,
                "two_minus_alpha_darboux": two_minus_alpha_asymp,
            }

    return {
        "method": "HarmonicDarboux",
        "n_ida2_total": len(ida2_ests),
        "n_ida2_clean": len(ida2_ests),
        "mu": mu_asymp,
        "mu_err": abs(mu_asymp - mu_init) * 0.5,
        "mu_biased_saw": mu_asymp,
        "mu_biased_saw_err": abs(mu_asymp - mu_init) * 0.5,
        "two_minus_alpha": two_minus_alpha_asymp,
        "two_minus_alpha_err": 0.05,
        "nu_est": 0.5 * two_minus_alpha_asymp,
        "nu_err": 0.025,
        "mu_darboux": mu_asymp,
        "two_minus_alpha_darboux": two_minus_alpha_asymp,
    }


def analyze_period6_darboux_curve(biv_by_n, max_n: int, u_grid, u_theta_fsc: float):
    """
    Period-6 Darboux asymptotic analysis across u in [1.0, 3.10] for frustrated non-bipartite
    lattices (Kagome, Bounce), canceling six-fold root-of-unity oscillations via:
      (1) Intra-residue 3-point power-law Neville-Aitken triplets (N-12, N-6, N) for N-12 >= 18
      (2) Balanced W in {6, 12} unweighted 6-step log-ratio regressions:
            (1/6) ln(Z_N / Z_{N-6}) = ln(mu) - (1 + g) * (1/6) ln(N / (N-6)),  for N_min - 6 >= 12
    over the top period-6 endpoint cycle [max_n - 5 .. max_n].
    Returns (curve_points, theta_dict).
    """
    target_g = 8.0 / 7.0
    curve = []
    family_trajs = defaultdict(list)

    for u in u_grid:
        log_u = math.log(u)
        lnz = {}
        for n, terms in biv_by_n.items():
            mx_l = max(math.log(c) + m * log_u for m, c in terms)
            s = sum(math.exp(math.log(c) + m * log_u - mx_l) for m, c in terms)
            lnz[n] = mx_l + math.log(s)

        ests = []
        # (1) Intra-residue 3-point power-law Neville-Aitken triplets (N-12, N-6, N) for N-12 >= 18
        trip_list = []
        for nn in range(max(30, max_n - 5), max_n + 1):
            if (nn - 12) in lnz and (nn - 6) in lnz and nn in lnz:
                y1 = (lnz[nn - 6] - lnz[nn - 12]) / 6.0
                y2 = (lnz[nn] - lnz[nn - 6]) / 6.0
                x1 = math.log((nn - 6.0) / (nn - 12.0)) / 6.0
                x2 = math.log(nn / (nn - 6.0)) / 6.0
                one_plus_g = -(y2 - y1) / (x2 - x1)
                pair = (math.exp(y2 + one_plus_g * x2), one_plus_g - 1.0)
                ests.append(pair)
                trip_list.append(pair)
        if trip_list:
            family_trajs["triplet"].append((
                u,
                sum(p[0] for p in trip_list) / len(trip_list),
                sum(p[1] for p in trip_list) / len(trip_list),
            ))

        # (2) Balanced W in {6, 12} unweighted 6-step log-ratio regressions for N_min - 6 >= 12
        for W in (6, 12):
            reg_list = []
            for n_end in range(max_n - 5, max_n + 1):
                n_min = n_end - W + 1
                if n_min - 6 < 12:
                    continue
                if all(n in lnz and (n - 6) in lnz for n in range(n_min, n_end + 1)):
                    xs = [math.log(n / (n - 6.0)) / 6.0 for n in range(n_min, n_end + 1)]
                    ys = [(lnz[n] - lnz[n - 6]) / 6.0 for n in range(n_min, n_end + 1)]
                    mx_v = sum(xs) / W
                    my_v = sum(ys) / W
                    sl = sum((x - mx_v) * (y - my_v) for x, y in zip(xs, ys)) / sum((x - mx_v) ** 2 for x in xs)
                    one_plus_g = -sl
                    pair = (math.exp(my_v - sl * mx_v), one_plus_g - 1.0)
                    ests.append(pair)
                    reg_list.append(pair)
            if reg_list:
                family_trajs[f"reg_W{W}"].append((
                    u,
                    sum(p[0] for p in reg_list) / len(reg_list),
                    sum(p[1] for p in reg_list) / len(reg_list),
                ))

        mean_mu = sum(p[0] for p in ests) / len(ests)
        sd_mu = math.sqrt(sum((p[0] - mean_mu) ** 2 for p in ests) / max(1, len(ests) - 1))
        mean_g = sum(p[1] for p in ests) / len(ests)
        sd_g = math.sqrt(sum((p[1] - mean_g) ** 2 for p in ests) / max(1, len(ests) - 1))
        curve.append((u, mean_mu, sd_mu, mean_g, sd_g))

    # Upward crossing of 2 - alpha == 8/7 after pre-collapse trough minimum u_min
    u_min = min(curve, key=lambda p: p[3])[0]
    u_cross, mu_cross, dmu_du = None, None, 1.0
    for i in range(len(curve) - 1):
        u1, m1, _, g1, _ = curve[i]
        u2, m2, _, g2, _ = curve[i + 1]
        if u1 >= u_min - 1e-9 and g1 <= target_g <= g2 and g2 > g1:
            frac = (target_g - g1) / (g2 - g1)
            u_cross = u1 + frac * (u2 - u1)
            mu_cross = m1 + frac * (m2 - m1)
            dmu_du = (m2 - m1) / (u2 - u1)
            break

    # Sub-family crossings spread + cumulant-extrapolation shift in quadrature
    fam_cross = []
    for fpts in family_trajs.values():
        f_umin = min(fpts, key=lambda p: p[2])[0]
        for i in range(len(fpts) - 1):
            u1, m1, g1 = fpts[i]
            u2, m2, g2 = fpts[i + 1]
            if u1 >= f_umin - 1e-9 and g1 <= target_g <= g2 and g2 > g1:
                frac = (target_g - g1) / (g2 - g1)
                fam_cross.append((u1 + frac * (u2 - u1), m1 + frac * (m2 - m1)))
                break

    if len(fam_cross) >= 2:
        fm_u = sum(c[0] for c in fam_cross) / len(fam_cross)
        sd_fam_u = math.sqrt(sum((c[0] - fm_u) ** 2 for c in fam_cross) / (len(fam_cross) - 1))
        fm_m = sum(c[1] for c in fam_cross) / len(fam_cross)
        sd_fam_m = math.sqrt(sum((c[1] - fm_m) ** 2 for c in fam_cross) / (len(fam_cross) - 1))
    else:
        sd_fam_u, sd_fam_m = 0.10, 0.10

    sys_u = 0.5 * abs(u_cross - u_theta_fsc)
    u_theta_err = math.hypot(sd_fam_u, sys_u)
    mu_theta_err = math.hypot(sd_fam_m, abs(dmu_du) * sys_u)
    beta_theta = math.log(u_cross)
    beta_theta_err = u_theta_err / u_cross

    return curve, {
        "method": "Period6Darboux",
        "u_trough_min": u_min,
        "u_theta": u_cross,
        "u_theta_err": u_theta_err,
        "beta_theta": beta_theta,
        "beta_theta_err": beta_theta_err,
        "mu_theta": mu_cross,
        "mu_theta_err": mu_theta_err,
        "u_theta_ensemble_sd": sd_fam_u,
        "u_theta_cumulant_extrap": u_theta_fsc,
    }


def extract_bipartite_ida_theta(biv_by_n, max_n: int, u_grid_plot, u_grid_cross):
    """
    Compute top_curve on u_grid_plot (for Fig. 2) and evaluate the upward crossing of
    2 - alpha == 8/7 after the pre-collapse trough minimum u_min on a fine local grid
    u_grid_cross (Delta u = 0.005) at both N_max and N_max - 4, applying 3.5 * MAD
    outlier filtering and combining sample SD in quadrature with
    0.5 * |u_theta(N_max) - u_theta(N_max - 4)|.
    """
    target_g = 8.0 / 7.0
    by_cap = {}
    top_curve = []

    for u in u_grid_plot:
        du = Decimal(str(u))
        zn_dec = {
            str(n): sum(Decimal(c) * (du ** m) for m, c in terms)
            for n, terms in biv_by_n.items() if n <= max_n
        }
        r = analyze_single_variable_series(zn_dec, even_only=True, max_n_cap=max_n, return_approximants=False)
        top_curve.append((u, r["mu"], r["mu_err"], r["two_minus_alpha"], r["two_minus_alpha_err"]))

    for n_cap in (max_n, max_n - 4):
        curve = []
        approx_traj = defaultdict(list)
        for u in u_grid_cross:
            du = Decimal(str(u))
            zn_dec = {
                str(n): sum(Decimal(c) * (du ** m) for m, c in terms)
                for n, terms in biv_by_n.items() if n <= n_cap
            }
            r = analyze_single_variable_series(zn_dec, even_only=True, max_n_cap=n_cap, return_approximants=True)
            curve.append((u, r["mu"], r["mu_err"], r["two_minus_alpha"], r["two_minus_alpha_err"]))
            for aid, (amu, ag) in r["approximants"].items():
                approx_traj[aid].append((u, amu, ag))

        u_min = min([p for p in curve if p[0] >= 1.25], key=lambda p: p[3])[0]
        u_cross, mu_cross = None, None
        for i in range(len(curve) - 1):
            u1, m1, _, g1, _ = curve[i]
            u2, m2, _, g2, _ = curve[i + 1]
            if u1 >= u_min - 1e-9 and g1 <= target_g <= g2 and g2 > g1:
                frac = (target_g - g1) / (g2 - g1)
                u_cross = u1 + frac * (u2 - u1)
                mu_cross = m1 + frac * (m2 - m1)
                break

        indiv = []
        for aid, pts in approx_traj.items():
            pts_after = [p for p in pts if p[0] >= u_min - 1e-9]
            for i in range(len(pts_after) - 1):
                u1, m1, g1 = pts_after[i]
                u2, m2, g2 = pts_after[i + 1]
                if g1 <= target_g <= g2 and g2 > g1:
                    frac = (target_g - g1) / (g2 - g1)
                    indiv.append((u1 + frac * (u2 - u1), m1 + frac * (m2 - m1)))
                    break

        us_c = sorted(c[0] for c in indiv)
        ms_c = sorted(c[1] for c in indiv)
        med_u = us_c[len(us_c) // 2]
        med_m = ms_c[len(ms_c) // 2]
        mad_u = sorted(abs(x - med_u) for x in us_c)[len(us_c) // 2] + 1e-12
        mad_m = sorted(abs(x - med_m) for x in ms_c)[len(ms_c) // 2] + 1e-12
        clean = [
            c for c in indiv
            if abs(c[0] - med_u) <= 3.5 * mad_u and abs(c[1] - med_m) <= 3.5 * mad_m
        ]
        if len(clean) < 3:
            clean = indiv
        mean_uc = sum(c[0] for c in clean) / len(clean)
        sd_uc = math.sqrt(sum((c[0] - mean_uc) ** 2 for c in clean) / max(1, len(clean) - 1))
        mean_mc = sum(c[1] for c in clean) / len(clean)
        sd_mc = math.sqrt(sum((c[1] - mean_mc) ** 2 for c in clean) / max(1, len(clean) - 1))

        by_cap[n_cap] = {
            "u_min": u_min,
            "u_cross": u_cross,
            "mu_cross": mu_cross,
            "clean_crossings": clean,
            "n_crossings_clean": len(clean),
            "sd_uc": sd_uc,
            "sd_mc": sd_mc,
        }

    top = by_cap[max_n]
    prv = by_cap[max_n - 4]
    u_th = top["u_cross"]
    u_shift = 0.5 * abs(top["u_cross"] - prv["u_cross"])
    u_th_err = math.hypot(top["sd_uc"], u_shift)

    mu_th = top["mu_cross"]
    mu_shift = 0.5 * abs(top["mu_cross"] - prv["mu_cross"])
    mu_th_err = math.hypot(top["sd_mc"], mu_shift)

    beta_th = math.log(u_th)
    beta_th_err = u_th_err / u_th

    return top_curve, by_cap, {
        "method": "IDA_upward_crossing",
        "crossing_grid_du": round(u_grid_cross[1] - u_grid_cross[0], 6),
        "u_trough_min": top["u_min"],
        "n_crossings_clean": top["n_crossings_clean"],
        "u_theta": u_th,
        "u_theta_err": u_th_err,
        "beta_theta": beta_th,
        "beta_theta_err": beta_th_err,
        "mu_theta": mu_th,
        "mu_theta_err": mu_th_err,
        "u_theta_sd_approximants": top["sd_uc"],
        "u_theta_half_shift_n4": u_shift,
    }


def find_specific_heat_peak_u(biv_by_n, N: int, u_lo: float = 1.1, u_hi: float = 3.8) -> tuple:
    """Find exact u_peak(N) where K_3(N, u) == 0 (i.e. d C_N(u) / d beta == 0) via bisection."""
    us = [u_lo + (u_hi - u_lo) * i / 80.0 for i in range(81)]
    vals = [(u, compute_cumulants_at_u(biv_by_n, N, u)) for u in us]
    brackets = []
    for i in range(len(vals) - 1):
        if vals[i][1]["k3"] >= 0.0 and vals[i + 1][1]["k3"] <= 0.0:
            brackets.append((vals[i][0], vals[i + 1][0]))
    if not brackets:
        best_u, best_c = max(vals, key=lambda x: x[1]["c_v"])
        return best_u, best_c["c_v"], best_c["mean_m_per_N"]
    a, b = brackets[-1]
    for _ in range(50):
        mid = 0.5 * (a + b)
        cm = compute_cumulants_at_u(biv_by_n, N, mid)
        if cm["k3"] > 0.0:
            a = mid
        else:
            b = mid
    u_pk = 0.5 * (a + b)
    c_pk = compute_cumulants_at_u(biv_by_n, N, u_pk)
    return u_pk, c_pk["c_v"], c_pk["mean_m_per_N"]


def lattice_label_spans(lat: str, font: str = "F1", prefix: str = "", short: bool = False):
    """Return rich_text spans with formatted superscripts."""
    if lat == "square":
        return [(font, prefix + "Square (4", 1.0, 0.0), (font, "4", 0.72, 0.36), (font, ")", 1.0, 0.0)]
    if lat == "honeycomb":
        return [(font, prefix + "Honeycomb (6", 1.0, 0.0), (font, "3", 0.72, 0.36), (font, ")", 1.0, 0.0)]
    if lat == "star_3_12_12":
        sp = ", " if prefix else ","
        return [(font, prefix + f"Star (3{sp}12", 1.0, 0.0), (font, "2", 0.72, 0.36), (font, ")", 1.0, 0.0)]
    if lat == "kagome":
        if short:
            return [(font, prefix + "Kagome", 1.0, 0.0)]
        sp = ", " if prefix else ","
        return [(font, prefix + f"Kagome (3{sp}6{sp}3{sp}6)", 1.0, 0.0)]
    if lat == "bounce":
        if short:
            return [(font, prefix + "Bounce", 1.0, 0.0)]
        sp = ", " if prefix else ","
        return [(font, prefix + f"Bounce (3{sp}4{sp}6{sp}4)", 1.0, 0.0)]
    return [(font, prefix + lat, 1.0, 0.0)]


def draw_fig1_lattices(out_pdf: str):
    """
    Figure 1: 4-panel Euclidean Archimedean lattice embeddings with representative ISAPs and contacts.
    """
    c = PDFCanvas(510, 152)
    panels = [
        ("honeycomb", "(a) ", 12, 18, 112, 112, 3.9),
        ("star_3_12_12", "(b) ", 138, 18, 112, 112, 5.2),
        ("kagome", "(c) ", 264, 18, 112, 112, 3.1),
        ("bounce", "(d) ", 390, 18, 112, 112, 4.3),
    ]

    for lat, pref, x0, y0, pw, ph, span_r in panels:
        u1, u2, basis, _ = get_lattice_geometry(lat)
        c.save()
        c.set_stroke_rgb(0.75, 0.77, 0.80)
        c.set_line_width(0.55)
        c.rect(x0, y0, pw, ph, fill=False, stroke=True)
        c.clip_rect(x0 + 1, y0 + 1, pw - 2, ph - 2)

        pts = []
        for ix in range(-6, 7):
            for iy in range(-6, 7):
                for b_idx, (bx, by) in enumerate(basis):
                    px = ix * u1[0] + iy * u2[0] + bx
                    py = ix * u1[1] + iy * u2[1] + by
                    if abs(px) <= span_r * 1.4 and abs(py) <= span_r * 1.4:
                        pts.append((px, py, ix, iy, b_idx))

        scale = pw / (2.0 * span_r)
        cx0 = x0 + 0.5 * pw
        cy0 = y0 + 0.5 * ph

        def to_scr(px, py):
            return cx0 + px * scale, cy0 + py * scale

        edges = []
        nP = len(pts)
        for i in range(nP):
            for j in range(i + 1, nP):
                d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                if abs(d - 1.0) < 1e-4:
                    edges.append((i, j))

        c.set_stroke_rgb(0.78, 0.80, 0.84)
        c.set_line_width(0.65)
        for i, j in edges:
            sx1, sy1 = to_scr(pts[i][0], pts[i][1])
            sx2, sy2 = to_scr(pts[j][0], pts[j][1])
            c.line(sx1, sy1, sx2, sy2)

        adj = defaultdict(list)
        for i, j in edges:
            adj[i].append(j)
            adj[j].append(i)
        center_nodes = sorted(range(nP), key=lambda i: math.hypot(pts[i][0], pts[i][1]))
        target_len = {"honeycomb": 14, "star_3_12_12": 15, "kagome": 11, "bounce": 12}[lat]

        best_cycle = None
        best_contacts = -1
        min_req_contacts = 2 if lat == "honeycomb" else 3
        for s_node in center_nodes[:12]:
            vis = {s_node}
            path = [s_node]

            def search_cyc(u):
                nonlocal best_cycle, best_contacts
                if best_contacts >= min_req_contacts:
                    return
                if len(path) == target_len:
                    if s_node in adj[u]:
                        vset = set(path)
                        ind = sum(1 for x in vset for y in adj[x] if y in vset) // 2
                        mc = ind - target_len
                        if mc > best_contacts:
                            best_contacts = mc
                            best_cycle = list(path)
                    return
                for w in adj[u]:
                    if w not in vis and math.hypot(pts[w][0], pts[w][1]) < span_r * 0.88:
                        vis.add(w)
                        path.append(w)
                        search_cyc(w)
                        path.pop()
                        vis.remove(w)

            search_cyc(s_node)
            if best_contacts >= min_req_contacts:
                break

        if best_cycle:
            cyc_set = set(best_cycle)
            cyc_edges = set()
            for k in range(len(best_cycle)):
                a, b = best_cycle[k], best_cycle[(k + 1) % len(best_cycle)]
                cyc_edges.add((min(a, b), max(a, b)))

            c.set_stroke_rgb(0.86, 0.18, 0.15)
            c.set_line_width(1.35)
            c.set_dash([2.2, 1.8])
            for a in cyc_set:
                for b in adj[a]:
                    if b in cyc_set and a < b and (a, b) not in cyc_edges:
                        sx1, sy1 = to_scr(pts[a][0], pts[a][1])
                        sx2, sy2 = to_scr(pts[b][0], pts[b][1])
                        c.line(sx1, sy1, sx2, sy2)

            c.set_dash(None)
            c.set_stroke_rgb(0.10, 0.32, 0.68)
            c.set_line_width(1.9)
            poly_scr = [to_scr(pts[v][0], pts[v][1]) for v in best_cycle]
            c.polyline(poly_scr, close=True, fill=False, stroke=True)

            c.set_fill_rgb(0.10, 0.32, 0.68)
            c.set_stroke_rgb(1.0, 1.0, 1.0)
            c.set_line_width(0.5)
            for sx, sy in poly_scr:
                c.circle(sx, sy, 2.0, fill=True, stroke=True)

        c.restore()
        c.set_fill_rgb(0.08, 0.08, 0.10)
        c.rich_text(x0 + 0.5 * pw, y0 + ph + 5.5, lattice_label_spans(lat, font="F3", prefix=pref), size=8.2, align="center")
        if best_cycle:
            c.rich_text(
                x0 + 0.5 * pw, y0 - 11.0,
                [
                    ("F1", "Example ISAP: ", 1.0, 0.0),
                    ("F2", "N", 1.0, 0.0),
                    ("F1", f" = {len(best_cycle)}, ", 1.0, 0.0),
                    ("F2", "m", 1.0, 0.0),
                    ("F1", f" = {best_contacts}", 1.0, 0.0),
                ],
                size=7.6, align="center",
            )

    c.write_pdf(out_pdf)


def draw_fig2_ida(ida_curves, summary, out_pdf: str):
    c = PDFCanvas(246, 324)
    colors = {
        "square":    (0.12, 0.35, 0.72),
        "honeycomb": (0.10, 0.58, 0.32),
        "kagome":    (0.84, 0.22, 0.16),
        "bounce":    (0.58, 0.22, 0.68),
    }
    markers = {"square": "s", "honeycomb": "o", "kagome": "^", "bounce": "d"}

    # Top 2x2 legend bar
    c.save()
    c.set_fill_rgb(0.985, 0.985, 0.99)
    c.set_stroke_rgb(0.80, 0.80, 0.82)
    c.set_line_width(0.45)
    c.rect(42, 295, 192, 24, fill=True, stroke=True)
    leg_pos = [
        ("square", 47, 308), ("honeycomb", 139, 308),
        ("kagome", 47, 298), ("bounce", 139, 298),
    ]
    for lat, lx, ly in leg_pos:
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        c.set_fill_rgb(r, gc, bc)
        c.set_line_width(1.05)
        c.line(lx, ly + 2.3, lx + 12, ly + 2.3)
        c.marker(markers[lat], lx + 6.0, ly + 2.3, size=1.9)
        c.set_fill_rgb(0.1, 0.1, 0.1)
        c.rich_text(lx + 15, ly, lattice_label_spans(lat, font="F1"), size=7.1, align="left")
    c.restore()

    # Panel (a): Effective exponent 2 - alpha_eff(u) vs u across [0.95, 3.18] x [0.72, 3.65]
    ax1 = PlotBox(c, 42, 174, 192, 114, 0.95, 3.18, 0.72, 3.65)
    ax1.draw_frame_and_ticks([1.0, 1.5, 2.0, 2.5, 3.0], [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], xfmt="{:.1f}", yfmt="{:.1f}")

    # Reference lines: SAW 2\nu = 3/2 and Tricritical \theta: 2\nu = 8/7
    c.save()
    c.set_stroke_rgb(0.35, 0.35, 0.38)
    c.set_line_width(0.8)
    c.set_dash([3.0, 2.0])
    y_saw = ax1.py(1.5)
    c.line(ax1.x0, y_saw, ax1.x0 + ax1.w, y_saw)
    c.set_fill_rgb(0.20, 0.20, 0.22)
    c.rich_text(
        ax1.px(1.22), ax1.py(1.70),
        [("F1", "SAW: 2", 1.0, 0.0), ("F4", "n", 1.0, 0.0), ("F1", " = 3/2", 1.0, 0.0)],
        size=7.1, align="left",
    )

    c.set_stroke_rgb(0.80, 0.12, 0.12)
    y_th = ax1.py(8.0 / 7.0)
    c.line(ax1.x0, y_th, ax1.x0 + ax1.w, y_th)
    c.set_fill_rgb(0.68, 0.08, 0.08)
    c.rich_text(
        ax1.x0 + ax1.w - 3.5, y_th - 8.2,
        [("F1", "Tricritical ", 1.0, 0.0), ("F4", "q", 1.0, 0.0), ("F1", ": 2", 1.0, 0.0),
         ("F4", "n", 1.0, 0.0), ("F1", " = 8/7", 1.0, 0.0)],
        size=7.0, align="right",
    )
    c.restore()

    c.save()
    c.clip_rect(ax1.x0, ax1.y0, ax1.w, ax1.h)
    for lat in ["square", "honeycomb", "kagome", "bounce"]:
        pts = [(u, g) for (u, _, _, g, _) in ida_curves.get(lat, []) if 0.95 <= u <= 3.16]
        if len(pts) >= 2:
            r, g_col, b_col = colors[lat]
            c.set_stroke_rgb(r, g_col, b_col)
            c.set_fill_rgb(r, g_col, b_col)
            c.set_line_width(1.1)
            scr = [(ax1.px(u), ax1.py(gv)) for u, gv in pts]
            c.polyline(scr, close=False, fill=False, stroke=True)
            for sx, sy in scr[::2]:
                c.marker(markers[lat], sx, sy, size=1.9, fill=True, stroke=True)
    c.restore()

    c.text(ax1.x0 + 5, ax1.y0 + ax1.h - 11, "(a)", font="F3", size=8.8)
    c.rich_text(
        11, ax1.y0 + 0.5 * ax1.h,
        [("F1", "Exponent 2 ", 1.0, 0.0), ("F4", "-", 1.0, 0.0), ("F1", " ", 1.0, 0.0),
         ("F4", "a", 1.0, 0.0), ("F1", "eff", 0.70, -0.22),
         ("F1", "(", 1.0, 0.0), ("F2", "u", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.5, align="center", angle_deg=90,
    )

    # Panel (b): Growth constant mu(u) vs u across [0.95, 3.18] x [1.72, 4.85]
    ax2 = PlotBox(c, 42, 34, 192, 114, 0.95, 3.18, 1.72, 4.85)
    ax2.draw_frame_and_ticks([1.0, 1.5, 2.0, 2.5, 3.0], [2.0, 2.5, 3.0, 3.5, 4.0, 4.5], xfmt="{:.1f}", yfmt="{:.1f}")

    c.save()
    c.clip_rect(ax2.x0, ax2.y0, ax2.w, ax2.h)
    for lat in ["square", "honeycomb", "kagome", "bounce"]:
        pts = [(u, mu) for (u, mu, _, _, _) in ida_curves.get(lat, []) if 0.95 <= u <= 3.16]
        if len(pts) >= 2:
            r, gc, bc = colors[lat]
            c.set_stroke_rgb(r, gc, bc)
            c.set_fill_rgb(r, gc, bc)
            c.set_line_width(1.1)
            scr = [(ax2.px(u), ax2.py(mv)) for u, mv in pts]
            c.polyline(scr, close=False, fill=False, stroke=True)
            for sx, sy in scr[::2]:
                c.marker(markers[lat], sx, sy, size=1.9, fill=True, stroke=True)
    c.restore()

    c.text(ax2.x0 + 5, ax2.y0 + ax2.h - 11, "(b)", font="F3", size=8.8)
    c.rich_text(
        11, ax2.y0 + 0.5 * ax2.h,
        [("F1", "Growth factor ", 1.0, 0.0), ("F4", "m", 1.0, 0.0),
         ("F1", "(", 1.0, 0.0), ("F2", "u", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.5, align="center", angle_deg=90,
    )
    c.rich_text(
        ax2.x0 + 0.5 * ax2.w, 8,
        [("F1", "Contact fugacity ", 1.0, 0.0), ("F2", "u", 1.0, 0.0),
         ("F1", " = exp(", 1.0, 0.0), ("F4", "b", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.6, align="center",
    )

    c.write_pdf(out_pdf)


def draw_fig3_cumulants(cumulant_curves, summary, out_pdf: str):
    c = PDFCanvas(246, 305)
    colors = {
        "square":       (0.12, 0.35, 0.72),
        "honeycomb":    (0.10, 0.58, 0.32),
        "star_3_12_12": (0.85, 0.52, 0.08),
        "kagome":       (0.84, 0.22, 0.16),
        "bounce":       (0.58, 0.22, 0.68),
    }

    # Panel (a): Contact density <m>_N / N vs u at max N
    ax1 = PlotBox(c, 42, 174, 192, 114, 1.0, 3.4, 0.0, 0.68)
    ax1.draw_frame_and_ticks([1.0, 1.5, 2.0, 2.5, 3.0], [0.0, 0.2, 0.4, 0.6], xfmt="{:.1f}", yfmt="{:.1f}")

    c.save()
    c.set_stroke_rgb(0.58, 0.16, 0.14)
    c.set_line_width(0.75)
    c.set_dash([2.5, 2.0])
    y_half = ax1.py(0.5)
    c.line(ax1.x0, y_half, ax1.x0 + ax1.w, y_half)
    c.set_fill_rgb(0.48, 0.10, 0.10)
    c.rich_text(
        ax1.x0 + 5, y_half + 3.5,
        [("F1", "Kagome triangle detour ", 1.0, 0.0), ("F2", "m", 1.0, 0.0),
         ("F1", "/", 1.0, 0.0), ("F2", "N", 1.0, 0.0), ("F1", " = 1/2", 1.0, 0.0)],
        size=6.6, align="left",
    )

    c.set_stroke_rgb(0.45, 0.18, 0.55)
    y_third = ax1.py(1.0 / 3.0)
    c.line(ax1.x0, y_third, ax1.x0 + ax1.w, y_third)
    c.set_fill_rgb(0.38, 0.12, 0.48)
    c.rich_text(
        ax1.x0 + ax1.w - 4.5, y_third + 3.4,
        [("F1", "Bounce triangle detour ", 1.0, 0.0), ("F2", "m", 1.0, 0.0),
         ("F1", "/", 1.0, 0.0), ("F2", "N", 1.0, 0.0), ("F1", " = 1/3", 1.0, 0.0)],
        size=6.6, align="right",
    )
    c.restore()

    c.save()
    c.clip_rect(ax1.x0, ax1.y0, ax1.w, ax1.h)
    for lat in ["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]:
        cc = cumulant_curves[lat]
        top_n = max(cc["series"].keys())
        us = cc["u"]
        ys = [row["mean_m_per_N"] for row in cc["series"][top_n]]
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        c.set_line_width(1.3)
        c.polyline([(ax1.px(u), ax1.py(y)) for u, y in zip(us, ys)], close=False, fill=False, stroke=True)
    c.restore()

    c.text(ax1.x0 + 5, ax1.y0 + ax1.h - 11, "(a)", font="F3", size=8.8)
    c.rich_text(
        11, ax1.y0 + 0.5 * ax1.h,
        [("F1", "Contact density ", 1.0, 0.0), ("F4", "\xe1", 1.0, 0.0), ("F2", "m", 1.0, 0.0),
         ("F4", "\xf1", 1.0, 0.0), ("F2", "N", 0.72, -0.22),
         ("F1", " / ", 1.0, 0.0), ("F2", "N", 1.0, 0.0)],
        size=8.4, align="center", angle_deg=90,
    )

    # Panel (b): Specific heat per monomer C_N(u) = Var(m)_N / N vs u at max N
    ax2 = PlotBox(c, 42, 34, 192, 114, 1.0, 3.4, 0.04, 0.56)
    ax2.draw_frame_and_ticks([1.0, 1.5, 2.0, 2.5, 3.0], [0.1, 0.2, 0.3, 0.4, 0.5], xfmt="{:.1f}", yfmt="{:.1f}")

    c.save()
    c.clip_rect(ax2.x0, ax2.y0, ax2.w, ax2.h)
    for lat in ["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]:
        cc = cumulant_curves[lat]
        us = cc["u"]
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        ns_sorted = sorted(cc["series"].keys())
        if len(ns_sorted) >= 2:
            c.set_line_width(0.8)
            c.set_dash([2.0, 1.8])
            ys_prev = [row["c_v"] for row in cc["series"][ns_sorted[-2]]]
            c.polyline([(ax2.px(u), ax2.py(y)) for u, y in zip(us, ys_prev)], close=False, fill=False, stroke=True)
        c.set_dash(None)
        c.set_line_width(1.35)
        ys_top = [row["c_v"] for row in cc["series"][ns_sorted[-1]]]
        c.polyline([(ax2.px(u), ax2.py(y)) for u, y in zip(us, ys_top)], close=False, fill=False, stroke=True)
    c.restore()

    # Legend in panel (b) with solid/dashed key row
    lx, ly = ax2.x0 + 106, ax2.y0 + 55
    c.save()
    c.set_fill_rgb(1.0, 1.0, 1.0)
    c.set_stroke_rgb(0.80, 0.80, 0.82)
    c.set_line_width(0.4)
    c.rect(lx, ly, 83, 56, fill=True, stroke=True)
    short_Map = {
        "square": [("F1", "Square", 1.0, 0.0)],
        "honeycomb": [("F1", "Honeycomb", 1.0, 0.0)],
        "star_3_12_12": [("F1", "Star (3,12", 1.0, 0.0), ("F1", "2", 0.72, 0.36), ("F1", ")", 1.0, 0.0)],
        "kagome": [("F1", "Kagome", 1.0, 0.0)],
        "bounce": [("F1", "Bounce", 1.0, 0.0)],
    }
    for idx, lat in enumerate(["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]):
        yy = ly + 47.6 - idx * 8.1
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        c.set_dash(None)
        c.set_line_width(1.3)
        c.line(lx + 3.5, yy + 2.2, lx + 12.5, yy + 2.2)
        c.set_fill_rgb(0.1, 0.1, 0.1)
        top_n = max(cumulant_curves[lat]["series"].keys())
        spans = list(short_Map[lat]) + [("F1", " (", 1.0, 0.0), ("F2", "N", 1.0, 0.0), ("F1", f"={top_n})", 1.0, 0.0)]
        c.rich_text(lx + 15.0, yy, spans, size=6.1, align="left")

    # Subtle separator + solid/dashed key row at bottom of legend box
    c.set_stroke_rgb(0.84, 0.84, 0.86)
    c.set_line_width(0.35)
    c.line(lx + 3, ly + 11.2, lx + 80, ly + 11.2)
    yk = ly + 3.1
    c.set_stroke_rgb(0.20, 0.20, 0.22)
    c.set_fill_rgb(0.12, 0.12, 0.14)
    c.set_line_width(1.25)
    c.set_dash(None)
    c.line(lx + 3.5, yk + 2.1, lx + 11.5, yk + 2.1)
    c.rich_text(lx + 13.5, yk, [("F2", "N", 1.0, 0.0), ("F1", "max", 0.72, -0.22)], size=5.9, align="left")
    c.set_line_width(0.85)
    c.set_dash([2.0, 1.6])
    c.line(lx + 33.0, yk + 2.1, lx + 41.0, yk + 2.1)
    c.set_dash(None)
    c.rich_text(
        lx + 43.0, yk,
        [("F2", "N", 1.0, 0.0), ("F1", "max", 0.72, -0.22),
         ("F1", " ", 1.0, 0.0), ("F4", "-", 1.0, 0.0), ("F1", " ", 1.0, 0.0),
         ("F4", "D", 1.0, 0.0), ("F2", "N", 1.0, 0.0)],
        size=5.9, align="left",
    )
    c.restore()

    c.text(ax2.x0 + 5, ax2.y0 + ax2.h - 11, "(b)", font="F3", size=8.8)
    c.rich_text(
        11, ax2.y0 + 0.5 * ax2.h,
        [("F1", "Specific heat ", 1.0, 0.0), ("F2", "C", 1.0, 0.0), ("F2", "N", 0.72, -0.22),
         ("F1", "(", 1.0, 0.0), ("F2", "u", 1.0, 0.0), ("F1", ") = Var(", 1.0, 0.0),
         ("F2", "m", 1.0, 0.0), ("F1", ")", 1.0, 0.0), ("F2", "N", 0.72, -0.22),
         ("F1", " / ", 1.0, 0.0), ("F2", "N", 1.0, 0.0)],
        size=8.0, align="center", angle_deg=90,
    )
    c.rich_text(
        ax2.x0 + 0.5 * ax2.w, 8,
        [("F1", "Contact fugacity ", 1.0, 0.0), ("F2", "u", 1.0, 0.0),
         ("F1", " = exp(", 1.0, 0.0), ("F4", "b", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.6, align="center",
    )

    c.write_pdf(out_pdf)


def draw_fig4_fisher(fisher_data, out_pdf: str):
    c = PDFCanvas(246, 336)
    colors = {
        "square":       (0.12, 0.35, 0.72),
        "honeycomb":    (0.10, 0.58, 0.32),
        "star_3_12_12": (0.85, 0.52, 0.08),
        "kagome":       (0.84, 0.22, 0.16),
        "bounce":       (0.58, 0.22, 0.68),
    }
    markers = {"square": "s", "honeycomb": "o", "star_3_12_12": "v", "kagome": "^", "bounce": "d"}

    # Top 5-lattice Legend Bar (2 rows: 3 items on top row, 2 items on bottom row)
    c.save()
    c.set_fill_rgb(0.985, 0.985, 0.99)
    c.set_stroke_rgb(0.80, 0.80, 0.82)
    c.set_line_width(0.45)
    c.rect(42, 306, 192, 25, fill=True, stroke=True)
    leg_items = [
        ("square",       46, 320, [("F1", "Square (4", 1.0, 0.0), ("F1", "4", 0.72, 0.36), ("F1", ")", 1.0, 0.0)]),
        ("honeycomb",   106, 320, [("F1", "Honeycomb (6", 1.0, 0.0), ("F1", "3", 0.72, 0.36), ("F1", ")", 1.0, 0.0)]),
        ("star_3_12_12", 177, 320, [("F1", "Star (3,12", 1.0, 0.0), ("F1", "2", 0.72, 0.36), ("F1", ")", 1.0, 0.0)]),
        ("kagome",       58, 310, [("F1", "Kagome (3,6,3,6)", 1.0, 0.0)]),
        ("bounce",      146, 310, [("F1", "Bounce (3,4,6,4)", 1.0, 0.0)]),
    ]
    for lat, lx, ly, spans in leg_items:
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        c.set_fill_rgb(r, gc, bc)
        c.set_line_width(0.95)
        c.line(lx, ly + 2.2, lx + 9, ly + 2.2)
        c.marker(markers[lat], lx + 4.5, ly + 2.2, size=1.75)
        c.set_fill_rgb(0.1, 0.1, 0.1)
        c.rich_text(lx + 11.5, ly, spans, size=6.4, align="left")
    c.restore()

    # Panel (a): Complex u-plane Fisher zero locus (Im u > 0) at top N across [-4.6, 5.4] x [0.0, 4.2]
    ax1 = PlotBox(c, 42, 184, 192, 114, -4.6, 5.4, 0.0, 4.2)
    ax1.draw_frame_and_ticks([-4.0, -2.0, 0.0, 2.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0], xfmt="{:.1f}", yfmt="{:.1f}")

    c.save()
    c.clip_rect(ax1.x0, ax1.y0, ax1.w, ax1.h)
    for lat in ["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]:
        roots = fisher_data[lat]["top_roots"]
        r, gc, bc = colors[lat]
        c.set_stroke_rgb(r, gc, bc)
        c.set_fill_rgb(r, gc, bc)
        c.set_line_width(0.45)
        for ur, ui in roots:
            if ui > 1e-4 and -4.6 <= ur <= 5.4 and ui <= 4.2:
                c.marker(markers[lat], ax1.px(ur), ax1.py(ui), size=1.75, fill=True, stroke=True)
    c.restore()

    c.text(ax1.x0 + 5, ax1.y0 + ax1.h - 11, "(a)", font="F3", size=8.8)
    c.rich_text(
        11, ax1.y0 + 0.5 * ax1.h,
        [("F1", "Im(", 1.0, 0.0), ("F2", "u", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.6, align="center", angle_deg=90,
    )
    c.rich_text(
        ax1.x0 + 0.5 * ax1.w, ax1.y0 - 21,
        [("F1", "Re(", 1.0, 0.0), ("F2", "u", 1.0, 0.0), ("F1", ")", 1.0, 0.0)],
        size=8.5, align="center",
    )

    # Panel (b): Log-log leading Fisher zero pinch angle vs N compared with slope -phi = -3/7
    ax2 = PlotBox(c, 42, 34, 192, 114, 2.85, 5.05, -0.90, 0.10)
    ax2.draw_frame_and_ticks([3.0, 3.5, 4.0, 4.5, 5.0], [-0.8, -0.6, -0.4, -0.2, 0.0], xfmt="{:.1f}", yfmt="{:.1f}")

    # Theoretical slope -3/7 guide line placed cleanly in open upper-right region
    c.save()
    c.set_stroke_rgb(0.25, 0.25, 0.28)
    c.set_line_width(0.9)
    c.set_dash([3.0, 2.0])
    x_g1, x_g2 = 3.75, 4.85
    y_g1 = -0.02
    y_g2 = y_g1 - (3.0 / 7.0) * (x_g2 - x_g1)
    c.line(ax2.px(x_g1), ax2.py(y_g1), ax2.px(x_g2), ax2.py(y_g2))
    c.set_fill_rgb(0.18, 0.18, 0.20)
    c.rich_text(
        ax2.px(4.20), ax2.py(-0.13),
        [("F1", "Exact slope ", 1.0, 0.0), ("F4", "-", 1.0, 0.0),
         ("F4", "f", 1.0, 0.0), ("F1", " = ", 1.0, 0.0), ("F4", "-", 1.0, 0.0), ("F1", "3/7", 1.0, 0.0)],
        size=7.0, align="left",
    )
    c.restore()

    c.save()
    c.clip_rect(ax2.x0, ax2.y0, ax2.w, ax2.h)
    for lat in ["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]:
        seq = fisher_data[lat]["leading_seq"]
        pts = [(math.log(nn), math.log(math.atan2(ui, ur))) for (nn, ur, ui) in seq if ui > 0 and ur > 0]
        if len(pts) >= 2:
            r, gc, bc = colors[lat]
            c.set_stroke_rgb(r, gc, bc)
            c.set_fill_rgb(r, gc, bc)
            c.set_line_width(1.1)
            scr = [(ax2.px(lx_v), ax2.py(ly_v)) for lx_v, ly_v in pts]
            c.polyline(scr, close=False, fill=False, stroke=True)
            for sx, sy in scr:
                c.marker(markers[lat], sx, sy, size=2.0, fill=True, stroke=True)
    c.restore()

    c.text(ax2.x0 + 5, ax2.y0 + ax2.h - 11, "(b)", font="F3", size=8.8)
    c.rich_text(
        11, ax2.y0 + 0.5 * ax2.h,
        [("F1", "ln arg(", 1.0, 0.0), ("F2", "u", 1.0, 0.0),
         ("F1", "0", 0.72, -0.22), ("F1", ")", 1.0, 0.0)],
        size=8.4, align="center", angle_deg=90,
    )
    c.rich_text(
        ax2.x0 + 0.5 * ax2.w, 8,
        [("F1", "ln ", 1.0, 0.0), ("F2", "N", 1.0, 0.0)],
        size=8.6, align="center",
    )

    c.write_pdf(out_pdf)


def run_all():
    os.makedirs(os.path.join(ROOT_DIR, "paper"), exist_ok=True)

    paths = {lat: pick_best_json(lat) for lat in ["square", "honeycomb", "kagome", "bounce"]}
    hc_data = json.load(open(paths["honeycomb"]))
    star_n = 2 * hc_data["max_n"] + 3
    star_path = os.path.join(ROOT_DIR, "data", f"gpu_star_N{star_n}.json")
    expand_honeycomb_to_star(paths["honeycomb"], star_path)
    paths["star_3_12_12"] = star_path

    print("Selected highest-order exact datasets:")
    for k, p in paths.items():
        print(f"  {k:14s} -> {os.path.basename(p)}")

    summary = {"datasets": {}, "pure_sap": {}, "theta_point": {}, "fisher_zeros": {}}

    for lat, path in paths.items():
        d = json.load(open(path))
        max_n = d["max_n"]
        n_coeffs = len(d["isap_bivariate"])
        biv_tmp = defaultdict(list)
        for k, v in d["isap_bivariate"].items():
            nn, mm = map(int, k.split(","))
            biv_tmp[nn].append((mm, int(v)))
        c_u1 = compute_cumulants_at_u(biv_tmp, max_n, 1.0)
        summary["datasets"][lat] = {
            "file": os.path.basename(path),
            "max_n": max_n,
            "peak_states": d.get("peak_states", 0),
            "nonzero_bivariate_terms": n_coeffs,
            "max_sap_count": d["sap_totals"][str(max_n)],
            "u1_contact_density_at_max_n": c_u1["mean_m_per_N"],
        }
        if lat in ("square", "honeycomb"):
            res = analyze_single_variable_series(d["sap_totals"], even_only=True)
        elif lat == "star_3_12_12":
            res = analyze_single_variable_series(d["sap_totals"], even_only=False)
            res["mu_exact"] = resolve_exact_star_mu()
        else:
            res = analyze_frustrated_nonbipartite_series(d["sap_totals"], u_val=1.0)
        if lat == "honeycomb":
            res["mu_exact"] = math.sqrt(2.0 + math.sqrt(2.0))
        summary["pure_sap"][lat] = res

    # Uniform 43-point u grid across [1.00, 3.10] (odd count -> markers on both endpoints in Fig. 2)
    u_grid_common = [round(1.0 + 0.05 * i, 4) for i in range(43)]
    u_fine_cross_map = {
        "square":    [round(1.70 + 0.005 * i, 4) for i in range(81)],   # [1.70, 2.10]
        "honeycomb": [round(2.20 + 0.005 * i, 4) for i in range(161)],  # [2.20, 3.00]
    }

    # Verified fixed modular parity sequences for complex Fisher zeros
    fisher_parity_seqs = {
        "square":       [40, 42, 44, 46, 48, 50, 52],
        "honeycomb":    [48, 52, 56, 60, 64],
        "star_3_12_12": [81, 93, 105, 117, 129],
        "kagome":       [25, 31, 37, 43],
        "bounce":       [20, 23, 26, 29, 32],
    }

    ida_curves = {}
    cumulant_curves = {}
    fisher_data = {}
    bipartite_caps = {}

    for lat in ["square", "honeycomb", "star_3_12_12", "kagome", "bounce"]:
        d = json.load(open(paths[lat]))
        max_n = d["max_n"]
        biv = defaultdict(list)
        for k, v in d["isap_bivariate"].items():
            n, m = map(int, k.split(","))
            biv[n].append((m, int(v)))

        step_n = 4 if lat in ("square", "honeycomb") else (12 if lat == "star_3_12_12" else 3)
        n_trio = [max_n - 2 * step_n, max_n - step_n, max_n]
        u_fine = [round(1.0 + 0.04 * i, 4) for i in range(61)]  # 1.00 .. 3.40
        cumulant_curves[lat] = {"n_trio": n_trio, "u": u_fine, "series": {}}
        for nn in n_trio:
            if nn in biv:
                cumulant_curves[lat]["series"][nn] = [compute_cumulants_at_u(biv, nn, u) for u in u_fine]

        # Specific-heat peak sequence within a single modular parity branch
        if lat == "honeycomb":
            pk_ns = [n for n in sorted(biv.keys()) if n >= max_n - 24 and n % 4 == (max_n % 4)]
            u_hi_pk = 3.8
        elif lat == "square":
            pk_ns = [n for n in sorted(biv.keys()) if n >= max_n - 18]
            u_hi_pk = 3.8
        elif lat == "star_3_12_12":
            pk_ns = [n for n in sorted(biv.keys()) if n >= max_n - 60 and n % 12 == (max_n % 12)]
            u_hi_pk = 5.0
        else:
            pk_ns = [n for n in sorted(biv.keys()) if n >= max_n - 11]
            u_hi_pk = 3.8

        peaks = [
            [nn, *find_specific_heat_peak_u(biv, nn, 1.1, u_hi_pk)]
            for nn in pk_ns
        ]

        xs_f = [nn ** (-3.0 / 7.0) for (nn, _, _, _) in peaks[-6:]]
        ys_f = [upk for (_, upk, _, _) in peaks[-6:]]
        mx_f = sum(xs_f) / len(xs_f)
        my_f = sum(ys_f) / len(ys_f)
        sl_f = sum((x - mx_f) * (y - my_f) for x, y in zip(xs_f, ys_f)) / max(1e-15, sum((x - mx_f) ** 2 for x in xs_f))
        u_theta_fsc = my_f - sl_f * mx_f

        if lat in ("square", "honeycomb"):
            curve_pts, caps_info, th_info = extract_bipartite_ida_theta(
                biv, max_n, u_grid_common, u_fine_cross_map[lat]
            )
            ida_curves[lat] = curve_pts
            bipartite_caps[lat] = caps_info
            th_info.update({
                "u_theta_cumulant_extrap": u_theta_fsc,
                "u_peak_at_max_n": peaks[-1][1],
                "cv_peak_at_max_n": peaks[-1][2],
                "m_density_at_peak": peaks[-1][3],
                "peaks_tail": peaks[-5:],
            })
            summary["theta_point"][lat] = th_info
        elif lat in ("kagome", "bounce"):
            curve_pts, th_info = analyze_period6_darboux_curve(biv, max_n, u_grid_common, u_theta_fsc)
            ida_curves[lat] = curve_pts
            th_info.update({
                "u_peak_at_max_n": peaks[-1][1],
                "cv_peak_at_max_n": peaks[-1][2],
                "m_density_at_peak": peaks[-1][3],
                "peaks_tail": peaks[-5:],
            })
            summary["theta_point"][lat] = th_info
        elif lat == "star_3_12_12":
            pk_ns_9 = [n for n in sorted(biv.keys()) if n >= 81 and n % 12 == 9]
            peaks_9 = [
                [nn, *find_specific_heat_peak_u(biv, nn, 1.1, u_hi_pk)]
                for nn in pk_ns_9
            ]
            summary["theta_point"][lat] = {
                "u_peak_at_max_n": peaks[-1][1],
                "cv_peak_at_max_n": peaks[-1][2],
                "m_density_at_peak": peaks[-1][3],
                "peaks_tail": peaks[-5:],
                "peaks_tail_mod12_9": peaks_9[-5:],
            }

        # Exact Fisher zeros along verified fixed modular parity sequences + top N locus
        seq_ns = fisher_parity_seqs[lat]
        fz_list = []
        for nn in seq_ns:
            fz = find_leading_fisher_zero(biv[nn])
            if fz:
                fz_list.append([nn, fz[0], fz[1], math.atan2(fz[1], fz[0])])
        top_fz = find_leading_fisher_zero(biv[max_n])
        all_roots_top = top_fz[2] if top_fz else []

        # Log-log linear fit of ln arg(u_0) vs ln N + consecutive two-point effective slopes
        lx_s = [math.log(r[0]) for r in fz_list]
        ly_s = [math.log(r[3]) for r in fz_list]
        mlx = sum(lx_s) / len(lx_s)
        mly = sum(ly_s) / len(ly_s)
        sxx = sum((x - mlx) ** 2 for x in lx_s)
        f_slope = sum((x - mlx) * (y - mly) for x, y in zip(lx_s, ly_s)) / sxx
        res_ly = [y - (mly + f_slope * (x - mlx)) for x, y in zip(lx_s, ly_s)]
        f_slope_err = math.sqrt(sum(r * r for r in res_ly) / max(1, len(lx_s) - 2) / sxx) if len(lx_s) > 2 else 0.0
        two_pt_slopes = [
            {
                "N1": fz_list[i][0],
                "N2": fz_list[i + 1][0],
                "slope": (ly_s[i + 1] - ly_s[i]) / (lx_s[i + 1] - lx_s[i]),
            }
            for i in range(len(fz_list) - 1)
        ]

        fisher_data[lat] = {
            "leading_seq": [(r[0], r[1], r[2]) for r in fz_list],
            "top_n": max_n,
            "top_roots": all_roots_top,
        }
        summary["fisher_zeros"][lat] = {
            "parity_sequence_n": seq_ns,
            "log_arg_vs_log_n_slope": f_slope,
            "log_arg_vs_log_n_slope_err": f_slope_err,
            "two_point_effective_slopes": two_pt_slopes,
            "exact_minus_phi": -3.0 / 7.0,
            "leading_zeros": [
                {"N": r[0], "re_u0": r[1], "im_u0": r[2], "arg_u0": r[3]}
                for r in fz_list
            ],
        }

    # Propagate Honeycomb theta-point and uncertainty to Star (3,12^2) via exact Theorem 1 mapping
    hc_th = summary["theta_point"]["honeycomb"]
    hc_caps = bipartite_caps["honeycomb"]
    hc_max_n = summary["datasets"]["honeycomb"]["max_n"]
    top_hc = hc_caps[hc_max_n]
    prv_hc = hc_caps[hc_max_n - 4]

    x_star_0, u_star_0 = map_honeycomb_theta_to_star(1.0 / hc_th["mu_theta"], hc_th["u_theta"])
    x_star_p, u_star_p = map_honeycomb_theta_to_star(1.0 / prv_hc["mu_cross"], prv_hc["u_cross"])
    mapped_clean = [map_honeycomb_theta_to_star(1.0 / mc, uc) for (uc, mc) in top_hc["clean_crossings"]]
    u_stars = [us for (_, us) in mapped_clean]
    mu_stars = [1.0 / xs for (xs, _) in mapped_clean]
    mean_us = sum(u_stars) / len(u_stars)
    mean_ms = sum(mu_stars) / len(mu_stars)
    sd_us = math.sqrt(sum((x - mean_us) ** 2 for x in u_stars) / max(1, len(u_stars) - 1))
    sd_ms = math.sqrt(sum((x - mean_ms) ** 2 for x in mu_stars) / max(1, len(mu_stars) - 1))

    u_star_err = math.hypot(sd_us, 0.5 * abs(u_star_0 - u_star_p))
    mu_star_0 = 1.0 / x_star_0
    mu_star_err = math.hypot(sd_ms, 0.5 * abs(mu_star_0 - (1.0 / x_star_p)))
    beta_star_0 = math.log(u_star_0)
    beta_star_err = u_star_err / u_star_0

    summary["theta_point"]["star_3_12_12"].update({
        "method": "ExactTheorem1MappedFromHoneycomb",
        "u_theta": u_star_0,
        "u_theta_err": u_star_err,
        "beta_theta": beta_star_0,
        "beta_theta_err": beta_star_err,
        "mu_theta": mu_star_0,
        "mu_theta_err": mu_star_err,
        "x_theta": x_star_0,
    })

    with open(os.path.join(ROOT_DIR, "data", "physics_summary.json"), "w") as sf:
        json.dump(summary, sf, indent=2)

    draw_fig1_lattices(os.path.join(ROOT_DIR, "paper", "fig1_lattices.pdf"))
    draw_fig2_ida(ida_curves, summary, os.path.join(ROOT_DIR, "paper", "fig2_ida_theta.pdf"))
    draw_fig3_cumulants(cumulant_curves, summary, os.path.join(ROOT_DIR, "paper", "fig3_cumulants.pdf"))
    draw_fig4_fisher(fisher_data, os.path.join(ROOT_DIR, "paper", "fig4_fisher_zeros.pdf"))
    print("Wrote data/physics_summary.json and paper/fig1..fig4.pdf")


if __name__ == "__main__":
    run_all()
