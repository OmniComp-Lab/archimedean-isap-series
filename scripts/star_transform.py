#!/usr/bin/env python3
"""
Analytical bivariate vertex-triangle decoration transformation (Theorem 1):
Maps exact honeycomb (6^3) ISAP coefficients c_{N, M}^{(6^3)} (N <= N_hc)
to untruncated truncated-hexagonal / star (3, 12^2) ISAP coefficients
c_{n, m}^{(3, 12^2)} for perimeters n <= 2 * N_hc + 3.

Formula per honeycomb unit cell (2 triangles = 6 vertices of (3, 12^2)):
  P_{(3,12^2)}(x, u) = 2 * x^3 + sum_{N, M} c_{N, M}^{(6^3)} * x^{2N} * (1 + u x)^{N - 2M} * (1 + 2 u x + u^3 x^2)^M
"""

from collections import defaultdict
import json
import math
import sys


def expand_honeycomb_to_star(hc_json_path: str, star_json_path: str):
    hc_data = json.load(open(hc_json_path))
    N_hc = hc_data["max_n"]
    # Next omitted honeycomb perimeter is N_hc + 2, starting at x^{2*(N_hc + 2)} = x^{2*N_hc + 4}.
    N_star_exact = 2 * N_hc + 3

    biv_hc = defaultdict(list)
    for k, v in hc_data["isap_bivariate"].items():
        n_s, m_s = k.split(",")
        biv_hc[(int(n_s), int(m_s))] = int(v)

    # Group by (N, M) and use precomputed powers of A(x,u) = (1 + u x) and B(x,u) = (1 + 2 u x + u^3 x^2)
    max_A = N_hc
    max_B = N_hc // 2

    # Represent bivariate polynomials as dict[(dx, du) -> int]
    pow_A = [{(0, 0): 1}]
    for k in range(1, max_A + 1):
        prev = pow_A[-1]
        cur = defaultdict(int)
        for (dx, du), c in prev.items():
            cur[(dx, du)] += c
            if dx + 1 <= N_hc + 4:
                cur[(dx + 1, du + 1)] += c
        pow_A.append(dict(cur))

    pow_B = [{(0, 0): 1}]
    for k in range(1, max_B + 1):
        prev = pow_B[-1]
        cur = defaultdict(int)
        for (dx, du), c in prev.items():
            cur[(dx, du)] += c
            cur[(dx + 1, du + 1)] += 2 * c
            cur[(dx + 2, du + 3)] += c
        pow_B.append(dict(cur))

    star_counts = defaultdict(int)
    star_counts[(3, 0)] = 2

    for (N, M), c_hc in sorted(biv_hc.items()):
        if 2 * N > N_star_exact:
            continue
        lim_dx = N_star_exact - 2 * N
        pA = pow_A[N - 2 * M]
        pB = pow_B[M]
        for (dx1, du1), v1 in pA.items():
            if dx1 > lim_dx:
                continue
            rem_dx = lim_dx - dx1
            cv1 = c_hc * v1
            for (dx2, du2), v2 in pB.items():
                if dx2 <= rem_dx:
                    star_counts[(2 * N + dx1 + dx2, du1 + du2)] += cv1 * v2

    sap_totals = defaultdict(int)
    biv_out = {}
    for (n, m), val in sorted(star_counts.items()):
        if n <= N_star_exact and val > 0:
            biv_out[f"{n},{m}"] = val
            sap_totals[n] += val

    out_payload = {
        "lattice": "star_3_12_12",
        "source_honeycomb_max_n": N_hc,
        "max_n": N_star_exact,
        "exact_connective_constant_analytic": resolve_exact_star_mu(),
        "sap_totals": {str(n): sap_totals[n] for n in sorted(sap_totals)},
        "isap_bivariate": biv_out,
    }
    with open(star_json_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(
        f"[STAR (3,12^2)] Transformed Honeycomb N={N_hc} -> Star exact N={N_star_exact}: "
        f"{len(biv_out)} non-zero (n,m) coefficients"
    )


def resolve_exact_star_mu() -> float:
    """Solve mu^3 - sqrt(2 + sqrt(2)) * (mu + 1) = 0 to machine precision."""
    c = math.sqrt(2.0 + math.sqrt(2.0))
    mu = 1.71104129
    for _ in range(30):
        f = mu ** 3 - c * (mu + 1.0)
        df = 3.0 * mu * mu - c
        mu -= f / df
    return mu


def map_honeycomb_theta_to_star(x_hc: float, u_hc: float):
    """
    Solve exact algebraic mapping for (x_star, u_star) given Honeycomb (x_hc, u_hc):
      1 + 2*t + t^3 * sqrt((1 + t)/x_hc) - u_hc * (1 + t)^2 = 0,   where t = u_star * x_star > 0.
    """
    # Bisection on t in [0.01, 50.0]
    def f(t):
        return 1.0 + 2.0 * t + (t ** 3) * math.sqrt((1.0 + t) / x_hc) - u_hc * ((1.0 + t) ** 2)

    lo, hi = 1e-4, 50.0
    # As t -> 0+, f(0) = 1 - u_hc < 0 for u_hc > 1; as t -> +inf, t^{3.5} dominates t^2 so f(hi) > 0.
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    x_star = math.sqrt(x_hc / (1.0 + t))
    u_star = t / x_star
    return x_star, u_star


if __name__ == "__main__":
    if len(sys.argv) == 3:
        expand_honeycomb_to_star(sys.argv[1], sys.argv[2])
    else:
        print("Exact mu_(3,12^2) =", f"{resolve_exact_star_mu():.15f}")
