#!/usr/bin/env python3
"""
Exact Euclidean-coordinate verified graph builder & brute-force ISAP enumerator
for 2D regular and Archimedean lattices:
  1. Square (4^4)
  2. Honeycomb (6^3)
  3. Truncated Hexagonal / Star (3, 12^2)
  4. Kagome (3, 6, 3, 6)
  5. Bounce / Ruby / Rhombitrihexagonal (3, 4, 6, 4)
"""

from collections import defaultdict
import math


def get_lattice_geometry(name: str):
    """
    Returns (u1, u2, basis_coords, expected_degree) where all lattice bonds
    have unit Euclidean length.
    """
    s3 = math.sqrt(3.0)
    if name == "square":
        u1 = (1.0, 0.0)
        u2 = (0.0, 1.0)
        basis = [(0.0, 0.0)]
        deg = 4
    elif name == "honeycomb":
        u1 = (s3, 0.0)
        u2 = (0.5 * s3, 1.5)
        basis = [(0.0, 0.0), (0.0, 1.0)]
        deg = 3
    elif name == "kagome":
        u1 = (2.0, 0.0)
        u2 = (1.0, s3)
        basis = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.5 * s3)]
        deg = 4
    elif name == "star_3_12_12":
        # Unit-edge A/B triangles of circumradius r = 1/sqrt(3) separated by center distance d = 1 + 2/sqrt(3),
        # so the inter-triangle bond has length d - 2*r = 1 and Bravais period L = d * sqrt(3) = 2 + sqrt(3).
        r = 1.0 / s3
        d = 1.0 + 2.0 * r
        L = d * s3
        u1 = (L, 0.0)
        u2 = (0.5 * L, 1.5 * d)
        dirs_A = [(0.0, 1.0), (-0.5 * s3, -0.5), (0.5 * s3, -0.5)]
        dirs_B = [(0.0, -1.0), (0.5 * s3, 0.5), (-0.5 * s3, 0.5)]
        basis = [(r * dx, r * dy) for dx, dy in dirs_A] + [
            (r * dx, d + r * dy) for dx, dy in dirs_B
        ]
        deg = 3
    elif name == "bounce":
        # (3, 4, 6, 4): regular hexagons of side 1 (radius 1) at spacing L = 1 + sqrt(3)
        L = 1.0 + s3
        u1 = (L, 0.0)
        u2 = (0.5 * L, 0.5 * s3 * L)
        basis = [
            (math.cos(math.pi / 6.0 + k * math.pi / 3.0),
             math.sin(math.pi / 6.0 + k * math.pi / 3.0))
            for k in range(6)
        ]
        deg = 4
    else:
        raise ValueError(f"Unknown lattice: {name}")
    return u1, u2, basis, deg


def build_lattice_from_coords(name: str, R: int = 8):
    u1, u2, basis, expected_deg = get_lattice_geometry(name)
    num_basis = len(basis)

    def pos(ux, uy, b):
        bx, by = basis[b]
        return (ux * u1[0] + uy * u2[0] + bx, ux * u1[1] + uy * u2[1] + by)

    # Determine unit-cell neighbor offsets (dx, dy, b1, b2) at origin cell (0, 0)
    unit_offsets = defaultdict(list)  # b1 -> list of (dx, dy, b2)
    for b1 in range(num_basis):
        p1 = pos(0, 0, b1)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                for b2 in range(num_basis):
                    if dx == 0 and dy == 0 and b1 == b2:
                        continue
                    p2 = pos(dx, dy, b2)
                    dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if abs(dist - 1.0) < 1e-6:
                        unit_offsets[b1].append((dx, dy, b2))
        assert len(unit_offsets[b1]) == expected_deg, (
            f"{name} basis {b1} has degree {len(unit_offsets[b1])} != {expected_deg}"
        )

    adj = {}
    for x in range(-R, R + 1):
        for y in range(-R, R + 1):
            for b1 in range(num_basis):
                nbrs = []
                for dx, dy, b2 in unit_offsets[b1]:
                    nx, ny = x + dx, y + dy
                    if -R <= nx <= R and -R <= ny <= R:
                        nbrs.append((nx, ny, b2))
                nbrs.sort()
                adj[(x, y, b1)] = nbrs

    return adj, num_basis, dict(unit_offsets)


def enumerate_isap_per_cell(name: str, max_n: int):
    R = max_n // 2 + 2
    adj, num_basis, _ = build_lattice_from_coords(name, R=R)
    counts = defaultdict(int)

    for b0 in range(num_basis):
        s = (0, 0, b0)
        visited = {s}
        path = [s]

        dist_to_s = {s: 0}
        queue = [s]
        head = 0
        while head < len(queue):
            curr = queue[head]
            head += 1
            d = dist_to_s[curr]
            if d < max_n:
                for nxt in adj[curr]:
                    if nxt not in dist_to_s:
                        dist_to_s[nxt] = d + 1
                        queue.append(nxt)

        def dfs(u, length):
            rem = max_n - length
            for v in adj[u]:
                if v == s:
                    if length >= 3 and path[1] < path[-1]:
                        deg_sum = 0
                        for x in visited:
                            for y in adj[x]:
                                if y in visited:
                                    deg_sum += 1
                        contacts = deg_sum // 2 - length
                        counts[(length, contacts)] += 1
                elif v > s and v not in visited:
                    d_vs = dist_to_s.get(v, 999999)
                    if d_vs <= rem:
                        visited.add(v)
                        path.append(v)
                        dfs(v, length + 1)
                        path.pop()
                        visited.remove(v)

        dfs(s, 1)

    return counts, num_basis


def verify_star_transformation(max_n_star=24):
    hc_counts, _ = enumerate_isap_per_cell("honeycomb", max_n=max_n_star // 2 + 2)
    star_counts, _ = enumerate_isap_per_cell("star_3_12_12", max_n=max_n_star)

    pred = defaultdict(int)
    pred[(3, 0)] = 2
    for (N, M), c in hc_counts.items():
        if 2 * N > max_n_star:
            continue
        poly = {(2 * N, 0): c}
        for _ in range(N - 2 * M):
            nxt = defaultdict(int)
            for (dx, du), val in poly.items():
                if dx <= max_n_star:
                    nxt[(dx, du)] += val
                if dx + 1 <= max_n_star:
                    nxt[(dx + 1, du + 1)] += val
            poly = nxt
        for _ in range(M):
            nxt = defaultdict(int)
            for (dx, du), val in poly.items():
                if dx <= max_n_star:
                    nxt[(dx, du)] += val
                if dx + 1 <= max_n_star:
                    nxt[(dx + 1, du + 1)] += 2 * val
                if dx + 2 <= max_n_star:
                    nxt[(dx + 2, du + 3)] += val
            poly = nxt
        for (dx, du), val in poly.items():
            if dx <= max_n_star:
                pred[(dx, du)] += val

    all_keys = sorted(set(pred.keys()) | set(star_counts.keys()))
    mismatches = 0
    for k in all_keys:
        if k[0] <= max_n_star:
            if pred[k] != star_counts[k]:
                print(f"Mismatch at {k}: pred={pred[k]}, actual={star_counts[k]}")
                mismatches += 1
    print(f"Theorem 1 check Honeycomb (6^3) <-> Star (3,12^2) up to N={max_n_star}: {mismatches} mismatches ({len(all_keys)} terms verified)")


if __name__ == "__main__":
    for lat, max_n in [("square", 14), ("honeycomb", 18), ("kagome", 15), ("bounce", 12)]:
        counts, nb = enumerate_isap_per_cell(lat, max_n=max_n)
        sap = defaultdict(int)
        max_m = defaultdict(int)
        for (n, m), c in counts.items():
            sap[n] += c
            max_m[n] = max(max_m[n], m)
        print(f"[{lat.upper()}] basis={nb}, SAP p_N (N<={max_n}): {dict(sorted(sap.items()))}")
        print(f"   max contacts m_max(N): {dict(sorted(max_m.items()))}")

    print()
    verify_star_transformation(24)
