#!/usr/bin/env python3
"""
Finite-lattice transfer-matrix pipeline for bivariate ISAP enumeration:
  - Exports binary schedules (.sched) with geodesic pruning and dead-contact metadata
  - Evaluates (K + 1) 61-bit primes x (M_max + 2) modular fugacity points u_b via flm_solver (CPU or GPU)
  - Saves incremental per-width checkpoints
  - Performs 2D finite-lattice inclusion-exclusion (Delta_w^2 Delta_l^2)
  - Performs modular Newton interpolation over F_p with an overdetermined u-point degree check
  - Reconstructs signed arbitrary-precision integers c_{N, m} via CRT with (K+1)-th prime verification
"""

import argparse
from collections import defaultdict, deque
import json
import math
import os
import struct
import subprocess
import sys
import time

PRIMES_61 = [
    2305843009213693951,
    2305843009213693921,
    2305843009213693907,
    2305843009213693723,
    2305843009213693693,
    2305843009213693669,
]


def get_orthogonal_geometry(name: str):
    s3 = math.sqrt(3.0)
    if name == "square":
        return 1.0, 1.0, [(0.0, 0.0)], 1, 1, 4
    elif name == "honeycomb":
        b0 = [(0.0, 0.0), (0.5 * s3, 0.5)]
        b1 = [(0.5 * s3, 1.5), (0.0, 2.0)]
        return s3, 3.0, b0 + b1, 2, 1, 3
    elif name == "kagome":
        b0 = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.5 * s3)]
        b1 = [(1.0, s3), (0.0, s3), (1.5, 1.5 * s3)]
        return 2.0, 2.0 * s3, b0 + b1, 2, 0, 4
    elif name == "bounce":
        L = 1.0 + s3
        hex0 = [
            (math.cos(math.pi / 6.0 + k * math.pi / 3.0),
             math.sin(math.pi / 6.0 + k * math.pi / 3.0))
            for k in range(6)
        ]
        hex1 = [(x + 0.5 * L, y + 0.5 * s3 * L) for (x, y) in hex0]
        return L, s3 * L, hex0 + hex1, 2, 0, 4
    else:
        raise ValueError(f"Unknown lattice: {name}")


def max_contacts_bound(lattice_name: str, max_n: int) -> int:
    if lattice_name == "honeycomb":
        # Exact z=3 degree bound: m <= floor((3 - 2) * N / 2) = floor(N / 2)
        return max(1, max_n // 2)
    else:
        # Exact z=4 finite-subset lattice bound: m <= N - 3
        return max(1, max_n - 3)


def export_schedule_binary(lattice_name: str, Wc: int, Lc: int, swap_axes: bool, out_path: str) -> int:
    """Build schedule and write binary .sched file; returns max_cut."""
    Lx, Ly, basis, _, even_only, _ = get_orthogonal_geometry(lattice_name)
    u1 = (Lx, 0.0)
    u2 = (0.0, Ly)
    if swap_axes:
        u1, u2 = u2, u1
    num_basis = len(basis)

    norm1 = math.hypot(u1[0], u1[1])
    e1x, e1y = u1[0] / norm1, u1[1] / norm1
    perp_x, perp_y = -e1y, e1x
    if perp_x * u2[0] + perp_y * u2[1] < 0:
        perp_x, perp_y = -perp_x, -perp_y

    verts = []
    coords = []
    for uy in range(Lc):
        row_items = []
        for ux in range(Wc):
            for b in range(num_basis):
                px = ux * u1[0] + uy * u2[0] + basis[b][0]
                py = ux * u1[1] + uy * u2[1] + basis[b][1]
                y_proj = px * perp_x + py * perp_y
                x_proj = px * e1x + py * e1y
                row_items.append((y_proj, x_proj, ux, uy, b, px, py))
        row_items.sort(
            key=lambda item: (
                int(math.floor((item[0] - uy * math.hypot(u2[0], u2[1])) / 1.05 + 1e-6)),
                item[1],
                item[0],
            )
        )
        for _, _, ux, uy_, b, px, py in row_items:
            verts.append((ux, uy_, b))
            coords.append((px, py))

    row_end_steps = [l * Wc * num_basis for l in range(1, Lc + 1)]
    nV = len(verts)

    buckets = defaultdict(list)
    for i, (px, py) in enumerate(coords):
        buckets[(int(math.floor(px / 1.5)), int(math.floor(py / 1.5)))].append(i)

    adj = [[] for _ in range(nV)]
    for i, (px, py) in enumerate(coords):
        gx, gy = int(math.floor(px / 1.5)), int(math.floor(py / 1.5))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((gx + dx, gy + dy), ()):
                    if j > i:
                        qx, qy = coords[j]
                        if abs(math.hypot(px - qx, py - qy) - 1.0) < 1e-6:
                            adj[i].append(j)
                            adj[j].append(i)

    X = [coords[i][0] * e1x + coords[i][1] * e1y for i in range(nV)]
    Y = [coords[i][0] * perp_x + coords[i][1] * perp_y for i in range(nV)]

    frontier = []
    max_cut = 0
    step_blobs = []

    for t in range(nV):
        inc_indices = [idx for idx, (u, w) in enumerate(frontier) if w == t]
        d_in = len(inc_indices)
        nbrs_ccw = sorted(adj[t], key=lambda u: math.atan2(Y[u] - Y[t], X[u] - X[t]))

        if d_in > 0:
            assert inc_indices == list(range(inc_indices[0], inc_indices[0] + d_in))
            pos = inc_indices[0]
            u_first = frontier[pos][0]
            k_start = nbrs_ccw.index(u_first)
            ccw_rotated = nbrs_ccw[k_start:] + nbrs_ccw[:k_start]
            outs = list(reversed([w for w in ccw_rotated if w > t]))
        else:
            pos = len(frontier)
            for idx, (u, w) in enumerate(frontier):
                if min(X[u], X[w]) > X[t] + 1e-9:
                    pos = idx
                    break
            outs = sorted(
                [w for w in adj[t] if w > t],
                key=lambda w: -((math.atan2(Y[w] - Y[t], X[w] - X[t]) + 0.5 * math.pi) % (2.0 * math.pi)),
            )

        d_out = len(outs)
        frontier = frontier[:pos] + [(t, w) for w in outs] + frontier[pos + d_in:]
        F_after = len(frontier)
        max_cut = max(max_cut, F_after)
        if F_after > 31:
            raise RuntimeError(f"Frontier cutwidth {F_after} exceeds 31-edge 64-bit word limit")

        targets = [w for (_, w) in frontier]
        uniq_targets = sorted(set(targets))
        U_t = len(uniq_targets)
        w_to_uid = {w: idx for idx, w in enumerate(uniq_targets)}

        target_id_arr = [0] * 32
        for slot_i, w in enumerate(targets):
            target_id_arr[slot_i] = w_to_uid[w]

        fut_deg_arr = [0] * 32
        for uid, w in enumerate(uniq_targets):
            fut_deg_arr[uid] = min(255, sum(1 for z in adj[w] if z > t))

        dist_flat = [9999] * (32 * 32)
        for uid_src, src in enumerate(uniq_targets):
            dmap = {src: 0}
            q = deque([src])
            while q:
                cur = q.popleft()
                dc = dmap[cur]
                for nxt in adj[cur]:
                    if nxt > t and nxt not in dmap:
                        dmap[nxt] = dc + 1
                        q.append(nxt)
            for uid_dst, dst in enumerate(uniq_targets):
                d_val = dmap.get(dst, 9999)
                dist_flat[uid_src * 32 + uid_dst] = min(9999, d_val)

        blob = struct.pack(
            "<BBBBBBBB32B32B1024H",
            pos, d_in, d_out, F_after, U_t, 0, 0, 0,
            *target_id_arr,
            *fut_deg_arr,
            *dist_flat,
        )
        step_blobs.append(blob)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<IIIII", 0x464C4D31, nV, max_cut, Lc, even_only))
        f.write(struct.pack(f"<{Lc}I", *row_end_steps))
        for b in step_blobs:
            f.write(b)

    return max_cut


def newton_interpolate_mod_p(xs, ys, p):
    """
    Given K = len(xs) distinct points xs[0..K-1] and values ys[0..K-1] mod p,
    returns standard power-basis coefficients c[0..K-1] such that
      sum_{m=0}^{K-1} c[m] * x^m == ys[i] (mod p) for all i.
    """
    K = len(xs)
    # 1. Divided differences dd[0..K-1]
    dd = list(ys)
    for j in range(1, K):
        for i in range(K - 1, j - 1, -1):
            num = (dd[i] - dd[i - 1]) % p
            den = (xs[i] - xs[i - j]) % p
            dd[i] = (num * pow(den, p - 2, p)) % p

    # 2. Convert Newton basis to monomial basis via Horner-like expansion
    coeffs = [0] * K
    coeffs[0] = dd[K - 1]
    for i in range(K - 2, -1, -1):
        xi = xs[i]
        # Multiply current polynomial by (x - xi) and add dd[i]
        for d in range(K - 1 - i, 0, -1):
            coeffs[d] = (coeffs[d - 1] - xi * coeffs[d]) % p
        coeffs[0] = (dd[i] - xi * coeffs[0]) % p
    return coeffs


def crt_reconstruct_signed(residues, primes):
    """Reconstruct exact signed integer in (-P/2, P/2] from residues mod primes."""
    M = 1
    for p in primes:
        M *= p
    acc = 0
    for r, p in zip(residues, primes):
        Mi = M // p
        inv = pow(Mi % p, p - 2, p)
        acc = (acc + r * Mi * inv) % M
    if acc > M // 2:
        acc -= M
    return acc


def probe_cutwidth(lattice_name: str, k: int, swap_axes: bool, tmp_dir: str) -> int:
    tmp_sched = os.path.join(tmp_dir, f"_probe_{lattice_name}_{int(swap_axes)}_{k}.sched")
    try:
        mc = export_schedule_binary(lattice_name, k, 2, swap_axes, tmp_sched)
    except RuntimeError:
        mc = 999
    if os.path.exists(tmp_sched):
        os.remove(tmp_sched)
    return mc


def run_lattice_flm(
    lattice_name: str,
    max_n: int,
    solver_bin: str,
    work_dir: str,
    out_json: str,
    num_main_primes: int = 2,
    force_cpu: bool = False,
):
    os.makedirs(work_dir, exist_ok=True)
    Lx, Ly, basis, cells_mult, even_only, _ = get_orthogonal_geometry(lattice_name)
    span_bx = max(p[0] for p in basis) - min(p[0] for p in basis)
    span_by = max(p[1] for p in basis) - min(p[1] for p in basis)

    def min_perim_euclid(w, l):
        if w == 1 and l == 1:
            return 3
        dx = max(0.0, (w - 1) * Lx - span_bx)
        dy = max(0.0, (l - 1) * Ly - span_by)
        if lattice_name == "square":
            # L1 Manhattan norm on the square lattice
            return int(math.ceil(2.0 * (dx + dy) - 1e-7))
        return int(math.ceil(2.0 * math.hypot(dx, dy) - 1e-7))

    S = set()
    w = 1
    while min_perim_euclid(w, 1) <= max_n:
        l = 1
        while min_perim_euclid(w, l) <= max_n:
            S.add((w, l))
            l += 1
        w += 1

    max_w_any = max(x[0] for x in S)
    max_l_any = max(x[1] for x in S)
    cut_f = {k: probe_cutwidth(lattice_name, k, False, work_dir) for k in range(1, max_w_any + 1)}
    cut_t = {k: probe_cutwidth(lattice_name, k, True, work_dir) for k in range(1, max_l_any + 1)}

    max_l_for_w = defaultdict(int)
    max_w_for_l = defaultdict(int)
    for (w, l) in S:
        # On the square lattice, Z_box(w, l) == Z_box(l, w) by 90-degree rotation
        if lattice_name == "square":
            w0, l0 = (w, l) if w <= l else (l, w)
            max_l_for_w[w0] = max(max_l_for_w[w0], l0)
        else:
            if cut_f[w] <= cut_t[l]:
                max_l_for_w[w] = max(max_l_for_w[w], l)
            else:
                max_w_for_l[l] = max(max_w_for_l[l], w)

    # Prepare evaluation points: (num_main_primes + 1 check prime) x (M_max + 2 u-points)
    M_max = max_contacts_bound(lattice_name, max_n)
    n_u_pts = M_max + 2  # u = 0, 1, ..., M_max (for interpolation) + u = M_max + 1 (degree check)
    primes = PRIMES_61[: num_main_primes + 1]
    u_nodes = list(range(n_u_pts))

    pts_path = os.path.join(work_dir, f"eval_pts_{lattice_name}_N{max_n}.txt")
    eval_pairs = []
    with open(pts_path, "w") as pf:
        for p in primes:
            for u in u_nodes:
                pf.write(f"{p} {u}\n")
                eval_pairs.append((p, u))

    ckpt_path = os.path.join(work_dir, f"checkpoint_{lattice_name}_N{max_n}.json")
    ckpt = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r") as cf:
            ckpt = json.load(cf)

    tasks = []
    for w, L_lim in sorted(max_l_for_w.items()):
        tasks.append((False, w, L_lim, cut_f[w]))
    for l, W_lim in sorted(max_w_for_l.items()):
        tasks.append((True, l, W_lim, cut_t[l]))

    print(
        f"[{lattice_name.upper()} N_max={max_n}] {len(tasks)} width sweeps | "
        f"max_cut={max(t[3] for t in tasks)} | M_max={M_max} | "
        f"{len(primes)} primes x {n_u_pts} u-pts = {len(eval_pairs)} eval points"
    )

    t_start_all = time.time()
    peak_states_global = 0

    for swap, width, length_lim, mc in tasks:
        task_key = f"swap{int(swap)}_w{width}"
        if task_key in ckpt and ckpt[task_key]["n_rows"] >= length_lim:
            peak_states_global = max(peak_states_global, ckpt[task_key]["peak_states"])
            print(f"  [SKIP cached] {task_key} (L={length_lim}, cut={mc}, peak_states={ckpt[task_key]['peak_states']})")
            continue

        sched_path = os.path.join(work_dir, f"{lattice_name}_{task_key}_L{length_lim}.sched")
        raw_out_path = os.path.join(work_dir, f"{lattice_name}_{task_key}_L{length_lim}.out.json")
        export_schedule_binary(lattice_name, width, length_lim, swap, sched_path)

        cmd = [solver_bin, sched_path, str(max_n), pts_path, raw_out_path]
        if force_cpu:
            cmd.append("--cpu")
        t0 = time.time()
        subprocess.run(cmd, check=True)
        dt = time.time() - t0

        with open(raw_out_path, "r") as rf:
            res_data = json.load(rf)

        os.remove(sched_path)
        os.remove(raw_out_path)

        ckpt[task_key] = res_data
        peak_states_global = max(peak_states_global, res_data["peak_states"])
        with open(ckpt_path + ".tmp", "w") as cf:
            json.dump(ckpt, cf)
        os.replace(ckpt_path + ".tmp", ckpt_path)

        print(
            f"  [DONE] {task_key:10s} L={length_lim:2d} cut={mc:2d} | "
            f"peak_states={res_data['peak_states']:10d} | {dt:6.2f}s"
        )

    # Assemble Z_box[(w, l)][deg][pt_idx]
    Z_box = {}
    for w, L_lim in max_l_for_w.items():
        snaps = ckpt[f"swap0_w{w}"]["snapshots"]
        for l in range(1, L_lim + 1):
            Z_box[(w, l)] = snaps[l - 1]
            if lattice_name == "square" and w != l:
                Z_box[(l, w)] = snaps[l - 1]

    for l, W_lim in max_w_for_l.items():
        snaps = ckpt[f"swap1_w{l}"]["snapshots"]
        for w in range(1, W_lim + 1):
            if (w, l) not in Z_box:
                Z_box[(w, l)] = snaps[w - 1]

    # Compute infinite-lattice series evaluations mod p for each (deg, prime_idx, u_idx)
    P_tot = len(eval_pairs)
    inf_evals = [[0] * P_tot for _ in range(max_n + 1)]

    def get_z_row(w, l):
        if w <= 0 or l <= 0:
            return None
        return Z_box.get((w, l), None)

    for (w, l) in S:
        stencil = [
            (w, l, 1), (w - 1, l, -2), (w - 2, l, 1),
            (w, l - 1, -2), (w - 1, l - 1, 4), (w - 2, l - 1, -2),
            (w, l - 2, 1), (w - 1, l - 2, -2), (w - 2, l - 2, 1),
        ]
        active_terms = [(get_z_row(ww, ll), wt) for (ww, ll, wt) in stencil if get_z_row(ww, ll) is not None]
        for deg in range(3, max_n + 1):
            row_acc = inf_evals[deg]
            for z_mat, wt in active_terms:
                z_deg = z_mat[deg]
                for idx in range(P_tot):
                    row_acc[idx] += wt * z_deg[idx]

    # Reduce mod p, divide by cells_mult mod p, Newton interpolate in u, and verify redundant u and prime
    main_primes = primes[:num_main_primes]
    check_prime = primes[num_main_primes]

    exact_bivariate = {}  # "N,m" -> exact int
    sap_totals = {}       # N -> exact sum_m c_{N, m}
    u_deg_checks = 0
    crt_checks = 0

    for deg in range(3, max_n + 1):
        if even_only and (deg % 2 != 0):
            continue
        coeffs_per_prime = []
        u1_vals_per_prime = []

        for p_idx, p in enumerate(primes):
            inv_mult = pow(cells_mult, p - 2, p)
            base = p_idx * n_u_pts
            ys_all = [((inf_evals[deg][base + u_i] % p) * inv_mult) % p for u_i in range(n_u_pts)]

            # Interpolate using u = 0 .. M_max (first M_max + 1 points)
            poly_c = newton_interpolate_mod_p(u_nodes[: M_max + 1], ys_all[: M_max + 1], p)

            # Verify overdetermined (M_max + 2)-th evaluation point u = M_max + 1
            x_chk = u_nodes[M_max + 1]
            pred_chk = 0
            x_pw = 1
            for cm in poly_c:
                pred_chk = (pred_chk + cm * x_pw) % p
                x_pw = (x_pw * x_chk) % p
            if pred_chk != ys_all[M_max + 1]:
                raise RuntimeError(
                    f"Degree check failed at deg={deg}, prime={p}: "
                    f"pred={pred_chk} != actual={ys_all[M_max + 1]}"
                )
            u_deg_checks += 1

            # Verify sum_m c_{deg, m} == P(u=1) mod p
            if sum(poly_c) % p != ys_all[1]:
                raise RuntimeError(f"u=1 sum check failed at deg={deg}, prime={p}")

            coeffs_per_prime.append(poly_c)
            u1_vals_per_prime.append(ys_all[1])

        # CRT reconstruct across `main_primes` and verify against `check_prime`
        deg_sum = 0
        for m in range(M_max + 1):
            residues_main = [coeffs_per_prime[pi][m] for pi in range(num_main_primes)]
            val_exact = crt_reconstruct_signed(residues_main, main_primes)
            if val_exact < 0:
                raise RuntimeError(f"Negative polygon count {val_exact} reconstructed at N={deg}, m={m}")
            if (val_exact % check_prime) != coeffs_per_prime[num_main_primes][m]:
                raise RuntimeError(
                    f"CRT redundant prime mismatch at N={deg}, m={m}: "
                    f"CRT%{check_prime}={val_exact % check_prime} != {coeffs_per_prime[num_main_primes][m]}"
                )
            crt_checks += 1
            if val_exact > 0:
                exact_bivariate[f"{deg},{m}"] = val_exact
                deg_sum += val_exact

        if deg_sum > 0:
            sap_totals[str(deg)] = deg_sum

    total_time = time.time() - t_start_all
    output_payload = {
        "lattice": lattice_name,
        "max_n": max_n,
        "peak_states": peak_states_global,
        "num_main_primes": num_main_primes,
        "check_prime": check_prime,
        "u_degree_checks_passed": u_deg_checks,
        "crt_prime_checks_passed": crt_checks,
        "elapsed_sec": round(total_time, 3),
        "sap_totals": sap_totals,
        "isap_bivariate": exact_bivariate,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as outf:
        json.dump(output_payload, outf, indent=2)

    print(
        f"[SUCCESS {lattice_name.upper()} N_max={max_n}] "
        f"{len(exact_bivariate)} non-zero (N,m) coefficients | "
        f"u_checks={u_deg_checks} OK | crt_checks={crt_checks} OK | {total_time:.2f}s -> {out_json}"
    )
    return output_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lattice", required=True, choices=["square", "honeycomb", "kagome", "bounce"])
    parser.add_argument("--max-n", type=int, required=True)
    parser.add_argument("--solver", default="build/flm_solver_cpu")
    parser.add_argument("--work-dir", default="build/work")
    parser.add_argument("--out", required=True)
    parser.add_argument("--primes", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    run_lattice_flm(
        lattice_name=args.lattice,
        max_n=args.max_n,
        solver_bin=args.solver,
        work_dir=args.work_dir,
        out_json=args.out,
        num_main_primes=args.primes,
        force_cpu=args.cpu,
    )
