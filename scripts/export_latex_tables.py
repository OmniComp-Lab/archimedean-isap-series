#!/usr/bin/env python3
"""
Export integer sequences (data/oeis_sequences.txt) and LaTeX-formatted summary
tables (paper/tables_generated.tex) from the verified GPU JSON outputs.
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    files = {
        "square":       ("Square $(4^4)$",       os.path.join(ROOT, "data/gpu_square_N52.json"),       4, 2, " (cf. OEIS A002931)"),
        "honeycomb":    ("Honeycomb $(6^3)$",    os.path.join(ROOT, "data/gpu_honeycomb_N66.json"),    6, 2, ""),
        "star_3_12_12": ("Star $(3,12^2)$",      os.path.join(ROOT, "data/gpu_star_N135.json"),        3, 1, ""),
        "kagome":       ("Kagome $(3,6,3,6)$",   os.path.join(ROOT, "data/gpu_kagome_N44.json"),       3, 1, ""),
        "bounce":       ("Bounce $(3,4,6,4)$",   os.path.join(ROOT, "data/gpu_bounce_N32.json"),       3, 1, ""),
    }

    oeis_lines = [
        "# Exact Self-Avoiding Polygon (SAP, u=1) & Contact Moment (sum m*c_{N,m}) Sequences per Primitive Unit Cell",
        "# Verified via 61-bit Mont64 FLM + Redundant Evaluation Point + Redundant (K+1)-th Prime CRT",
        "",
    ]

    loaded = {}
    for key, (label, path, n_start, n_step, oeis_note) in files.items():
        d = json.load(open(path))
        loaded[key] = d
        max_n = int(d["max_n"])
        sap = {int(k): int(v) for k, v in d["sap_totals"].items()}
        ns = list(range(n_start, max_n + 1, n_step))
        seq_str = ", ".join(str(sap.get(n, 0)) for n in ns)
        step_desc = f"step {n_step}: {ns[0]}, {ns[1]}, ..., {ns[-1]}" if len(ns) >= 2 else f"{ns[0]}"
        oeis_lines.append(f"[{key.upper()}] Pure SAP p_N ({step_desc}){oeis_note}:")
        oeis_lines.append(seq_str)

        # First contact moment M1(N) = sum_m m * c_{N, m}
        m1 = {n: 0 for n in ns}
        for nm_s, val in d["isap_bivariate"].items():
            n, m = map(int, nm_s.split(","))
            if n in m1:
                m1[n] += m * int(val)
        m1_str = ", ".join(str(m1.get(n, 0)) for n in ns)
        oeis_lines.append(f"[{key.upper()}] First Contact Moment M_1(N) = sum_m m * c_{{N,m}} ({step_desc}):")
        oeis_lines.append(m1_str)
        oeis_lines.append("")

    with open(os.path.join(ROOT, "data/oeis_sequences.txt"), "w") as f:
        f.write("\n".join(oeis_lines))

    # Build clean 7-column Table IV across 45 rows:
    #   Cols 1-5: N = 3..44 (42 rows, plus 3 trailing '---' rows) for Kagome (N <= 44) and Bounce (N <= 32)
    #   Cols 6-7: n = 3, 6, ..., 135 (all 45 rows, including p_3 = 2 and p_135) on Star (3,12^2)
    kg_sap = {int(k): int(v) for k, v in loaded["kagome"]["sap_totals"].items()}
    bn_sap = {int(k): int(v) for k, v in loaded["bounce"]["sap_totals"].items()}
    st_sap = {int(k): int(v) for k, v in loaded["star_3_12_12"]["sap_totals"].items()}

    kg_m1 = {n: 0 for n in range(3, 45)}
    for nm_s, val in loaded["kagome"]["isap_bivariate"].items():
        n, m = map(int, nm_s.split(","))
        kg_m1[n] = kg_m1.get(n, 0) + m * int(val)

    bn_m1 = {n: 0 for n in range(3, 33)}
    for nm_s, val in loaded["bounce"]["isap_bivariate"].items():
        n, m = map(int, nm_s.split(","))
        bn_m1[n] = bn_m1.get(n, 0) + m * int(val)

    tex = []
    tex.append("% Auto-generated exact series tables from verified GPU datasets")
    tex.append("\\begingroup\\squeezetable")
    tex.append("\\begin{table*}[p]")
    tex.append(
        "\\caption{\\label{tab:kagome_bounce_series}Exact self-avoiding polygon counts "
        "$p_N = \\sum_m c_{N,m}$ and first contact moments $M_1(N) = \\sum_m m\\,c_{N,m}$ "
        "per primitive unit cell on Kagome $(3,6,3,6)$ for $3 \\le N \\le 44$ and "
        "Bounce $(3,4,6,4)$ for $3 \\le N \\le 32$, together with the $n \\in 3\\mathbb{Z}$ subsequence "
        "$p_n^{(3,12^2)}$ for $n = 3, 6, \\dots, 135$ on $(3,12^2)$. "
        "In the full step-$1$ series on $(3,12^2)$, $p_n^{(3,12^2)} > 0$ for $n = 3$ and for every integer "
        "$12 \\le n \\le 135$ except $n = 19$, where $p_{19}^{(3,12^2)} = 0$ because $p_8^{(6^3)} = 0$ "
        "[Corollary~\\ref{cor:star_props}(iii)]. Complete step-$1$ sequences and all $4{,}735$ non-zero "
        "$c_{N,m}$ entries are available at \\url{https://github.com/OmniComp-Lab/archimedean-isap-series}.}"
    )
    tex.append("\\begin{ruledtabular}")
    tex.append("\\begin{tabular}{rrrrrrr}")
    tex.append(
        "$N$ & $p_N^{\\mathrm{Kagome}}$ & $M_1^{\\mathrm{Kagome}}(N)$ & "
        "$p_N^{\\mathrm{Bounce}}$ & $M_1^{\\mathrm{Bounce}}(N)$ & $n$ & $p_n^{(3,12^2)}$ \\\\"
    )
    tex.append("\\colrule")

    for row_idx in range(45):
        n_kb = 3 + row_idx
        n_st = 3 * (row_idx + 1)
        if n_kb <= 44:
            col_n = f"{n_kb}"
            pk = f"{kg_sap.get(n_kb, 0)}"
            mk = f"{kg_m1.get(n_kb, 0)}"
        else:
            col_n = "---"
            pk = "---"
            mk = "---"

        if n_kb <= 32:
            pb = f"{bn_sap.get(n_kb, 0)}"
            mb = f"{bn_m1.get(n_kb, 0)}"
        else:
            pb = "---"
            mb = "---"

        ps = f"{st_sap.get(n_st, 0)}"
        tex.append(f"{col_n} & {pk} & {mk} & {pb} & {mb} & {n_st} & {ps} \\\\")

    tex.append("\\end{tabular}")
    tex.append("\\end{ruledtabular}")
    tex.append("\\end{table*}")
    tex.append("\\endgroup")

    with open(os.path.join(ROOT, "paper/tables_generated.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("Wrote data/oeis_sequences.txt and paper/tables_generated.tex")


if __name__ == "__main__":
    main()
