# Interacting Self-Avoiding Polygons on Regular and Frustrated Archimedean Lattices

Repository: <https://github.com/OmniComp-Lab/archimedean-isap-series>

C++17/CUDA finite-lattice transfer-matrix code, exact bivariate integer series ($4,735$ non-zero coefficients $c_{N,m}$), arbitrary-precision differential-approximant and complex Fisher-zero analysis scripts, and the *Physical Review E* (REVTeX 4.2) manuscript.

## Directory Layout

- `paper/`
  - `main.tex`, `references.bib`, `tables_generated.tex`: *Physical Review E* two-column REVTeX 4.2 manuscript sources.
  - `main.pdf`: Compiled 11-page PDF manuscript.
  - `fig1_lattices.pdf`, `fig2_ida_theta.pdf`, `fig3_cumulants.pdf`, `fig4_fisher_zeros.pdf`: Vector PDF figures.
- `src/`
  - `mont64.hpp`: 61-bit Montgomery modular arithmetic (`Mont64`) and lock-free atomic modular accumulators.
  - `flm_solver.cu`: Dual-backend (C++17 CPU and CUDA GPU) planar ribbon-graph finite-lattice transfer-matrix solver with future-subgraph geodesic pruning, dead-contact (`3`-state) erasure, and prefix-scanned variable degree windows.
- `scripts/`
  - `verify_lattices.py`: Independent depth-first graph enumerator and verification of Theorem 1 ($(6^3) \leftrightarrow (3,12^2)$ bivariate decoration mapping).
  - `flm_pipeline.py`: Orthogonal-supercell schedule exporter, modular Newton interpolator with overdetermined $(M_{\max}+2)$-th node check, and signed $(K+1)$-prime Chinese remainder reconstructor.
  - `star_transform.py`: Analytical bivariate expansion of the honeycomb $(6^3)$ ISAP series to the truncated hexagonal $(3,12^2)$ ISAP series ($N_{\max} = 2N_{\mathrm{HC}} + 3 = 135$).
  - `ida_analysis.py`: 85-digit first- and second-order inhomogeneous differential approximants, canonical contact cumulants, and 55-digit Aberth--Ehrlich complex Fisher-zero solver.
  - `generate_all_results_and_figures.py` and `pdf_canvas.py`: Asymptotic analysis pipeline and standalone PostScript Type-1 vector PDF figure generator.
  - `export_latex_tables.py`: Step-1 integer sequence and LaTeX table exporter.
- `data/`
  - `gpu_square_N52.json`, `gpu_honeycomb_N66.json`, `gpu_star_N135.json`, `gpu_kagome_N44.json`, `gpu_bounce_N32.json`: Final exact bivariate integer datasets.
  - `gpu_honeycomb_N58.json`, `gpu_kagome_N38.json`, `gpu_bounce_N28.json`: Intermediate GPU sweeps retained for prefix consistency verification.
  - `oeis_sequences.txt`: Exact step-1 and step-2 pure SAP counts $p_N$ and first contact moments $M_1(N)$.
  - `physics_summary.json`: Extracted connective constants, critical exponents, cumulant peaks, and $\theta$-point estimates.
  - `gpu_sweep.log`: Execution log from the NVIDIA L20 (48 GB) GPU run.
- `LICENSE`: MIT license.

## Reproduction and Verification Commands

```bash
# 1. Verify Euclidean lattice geometries and Theorem 1 against graph DFS
python3 scripts/verify_lattices.py

# 2. Compile CPU reference solver on macOS / Linux
mkdir -p build
clang++ -x c++ -std=c++17 -O3 src/flm_solver.cu -o build/flm_solver_cpu

# 3. Compile CUDA GPU solver (NVIDIA L20, sm_89)
nvcc -std=c++17 -O3 -arch=sm_89 src/flm_solver.cu -o build/flm_solver_gpu

# 4. Regenerate physics_summary.json, integer sequences, LaTeX tables, and vector PDF figures
python3 scripts/generate_all_results_and_figures.py
python3 scripts/export_latex_tables.py
```
