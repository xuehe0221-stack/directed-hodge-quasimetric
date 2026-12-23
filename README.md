# Directed Hodge–Quasimetric Tomography

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25535653.svg)](https://doi.org/10.5281/zenodo.25535653)
[![Hugging Face Dataset](https://img.shields.io/badge/HuggingFace-Dataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Zhenji-Xue/nyc-tlc-directed-hodge-benchmark)

**Matrix-free $O(L^3)$ baseline travel-time recovery and directed congestion decoupling from cyclic loop observations on asymmetric road networks.**

## Overview

In urban mobility and logistics networks, one-way streets, turn restrictions, and directional rush-hour bottlenecks make pairwise travel times **asymmetric** ($d_{ij} \ne d_{ji}$). Given noisy, partially observed directed 3-cycle loop durations $y_{ijk} \approx d_{ij} + d_{jk} + d_{ki} + \text{congestion}_{ijk}$ and $L-1$ depot anchor edges, this repository recovers the baseline directed quasimetric $d \in \mathbb{R}_{\ge 0}^{L(L-1)}$ satisfying all $L(L-1)(L-2)$ directed triangle inequalities $d_{ik} \le d_{ij} + d_{jk}$.

### Key Contributions

1. **Exact 5-Eigenspace Hodge–Johnson Spectral Inversion ($O(L^2)$ per step)**: Decomposes $G_{\text{dir}} = M_{\text{dir}}^T M_{\text{dir}}$ into 5 orthogonal eigenspaces (3 symmetric Johnson + 2 skew Hodge) with exact integer eigenvalues $\{3(L-2), 2(L-3), L-4, 0, L\}$, enabling matrix-free inversion without forming or Cholesky-factoring $O(L^4)$ normal matrices.
2. **Exact $\ell_1$ Coherence Characterization (Theorem D6)**: Symbolically and rationally verified closed form for all $L \ge 5$:
   $$\mu_1(M_{\text{dir}}) = \frac{7(L^2 - 5L + 3)}{3(L - 1)} \ge \frac{7}{4} > 1.$$
   This establishes an exact structural characterization and negative worst-case deterministic $\ell_1$ coherence bound, motivating randomized observation designs and asymmetric robust losses.
3. **Formal Verification (Lean 4.16.0 + SymPy)**: Lean 4 formally proves gradient-kernel gauge invariance & depot anchor pinning (D1), exact Euclidean projection onto the directed triangle halfspace $\{c \le a + b\}$ (D5), and scalar spectral-positivity identities (D2–D4); exact rational & symbolic Python (`prove_mu1_exact.py`) verifies the full matrix-level spectrum and Theorem D6.
4. **Two Complementary Backends**:
   - **Spectral ADMM (`admm_directed_hodge_quasimetric_v2`)**: Exterior-penalty-free exact cone splitting; **7.1x–22.7x+ faster** than exact LP (`HiGHS`) and **1.89x faster** than dense `Cholesky-ADMM` at $L=50$ (117,600 inequalities), scaling as $O(L^3)$ vs $O(L^6)$.
   - **Smooth `L-BFGS-B` Penalty Backend (`solve_lbfgsb_v2`)**: **2.0x–5.4x faster** wall-clock time for $L \le 50$ at matching accuracy, trading off exterior penalty tuning (`pen_q`) and slightly looser pre-debias cone feasibility.

## Quick Start

```bash
# Verify Theorem D6 (first-principles SymPy derivation + exact Fraction check)
python3 03_exact_theory/prove_mu1_exact.py

# Reproduce NYC TLC 2024-01 (L=25, 10 seeds) & L=10..50 scaling benchmarks
python3 04_fair_benchmarks/run_fair_audit_benchmarks.py
```

## Benchmark Summary (NYC TLC 2024-01, Top 25 Zones, 55% Rush-Hour, 10 Seeds)

| Method | Time (ms) | Pre-Debias MAE (min) | Anchor MAE (min) | Rush AUROC | Unmasked Max Cone Viol |
|:---|---:|---:|---:|---:|---:|
| `Ours_Spectral_ADMM` | 1,458.5 | **2.582** | 0.050 | 0.8892 | `1.11e-02` |
| `Cholesky_ADMM` (ablation) | 1,832.5 | 2.582 | 0.050 | 0.8892 | `1.11e-02` |
| `LBFGSB_Tight_p500` | **725.1** | 2.610 | 0.041 | 0.8892 | `2.80e-02` |
| `HiGHS_Asym_Pinball` (exact LP) | 10,415.5 | 2.594 | **0.000** | 0.8912 | `1.73e-12` |
| `HiGHS_Sym_L1` (symmetric LP) | 11,220.7 | 5.086 | 0.000 | **0.9018** | `1.39e-12` |

## Citation & License

Released for open-source research and independent verification. See `01_lean4_proofs/` and `03_exact_theory/` for complete formal and symbolic proofs.
