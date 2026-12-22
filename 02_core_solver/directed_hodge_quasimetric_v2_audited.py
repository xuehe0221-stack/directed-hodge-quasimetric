"""
Audited Directed Hodge-Quasimetric Solver (V2)
Addresses all V1 independent audit items:
  1. True Boyd et al. (2011) primal-dual residual stopping checking:
       - Cycle primal residual: ||(Md - y_obs - r)_obs||_2
       - Non-negativity/anchor primal residual: ||d - z||_2
       - Quasimetric cone primal residual: ||[d_ij-w1, d_jk-w2, d_ik-w3]||_2
       - True dual residual: ||rho M^T(r - r_prev) + rho_z(z - z_prev) + rho_q Q^T(w - w_prev)||_2
  2. Symmetric warm-start (d0 = median(y_obs)/3 with anchor clamping), matching L-BFGS-B.
  3. Returns BOTH pre-debias (d_pre) and post-debias (d_post) estimates so auditors
     can inspect unmasked pre-debias cone feasibility (PreV) and exact anchor MAE
     separately from uniform lower-envelope debiasing.
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from directed_hodge_quasimetric import (
    build_Mdir_pack,
    apply_Mdir,
    apply_Mdir_T,
    apply_Mdir_gram_spectral,
    project_quasimetric_triples,
)


def max_quasimetric_violation(pack, d):
    viol = d[pack['q_ik']] - d[pack['q_ij']] - d[pack['q_jk']]
    return float(max(0.0, np.max(viol)))


def eval_asym_huber_objective(
    pack, d, y_obs, mask_obs, anchor_idx, anchor_vals,
    anchor_weight=10.0, tau_huber=1.5, alpha_neg=8.0
):
    obs_idx = np.flatnonzero(mask_obs)
    r = apply_Mdir(pack, d)[obs_idx] - y_obs[obs_idx]
    pos = r >= 0.0
    neg_s = (~pos) & (r >= -tau_huber)
    neg_l = (~pos) & (~neg_s)
    loss = 0.0
    if np.any(pos):
        rp = r[pos]
        loss += 0.5 * (alpha_neg / tau_huber) * float(np.dot(rp, rp))
    if np.any(neg_s):
        rs = r[neg_s]
        loss += 0.5 * (1.0 / tau_huber) * float(np.dot(rs, rs))
    if np.any(neg_l):
        rl = r[neg_l]
        loss += float(np.sum(-rl - 0.5 * tau_huber))
    if anchor_idx is not None and len(anchor_idx) > 0:
        da = d[anchor_idx] - anchor_vals
        loss += 0.5 * anchor_weight * float(np.dot(da, da))
    return loss


def apply_feasible_debias(pack, d, y_obs, mask_obs, clean_quantile=0.25):
    """
    Feasibility-preserving uniform lower-envelope debiasing.
    Adding c = max(0, quantile(y_obs - Md, clean_quantile)) / 3 >= 0 to every edge
    preserves directed triangle inequalities, but note two audit-documented effects:
      (1) Any pre-debias violation <= c is masked in PostV (always inspect PreV!).
      (2) Known depot anchor edges are also shifted by +c.
    """
    obs_idx = np.flatnonzero(mask_obs)
    if len(obs_idx) == 0:
        return d.copy(), 0.0
    res_obs = y_obs[obs_idx] - apply_Mdir(pack, d)[obs_idx]
    raw_shift = float(np.quantile(res_obs, clean_quantile))
    bias_shift = max(0.0, raw_shift)
    if bias_shift > 1e-6:
        d_post = np.maximum(0.0, d + bias_shift / 3.0)
    else:
        d_post = d.copy()
    return d_post, bias_shift


def admm_directed_hodge_quasimetric_v2(
    pack, y_obs, mask_obs,
    anchor_idx=None, anchor_vals=None, anchor_weight=10.0,
    tau_huber=1.5, alpha_neg=8.0, clean_quantile=0.25,
    rho=1.0, rho_q=0.5, max_iter=2000, eps_abs=1e-3, eps_rel=1e-3,
    use_spectral=True, warm_start=True, debias=False, return_info=False
):
    """
    Single-loop Directed Hodge-Quasimetric ADMM (Spectral O(L^3) or Cholesky O(L^6) ablation)
    with true Boyd et al. (2011) primal-dual residual stopping.
    """
    n_e = pack['n_edges']
    n_c = pack['n_cycles']
    L = pack['L']
    obs_idx = np.flatnonzero(mask_obs)
    n_obs = len(obs_idx)

    has_anchors = anchor_idx is not None and len(anchor_idx) > 0
    if has_anchors:
        anchor_idx = np.asarray(anchor_idx, dtype=np.int32)
        anchor_vals = np.asarray(anchor_vals, dtype=np.float64)

    rho_z = rho * 0.5
    use_q = rho_q > 0.0
    tau_eff = (rho_z + (3.0 * (L - 2) * rho_q if use_q else 0.0)) / rho

    c_fac = None
    if not use_spectral:
        rc = np.arange(n_c, dtype=np.int32)
        M_sp = sp.csr_matrix(
            (np.ones(3 * n_c), (
                np.concatenate([rc, rc, rc]),
                np.concatenate([pack['e_ij'], pack['e_jk'], pack['e_ki']])
            )),
            shape=(n_c, n_e)
        )
        G = (M_sp.T @ M_sp).toarray()
        G[np.diag_indices(n_e)] += tau_eff
        c_fac = la.cho_factor(G, overwrite_a=True, check_finite=False)

    q_ij, q_jk, q_ik = pack['q_ij'], pack['q_jk'], pack['q_ik']
    n_q = len(q_ij)

    if warm_start and n_obs > 0:
        d = np.full(n_e, float(np.median(y_obs[obs_idx])) / 3.0, dtype=np.float64)
        if has_anchors:
            d[anchor_idx] = anchor_vals
        r = apply_Mdir(pack, d) - y_obs
        z = d.copy()
        w1, w2, w3 = d[q_ij].copy(), d[q_jk].copy(), d[q_ik].copy()
    else:
        d = np.zeros(n_e, dtype=np.float64)
        r = np.zeros(n_c, dtype=np.float64)
        z = np.zeros(n_e, dtype=np.float64)
        w1 = np.zeros(n_q, dtype=np.float64)
        w2 = np.zeros(n_q, dtype=np.float64)
        w3 = np.zeros(n_q, dtype=np.float64)

    u_r = np.zeros(n_c, dtype=np.float64)
    u_z = np.zeros(n_e, dtype=np.float64)
    u1 = np.zeros(n_q, dtype=np.float64)
    u2 = np.zeros(n_q, dtype=np.float64)
    u3 = np.zeros(n_q, dtype=np.float64)

    p_dim = n_obs + n_e + (3 * n_q if use_q else 0)
    sqrt_p = np.sqrt(float(p_dim))
    sqrt_n = np.sqrt(float(n_e))

    converged = False
    nit = max_iter
    r_prim_final = float('inf')
    s_dual_final = float('inf')

    for it in range(1, max_iter + 1):
        r_prev = r
        z_prev = z
        if use_q:
            w1_prev, w2_prev, w3_prev = w1, w2, w3

        rhs = rho * apply_Mdir_T(pack, y_obs + r - u_r) + rho_z * (z - u_z)
        if use_q:
            q_rhs = np.zeros(n_e, dtype=np.float64)
            np.add.at(q_rhs, q_ij, w1 - u1)
            np.add.at(q_rhs, q_jk, w2 - u2)
            np.add.at(q_rhs, q_ik, w3 - u3)
            rhs += rho_q * q_rhs

        if use_spectral:
            d = apply_Mdir_gram_spectral(pack, rhs / rho, tau=tau_eff)
        else:
            d = la.cho_solve(c_fac, rhs / rho, check_finite=False)

        Md = apply_Mdir(pack, d)
        v_r = Md - y_obs + u_r
        r_new = v_r.copy()
        vo = v_r[obs_idx]
        ro = np.empty_like(vo)
        pos = vo >= 0.0
        ro[pos] = vo[pos] / (1.0 + alpha_neg / (rho * tau_huber))
        neg_s = (~pos) & (vo >= -(tau_huber + 1.0 / rho))
        ro[neg_s] = vo[neg_s] / (1.0 + 1.0 / (rho * tau_huber))
        neg_l = (~pos) & (~neg_s)
        ro[neg_l] = vo[neg_l] + 1.0 / rho
        r_new[obs_idx] = ro
        r = r_new

        v_z = d + u_z
        z = np.maximum(0.0, v_z)
        if has_anchors:
            z[anchor_idx] = np.maximum(
                0.0,
                (rho_z * v_z[anchor_idx] + anchor_weight * anchor_vals) / (rho_z + anchor_weight)
            )

        if use_q:
            w1, w2, w3 = project_quasimetric_triples(d[q_ij] + u1, d[q_jk] + u2, d[q_ik] + u3)
            u1 += d[q_ij] - w1
            u2 += d[q_jk] - w2
            u3 += d[q_ik] - w3

        u_r += Md - y_obs - r
        u_z += d - z

        if it >= 25 and it % 25 == 0:
            # True Boyd et al. (2011) primal residual (cycle + z + cone)
            rc_res = Md[obs_idx] - y_obs[obs_idx] - r[obs_idx]
            rz_res = d - z
            pr_sq = float(np.dot(rc_res, rc_res) + np.dot(rz_res, rz_res))
            ax_sq = float(np.dot(Md[obs_idx], Md[obs_idx]) + np.dot(d, d))
            bz_sq = float(np.dot(y_obs[obs_idx] + r[obs_idx], y_obs[obs_idx] + r[obs_idx]) + np.dot(z, z))
            if use_q:
                dq1, dq2, dq3 = d[q_ij] - w1, d[q_jk] - w2, d[q_ik] - w3
                pr_sq += float(np.dot(dq1, dq1) + np.dot(dq2, dq2) + np.dot(dq3, dq3))
                ax_sq += float(np.dot(d[q_ij], d[q_ij]) + np.dot(d[q_jk], d[q_jk]) + np.dot(d[q_ik], d[q_ik]))
                bz_sq += float(np.dot(w1, w1) + np.dot(w2, w2) + np.dot(w3, w3))
            r_prim = np.sqrt(pr_sq)

            # True Boyd et al. (2011) dual residual: ||rho M^T dr + rho_z dz + rho_q Q^T dw||_2
            dr_obs = np.zeros_like(r)
            dr_obs[obs_idx] = r[obs_idx] - r_prev[obs_idx]
            s_vec = rho * apply_Mdir_T(pack, dr_obs) + rho_z * (z - z_prev)
            y_dual = rho * apply_Mdir_T(pack, u_r) + rho_z * u_z
            if use_q:
                dq_s = np.zeros(n_e, dtype=np.float64)
                np.add.at(dq_s, q_ij, w1 - w1_prev)
                np.add.at(dq_s, q_jk, w2 - w2_prev)
                np.add.at(dq_s, q_ik, w3 - w3_prev)
                s_vec += rho_q * dq_s

                yq = np.zeros(n_e, dtype=np.float64)
                np.add.at(yq, q_ij, u1)
                np.add.at(yq, q_jk, u2)
                np.add.at(yq, q_ik, u3)
                y_dual += rho_q * yq

            s_dual = float(np.linalg.norm(s_vec))
            eps_pri = sqrt_p * eps_abs + eps_rel * np.sqrt(max(ax_sq, bz_sq))
            eps_dual = sqrt_n * eps_abs + eps_rel * float(np.linalg.norm(y_dual))

            r_prim_final = r_prim
            s_dual_final = s_dual
            if r_prim <= eps_pri and s_dual <= eps_dual:
                converged = True
                nit = it
                break

    pre_obj = eval_asym_huber_objective(
        pack, d, y_obs, mask_obs, anchor_idx, anchor_vals,
        anchor_weight=anchor_weight, tau_huber=tau_huber, alpha_neg=alpha_neg
    )
    pre_viol = max_quasimetric_violation(pack, d)
    d_post, bias_shift = apply_feasible_debias(pack, d, y_obs, mask_obs, clean_quantile)
    post_viol = max_quasimetric_violation(pack, d_post)

    d_out = d_post if debias else d
    if return_info:
        return d_out, {
            'd_pre': d,
            'd_post': d_post,
            'nit': nit,
            'converged': converged,
            'r_prim': r_prim_final,
            's_dual': s_dual_final,
            'pre_obj': pre_obj,
            'pre_viol': pre_viol,
            'bias_shift': bias_shift,
            'post_viol': post_viol,
        }
    return d_out
