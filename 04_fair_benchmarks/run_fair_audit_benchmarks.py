"""
Fair, Unhandicapped Benchmark Suite V2 (Directed Hodge-Quasimetric Tomography)
Addresses EVERY item from TRACK2_INDEPENDENT_AUDIT_FEEDBACK_V1.md:
  1. Adds HiGHS_Asym_Pinball_LP (alpha_pos=8.0, alpha_neg=1.0) alongside HiGHS_Sym_L1_LP
     to cleanly decouple asymmetric modeling gain from O(L^3) algorithmic scalability.
  2. Uses true Boyd et al. (2011) primal-dual residual stopping for ADMM.
  3. Reports BOTH Pre-Debias (PreMAE, PreAncMAE, PreV) and Post-Debias (PostMAE, PostAncMAE, PostV)
     so unmasked solver cone feasibility and anchor preservation are fully transparent.
  4. Reports empirical ground-truth D_off quasimetric violation statistics.
  5. Clearly distinguishes HiGHS TIMEOUT (>20s) vs SKIPPED (L>=40) in Benchmark B and
     logs wall-clock timing transparency.
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize, linprog
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "02_core_solver"))

from directed_hodge_quasimetric import build_Mdir_pack, apply_Mdir
from directed_hodge_quasimetric_v2_audited import (
    admm_directed_hodge_quasimetric_v2,
    apply_feasible_debias,
    eval_asym_huber_objective,
    max_quasimetric_violation,
)


def roc_auc_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=bool)
    n_pos = int(np.sum(y_true))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_nyc_empirical():
    compact_path = ROOT / "06_data" / "nyc_tlc_2024_01_top25_offpeak_rush.parquet"
    zones_path = ROOT / "06_data" / "nyc_top25_zones.json"
    df = pd.read_parquet(compact_path)
    with open(zones_path) as f:
        top_zones = json.load(f)

    L = len(top_zones)
    z2i = {z: i for i, z in enumerate(top_zones)}
    df['u'] = df['PULocationID'].map(z2i)
    df['v'] = df['DOLocationID'].map(z2i)

    offpeak = df[df['hour'].isin([0, 1, 2, 3, 4, 5])]
    rush = df[(df['dow'] < 5) & (df['hour'].isin([16, 17, 18]))]

    pack = build_Mdir_pack(L)
    D_off = np.zeros((L, L), dtype=np.float64)
    off_p, rush_p = {}, {}
    for (u, v), g in offpeak.groupby(['u', 'v']):
        arr = g['dur_min'].to_numpy(dtype=np.float64)
        D_off[u, v] = float(np.median(arr))
        off_p[(u, v)] = arr
    for (u, v), g in rush.groupby(['u', 'v']):
        rush_p[(u, v)] = g['dur_min'].to_numpy(dtype=np.float64)

    d_true = D_off[pack['eu'], pack['ev']]
    anc_idx = np.array([pack['edge_mat'][0, j] for j in range(1, L)], dtype=np.int32)
    anc_vals = d_true[anc_idx]
    return pack, d_true, anc_idx, anc_vals, off_p, rush_p


def sample_nyc_instance(pack, off_p, rush_p, seed, rush_frac=0.55, obs_frac=0.40):
    rng = np.random.default_rng(seed)
    n_c = pack['n_cycles']
    mask_obs = rng.random(n_c) < obs_frac
    y_obs = np.zeros(n_c, dtype=np.float64)
    is_rush = np.zeros(n_c, dtype=bool)
    eu, ev = pack['eu'], pack['ev']
    e_ij, e_jk = pack['e_ij'], pack['e_jk']
    for idx in np.flatnonzero(mask_obs):
        u, v, w = int(eu[e_ij[idx]]), int(ev[e_ij[idx]]), int(ev[e_jk[idx]])
        if rng.random() < rush_frac:
            is_rush[idx] = True
            p1, p2, p3 = rush_p[(u, v)], rush_p[(v, w)], rush_p[(w, u)]
        else:
            p1, p2, p3 = off_p[(u, v)], off_p[(v, w)], off_p[(w, u)]
        y_obs[idx] = rng.choice(p1) + rng.choice(p2) + rng.choice(p3)
    return y_obs, mask_obs, is_rush


def solve_lbfgsb_v2(
    pack, y_obs, mask_obs, anc_idx, anc_vals,
    anchor_weight=10.0, tau_huber=1.5, alpha_neg=8.0,
    clean_quantile=0.25, pen_q=500.0, maxiter=2000, debias=False
):
    n_e = pack['n_edges']
    obs_idx = np.flatnonzero(mask_obs)
    e_ij_o, e_jk_o, e_ki_o = pack['e_ij'][obs_idx], pack['e_jk'][obs_idx], pack['e_ki'][obs_idx]
    y_o = y_obs[obs_idx]
    q_ij, q_jk, q_ik = pack['q_ij'], pack['q_jk'], pack['q_ik']

    def fg(d):
        r = d[e_ij_o] + d[e_jk_o] + d[e_ki_o] - y_o
        pos = r >= 0.0
        neg_s = (~pos) & (r >= -tau_huber)
        neg_l = (~pos) & (~neg_s)
        loss = 0.0
        gr = np.empty_like(r)
        if np.any(pos):
            rp = r[pos]
            loss += 0.5 * (alpha_neg / tau_huber) * float(np.dot(rp, rp))
            gr[pos] = (alpha_neg / tau_huber) * rp
        if np.any(neg_s):
            rs = r[neg_s]
            loss += 0.5 * (1.0 / tau_huber) * float(np.dot(rs, rs))
            gr[neg_s] = (1.0 / tau_huber) * rs
        if np.any(neg_l):
            rl = r[neg_l]
            loss += float(np.sum(-rl - 0.5 * tau_huber))
            gr[neg_l] = -1.0

        grad = np.zeros(n_e, dtype=np.float64)
        np.add.at(grad, e_ij_o, gr)
        np.add.at(grad, e_jk_o, gr)
        np.add.at(grad, e_ki_o, gr)

        if anc_idx is not None and len(anc_idx) > 0:
            da = d[anc_idx] - anc_vals
            loss += 0.5 * anchor_weight * float(np.dot(da, da))
            grad[anc_idx] += anchor_weight * da

        if pen_q > 0.0:
            viol = d[q_ik] - d[q_ij] - d[q_jk]
            act = viol > 0.0
            if np.any(act):
                va = viol[act]
                loss += 0.5 * pen_q * float(np.dot(va, va))
                gv = pen_q * va
                np.add.at(grad, q_ik[act], gv)
                np.add.at(grad, q_ij[act], -gv)
                np.add.at(grad, q_jk[act], -gv)
        return loss, grad

    d0 = np.full(n_e, float(np.median(y_o)) / 3.0, dtype=np.float64)
    if anc_idx is not None and len(anc_idx) > 0:
        d0[anc_idx] = anc_vals

    res = minimize(
        fg, d0, method="L-BFGS-B", jac=True,
        bounds=[(0.0, None)] * n_e,
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-6}
    )
    d_pre = res.x
    pre_obj = eval_asym_huber_objective(
        pack, d_pre, y_obs, mask_obs, anc_idx, anc_vals,
        anchor_weight=anchor_weight, tau_huber=tau_huber, alpha_neg=alpha_neg
    )
    pre_viol = max_quasimetric_violation(pack, d_pre)
    d_post, bshift = apply_feasible_debias(pack, d_pre, y_obs, mask_obs, clean_quantile)
    d_out = d_post if debias else d_pre
    return d_out, {
        'd_pre': d_pre,
        'd_post': d_post,
        'nit': int(res.nit),
        'converged': bool(res.success),
        'pre_obj': pre_obj,
        'pre_viol': pre_viol,
        'bias_shift': bshift,
        'post_viol': max_quasimetric_violation(pack, d_post),
    }


def solve_highs_lp_quasi(
    pack, y_obs, mask_obs, anc_idx, anc_vals,
    w_pos=1.0, w_neg=1.0, anchor_weight=10.0, clean_quantile=0.25, time_limit=20.0
):
    """
    Industrial SciPy HiGHS Exact LP solving weighted pinball / L1 cycle regression:
      min sum_{c in obs} (w_pos * s_pos_c + w_neg * s_neg_c) + anchor_weight * ||d_a - a||_1
      s.t. (Md)_c - s_pos_c + s_neg_c = y_c,  d_ik - d_ij - d_jk <= 0,  d >= 0.
    w_pos=1, w_neg=1 gives exact symmetric L1 LP.
    w_pos=8, w_neg=1 gives exact asymmetric pinball LP (matching alpha_neg=8.0 over-prediction penalty).
    """
    n_e = pack['n_edges']
    obs_idx = np.flatnonzero(mask_obs)
    m = len(obs_idx)
    na = len(anc_idx) if anc_idx is not None else 0
    n_var = n_e + 2 * m + 2 * na
    c = np.zeros(n_var, dtype=np.float64)
    c[n_e:n_e + m] = w_pos
    c[n_e + m:n_e + 2 * m] = w_neg
    c[n_e + 2 * m:] = anchor_weight

    rows, cols, vals = [], [], []
    ro = np.arange(m, dtype=np.int32)
    rows.extend([ro, ro, ro, ro, ro])
    cols.extend([
        pack['e_ij'][obs_idx], pack['e_jk'][obs_idx], pack['e_ki'][obs_idx],
        n_e + ro, n_e + m + ro
    ])
    vals.extend([np.ones(m), np.ones(m), np.ones(m), -np.ones(m), np.ones(m)])
    if na > 0:
        ra = np.arange(na, dtype=np.int32)
        rows.extend([m + ra, m + ra, m + ra])
        cols.extend([anc_idx, n_e + 2 * m + ra, n_e + 2 * m + na + ra])
        vals.extend([np.ones(na), -np.ones(na), np.ones(na)])
    A_eq = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m + na, n_var)
    )
    b_eq = np.concatenate([y_obs[obs_idx], anc_vals]) if na > 0 else y_obs[obs_idx]

    q_ij, q_jk, q_ik = pack['q_ij'], pack['q_jk'], pack['q_ik']
    nq = len(q_ij)
    rq = np.arange(nq, dtype=np.int32)
    A_ub = sp.csc_matrix(
        (
            np.concatenate([np.ones(nq), -np.ones(nq), -np.ones(nq)]),
            (np.concatenate([rq, rq, rq]), np.concatenate([q_ik, q_ij, q_jk]))
        ),
        shape=(nq, n_var)
    )
    b_ub = np.zeros(nq, dtype=np.float64)

    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=(0.0, None), method="highs", options={"time_limit": time_limit}
    )
    if not res.success or res.x is None:
        return None, {'converged': False, 'status': int(res.status)}
    d_pre = res.x[:n_e]
    pre_viol = max_quasimetric_violation(pack, d_pre)
    d_post, bshift = apply_feasible_debias(pack, d_pre, y_obs, mask_obs, clean_quantile)
    return d_post, {
        'd_pre': d_pre,
        'd_post': d_post,
        'converged': True,
        'pre_viol': pre_viol,
        'bias_shift': bshift,
        'post_viol': max_quasimetric_violation(pack, d_post),
    }


def eval_pair(pack, d_pre, d_post, d_true, anc_idx, y_obs, mask_obs, is_rush):
    obs_idx = np.flatnonzero(mask_obs)
    pre_mae = float(np.mean(np.abs(d_pre - d_true)))
    post_mae = float(np.mean(np.abs(d_post - d_true)))
    post_rmse = float(np.sqrt(np.mean((d_post - d_true) ** 2)))
    pre_anc = float(np.mean(np.abs(d_pre[anc_idx] - d_true[anc_idx])))
    post_anc = float(np.mean(np.abs(d_post[anc_idx] - d_true[anc_idx])))
    res_o = y_obs[obs_idx] - apply_Mdir(pack, d_post)[obs_idx]
    auroc = float(roc_auc_score(is_rush[obs_idx].astype(int), res_o))
    return pre_mae, post_mae, post_rmse, pre_anc, post_anc, auroc


def run_all():
    pack, d_true, anc_idx, anc_vals, off_p, rush_p = load_nyc_empirical()
    gt_viols = d_true[pack['q_ik']] - d_true[pack['q_ij']] - d_true[pack['q_jk']]
    gt_frac = float(np.mean(gt_viols > 1e-9))
    gt_max = float(np.max(np.maximum(0.0, gt_viols)))
    print(f"Empirical NYC D_off ground truth: {int(np.sum(gt_viols > 1e-9))}/{len(gt_viols)} ({100*gt_frac:.2f}%) triangle violations, max = {gt_max:.3f} min")

    results = {
        'nyc_gt_triangle_stats': {
            'n_viol': int(np.sum(gt_viols > 1e-9)),
            'n_total': int(len(gt_viols)),
            'pct_viol': 100.0 * gt_frac,
            'max_viol_min': gt_max,
        }
    }

    print("\n" + "=" * 124)
    print("BENCHMARK A: NYC TLC 2024-01 (L=25, 10 seeds, 55% rush-hour, 40% obs) — V2 FULL AUDIT (WITH HiGHS ASYM PINBALL LP)")
    print("=" * 124)
    methods = [
        "Ours_Spectral_ADMM",
        "Cholesky_ADMM",
        "LBFGSB_Tight_p500",
        "LBFGSB_Mod_p100",
        "HiGHS_Asym_Pinball",
        "HiGHS_Sym_L1",
    ]
    rec = {m: {k: [] for k in ['ms', 'preMAE', 'postMAE', 'postRMSE', 'preAnc', 'postAnc', 'auroc', 'preV', 'postV', 'conv']} for m in methods}

    for s_idx in range(10):
        seed = 2026 + s_idx
        y_obs, mask_obs, is_rush = sample_nyc_instance(pack, off_p, rush_p, seed, rush_frac=0.55, obs_frac=0.40)

        runners = [
            ("Ours_Spectral_ADMM", lambda: admm_directed_hodge_quasimetric_v2(
                pack, y_obs, mask_obs, anc_idx, anc_vals, rho=1.0, rho_q=0.5, max_iter=2000, use_spectral=True, warm_start=True, return_info=True)),
            ("Cholesky_ADMM", lambda: admm_directed_hodge_quasimetric_v2(
                pack, y_obs, mask_obs, anc_idx, anc_vals, rho=1.0, rho_q=0.5, max_iter=2000, use_spectral=False, warm_start=True, return_info=True)),
            ("LBFGSB_Tight_p500", lambda: solve_lbfgsb_v2(
                pack, y_obs, mask_obs, anc_idx, anc_vals, pen_q=500.0, maxiter=2000)),
            ("LBFGSB_Mod_p100", lambda: solve_lbfgsb_v2(
                pack, y_obs, mask_obs, anc_idx, anc_vals, pen_q=100.0, maxiter=2000)),
            ("HiGHS_Asym_Pinball", lambda: solve_highs_lp_quasi(
                pack, y_obs, mask_obs, anc_idx, anc_vals, w_pos=8.0, w_neg=1.0, time_limit=30.0)),
            ("HiGHS_Sym_L1", lambda: solve_highs_lp_quasi(
                pack, y_obs, mask_obs, anc_idx, anc_vals, w_pos=1.0, w_neg=1.0, time_limit=30.0)),
        ]
        for name, fn in runners:
            t0 = time.perf_counter()
            _, info = fn()
            dt = (time.perf_counter() - t0) * 1000.0
            pre_mae, post_mae, post_rmse, pre_anc, post_anc, auroc = eval_pair(
                pack, info['d_pre'], info['d_post'], d_true, anc_idx, y_obs, mask_obs, is_rush
            )
            r = rec[name]
            r['ms'].append(dt); r['preMAE'].append(pre_mae); r['postMAE'].append(post_mae)
            r['postRMSE'].append(post_rmse); r['preAnc'].append(pre_anc); r['postAnc'].append(post_anc)
            r['auroc'].append(auroc); r['preV'].append(info['pre_viol']); r['postV'].append(info['post_viol'])
            r['conv'].append(int(info['converged']))

    hdr = f"{'Method':<20} | {'Time(ms)':>8} | {'PreMAE':>6} | {'PostMAE(±sd)':>13} | {'PreAnc':>6} | {'PostAnc':>7} | {'AUROC':>6} | {'PreV(max)':>9} | {'PostV':>8} | {'Conv':>5}"
    print(hdr)
    print("-" * len(hdr))
    summary_a = {}
    for m in methods:
        r = rec[m]
        s = {
            'ms_mean': float(np.mean(r['ms'])),
            'preMAE_mean': float(np.mean(r['preMAE'])),
            'postMAE_mean': float(np.mean(r['postMAE'])), 'postMAE_std': float(np.std(r['postMAE'])),
            'postRMSE_mean': float(np.mean(r['postRMSE'])), 'postRMSE_std': float(np.std(r['postRMSE'])),
            'preAnc_mean': float(np.mean(r['preAnc'])), 'postAnc_mean': float(np.mean(r['postAnc'])),
            'auroc_mean': float(np.mean(r['auroc'])), 'auroc_std': float(np.std(r['auroc'])),
            'preV_max': float(np.max(r['preV'])), 'postV_max': float(np.max(r['postV'])),
            'conv_count': int(np.sum(r['conv'])),
        }
        summary_a[m] = s
        print(
            f"{m:<20} | {s['ms_mean']:8.1f} | {s['preMAE_mean']:6.3f} | "
            f"{s['postMAE_mean']:6.3f}±{s['postMAE_std']:5.3f} | {s['preAnc_mean']:6.3f} | "
            f"{s['postAnc_mean']:7.3f} | {s['auroc_mean']:6.4f} | {s['preV_max']:9.2e} | "
            f"{s['postV_max']:8.2e} | {s['conv_count']:2d}/10"
        )
    results['benchmark_a_nyc_10seeds'] = summary_a

    print("\n" + "=" * 116)
    print("BENCHMARK B: SCALING CURVE L = 10..50 (Unmasked PreV & Convergence Reported; HiGHS Asym Pinball LP time_limit=20s)")
    print("=" * 116)
    hdr_b = f"{'L':>3} | {'Edges':>5} | {'Ineqs':>7} | {'Ours(ms)':>8} | {'OursPreV':>8} | {'OC':>2} | {'Chol(ms)':>8} | {'LBFGS(ms)':>9} | {'LBFGSPreV':>9} | {'LC':>2} | {'HiGHS_Asym(ms)':>15}"
    print(hdr_b)
    print("-" * len(hdr_b))
    scaling_rows = []
    for L_s in [10, 15, 20, 25, 30, 35, 40, 50]:
        pk = build_Mdir_pack(L_s)
        rng = np.random.default_rng(100 + L_s)
        W = rng.uniform(5.0, 20.0, size=(L_s, L_s))
        np.fill_diagonal(W, 0.0)
        for k in range(L_s):
            W = np.minimum(W, W[:, k:k + 1] + W[k:k + 1, :])
        d_tr = W[pk['eu'], pk['ev']]
        a_idx = np.array([pk['edge_mat'][0, j] for j in range(1, L_s)], dtype=np.int32)
        a_val = d_tr[a_idx]
        m_obs = rng.random(pk['n_cycles']) < 0.40
        y_clean = apply_Mdir(pk, d_tr)
        noise = rng.normal(0.0, 0.5, size=pk['n_cycles'])
        spikes = (rng.random(pk['n_cycles']) < 0.35) * rng.uniform(8.0, 25.0, size=pk['n_cycles'])
        y_s = np.maximum(1.0, y_clean + noise + spikes)

        t0 = time.perf_counter()
        _, i1 = admm_directed_hodge_quasimetric_v2(
            pk, y_s, m_obs, a_idx, a_val, rho=1.0, rho_q=0.5, max_iter=1000, use_spectral=True, warm_start=True, return_info=True
        )
        t_ours = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, i2 = admm_directed_hodge_quasimetric_v2(
            pk, y_s, m_obs, a_idx, a_val, rho=1.0, rho_q=0.5, max_iter=1000, use_spectral=False, warm_start=True, return_info=True
        )
        t_chol = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, i3 = solve_lbfgsb_v2(pk, y_s, m_obs, a_idx, a_val, pen_q=500.0, maxiter=1000)
        t_lbfgs = (time.perf_counter() - t0) * 1000.0

        if L_s <= 35:
            t0 = time.perf_counter()
            _, i4 = solve_highs_lp_quasi(pk, y_s, m_obs, a_idx, a_val, w_pos=8.0, w_neg=1.0, time_limit=20.0)
            t_highs = (time.perf_counter() - t0) * 1000.0 if i4['converged'] else -1.0
            h_status = "OK" if i4['converged'] else "TIMEOUT(>20s)"
        else:
            t_highs = -2.0
            h_status = "SKIPPED(L>=40)"

        h_str = f"{t_highs:15.1f}" if t_highs > 0 else f"{h_status:>15s}"
        print(
            f"{L_s:3d} | {pk['n_edges']:5d} | {len(pk['q_ij']):7d} | {t_ours:8.1f} | {i1['pre_viol']:8.2e} | "
            f"{'Y' if i1['converged'] else 'N':>2} | {t_chol:8.1f} | {t_lbfgs:9.1f} | {i3['pre_viol']:9.2e} | "
            f"{'Y' if i3['converged'] else 'N':>2} | {h_str}"
        )
        scaling_rows.append({
            'L': L_s, 'n_edges': pk['n_edges'], 'n_ineqs': len(pk['q_ij']),
            'ours_ms': t_ours, 'ours_preV': i1['pre_viol'], 'ours_conv': i1['converged'],
            'chol_ms': t_chol, 'lbfgs_ms': t_lbfgs, 'lbfgs_preV': i3['pre_viol'], 'lbfgs_conv': i3['converged'],
            'highs_ms': t_highs, 'highs_status': h_status,
        })
    results['benchmark_b_scaling'] = scaling_rows

    out_json = ROOT / "05_verified_results" / "fair_audit_results_v2.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verified V2 JSON results to {out_json.name}")


if __name__ == "__main__":
    run_all()
