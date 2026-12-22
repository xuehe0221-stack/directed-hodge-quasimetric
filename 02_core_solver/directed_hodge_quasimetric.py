import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd


def build_Mdir_pack(L: int):
    """Precompute O(L^3) index arrays for directed 3-cycle operator M_dir."""
    eu, ev = np.where(~np.eye(L, dtype=bool))
    eu = eu.astype(np.int32)
    ev = ev.astype(np.int32)
    n_edges = len(eu)
    edge_mat = np.full((L, L), -1, dtype=np.int32)
    edge_mat[eu, ev] = np.arange(n_edges, dtype=np.int32)
    rev_edge = edge_mat[ev, eu]

    tris = list(combinations(range(L), 3))
    c_i, c_j, c_k = [], [], []
    for i, j, k in tris:
        c_i.append(i); c_j.append(j); c_k.append(k)
        c_i.append(i); c_j.append(k); c_k.append(j)
    c_i = np.array(c_i, dtype=np.int32)
    c_j = np.array(c_j, dtype=np.int32)
    c_k = np.array(c_k, dtype=np.int32)
    e_ij = edge_mat[c_i, c_j]
    e_jk = edge_mat[c_j, c_k]
    e_ki = edge_mat[c_k, c_i]
    e_ik = edge_mat[c_i, c_k]
    n_cycles = len(c_i)

    q_ij = np.concatenate([e_ij, e_jk, e_ki])
    q_jk = np.concatenate([e_jk, e_ki, e_ij])
    q_ik = np.concatenate([edge_mat[c_i, c_k], edge_mat[c_j, c_i], edge_mat[c_k, c_j]])

    return {
        'L': L, 'n_edges': n_edges, 'n_cycles': n_cycles,
        'eu': eu, 'ev': ev, 'edge_mat': edge_mat, 'rev_edge': rev_edge,
        'c_i': c_i, 'c_j': c_j, 'c_k': c_k,
        'e_ij': e_ij, 'e_jk': e_jk, 'e_ki': e_ki, 'e_ik': e_ik,
        'q_ij': q_ij, 'q_jk': q_jk, 'q_ik': q_ik,
    }


def apply_Mdir(pack, d_vec):
    """y_{ijk} = d_{ij} + d_{jk} + d_{ki} in O(L^3)."""
    return d_vec[pack['e_ij']] + d_vec[pack['e_jk']] + d_vec[pack['e_ki']]


def apply_Mdir_T(pack, y_vec):
    """Adjoint M_dir^T y in O(L^3)."""
    out = np.zeros(pack['n_edges'], dtype=np.float64)
    np.add.at(out, pack['e_ij'], y_vec)
    np.add.at(out, pack['e_jk'], y_vec)
    np.add.at(out, pack['e_ki'], y_vec)
    return out


def hodge_johnson_decompose(pack, z_vec):
    """
    Exact O(L^2) orthogonal decomposition of directed edge vector z in R^{L(L-1)}
    into the 5 eigenspaces of M_dir^T M_dir:
      S = V0_sym (dim 1) + V1_sym (dim L-1) + V2_sym (dim L(L-3)/2)
      A = V_grad (dim L-1) + V_curl (dim (L-1)(L-2)/2)
    """
    L = pack['L']
    Z = np.zeros((L, L), dtype=np.float64)
    Z[pack['eu'], pack['ev']] = z_vec

    S = 0.5 * (Z + Z.T)
    A = 0.5 * (Z - Z.T)

    row_s = S.sum(axis=1)
    tot_s = row_s.sum()
    c0 = tot_s / (L * (L - 1))
    V0 = np.full((L, L), c0, dtype=np.float64)
    np.fill_diagonal(V0, 0.0)

    r_centered = row_s - tot_s / L
    V1 = (r_centered[:, None] + r_centered[None, :]) / (L - 2)
    np.fill_diagonal(V1, 0.0)

    V2 = S - V0 - V1

    row_a = A.sum(axis=1)
    V_grad = (row_a[:, None] - row_a[None, :]) / L
    np.fill_diagonal(V_grad, 0.0)
    V_curl = A - V_grad

    eu, ev = pack['eu'], pack['ev']
    return V0[eu, ev], V1[eu, ev], V2[eu, ev], V_grad[eu, ev], V_curl[eu, ev]


def apply_Mdir_gram_spectral(pack, z_vec, tau=0.0):
    """Closed-form O(L^2) spectral inverse for (M_dir^T M_dir)^+ or (M_dir^T M_dir + tau I)^{-1}."""
    L = pack['L']
    V0, V1, V2, V_grad, V_curl = hodge_johnson_decompose(pack, z_vec)
    lam0 = 3.0 * (L - 2)
    lam1 = 2.0 * L - 6.0
    lam2 = float(L - 4)
    lam_curl = float(L)

    if tau == 0.0:
        assert L >= 5, "Exact V2 identifiability requires L >= 5"
        return V0 / lam0 + V1 / lam1 + V2 / lam2 + V_curl / lam_curl
    else:
        return (V0 / (lam0 + tau) + V1 / (lam1 + tau) + V2 / (lam2 + tau)
                + V_grad / tau + V_curl / (lam_curl + tau))


def apply_Mdir_pinv(pack, y_vec):
    """Exact O(L^3) matrix-free Moore-Penrose pseudoinverse M_dir^+ y."""
    return apply_Mdir_gram_spectral(pack, apply_Mdir_T(pack, y_vec), tau=0.0)


def verify_exact_algebra():
    print("=" * 78)
    print("PART 1: EXACT ALGEBRAIC VERIFICATION OF 5-EIGENSPACE HODGE-JOHNSON THEORY")
    print("=" * 78)
    for L in [5, 7, 10]:
        pack = build_Mdir_pack(L)
        n_e, n_c = pack['n_edges'], pack['n_cycles']
        M = np.zeros((n_c, n_e), dtype=np.float64)
        M[np.arange(n_c), pack['e_ij']] = 1.0
        M[np.arange(n_c), pack['e_jk']] = 1.0
        M[np.arange(n_c), pack['e_ki']] = 1.0

        rng = np.random.default_rng(L)
        y = rng.normal(size=n_c)
        z = rng.normal(size=n_e)

        x_fast = apply_Mdir_pinv(pack, y)
        x_dense = np.linalg.pinv(M) @ y
        err_pinv = np.linalg.norm(x_fast - x_dense) / np.linalg.norm(x_dense)

        tau = 1.7
        r_fast = apply_Mdir_gram_spectral(pack, z, tau=tau)
        r_dense = np.linalg.solve(M.T @ M + tau * np.eye(n_e), z)
        err_ridge = np.linalg.norm(r_fast - r_dense) / np.linalg.norm(r_dense)

        P_range = M @ np.linalg.pinv(M)
        diag_P = np.diag(P_range)
        off_l1 = np.sum(np.abs(P_range - np.diag(diag_P)), axis=0)
        print(f"L={L:2d}: pinv_err={err_pinv:.2e} | ridge_inv_err={err_ridge:.2e} | "
              f"P_rr={diag_P[0]:.4f} (rank/C={(n_e-(L-1))/n_c:.4f}) | max_off_l1={off_l1.max():.4f}")


def project_quasimetric_triples(d_ij, d_jk, d_ik):
    """Exact Euclidean projection onto directed triangle half-space {d_ik <= d_ij + d_jk}."""
    viol = np.maximum(0.0, d_ik - d_ij - d_jk)
    shift = viol / 3.0
    return d_ij + shift, d_jk + shift, d_ik - shift


def admm_directed_hodge_quasimetric(
    pack, y_obs, mask_obs,
    anchor_idx=None, anchor_vals=None, anchor_weight=5.0,
    mode='asym_huber', tau_huber=None, clean_quantile=0.25,
    rho=1.0, rho_q=0.5, max_iter=1500, tol=1e-6
):
    """Single-loop O(L^3) Directed Hodge-Simplicial ADMM with Quasimetric Cone & Asymmetric Huber."""
    n_e = pack['n_edges']
    n_c = pack['n_cycles']
    L = pack['L']
    obs_idx = np.flatnonzero(mask_obs)

    if tau_huber is None:
        med_y = float(np.median(np.abs(y_obs[obs_idx]))) if len(obs_idx) > 0 else 1.0
        tau_huber = max(1e-3, 0.05 * med_y)

    has_anchors = anchor_idx is not None and len(anchor_idx) > 0
    if has_anchors:
        anchor_idx = np.asarray(anchor_idx, dtype=np.int32)
        anchor_vals = np.asarray(anchor_vals, dtype=np.float64)

    d = np.zeros(n_e, dtype=np.float64)
    r = np.zeros(n_c, dtype=np.float64)
    u_r = np.zeros(n_c, dtype=np.float64)

    use_q = rho_q > 0.0
    q_ij, q_jk, q_ik = pack['q_ij'], pack['q_jk'], pack['q_ik']
    n_q = len(q_ij)
    if use_q:
        w1 = np.zeros(n_q, dtype=np.float64)
        w2 = np.zeros(n_q, dtype=np.float64)
        w3 = np.zeros(n_q, dtype=np.float64)
        u1 = np.zeros(n_q, dtype=np.float64)
        u2 = np.zeros(n_q, dtype=np.float64)
        u3 = np.zeros(n_q, dtype=np.float64)
    z = np.zeros(n_e, dtype=np.float64)
    u_z = np.zeros(n_e, dtype=np.float64)

    rho_z = rho * 0.5
    tau_eff = (rho_z + (3.0 * (L - 2) * rho_q if use_q else 0.0)) / rho
    alpha_neg = 8.0

    for it in range(max_iter):
        d_prev = d

        rhs = rho * apply_Mdir_T(pack, y_obs + r - u_r) + rho_z * (z - u_z)
        if use_q:
            q_rhs = np.zeros(n_e, dtype=np.float64)
            np.add.at(q_rhs, q_ij, w1 - u1)
            np.add.at(q_rhs, q_jk, w2 - u2)
            np.add.at(q_rhs, q_ik, w3 - u3)
            rhs += rho_q * q_rhs
        d = apply_Mdir_gram_spectral(pack, rhs / rho, tau=tau_eff)

        Md = apply_Mdir(pack, d)
        v_r = Md - y_obs + u_r
        r_new = v_r.copy()
        vo = v_r[obs_idx]
        if mode == 'l1':
            thr = 1.0 / rho
            r_new[obs_idx] = np.sign(vo) * np.maximum(0.0, np.abs(vo) - thr)
        elif mode == 'asym_huber':
            ro = np.empty_like(vo)
            pos = vo >= 0.0
            ro[pos] = vo[pos] / (1.0 + alpha_neg / (rho * tau_huber))
            neg_small = (~pos) & (vo >= -(tau_huber + 1.0 / rho))
            ro[neg_small] = vo[neg_small] / (1.0 + 1.0 / (rho * tau_huber))
            neg_large = (~pos) & (~neg_small)
            ro[neg_large] = vo[neg_large] + 1.0 / rho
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
            p1, p2, p3 = project_quasimetric_triples(d[q_ij] + u1, d[q_jk] + u2, d[q_ik] + u3)
            w1, w2, w3 = p1, p2, p3
            u1 += d[q_ij] - w1
            u2 += d[q_jk] - w2
            u3 += d[q_ik] - w3

        u_r += Md - y_obs - r
        u_z += d - z

        if it > 20 and it % 25 == 0:
            diff = np.linalg.norm(d - d_prev) / max(1.0, np.linalg.norm(d))
            if diff < tol:
                break

    if mode == 'asym_huber' and len(obs_idx) > 0:
        res_obs = y_obs[obs_idx] - apply_Mdir(pack, d)[obs_idx]
        bias_shift = float(np.quantile(res_obs, clean_quantile))
        if abs(bias_shift) > 1e-6:
            d = np.maximum(0.0, d + bias_shift / 3.0)

    return d


def test_directed_identifiability_and_nyc():
    print("\n" + "=" * 78)
    print("PART 2: EXACT IDENTIFIABILITY & GAUGE-PINNING PROOF ON SYNTHETIC DIRECTED METRIC")
    print("=" * 78)
    L = 15
    pack = build_Mdir_pack(L)
    rng = np.random.default_rng(7)
    W = rng.uniform(1.0, 5.0, size=(L, L))
    np.fill_diagonal(W, 0.0)
    D_true = W.copy()
    for k in range(L):
        D_true = np.minimum(D_true, D_true[:, k:k+1] + D_true[k:k+1, :])
    d_true = D_true[pack['eu'], pack['ev']]
    y_true = apply_Mdir(pack, d_true)

    mask = rng.random(pack['n_cycles']) < 0.60
    y_obs = np.zeros_like(y_true)
    obs_idx = np.flatnonzero(mask)
    y_obs[obs_idx] = y_true[obs_idx]
    n_out = int(0.20 * len(obs_idx))
    out_loc = rng.choice(len(obs_idx), size=n_out, replace=False)
    y_obs[obs_idx[out_loc]] += rng.uniform(3.0, 10.0, size=n_out)

    t0 = time.perf_counter()
    d_no_anc = admm_directed_hodge_quasimetric(pack, y_obs, mask, mode='l1', rho=1.0, rho_q=0.5, max_iter=1000)
    t_a = (time.perf_counter() - t0) * 1000.0
    v0t, v1t, v2t, vgt, vct = hodge_johnson_decompose(pack, d_true)
    v0h, v1h, v2h, vgh, vch = hodge_johnson_decompose(pack, d_no_anc)
    inv_true = v0t + v1t + v2t + vct
    inv_hat = v0h + v1h + v2h + vch
    print(f"No Anchors (20% outliers, 60% obs, {t_a:.0f}ms):")
    print(f"  Gauge-Invariant (Sym + Curl) RelErr = {100*np.linalg.norm(inv_hat - inv_true)/np.linalg.norm(inv_true):.4f}%")
    print(f"  Pure Curl (asymmetric circulation) RelErr = {100*np.linalg.norm(vch - vct)/np.linalg.norm(vct):.4f}%")
    print(f"  Full directed d RelErr (unpinned gauge)   = {100*np.linalg.norm(d_no_anc - d_true)/np.linalg.norm(d_true):.4f}%")

    anc_idx = np.array([pack['edge_mat'][0, j] for j in range(1, L)], dtype=np.int32)
    anc_vals = d_true[anc_idx]
    t0 = time.perf_counter()
    d_pinned = admm_directed_hodge_quasimetric(
        pack, y_obs, mask, anchor_idx=anc_idx, anchor_vals=anc_vals,
        anchor_weight=20.0, mode='l1', rho=1.0, rho_q=0.5, max_iter=1500
    )
    t_b = (time.perf_counter() - t0) * 1000.0
    print(f"With L-1={L-1} Depot Anchor Edges ({t_b:.0f}ms):")
    print(f"  FULL Directed Asymmetric d RelErr   = {100*np.linalg.norm(d_pinned - d_true)/np.linalg.norm(d_true):.4f}%")

    print("\n" + "=" * 78)
    print("PART 3: REAL NYC 2024-01 ASYMMETRIC DIRECTED LOGISTICS (L=25 HUBS)")
    print("55% Real Directed Rush-Hour 3-Stop Loops, p_obs=40%, 100% real trips")
    print("=" * 78)
    data_path = Path(__file__).resolve().parent.parent / '03_raw_data' / 'nyc_tlc_2024_01_top25_trips.parquet'
    df = pd.read_parquet(data_path,
                         columns=['tpep_pickup_datetime', 'tpep_dropoff_datetime', 'PULocationID', 'DOLocationID'])
    df['dur_min'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60.0
    df = df[(df['dur_min'] >= 1.0) & (df['dur_min'] <= 90.0) & (df['PULocationID'] != df['DOLocationID'])]
    df['hour'] = df['tpep_pickup_datetime'].dt.hour
    df['dow'] = df['tpep_pickup_datetime'].dt.dayofweek

    L_nyc = 25
    top_zones = pd.concat([df['PULocationID'], df['DOLocationID']]).value_counts().head(L_nyc).index.tolist()
    z2i = {z: i for i, z in enumerate(top_zones)}
    sub = df[df['PULocationID'].isin(top_zones) & df['DOLocationID'].isin(top_zones)].copy()
    sub['u'] = sub['PULocationID'].map(z2i)
    sub['v'] = sub['DOLocationID'].map(z2i)

    offpeak = sub[sub['hour'].isin([0, 1, 2, 3, 4, 5])]
    rush = sub[(sub['dow'] < 5) & (sub['hour'].isin([16, 17, 18]))]

    pack_nyc = build_Mdir_pack(L_nyc)
    D_off_dir = np.zeros((L_nyc, L_nyc))
    dir_off_pools = {}
    dir_rush_pools = {}
    for (u, v), g in offpeak.groupby(['u', 'v']):
        D_off_dir[u, v] = g['dur_min'].median()
        dir_off_pools[(u, v)] = g['dur_min'].values
    for (u, v), g in rush.groupby(['u', 'v']):
        dir_rush_pools[(u, v)] = g['dur_min'].values

    d_true_dir = D_off_dir[pack_nyc['eu'], pack_nyc['ev']]
    D_sym_oracle = 0.5 * (D_off_dir + D_off_dir.T)
    d_sym_oracle = D_sym_oracle[pack_nyc['eu'], pack_nyc['ev']]
    print(f"NYC True Directed Asymmetry Floor (if you force d_ij=d_ji): "
          f"MAE={np.mean(np.abs(d_sym_oracle - d_true_dir)):.2f} min, "
          f"RMSE={np.sqrt(np.mean((d_sym_oracle - d_true_dir)**2)):.2f} min")

    rng = np.random.default_rng(2026)
    n_c = pack_nyc['n_cycles']
    mask = rng.random(n_c) < 0.40
    y_obs = np.zeros(n_c)
    obs_idx = np.flatnonzero(mask)
    rush_flags = rng.random(len(obs_idx)) < 0.55
    for loc, cidx in enumerate(obs_idx):
        i, j, k = int(pack_nyc['c_i'][cidx]), int(pack_nyc['c_j'][cidx]), int(pack_nyc['c_k'][cidx])
        pool = dir_rush_pools if rush_flags[loc] else dir_off_pools
        y_obs[cidx] = rng.choice(pool[(i, j)]) + rng.choice(pool[(j, k)]) + rng.choice(pool[(k, i)])

    anc_idx = np.array([pack_nyc['edge_mat'][0, j] for j in range(1, L_nyc)], dtype=np.int32)
    anc_vals = d_true_dir[anc_idx]

    for name, mode, rho_q in [
        ('Directed_L1_NoCone', 'l1', 0.0),
        ('Directed_AsymHuber_NoCone', 'asym_huber', 0.0),
        ('Directed_AsymHuber_Quasimetric', 'asym_huber', 0.4),
    ]:
        t0 = time.perf_counter()
        d_hat = admm_directed_hodge_quasimetric(
            pack_nyc, y_obs, mask,
            anchor_idx=anc_idx, anchor_vals=anc_vals, anchor_weight=10.0,
            mode=mode, tau_huber=1.5, clean_quantile=0.25,
            rho=0.5, rho_q=rho_q, max_iter=800, tol=1e-5
        )
        dt = (time.perf_counter() - t0) * 1000.0
        mae = np.mean(np.abs(d_hat - d_true_dir))
        rmse = np.sqrt(np.mean((d_hat - d_true_dir) ** 2))
        rel = 100.0 * np.linalg.norm(d_hat - d_true_dir) / np.linalg.norm(d_true_dir)
        q_viol = np.max(np.maximum(0.0, d_hat[pack_nyc['q_ik']] - d_hat[pack_nyc['q_ij']] - d_hat[pack_nyc['q_jk']]))
        y_true_c = apply_Mdir(pack_nyc, d_true_dir)
        true_ex = y_obs[obs_idx] - y_true_c[obs_idx]
        est_ex = y_obs[obs_idx] - apply_Mdir(pack_nyc, d_hat)[obs_idx]
        severe = true_ex > 12.0
        order = np.argsort(est_ex)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(est_ex) + 1)
        n_pos = severe.sum()
        auroc = (ranks[severe].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * (len(severe) - n_pos))
        print(f"  {name:32s}: MAE={mae:5.2f}m | RMSE={rmse:5.2f}m ({rel:5.1f}%) | "
              f"AUROC={auroc:.3f} | MaxQViol={q_viol:.2e} | Time={dt:6.0f} ms")


if __name__ == '__main__':
    verify_exact_algebra()
    test_directed_identifiability_and_nyc()
