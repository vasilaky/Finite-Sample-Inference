import time
import numpy as np
from scipy.stats import chi2, f as f_dist
import matplotlib.pyplot as plt


def picard_select_vec(c_sq, h, delta, k_fb=1):
    """Vectorized Picard-tail stopping rule across rows of c_sq (shape: B x m)."""
    B, m = c_sq.shape
    k_max = m - h

    rev_cumsum = np.cumsum(c_sq[:, ::-1], axis=1)[:, ::-1]
    counts = np.arange(m, 0, -1)[None, :]
    V = rev_cumsum / counts

    V_k = V[:, :k_max]
    V_kh = V[:, h : k_max + h]
    cond = (np.abs(V_kh - V_k) / V_k) < delta

    any_true = np.any(cond, axis=1)
    first_idx = np.argmax(cond, axis=1)
    iota_0 = np.where(any_true, first_idx, k_fb - 1)

    iota = iota_0 + 1
    v_hat = V[np.arange(B), iota_0]
    return iota, v_hat


def simulate_rb_pure_noise(m, h, delta, k_fb=1, B=20000, seed=42):
    """Rao-Blackwellized simulation under the pure-noise tail hypothesis."""
    rng = np.random.default_rng(seed)
    z = rng.chisquare(df=1.0, size=(B, m))
    P = z / np.sum(z, axis=1, keepdims=True)
    iota_vals, A_vals = picard_select_vec(P, h, delta, k_fb=k_fb)
    c_star = m * np.mean(A_vals)
    return A_vals, iota_vals, c_star


def find_pivot_quantiles(m, A_vals, alpha=0.05):
    """Invert RB CDF to find exact (alpha/2, 1 - alpha/2) quantiles of Lambda."""
    grid = np.linspace(1e-4, 4.0, 20000)
    cdf_vals = np.mean(chi2.cdf(grid[:, None] / A_vals[None, :], df=m), axis=1)
    q_low = grid[np.searchsorted(cdf_vals, alpha / 2.0)]
    q_high = grid[np.searchsorted(cdf_vals, 1.0 - alpha / 2.0)]
    return q_low, q_high


def run_exhibit_a_table1(B_rb=20000, N_mc=10000, seed=123):
    """Exhibit A: Generates ready-to-paste LaTeX rows for Table 1."""
    rng = np.random.default_rng(seed)
    configs = [
        {"m": 15, "h": 3, "delta": 0.05, "kl_target": 0.0, "dist": "normal", "label": r"$\N(0,1)$"},
        {"m": 30, "h": 5, "delta": 0.05, "kl_target": 0.0, "dist": "normal", "label": r"$\N(0,1)$"},
        {"m": 60, "h": 10, "delta": 0.05, "kl_target": 0.0, "dist": "normal", "label": r"$\N(0,1)$"},
        {"m": 30, "h": 5, "delta": 0.15, "kl_target": 0.0, "dist": "normal", "label": r"$\N(0,1)$"},
        {"m": 30, "h": 5, "delta": 0.05, "kl_target": 0.25, "dist": "normal", "label": r"$\N(0,1)$"},
        {"m": 30, "h": 5, "delta": 0.05, "kl_target": 0.0, "dist": "t5", "label": r"$t_5$"},
    ]

    df_res = 100
    sigma2_true = 1.0
    print("\n=== TABLE 1 LATEX ROWS (tab:sim_coverage) ===")

    for cfg in configs:
        m, h, delta = cfg["m"], cfg["h"], cfg["delta"]
        A_vals, _, c_star = simulate_rb_pure_noise(m, h, delta, B=B_rb, seed=seed)
        q_low, q_high = find_pivot_quantiles(m, A_vals, alpha=0.05)

        t_grid = np.linspace(0.1, 5.0, 10000)
        f_cdf_rb = np.mean(
            f_dist.cdf(t_grid[:, None] / (m * A_vals[None, :]), dfn=m, dfd=df_res),
            axis=1,
        )
        t_crit_exact = t_grid[np.searchsorted(f_cdf_rb, 0.95)]

        theta = np.zeros(m)
        if cfg["kl_target"] > 0:
            raw_weights = np.exp(-0.4 * np.arange(m))
            theta = np.sqrt(2.0 * cfg["kl_target"] * raw_weights / np.sum(raw_weights))

        if cfg["dist"] == "normal":
            eps = rng.normal(0.0, 1.0, size=(N_mc, m))
        else:
            eps = rng.standard_t(df=5.0, size=(N_mc, m)) * np.sqrt(3.0 / 5.0)

        c_sq = (theta[None, :] + eps) ** 2
        iota, s2_hat = picard_select_vec(c_sq, h, delta, k_fb=1)
        df_tail = m - iota + 1

        raw_mean = np.mean(s2_hat)
        corr_mean = np.mean(s2_hat / c_star)

        ci_naive_low = df_tail * s2_hat / chi2.ppf(0.975, df=df_tail)
        ci_naive_high = df_tail * s2_hat / chi2.ppf(0.025, df=df_tail)
        naive_cov = np.mean((ci_naive_low <= sigma2_true) & (sigma2_true <= ci_naive_high))

        ci_exact_low = s2_hat / q_high
        ci_exact_high = s2_hat / q_low
        exact_cov = np.mean((ci_exact_low <= sigma2_true) & (sigma2_true <= ci_exact_high))

        s2_res = rng.chisquare(df=df_res, size=N_mc) / df_res
        T_stat = s2_hat / s2_res
        naive_rej = np.mean(T_stat > f_dist.ppf(0.95, dfn=df_tail, dfd=df_res))
        exact_rej = np.mean(T_stat > t_crit_exact)

        print(
            f"{m} & {delta:.2f} & {cfg['label']} & {cfg['kl_target']:.2f} & "
            f"{raw_mean:.3f} & {corr_mean:.3f} & "
            f"{naive_cov:.3f} & {exact_cov:.3f} & "
            f"{naive_rej:.3f} & {exact_rej:.3f} \\\\"
        )


def run_exhibit_b_table2(m=25, h=5, delta=0.05, B=2000, R_reps=400, seed=77):
    """Exhibit B: Generates ready-to-paste LaTeX rows for Table 2."""
    rng = np.random.default_rng(seed)
    sigma_j = np.geomspace(1.0, 0.05, m)

    print("\n=== TABLE 2 LATEX ROWS (tab:rb_efficiency) ===")
    for gamma2 in [0.0, 0.05, 0.25]:
        eps_j = gamma2 * (sigma_j ** 2)
        q_j = eps_j / (1.0 + eps_j)
        d_j = 1.0 + eps_j

        ref_draws = rng.normal(0.0, np.sqrt(d_j), size=(20000, m)) ** 2
        _, ref_s2 = picard_select_vec(ref_draws, h, delta, k_fb=1)
        x_targets = np.quantile(ref_s2, [0.50, 0.90, 0.95])

        rb_ests = np.empty((R_reps, 3))
        mc_ests = np.empty((R_reps, 3))

        for rep in range(R_reps):
            c_sq = rng.normal(0.0, np.sqrt(d_j), size=(B, m)) ** 2
            _, s2_direct = picard_select_vec(c_sq, h, delta, k_fb=1)
            mc_ests[rep] = np.mean(s2_direct[:, None] <= x_targets[None, :], axis=0)

            N_counts = np.zeros((B, m), dtype=int)
            for j in range(m):
                if q_j[j] > 0:
                    N_counts[:, j] = rng.negative_binomial(0.5, 1.0 - q_j[j], size=B)

            gammas = rng.gamma(0.5 + N_counts, scale=2.0)
            P = gammas / np.sum(gammas, axis=1, keepdims=True)
            df_tot = m + 2 * np.sum(N_counts, axis=1)

            _, A_vals = picard_select_vec(P, h, delta, k_fb=1)
            rb_ests[rep] = np.mean(
                chi2.cdf(x_targets[None, :] / A_vals[:, None], df=df_tot[:, None]),
                axis=0,
            )

        ratios = np.var(mc_ests, axis=0) / np.var(rb_ests, axis=0)
        print(f"{gamma2:.2f} & {ratios[0]:.1f}$\\times$ & {ratios[1]:.1f}$\\times$ & {ratios[2]:.1f}$\\times$ \\\\")


def run_exhibit_c_figure1(m=25, h=5, delta=0.05, B=25000, seed=99):
    """Exhibit C: Generates fig1_tv_mutual_info.png."""
    rng = np.random.default_rng(seed)
    sigma_j = np.geomspace(0.8, 0.05, m)

    c0_sq = rng.normal(0.0, 1.0, size=(B, m)) ** 2
    _, s2_null = picard_select_vec(c0_sq, h, delta, k_fb=1)
    grid = np.linspace(0.01, 4.5, 1500)
    cdf_null = np.mean(s2_null[:, None] <= grid[None, :], axis=0)

    gamma2_grid = np.geomspace(1e-3, 1.8, 18)
    mi_vals, tv_emp = [], []

    for gamma2 in gamma2_grid:
        eps_j = gamma2 * (sigma_j ** 2)
        mi = 0.5 * np.sum(np.log(1.0 + eps_j))
        d_j = 1.0 + eps_j

        c_sq = rng.normal(0.0, np.sqrt(d_j), size=(B, m)) ** 2
        _, s2_alt = picard_select_vec(c_sq, h, delta, k_fb=1)
        cdf_alt = np.mean(s2_alt[:, None] <= grid[None, :], axis=0)

        mi_vals.append(mi)
        tv_emp.append(np.max(np.abs(cdf_alt - cdf_null)))

    mi_arr = np.array(mi_vals)
    tv_arr = np.array(tv_emp)

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(mi_arr, np.sqrt(mi_arr), "--", color="gray", label=r"Pinsker bound $\sqrt{I(\beta; c_J)}$")
    plt.plot(mi_arr, mi_arr, "-.", color="#d95f02", label=r"Linear bound $I(\beta; c_J)$")
    plt.plot(mi_arr, 1.0 - np.exp(-mi_arr), "-", color="#1b9e77", linewidth=2, label=r"Exact zero-count bound $1 - e^{-I(\beta; c_J)}$")
    plt.plot(mi_arr, tv_arr, "o-", color="#7570b3", markersize=5, label=r"Simulated $d_{\mathrm{TV}}(\mathcal{L}(\hat{\sigma}_\epsilon^2), \mathcal{L}_0(\hat{\sigma}_\epsilon^2))$")

    plt.xlim(0, min(1.5, np.max(mi_arr)))
    plt.ylim(0, 1.05)
    plt.xlabel(r"Tail Mutual Information $I(\beta; c_J)$", fontsize=11)
    plt.ylabel(r"Total Variation Distance $d_{\mathrm{TV}}$", fontsize=11)
    plt.title("Pure-Noise Calibration Error vs. Tail Mutual Information", fontsize=12)
    plt.legend(frameon=True, fontsize=9.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig1_tv_mutual_info.png", dpi=300)
    plt.close()
    print("\nSaved figure to fig1_tv_mutual_info.png")


if __name__ == "__main__":
    t0 = time.time()
    run_exhibit_a_table1()
    run_exhibit_b_table2()
    run_exhibit_c_figure1()
    print(f"\nCompleted all exhibits in {time.time() - t0:.2f} seconds.")
