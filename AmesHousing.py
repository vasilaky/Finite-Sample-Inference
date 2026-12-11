import numpy as np
from scipy.stats import chi2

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

def simulate_rb_pure_noise(m, h, delta, k_fb=1, B=50000, seed=42):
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

if __name__ == "__main__":
    A_ames, _, c_star_ames = simulate_rb_pure_noise(m=227, h=10, delta=0.05, B=50000, seed=42)
    q_lo, q_hi = find_pivot_quantiles(m=227, A_vals=A_ames, alpha=0.05)
    s2_ames = 0.0709
    print(
        f"c* = {c_star_ames:.4f}, s2_corr = {s2_ames / c_star_ames:.4f}, "
        f"Exact 95% CI = ({s2_ames / q_hi:.4f}, {s2_ames / q_lo:.4f})"
    )
