"""Reproduce Ames calibration diagnostics from reported summary statistics."""
import numpy as np
from scipy.stats import chi2, f
from scipy.optimize import brentq
from picard_tail_corrected import simulate_rb_pure_noise, find_pivot_quantiles, picard_select_vec


def main():
    m, h, delta, d = 227, 10, 0.05, 1204
    s2, res = 0.0709, 0.0102
    A, _, c = simulate_rb_pure_noise(m, h, delta, B=50000, seed=42)
    lo, hi = find_pivot_quantiles(m, A)
    crit = brentq(lambda t: f.cdf(t/(m*A), m, d).mean()-.95, 0, 20)
    rng = np.random.default_rng(43)
    k, v = picard_select_vec(rng.chisquare(1, size=(50000,m)), h, delta)
    t = v/(rng.chisquare(d,50000)/d)
    print(f'Raw variance: {s2:.4f}; residual variance: {res:.4f}')
    print(f'c* = {c:.4f}; corrected variance = {s2/c:.4f}')
    print(f'Selection-adjusted 95% CI: ({s2/hi:.4f}, {s2/lo:.4f})')
    for label, value, df in [('Naive spectral',s2,m),('Residual',res,d)]:
        print(f'{label} 95% CI: ({df*value/chi2.ppf(.975,df):.4f}, {df*value/chi2.ppf(.025,df):.4f})')
    print(f'Observed T = {s2/res:.4f}; adjusted critical value = {crit:.4f}')
    print(f'Adjusted upper-tail p-value = {f.sf((s2/res)/(m*A),m,d).mean():.6g}')
    print(f'Naive null rejection rate = {np.mean(t>f.ppf(.95,m-k+1,d)):.4f}')
    print(f'Adjusted null rejection rate = {np.mean(t>crit):.4f}')

if __name__ == '__main__':
    main()
