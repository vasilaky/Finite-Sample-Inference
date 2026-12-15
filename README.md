# Exact Finite-Sample Inference for Spectral Regularization

Replication code for *Exact Finite-Sample Inference for Spectral Regularization* by Kathryn N. Vasilaky and Walter Vasilaky (2026).

The scripts accompany Section 7 (Computation and Numerical Verification) of the revised manuscript. They implement Picard-tail selection, Rao–Blackwellized calibration, and finite-sample numerical experiments under Gaussian errors and selected departures from Gaussianity.

## Files

| File | Description |
| --- | --- |
| `picard_tail_corrected.py` | Reproduces Tables 1–2 and Figure 1 (Section 7.6). |
| `AmesHousing.py` | Recomputes the variance correction, confidence intervals and tail-test diagnostics from the reported Ames housing summary statistics (Section 7.7). |
| `fig1_tv_corrected.png` | Corrected Figure 1, at 300 dpi. |
| `requirements.txt` | Python dependencies. |

The corrected simulation script supersedes `picard_tail_fast.py`. Figure 1 uses empirical bin probabilities to estimate discretized total variation and the Pinsker bound based on the prior-predictive KL divergence, rather than the Kolmogorov distance or a mutual-information reference curve.

## Installation

Python 3.9 or later is recommended. From the repository directory, run:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run all simulation exhibits:

```bash
python picard_tail_corrected.py
```

Or run individual exhibits:

```bash
python picard_tail_corrected.py table1
python picard_tail_corrected.py table2
python picard_tail_corrected.py figure1
```

Tables are printed as LaTeX rows. Figure 1 is saved in the script directory as `fig1_tv_corrected.png`.

Run the Ames illustration:

```bash
python AmesHousing.py
```

The Ames script uses the reported spectral variance (0.0709), residual variance (0.0102), and design dimensions. It does not load the original housing data, reconstruct the design matrix, or independently estimate these input quantities. No external dataset is required for these scripts.

## Numerical settings

- Table 1: 200,000 Monte Carlo replications and 200,000 Rao–Blackwellized calibration draws; fixed exponentially decaying contamination for the nonzero KL design. The standardized Student-t spectral-error experiment retains an independent chi-square residual benchmark.
- Table 2: 400 repeated experiments with 2,000 draws each, comparing direct and Rao–Blackwellized CDF estimation.
- Figure 1: 200,000 common Gaussian draws, 25 geometrically spaced singular values, and common bins of width 0.05 on [0, 5] plus an overflow bin. The population binned TV is a lower bound on continuous TV; its empirical estimate is subject to simulation error.
- Ames: 50,000 calibration draws and 50,000 null simulations for test-size diagnostics.

Fixed random seeds are included. Numerical results are Monte Carlo approximations to the exact distributional formulas; rounding and library versions may affect the last reported digits. The full simulation suite may take several minutes.

## Citation

```bibtex
@unpublished{vasilaky2026exact,
  title  = {Exact Finite-Sample Inference for Spectral Regularization},
  author = {Vasilaky, Kathryn N. and Vasilaky, Walter},
  year   = {2026},
  note   = {Working paper; companion to arXiv:2611.30440}
}
```

Related paper: [Spectral Regularization Beyond Ridge Regression](https://arxiv.org/abs/2611.30440).
