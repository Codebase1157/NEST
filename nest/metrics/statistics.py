"""Pre-registered statistical analysis — paired tests, corrections, TOST, bootstrap."""

from __future__ import annotations

import numpy as np

_DEFAULT_SEED = 20260101


def paired_wilcoxon(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided",
                     zero_method: str = "pratt") -> dict[str, float]:
    """Wilcoxon signed-rank test on paired per-image metrics."""
    from scipy.stats import wilcoxon
    stat, p = wilcoxon(a, b, zero_method=zero_method, alternative=alternative,
                        correction=False, mode="auto")
    return {"statistic": float(stat), "p": float(p),
            "n_pairs": int(len(a)), "alternative": alternative}


def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Matched-pair rank-biserial correlation ``r_rb``."""
    d = a - b
    nonzero = d != 0
    if not nonzero.any():
        return 0.0
    ranks = _rank_abs(d[nonzero])
    w_plus = ranks[d[nonzero] > 0].sum()
    w_minus = ranks[d[nonzero] < 0].sum()
    return float((w_plus - w_minus) / (w_plus + w_minus))


def _rank_abs(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.abs(x))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    return ranks


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Family-wise Holm correction. Returns corrected p-values in input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """BH-corrected q-values at FDR q = 0.05 in input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty_like(p)
    running_min = 1.0
    for rev_rank, idx in enumerate(order[::-1]):
        rank = m - rev_rank
        val = p[idx] * m / rank
        running_min = min(running_min, val)
        adjusted[idx] = min(running_min, 1.0)
    return adjusted.tolist()


def tost_dice(a: np.ndarray, b: np.ndarray, margin: float = 0.5,
              alpha: float = 0.05) -> dict[str, float]:
    """Two one-sided test (TOST) for Dice equivalence at the given margin."""
    from scipy.stats import t as student_t
    diff = a - b
    n = diff.size
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    # H_01: diff ≤ -margin ; H_02: diff ≥ +margin. Reject both to conclude equivalence.
    t1 = (mean - (-margin)) / se
    t2 = (mean - (+margin)) / se
    df = n - 1
    p1 = 1.0 - student_t.cdf(t1, df)
    p2 = student_t.cdf(t2, df)
    p_tost = max(p1, p2)
    return {"mean_diff": mean, "sd": sd, "p_tost": float(p_tost),
            "equivalent_at_alpha": bool(p_tost < alpha), "margin": margin}


def bca_bootstrap_ci(
    stat_fn,
    data: np.ndarray,
    num_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = _DEFAULT_SEED,
) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap CI on ``stat_fn(data)``."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    n = data.shape[0]
    thetas = np.empty(num_resamples, dtype=np.float64)
    theta_hat = float(stat_fn(data))
    for i in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        thetas[i] = stat_fn(data[idx])
    # Bias correction.
    z0 = norm.ppf((thetas < theta_hat).mean().clip(1e-6, 1 - 1e-6))
    # Acceleration via jackknife.
    jackknife = np.empty(n, dtype=np.float64)
    for i in range(n):
        jackknife[i] = stat_fn(np.delete(data, i, axis=0))
    jack_mean = jackknife.mean()
    num = ((jack_mean - jackknife) ** 3).sum()
    den = 6.0 * (((jack_mean - jackknife) ** 2).sum()) ** 1.5
    a = 0.0 if den == 0 else num / den
    alpha = (1.0 - confidence) / 2.0
    zlo, zhi = norm.ppf(alpha), norm.ppf(1.0 - alpha)
    plo = norm.cdf(z0 + (z0 + zlo) / (1.0 - a * (z0 + zlo)))
    phi = norm.cdf(z0 + (z0 + zhi) / (1.0 - a * (z0 + zhi)))
    lo = float(np.quantile(thetas, plo))
    hi = float(np.quantile(thetas, phi))
    return lo, hi
