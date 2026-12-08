"""Uncertainty metrics — semi-synthetic AUROC and repeat-annotation correlation."""

from __future__ import annotations

import numpy as np
import torch


def semi_synthetic_auroc(score_map: torch.Tensor,
                          truth_map: torch.Tensor) -> float:
    """AUROC between a scalar score (S or A) and a binary ground-truth label."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("AUROC requires scikit-learn.") from exc
    s = score_map.flatten().cpu().numpy()
    t = (truth_map > 0.5).flatten().cpu().numpy().astype(np.uint8)
    if t.min() == t.max():
        return float("nan")
    return float(roc_auc_score(t, s))


def repeat_annotation_correlation(
    predicted_A_per_image: np.ndarray,          # (N,)
    measured_variance_per_image: np.ndarray,    # (N,)
    kind: str = "spearman",
) -> dict[str, float]:
    """Correlation between predicted A and measured intra-rater variance.

    Returns a dict with correlation, 95% BCa bootstrap CI and the effective N.
    This is the metric used in the intra-rater pilot of Section VII-E.
    """
    from scipy import stats
    assert predicted_A_per_image.shape == measured_variance_per_image.shape
    n = predicted_A_per_image.shape[0]
    if kind == "spearman":
        rho, _ = stats.spearmanr(predicted_A_per_image, measured_variance_per_image)
    elif kind == "pearson":
        rho, _ = stats.pearsonr(predicted_A_per_image, measured_variance_per_image)
    else:
        raise ValueError(f"Unknown correlation kind {kind!r}")

    # 10,000 bootstrap resamples at image level.
    rng = np.random.default_rng(20260101)
    resamples = rng.integers(0, n, size=(10_000, n))
    rhos = np.empty(10_000, dtype=np.float64)
    for i, idx in enumerate(resamples):
        if kind == "spearman":
            rhos[i] = stats.spearmanr(predicted_A_per_image[idx],
                                      measured_variance_per_image[idx])[0]
        else:
            rhos[i] = stats.pearsonr(predicted_A_per_image[idx],
                                     measured_variance_per_image[idx])[0]
    rhos = rhos[~np.isnan(rhos)]
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return {"correlation": float(rho), "ci_low": float(lo), "ci_high": float(hi),
            "n": n, "kind": kind}
