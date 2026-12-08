# Pre-registered statistical analysis plan

**Status:** frozen before the IMA++ and LIDC-IDRI test sets were opened.
Any change to this file after that moment appears as a distinct commit under
`exp/` and is reported as an exploratory analysis, not as the primary one.

## 1. Paired tests at the image level

- Primary test: one-sided Wilcoxon signed-rank with the Pratt zero-handling
  convention, α = 0.05.  Alternative: NEST is at least as good as the baseline.
- Effect size: matched-pair rank-biserial correlation `r_rb`, reported with
  its 95 % BCa bootstrap confidence interval (10 000 image-level resamples
  with a frozen seed of 20260101).

## 2. Comparison families (Holm correction within family)

- **Family 1 — single-mask datasets.** 18 methods × 3 datasets × 3 metrics =
  162 tests on ISIC 2017, ISIC 2018 and PH2.
- **Family 2 — multi-annotator datasets.** 15 methods × 7 metrics = 105 tests
  on IMA++ and LIDC-IDRI.
- Holm correction is applied within each family independently.

## 3. Equivalence testing on consensus

- Two one-sided test (TOST) with pre-registered margin Δ = 0.5 Dice points.
- Report the larger of the two one-sided *p*-values.
- Used to argue that NEST and PAL perform equally well on single-mask
  consensus (Family 1).

## 4. Diagnosis analysis

- Two-sided Mann–Whitney U on each of Mean *S*, Mean *A* and *A*/(*S* + *A*).
- Benjamini–Hochberg correction across the three row quantities at FDR q = 0.05.
- Effect size: Vargha–Delaney A₁₂ with 95 % BCa CI.
- Pre-registered threshold for "ambiguity-dominated" label in Section IX:
  *A*/(*S* + *A*) > 0.70.

## 5. Monotonicity-satisfying vs violating subsets

- Subsets defined a priori from mask connected-component count and from the
  dermatologist-provided satellite flag — not from the model.
- Primary test: paired Wilcoxon on per-image Dice between NEST-2 and Pionono
  within each subset, with Holm correction across the two subsets.

## 6. Repeat-annotation pilot

- Spearman correlation between predicted *A* (border-band mean) and measured
  intra-rater border-band variance across the 60 pilot images.
- Pearson correlation between predicted *b_a* and the measured signed shift
  in mean border distance between the two passes.
- Reliability analysis in the border band: ECE (15 bins, 20-pixel band).

## 7. Skin-tone subgroup (exploratory, not part of Family 1 or 2)

- Clearly flagged as exploratory.  Counts: 612 Fitzpatrick I–II, 235 V–VI.
- Primary test: two-sided Mann–Whitney U on per-image Dice.
- Effect size: Vargha–Delaney A₁₂ with 95 % BCa CI.
- BH correction across the two subgroup quantities reported (Dice gap and
  *A* ratio) at FDR q = 0.05.

## 8. Bootstrap settings

- Method: bias-corrected and accelerated (BCa).
- Resamples: 10 000.
- Resample unit: image (preserves within-image dependence).
- Seed: 20260101.
