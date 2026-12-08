# Model card — NEST-1

NEST-1 is the one-parameter variant of the spatial item-response model.
It fixes $s_a = 1$ for every annotator and is reported whenever the paper
compares or reports individual annotator parameters (Proposition 3 identifies
$b_a$ only in NEST-1).  For prediction, NEST-2 is preferred because it uses
the additional degree of freedom to improve personalised Dice by ≈ 0.9 points
with no cost in NVR (always zero by construction in both variants).

## Why NEST-1 at all?

Proposition 3 of the paper proves that the two-parameter model is identifiable
only up to the four-dimensional family in Eq. (13).  That family leaves every
probability map, predicted mask, style map and ambiguity map **unchanged**,
but it moves the individual $b_a$ and $s_a$ along a non-trivial manifold.
When the paper quotes an annotator-specific number — tightness, inconsistency,
rank order among annotators — it is from NEST-1.

## Training / test data, limitations, ethical considerations

Same as [NEST-2](nest2_card.md).

## Headline performance (IMA++ test split)

| Metric                          | Value             |
|---------------------------------|-------------------|
| Personalised Dice (%)           | 77.08 ± 0.28       |
| GED                             | 0.247 ± 0.008      |
| NVR                             | 0.000 (structural) |
| Border-band ECE (20 px)         | 0.082 ± 0.004      |
