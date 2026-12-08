# Method overview

This note gives a self-contained summary of what NEST does, how the code
maps to the paper's equations, and where each quantity ends up on disk.

## The observation model

For every pixel $i$ of an image, NEST produces a shared *lesion-evidence
field* $\varphi(i) \in \mathbb{R}$ and a non-negative *ambiguity field*
$u(i)$.  Each annotator $a$ has two scalars: a cut level $b_a$ and an
inconsistency $s_a > 0$.  The probability that annotator $a$ includes pixel
$i$ in the lesion is

$$
p_a(i) \;=\; \sigma\!\left(\frac{\varphi(i) - b_a}{s_a\, u(i)}\right).
$$

The most-likely mask of annotator $a$ is then $\{\,\varphi(i) > b_a\,\}$.
Because every annotator thresholds the **same** evidence field, the predicted
masks are nested: if $b_1 < b_2$ then $\{\varphi > b_2\} \subseteq \{\varphi > b_1\}$.
This is Proposition 1 and is the test asserted in
`tests/regression/test_nestedness.py`.

## Code ↔ paper map

| Paper                                                    | Code                                              |
|----------------------------------------------------------|---------------------------------------------------|
| Evidence field $\varphi = \sum_k \pi_k e_k$              | `nest/models/attribute_evidence.py`               |
| Ambiguity field $u$                                      | `nest/models/ambiguity_head.py`                   |
| Observation model, Eq. (2)                               | `nest/models/response_model.py`                   |
| Anchors on $b$, $\log s$, $\log u$ (Sec. IV-D)           | `nest/annotators/constraints.py`, `AmbiguityHead` |
| Hierarchical prior, Eq. (7)                              | `nest/annotators/hierarchical_prior.py`           |
| Latent-style EM, Eq. (8) (LIDC-IDRI)                     | `nest/annotators/latent_style_em.py`              |
| Objective, Eq. (9)                                       | `nest/losses/total.py`                            |
| Boundary weights $\omega$, Sec. IV-F                     | `nest/losses/boundary_weighting.py`               |
| Routing balance, Eq. (10)                                | `nest/losses/routing_regularisation.py`           |
| Few-shot personalisation, Sec. IV-G                      | `nest/annotators/personalise.py`                  |
| Proposition 1 (nestedness)                               | `nest/theory/nestedness.py`                       |
| Proposition 2 (decomposition)                            | `nest/theory/decomposition.py`                    |
| Proposition 3 (triad condition)                          | `nest/theory/identifiability.py`                  |

## Decomposing disagreement — S and A

For any group of annotators $\mathcal{A}$ with per-pixel probabilities
$p_a(i)$, let $\bar p(i)$ denote the pixel-wise mean.  Then

$$
\bar p(i)\bigl(1 - \bar p(i)\bigr) \;=\; S(i) + A(i),
$$

where $S(i)$ is the variance of $p_a(i)$ across $a \in \mathcal{A}$ (the
style term) and $A(i)$ is the mean of $p_a(1 - p_a)$ (the ambiguity term).
This is Proposition 2 and the exact identity is checked in
`tests/regression/test_decomposition.py` — the test asserts that the maximum
pixel-wise residual is below $10^{-6}$.

## Identifiability — three senses

The manuscript now distinguishes three notions:

1. **Structural identifiability** (Prop. 3) — proven from the ideal
   observation model, under the triad condition on dataset metadata.
2. **Statistical identifiability** — follows from (1) and standard MLE
   consistency on a correctly specified model.  The rate depends on the
   number of shared annotators and the number of annotated images.
3. **Practical parameter recovery** — recovery during stochastic neural
   training, with finite data, label noise and missing annotations.  A
   numerical recovery pilot across $A \in \{2, 3, 5, 10, 15\}$ and
   $N \in \{100, 500, 1000, 2000\}$ is reported in Section V-B of the paper
   and the script lives at `scripts/evaluate/evaluate_latent_styles.py`.

The checker that reads IMA++ metadata and tells you whether Proposition 3 is
satisfied before training starts is
`nest.theory.check_triad_condition(metadata_path)`.
