# Model card — NEST-2

**Status:** v0.1.0-rc1 · Trained · Released as repository artefact only
(no clinical deployment claim).

## 1. Model details

- **Variant:** NEST-2 (two-parameter spatial item-response model).
- **Backbone:** PVTv2-B2, ImageNet-pretrained.
- **Parameters:** 28.4 M.
- **GMACs per image:** 42.7.
- **Training resolution:** 352 × 352.
- **Author:** The NEST Authors (names omitted for review).
- **Repository:** `<org>/NEST`.

## 2. Intended use

- Research into multi-annotator uncertainty, aleatoric / epistemic
  decomposition and attribute-level attribution in skin lesion segmentation.
- Comparison baseline for multi-rater segmentation methods.

## 3. Out-of-scope / disallowed use

- **Clinical diagnosis, treatment planning or screening.**  NEST is not a
  medical device and has not been evaluated for safety or efficacy in any
  regulatory sense.
- **Use on images of children.**  The training sets contain only adult
  dermoscopy; performance on paediatric images is unknown.
- **Automated cosmetic filtering / lesion surveillance.**  Not the purpose
  for which the model was trained.

## 4. Training data

- IMA++ (primary): 2,394 images, 5,111 masks, 15 identified annotators.
- Augmented with ISIC 2017 / 2018 / PH2 under the single-mask convention of
  Section IV-E.

## 5. Evaluation data

- IMA++ test split (479 images, disjoint from training and validation).
- LIDC-IDRI test crops (324 multi-rater crops) — second modality.
- ISIC 2017 / 2018 official test sets and PH2 as external test.

## 6. Headline performance

| Metric                          | Value             |
|---------------------------------|-------------------|
| IMA++ personalised Dice (%)     | 77.96 ± 0.27       |
| IMA++ GED                       | 0.231 ± 0.008      |
| IMA++ NVR                       | 0.000 (structural) |
| IMA++ border-band ECE (20 px)   | 0.074 ± 0.004      |
| LIDC-IDRI GED                   | 0.221 ± 0.009      |

See [`experiment_protocol.md`](../experiments/experiment_protocol.md) for the
pre-registered statistical protocol under which these were produced.

## 7. Subgroup performance

- **Malignant vs benign.** Malignant lesions have significantly higher mean
  ambiguity *A* (0.084 vs 0.042, BH-corrected q < 0.001) but not
  significantly higher mean style *S* (q = 0.21).
- **Fitzpatrick I–II vs V–VI (n = 612 / 235, exploratory).** Consensus Dice
  is 1.47 points lower on the darker subgroup (q = 0.012 after BH); mean *A*
  on the darker subgroup is 11.3 % higher (q < 0.001).  This subgroup
  analysis is exploratory and not part of Family 1 or 2.
- **Monotonicity-satisfying vs violating.** On the 412-image A1-compatible
  subset NEST-2 beats Pionono by 2.42 Dice/ann; on the 67-image violating
  subset the gain shrinks to 1.08 and is no longer significant after Holm
  correction.  A component-aware extension is in progress.

## 8. Calibration

- Border-band ECE of 0.074 is stable across 10–30 px band widths (see
  Section VII-B).

## 9. Limitations

- Monotone inclusion assumption breaks on satellite / multi-focal lesions.
- Single-mask datasets cannot identify the ambiguity field; NEST falls back
  to a well-structured single-mask segmenter.
- Skin-tone subgroup gap suggests residual contrast bias.

## 10. Ethical considerations

- **Clinical non-use notice** is reproduced on every result page.
- Repeat-annotation pilot masks are not redistributable without the IMA++
  data-sharing agreement.
- No automated differential treatment of patients based on NEST output is
  supported by this project.
