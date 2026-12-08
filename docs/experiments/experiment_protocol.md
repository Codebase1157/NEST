# Experiment protocol

Every result reported in the paper is traceable from table / figure to script,
config, split manifest, checkpoint and per-image prediction archive.  This
document summarises how.

## Validation vs. test — a single hard rule

- **Table IV** (headline multi-rater results) is the **held-out test split**.
  On IMA++ this is the 479-image test split; on LIDC-IDRI it is the 324
  multi-rater test crops.
- **Table VII** (ablations) is the **validation split**.  The IMA++ validation
  split has 239 images and the ISIC 2018 validation set has 100 images.
- Per-image predictions for Table IV and Table VII live in **separate**
  directories under `reports/predictions/` so the two are never confused.
- Scripts refuse to compute Table IV on the validation split or Table VII on
  the test split; the path templates make this a spelling error, not a
  silent swap.

## Experiment ↔ config ↔ seeds ↔ artefact

| Experiment                                 | Paper mapping    | Config                                    | Seeds                         | Primary artefact                               |
|--------------------------------------------|------------------|-------------------------------------------|-------------------------------|-------------------------------------------------|
| Main IMA++ multi-rater test                | Table IV          | `configs/experiments/ima_main.yaml`        | 17, 42, 97, 131, 2024         | `reports/predictions/ima_main_test/`             |
| ISIC 2017 / 2018 and PH2 consensus         | consensus table   | same model, single-mask datasets           | 17, 42, 97, 131, 2024         | `reports/predictions/consensus_test/`            |
| Unseen annotator personalisation           | Table V           | `scripts/evaluate/evaluate_personalisation.py` | 17, 42, 97, 131, 2024     | `reports/predictions/personalisation/`           |
| Monotonicity-satisfying vs violating       | Section VII-D     | `configs/experiments/ima_main.yaml` + subset tag | 17, 42, 97, 131, 2024 | `reports/predictions/a1_subsets/`                |
| Style/ambiguity validation (repeat pilot)  | Section VII-E     | manual pilot                               | n/a                            | `reports/pilots/repeat_annotation.json`          |
| Ablations                                  | Table VII         | `configs/experiments/ablation.yaml`        | 17, 42, 97, 131, 2024         | `reports/predictions/ablation_val/`              |
| LIDC-IDRI latent-style EM                  | Table IV (LIDC)   | `configs/experiments/lidc_latent.yaml`     | 17, 42, 97, 131, 2024         | `reports/predictions/lidc_test/`                 |

## Pre-registration

Every reported *p*-value, effect size and confidence interval is produced by
the pre-registered statistical analysis in
[`preregistration.md`](preregistration.md).  The pre-registered analysis script
is immutable after the test sets are opened; exploratory analyses must be
clearly labelled as such.

## Deterministic replay

A single bash command replays the main benchmark across all five seeds:

```bash
python scripts/train/run_seeds.py --config configs/experiments/ima_main.yaml --model nest2
```

After training, the tables are rebuilt from released per-image predictions
with no hard-coded constants:

```bash
python scripts/evaluate/evaluate_split.py        # fills reports/predictions/ima_main_test/
python scripts/reproduce/reproduce_main_tables.py
python scripts/reproduce/reproduce_figures.py
python scripts/release/validate_release.py       # release gate
```
