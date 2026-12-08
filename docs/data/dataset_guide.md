# Dataset guide

| Dataset   | Access                       | Licence                     | Role in paper                |
|-----------|------------------------------|-----------------------------|------------------------------|
| **IMA++** | Contact the authors of [13]  | IMA++ data-sharing agreement | Main multi-rater benchmark   |
| **ISIC 2017** | challenge.isic-archive.com | CC-BY-NC                 | Consensus benchmark          |
| **ISIC 2018** | challenge.isic-archive.com | CC-BY-NC                 | Consensus benchmark          |
| **PH2**   | Dermatology Service of Hospital Pedro Hispano | Academic research use | External test set |
| **LIDC-IDRI** | The Cancer Imaging Archive (TCIA) | TCIA Data Usage Policy | Second modality, latent-style EM |

## Directory layout

```
data/                                   # local only; gitignored
├── raw/
│   ├── ima_plus_plus/{images,masks,metadata.csv}
│   ├── isic2017/{images,masks,metadata.csv}
│   ├── isic2018/{images,masks,metadata.csv}
│   ├── ph2/{images,masks,metadata.csv}
│   └── lidc_idri/{volumes,masks,metadata.csv}
├── interim/                            # cached resized crops
├── processed/                          # cached tensors / indexes
└── manifests/                          # non-sensitive summaries (checked in)
```

Set the environment variables each config expects (`IMA_ROOT`, `ISIC2017_ROOT`,
…) before running any preparation script.

## IMA++ specific notes

- 2,394 images, 5,111 masks, 15 identified annotators.
- Train/val/test split = 1,676 / 239 / 479.
- The triad condition of Proposition 3 holds for 14 of the 15 annotators on
  the training split (checked by `nest.theory.check_triad_condition`).
- The 15th annotator keeps only the order of her cut level and is flagged
  wherever she appears.
- The 847-image Fitzpatrick-labelled subset breaks into 612 I–II and 235 V–VI
  (used by the skin-tone subgroup analysis in Section IX).
- The repeat-annotation pilot uses 60 test images and three dermatologists
  (A3, A7, A11) at 28 ± 3 days apart.  The pilot masks are not redistributable
  without the IMA++ data-sharing agreement.

## LIDC-IDRI specific notes

- 2-D axial crops centred on each nodule's bounding box.
- 15,096 training crops, 324 test crops carry ≥ 2 masks from distinct
  radiologists (which is what GED, HM-IoU and NVR require).
- Reader identities are not linked across nodules, so the model uses
  latent-style EM with $M = 4$ (selected on validation).
- Evaluation is per crop, not per volumetric nodule.

## Governance

- **Never** commit raw images, raw masks, patient identifiers, credentials or
  signed data-use agreements.  `.gitignore` already excludes `data/raw/`.
- `scripts/release/validate_release.py` refuses to ship a release with any
  unexpected large binary present.
