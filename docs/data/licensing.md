# Licensing

## This repository

Source code and documentation in this repository are released under the
Apache License, Version 2.0 (see [`LICENSE`](../../LICENSE)).

## Datasets

Dataset licences are **not** granted by this repository.  You must
independently obtain each dataset from its authoritative source and comply
with its licence.

| Dataset   | Licence summary                                      | Source                                 |
|-----------|------------------------------------------------------|----------------------------------------|
| IMA++     | Signed IMA++ data-sharing agreement                   | Authors of [13]                        |
| ISIC 2017 | CC-BY-NC — attribution, non-commercial                | https://challenge.isic-archive.com     |
| ISIC 2018 | CC-BY-NC — attribution, non-commercial                | https://challenge.isic-archive.com     |
| PH2       | Academic research use only                            | Hospital Pedro Hispano                 |
| LIDC-IDRI | TCIA Data Usage Policy                                | https://www.cancerimagingarchive.net   |

## Pretrained weights

- **PVTv2-B2 (ImageNet pretrained)** — released by the PVTv2 authors; see
  `nest/models/backbone.py` for the expected SHA-256 and attribution.

## Redistribution of NEST checkpoints

NEST checkpoints are released only where redistribution is compatible with
the training-dataset licence.  When redistribution is not compatible,
`checkpoints/MANIFEST.md` provides the SHA-256 and a reproducible access
procedure rather than the file itself.
