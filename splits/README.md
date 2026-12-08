# Frozen splits

Each sub-directory contains the frozen image-ID list that NEST uses for the
corresponding dataset. **Image bytes and mask bytes are never redistributed by
this repository** — only the ID list (plus derived stratification metadata,
where the dataset licence allows it) and a SHA-256 checksum of the manifest
file.

Scripts refuse to train or evaluate on a manifest whose SHA-256 does not
match the one declared in the matching `configs/data/*.yaml`. See
`nest/data/splits.py` and `scripts/data/check_splits.py`.

## Layout

```
splits/<dataset>/
├── manifest.json        # train / val / test image-ID lists
├── stratification.csv   # per-image metadata used for stratified sampling
└── annotator_id_map.json (IMA++ only)
```

## Dataset summaries

| Dataset   | Train  | Val  | Test | Total | Multi-rater | Role                             |
|-----------|-------:|-----:|-----:|------:|:-----------:|----------------------------------|
| IMA++     | 1,676  |  239 |  479 | 2,394 |     ✅      | main multi-annotator benchmark    |
| ISIC 2017 | 2,000  |  150 |  600 | 2,750 |     ❌      | consensus benchmark               |
| ISIC 2018 | 2,594  |  100 | 1,000| 3,694 |     ❌      | consensus benchmark               |
| PH2       |   —    |   —  |  200 |   200 |     ❌      | external test only                |
| LIDC-IDRI | 12,376 | 2,396| 2,320|15,096 |     ✅ (anon)| second modality, latent-style EM |

For LIDC-IDRI, 324 of the 2,320 test crops carry at least two masks from
distinct radiologists and so admit the multi-rater metrics (GED, HM-IoU, NVR);
the other test crops are used for single-mask metrics only.
