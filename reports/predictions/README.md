# reports/predictions/

Per-image prediction archives in NumPy `.npz` format, one per image.  Each
file carries the schema in `nest/inference/export.py` plus a JSON provenance
header (image ID, split, seed, checkpoint SHA-256).

## Why they are not in Git

A full per-image archive for the main IMA++ experiment with five seeds is
roughly 4.3 GiB.  That is published as a release asset and / or via Zenodo,
not committed to the source tree.  Each release includes a
`prediction_manifest.jsonl` naming every archive and its SHA-256.

## Expected layout once the release assets are downloaded

```
reports/predictions/
├── ima_main_test/              # Table IV
│   ├── nest2_ima_seed17/
│   ├── nest2_ima_seed42/
│   ├── nest2_ima_seed97/
│   ├── nest2_ima_seed131/
│   ├── nest2_ima_seed2024/
│   └── prediction_manifest.jsonl
├── ablation_val/               # Table VII
│   └── nest2_ablation_<variant>_seed<seed>/
├── consensus_test/             # single-mask benchmarks (ISIC 2017 / 2018 / PH2)
├── personalisation/            # Table V
├── a1_subsets/                 # Section VII-D
└── lidc_test/                  # Table IV LIDC columns
```

Scripts in `scripts/reproduce/` and `scripts/evaluate/run_statistics.py` are
the only consumers; they refuse to run against a manifest whose SHA-256 does
not match.
