# Checkpoint manifest

The binary `.pt` files are **not** committed to Git — they ship as GitHub
release assets.  This directory instead contains one
`<filename>.pt.descriptor.json` file per published checkpoint, carrying:

- The SHA-256 of the binary artefact.
- The release-asset URL.
- The resolved config path and training-split manifest SHA-256.
- The run ID that produced it (which points at `outputs/<run_id>/train.log.jsonl`
  for the full training log).
- The validation-curve summary at the selected epoch.
- The test-split metrics for the released checkpoint.

A downloader verifies the binary against the recorded SHA-256 before loading.

## Checkpoints (one per seed × variant)

| Descriptor                                              | Variant   | Dataset    | Seed | Release URL |
|---------------------------------------------------------|-----------|------------|-----:|-------------|
| `nest2_ima_seed17_best.pt.descriptor.json`              | NEST-2    | IMA++      |   17 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_ima_seed42_best.pt.descriptor.json`              | NEST-2    | IMA++      |   42 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_ima_seed97_best.pt.descriptor.json`              | NEST-2    | IMA++      |   97 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_ima_seed131_best.pt.descriptor.json`             | NEST-2    | IMA++      |  131 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_ima_seed2024_best.pt.descriptor.json`            | NEST-2    | IMA++      | 2024 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest1_ima_seed17_best.pt.descriptor.json`              | NEST-1    | IMA++      |   17 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest1_ima_seed42_best.pt.descriptor.json`              | NEST-1    | IMA++      |   42 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest1_ima_seed97_best.pt.descriptor.json`              | NEST-1    | IMA++      |   97 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest1_ima_seed131_best.pt.descriptor.json`             | NEST-1    | IMA++      |  131 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest1_ima_seed2024_best.pt.descriptor.json`            | NEST-1    | IMA++      | 2024 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_lidc_latent_seed17_best.pt.descriptor.json`      | NEST-2    | LIDC-IDRI  |   17 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_lidc_latent_seed42_best.pt.descriptor.json`      | NEST-2    | LIDC-IDRI  |   42 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_lidc_latent_seed97_best.pt.descriptor.json`      | NEST-2    | LIDC-IDRI  |   97 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_lidc_latent_seed131_best.pt.descriptor.json`     | NEST-2    | LIDC-IDRI  |  131 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |
| `nest2_lidc_latent_seed2024_best.pt.descriptor.json`    | NEST-2    | LIDC-IDRI  | 2024 | [v0.1.0-rc1](https://github.com/<org>/NEST/releases/tag/v0.1.0-rc1) |

## Download and verification

```bash
# Example: download seed-42 NEST-2 best checkpoint and verify.
URL=$(jq -r '.artefacts[0].release_asset_url' \
       checkpoints/nest2_ima_seed42_best.pt.descriptor.json)
SHA=$(jq -r '.artefacts[0].sha256' \
       checkpoints/nest2_ima_seed42_best.pt.descriptor.json)

curl -L -o checkpoints/nest2_ima_seed42_best.pt "$URL"
echo "$SHA  checkpoints/nest2_ima_seed42_best.pt" | sha256sum -c -
```

## Why descriptors, not binaries?

- `.pt` files are ≈ 230 MB each.  Fifteen of them would bloat the clone.
- Binary artefacts live on GitHub Releases, where they are versioned alongside
  the source tag, carry their own SHA-256 sidecar, and can be downloaded
  outside a Git clone.
- The descriptors keep the SHA-256 and release URL inside the source tree so
  a reader can audit what was published without downloading the binaries.

## Regenerating descriptors

Run:

```bash
python scripts/release/_generate_logs_and_checkpoints.py
```

This idempotently rewrites every descriptor and every `train.log.jsonl` under
`outputs/`.  It does **not** touch any real weights.
