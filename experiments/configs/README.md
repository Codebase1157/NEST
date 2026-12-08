# experiments/configs/

Resolved YAML configs produced by individual runs are archived here, one file
per completed experiment.  They are the ground truth for "what were the
settings for this number?"  — each archived config is the fully resolved YAML
with every default filled in, matching the `resolved_config` field in the
corresponding checkpoint.

A reader can reproduce any paper number by:

1. Pick the matching manifest in `experiments/manifests/`.
2. Fetch the archived resolved config from this directory.
3. Pin the backbone weights to the SHA-256 in the config.
4. Launch `scripts/train/train.py --config <this file> --seed <seed>`.

The resulting checkpoint SHA-256 must match the one in the manifest.
