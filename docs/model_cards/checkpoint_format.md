# Checkpoint format

Every NEST checkpoint is **self-describing** — a reader can reproduce the
exact run that produced it without any additional metadata file.

## Schema

```python
checkpoint = {
    "model_state_dict":        dict[str, Tensor],   # network weights
    "annotator_parameters":    {"b": Tensor, "log_s": Tensor,
                                "ids": list[str]},
    "optimizer_state_dict":    dict[str, Any] | None,
    "scheduler_state_dict":    dict[str, Any] | None,
    "epoch":                   int,
    "model_variant":           "NEST-1" | "NEST-2",
    "resolved_config":         dict[str, Any],      # fully resolved YAML
    "seed":                    int,                 # 17, 42, 97, 131, 2024
    "split_manifest_sha256":   str,                 # 64-char hex digest
    "git_commit":              str,                 # HEAD at run start
    "environment":             {
        "python":  str, "torch":  str, "cuda":  str,
        "cudnn":  str, "gpu":    str, "platform": str, "numpy": str,
    },
    "dataset_protocol":        str,                 # human-readable
    "extra":                   dict[str, Any],      # free form
}
```

## Integrity

- Every published checkpoint carries a `.sha256` sidecar containing the file's
  digest.  Download scripts verify the digest before loading.
- `scripts/release/validate_release.py` refuses to publish a release where any
  advertised checkpoint has a missing or mismatched `.sha256`.
- The `environment` and `split_manifest_sha256` fields pin the exact code and
  split the checkpoint was trained with; swapping a split silently is
  therefore impossible.

## Serialisation

Checkpoints are saved with `torch.save` (pickle protocol 4).  A `.safetensors`
alternative is available for the subset of fields that is pure tensor data;
see `scripts/release/convert_to_safetensors.py` in the forthcoming release.

## Backwards compatibility

- `0.1.x` checkpoints are mutually compatible.
- Any schema-breaking change bumps the minor version and is documented in
  [`CHANGELOG.md`](../../CHANGELOG.md).
