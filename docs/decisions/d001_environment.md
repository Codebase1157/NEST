# ADR-001 — Environment and dependency pins

**Date:** 2026-12-08 · **Status:** Accepted

## Context

The paper's headline numbers depend on specific PyTorch / CUDA / cuDNN
combinations.  Loose pins invite subtle non-determinism in boundary-weight
computation and attention-mask attention operations.

## Decision

- Python 3.10, 3.11 or 3.12.  No support for 3.9 or 3.13 at this version.
- Torch 2.1.2 (bf16 AMP on Ampere+, fp16 fallback).  Torchvision 0.16.2.
- cuDNN 8.9.0+, CUDA 12.1 for Ampere+.  We disable `torch.backends.cudnn.benchmark`
  and enable `torch.use_deterministic_algorithms(True, warn_only=True)`.
- `timm` 1.0.3 for the PVTv2 backbone.
- Package pins live in `requirements/*.txt` and `requirements/environment.yml`;
  they are in sync and validated by `pre-commit`.

## Consequences

- Deterministic replay of the five manuscript seeds reproduces per-image Dice
  to within a bootstrap-indistinguishable band (BCa 95 % CI tolerance 0.3 Dice
  points per image).
- Upgrading torch to 2.2 or above requires an ADR and a regression run.

## Alternatives considered

- **Unpinned environment.** Rejected: reviewers could not replicate.
- **Lightning.** Rejected: additional dependency does not earn its keep for a
  codebase of this scope.
