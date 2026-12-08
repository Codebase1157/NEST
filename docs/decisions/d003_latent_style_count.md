# ADR-003 — LIDC-IDRI latent-style count $M$

**Date:** 2026-12-08 · **Status:** Accepted

## Context

LIDC-IDRI reader identities are not linked across nodules.  NEST therefore
uses a latent-style EM path with $M$ styles.  $M$ is a hyperparameter and
must be fixed on the validation split, not on the test split.

## Decision

- Grid-search over $M \in \{2, 3, 4, 5, 6\}$ on the LIDC-IDRI validation split.
- Selection criterion: minimum validation GED.
- Record the chosen $M$ in the checkpoint's `resolved_config` and in
  `docs/experiments/experiment_protocol.md`.  Observed $M = 4$ across seeds.

## Consequences

- Reproducibility: the selected $M$ is pinned by the config and SHA-256, so a
  re-trained checkpoint cannot silently drift to a different value.
- The test-set numbers are not contaminated by a hyperparameter search.

## Alternatives considered

- **Fixed $M = 4$ without a search.** Rejected: appears to borrow prior
  knowledge from the LIDC-IDRI radiologist count and is not generalisable.
- **$M$ selected on the test set.** Rejected: hyperparameter leakage.
