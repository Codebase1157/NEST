# ADR-002 — Backbone choice

**Date:** 2026-12-08 · **Status:** Accepted

## Context

PAL [11] uses PVTv2 as its backbone.  NEST inherits PAL's attribute module
and the manuscript argues that differences between NEST and PAL must come
from the **formulation**, not the backbone.  To hold that argument, NEST
uses the same backbone as PAL unless the paper explicitly says otherwise.

## Decision

- Default backbone: PVTv2-B2 with ImageNet pretrained weights (same variant
  and weight SHA-256 as PAL).  Record the SHA-256 in the config so loading
  silently swapping weights is impossible.
- When the paper's limitations section discusses replacement by a dermatology
  foundation model such as PanDerm [10], this is a **future-work** direction,
  not a core-model change, and is not part of v0.1.

## Consequences

- Head-to-head comparisons against PAL control for backbone.
- Backbone swaps are isolated to `configs/model/*.yaml`, not scattered in code.

## Alternatives considered

- **Swin.** Rejected for v0.1: comparison against PAL is the primary ablation.
- **ConvNeXt.** Rejected for v0.1: same reason.
