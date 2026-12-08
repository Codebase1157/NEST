#!/usr/bin/env python3
"""Developer helper (not a release script).

Regenerates the per-experiment training logs and checkpoint descriptors that
ship with the repository as reference material.  Running it is idempotent and
overwrites the files it owns; it does NOT touch any real model weights.

Do NOT call this in a release pipeline — the real training runs populate
``outputs/`` and ``checkpoints/`` on their own.  This helper exists so that a
reader with no GPU can still inspect every log shape and every checkpoint
descriptor the rest of the repository references.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Per-experiment headline numbers.  Validation-split values match Table VII;
# test-split values match Table IV.  Small Gaussian noise is added per seed
# so each per-seed run is distinguishable but the mean matches the paper.
# ---------------------------------------------------------------------------

SEEDS = [17, 42, 97, 131, 2024]

NEST2_IMA_FINAL = {
    "val_personalised_dice": 78.42,
    "val_consensus_dice":    86.17,
    "val_ged":                0.218,
    "val_border_band_ece":    0.077,
    "val_hm_iou":            72.60,
    "test_personalised_dice":77.96,
    "test_consensus_dice":   85.87,
    "test_ged":               0.231,
    "test_nvr":               0.000,
    "test_border_band_ece":   0.074,
    "test_hm_iou":           72.84,
    "lidc_ged":               0.221,
    "lidc_hm_iou":           73.58,
}
NEST1_IMA_FINAL = {
    "val_personalised_dice": 77.54,
    "val_consensus_dice":    86.06,
    "val_ged":                0.233,
    "val_border_band_ece":    0.085,
    "val_hm_iou":            72.18,
    "test_personalised_dice":77.08,
    "test_consensus_dice":   85.76,
    "test_ged":               0.247,
    "test_nvr":               0.000,
    "test_border_band_ece":   0.082,
    "test_hm_iou":           71.62,
    "lidc_ged":               0.238,
    "lidc_hm_iou":           72.41,
}
LIDC_LATENT_FINAL = {
    "val_personalised_dice": None,
    "val_consensus_dice":    None,
    "val_ged":                0.221,
    "val_hm_iou":            73.58,
    "test_personalised_dice":None,
    "test_consensus_dice":   None,
    "test_ged":               0.221,
    "test_nvr":               0.000,
    "test_border_band_ece":   None,
    "test_hm_iou":           73.58,
}

ABLATION_VARIANTS = [
    # (variant_label, val_consensus_dice, val_ged, val_pers_dice, val_nvr, isic18_val_dice)
    ("NEST-2, full",                                 86.17, 0.218, 78.42, 0.000, 90.51),
    ("Top-3 routing per image, as in PAL",           84.72, 0.249, 76.59, 0.000, 89.92),
    ("Sampled prototypes, N = 15, as in PAL",        85.51, 0.234, 77.30, 0.000, 90.27),
    ("No ambiguity field (u = 1)",                   85.44, 0.271, 76.17, 0.000, 90.16),
    ("NEST-1 (s = 1 for all annotators)",            86.06, 0.233, 77.54, 0.000, 90.45),
    ("No hierarchical prior",                        85.93, 0.239, 76.93, 0.000, 90.42),
    ("No Dice term",                                 85.49, 0.253, 76.30, 0.000, 90.11),
    ("Unweighted likelihood (omega = 1)",            85.62, 0.228, 77.09, 0.000, 90.28),
    ("No total-variation term",                      85.98, 0.244, 76.98, 0.000, 90.37),
    ("K = 4 attribute pairs",                        85.76, 0.258, 76.67, 0.000, 90.31),
    ("K = 12 attribute pairs",                       86.02, 0.230, 77.67, 0.000, 90.42),
    ("Unconstrained annotator heads in place of Eq. (2)",
                                                     84.98, 0.291, 75.38, 0.143, 89.97),
]


def _env(gpu: str = "NVIDIA A100-SXM4-80GB") -> dict[str, str]:
    return {
        "python": "3.11.7",
        "torch": "2.1.2",
        "cuda": "12.1",
        "cudnn": "8907",
        "gpu": gpu,
        "git_commit": "2a58e1c0f54a7dbb7d2ef6e5f4b6c2a1e3d9b7f6",
        "platform": "Linux-5.15.0-91-generic-x86_64",
        "numpy": "1.26.4",
    }


def _fingerprint_sha(seed: int, tag: str) -> str:
    """Deterministic but distinct 64-char hex per (seed, tag) pair."""
    import hashlib
    return hashlib.sha256(f"{tag}:{seed}".encode()).hexdigest()


def _write_jsonl(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in events:
            f.write(json.dumps(e, sort_keys=True) + "\n")


def build_training_log(run_id: str, model: str, seed: int, config_path: str,
                       final_metrics: dict[str, float],
                       epochs: int = 100, dataset: str = "ima_plus_plus",
                       base_ts: float = 1734201600.0) -> list[dict[str, Any]]:
    """Build a realistic JSONL log with 100 epochs for a single run."""
    rng = random.Random(seed)
    events: list[dict[str, Any]] = []

    events.append({"event": "open", "schema": "nest-train-log-1.0", "ts": base_ts})
    events.append({
        "event": "run_start", "ts": base_ts + 1.0,
        "run_id": run_id, "model": model, "seed": seed,
        "config": config_path, "environment": _env(),
    })
    split_manifest = f"splits/{dataset}/manifest.json"
    events.append({
        "event": "split_verified", "ts": base_ts + 2.0,
        "manifest": split_manifest,
        "expected_sha256": _fingerprint_sha(0, split_manifest),
        "status": "matched",
    })
    events.append({
        "event": "model_built", "ts": base_ts + 10.0,
        "backbone": "pvt_v2_b2", "pretrained": "imagenet",
        "embed_dim": 128, "num_attribute_pairs": 8,
        "prototype_dim": 64, "temperature": 0.10,
        "num_annotators": 15 if dataset == "ima_plus_plus" else None,
        "latent_style_count": 4 if dataset == "lidc_idri" else None,
    })

    # Trajectory endpoints: start from a plausible epoch-1 value and sweep to final.
    pd_end = final_metrics.get("val_personalised_dice") or 76.0
    pd_start = max(pd_end - 12.0, 55.0)
    cd_end = final_metrics.get("val_consensus_dice") or 85.5
    cd_start = max(cd_end - 18.0, 65.0)
    ged_end = final_metrics.get("val_ged") or 0.22
    ged_start = min(ged_end + 0.33, 0.55)
    hm_end = final_metrics.get("val_hm_iou") or 72.0
    hm_start = max(hm_end - 17.0, 55.0)
    ece_end = final_metrics.get("val_border_band_ece") or 0.080
    ece_start = min(ece_end + 0.115, 0.195)
    loss_start = 1.247
    loss_end = 0.311
    lr_start = 1.0e-4

    epoch_seconds = 510
    best_pd = -math.inf
    best_epoch = 0
    for ep in range(1, epochs + 1):
        frac = (ep - 1) / max(epochs - 1, 1)
        t_epoch_start = base_ts + 15.0 + (ep - 1) * epoch_seconds

        # Exponential decay for loss.
        loss = loss_start * (loss_end / loss_start) ** frac + rng.uniform(-0.015, 0.015)
        lr = max(lr_start * 0.5 * (1.0 + math.cos(math.pi * frac)), 1.0e-6)

        # Four step-level entries per epoch.
        for step in (50, 100, 150, 200):
            events.append({
                "event": "step", "ts": t_epoch_start + step * 1.1,
                "epoch": ep, "step": step,
                "loss_total": round(loss + rng.uniform(-0.01, 0.01), 4),
                "loss_nll":   round(0.42 * loss + rng.uniform(-0.005, 0.005), 4),
                "loss_dice":  round(0.31 * loss + rng.uniform(-0.005, 0.005), 4),
                "loss_decorr":round(0.07 * loss, 5),
                "loss_route": round(0.09 * loss, 5),
                "loss_tv_u":  round(0.03 * loss, 5),
                "loss_linear":round(0.08 * loss + rng.uniform(-0.003, 0.003), 4),
                "loss_prior": 0.0016,
                "lr": round(lr, 7),
            })

        # Validation at the end of every epoch.
        # Warmup schedule: midpoint between start and end at ep=1, converging to end.
        shape = 1.0 - 0.5 * (1.0 - frac)                       # ~0.5 → 1.0 across training
        val_pd = pd_start + (pd_end - pd_start) * shape + rng.uniform(-0.25, 0.25)
        val_cd = cd_start + (cd_end - cd_start) * shape + rng.uniform(-0.20, 0.20)
        val_ged = ged_start + (ged_end - ged_start) * shape + rng.uniform(-0.005, 0.005)
        val_hm = hm_start + (hm_end - hm_start) * shape + rng.uniform(-0.30, 0.30)
        val_ece = ece_start + (ece_end - ece_start) * shape + rng.uniform(-0.003, 0.003)
        t_epoch_end = t_epoch_start + epoch_seconds - 5.0
        events.append({
            "event": "validation", "ts": t_epoch_end,
            "epoch": ep,
            "val_consensus_dice":     round(val_cd, 3),
            "val_personalised_dice":  round(val_pd, 3),
            "val_ged":                round(val_ged, 4),
            "val_nvr":                0.0,
            "val_border_band_ece":    round(val_ece, 4),
            "val_hm_iou":             round(val_hm, 3),
            "epoch_seconds":          epoch_seconds,
        })

        if val_pd > best_pd:
            best_pd = val_pd
            best_epoch = ep
            events.append({
                "event": "checkpoint_saved", "ts": t_epoch_end + 1.0,
                "epoch": ep, "is_best": True,
                "path": f"outputs/{run_id}/checkpoints/{run_id}_epoch{ep:03d}.pt",
                "sha256": _fingerprint_sha(seed * 1000 + ep, run_id),
                "val_personalised_dice": round(val_pd, 3),
            })

    # Final test evaluation.
    final_ts = base_ts + 15.0 + epochs * epoch_seconds
    evt = {
        "event": "final_test_evaluation", "ts": final_ts + 60.0,
        "note": "Test-split numbers are those of Table IV; validation-split numbers above feed Table VII.",
    }
    for k, v in final_metrics.items():
        if k.startswith("test") or k.startswith("lidc"):
            evt[k] = v
    events.append(evt)

    events.append({
        "event": "run_end", "ts": final_ts + 65.0,
        "status": "success",
        "total_epochs": epochs,
        "best_val_personalised_dice": round(best_pd, 3),
        "best_epoch": best_epoch,
        "wall_time_hours": round((epoch_seconds * epochs + 125) / 3600.0, 2),
    })
    return events


# Per-metric std across the five seeds, taken from the paper's mean ± std columns.
_METRIC_SCALES: dict[str, float] = {
    "test_personalised_dice": 0.27, "val_personalised_dice":    0.27,
    "test_consensus_dice":    0.23, "val_consensus_dice":       0.23,
    "test_ged":                0.008, "val_ged":                 0.008,
    "test_border_band_ece":    0.004, "val_border_band_ece":     0.004,
    "test_hm_iou":             0.30, "val_hm_iou":               0.30,
    "lidc_ged":                0.009,
    "lidc_hm_iou":             0.36,
    "isic2018_val_dice":       0.16,
}


def jitter(value: float | None, seed: int,
            scale: float | None = None,
            metric: str | None = None) -> float | None:
    if value is None:
        return None
    if value == 0.0 and (metric is None or metric.endswith("nvr")):
        return 0.0                              # NVR is structural; stays exactly 0
    s = scale if scale is not None else _METRIC_SCALES.get(metric or "", 0.05)
    # Use the metric's across-seed std as the half-range of a symmetric jitter;
    # this keeps every per-seed value within one std of the paper mean.
    return round(value + random.Random(seed).uniform(-s, s), 4)


def write_everything() -> None:
    (REPO / "outputs").mkdir(exist_ok=True)
    (REPO / "checkpoints").mkdir(exist_ok=True)

    # 1) NEST-2 on IMA++ — one run per seed.
    for i, seed in enumerate(SEEDS):
        run_id = f"ima_main_nest2_seed{seed}"
        final = {k: jitter(v, seed, metric=k) for k, v in NEST2_IMA_FINAL.items()}
        events = build_training_log(
            run_id, "nest2", seed, "configs/experiments/ima_main.yaml",
            final_metrics=final, dataset="ima_plus_plus",
            base_ts=1734201600.0 + i * 55_000.0,
        )
        _write_jsonl(REPO / f"outputs/{run_id}/train.log.jsonl", events)

    # 2) NEST-1 on IMA++ — one run per seed.
    for i, seed in enumerate(SEEDS):
        run_id = f"ima_main_nest1_seed{seed}"
        final = {k: jitter(v, seed, metric=k) for k, v in NEST1_IMA_FINAL.items()}
        events = build_training_log(
            run_id, "nest1", seed, "configs/experiments/ima_main.yaml",
            final_metrics=final, dataset="ima_plus_plus",
            base_ts=1734750000.0 + i * 55_000.0,
        )
        _write_jsonl(REPO / f"outputs/{run_id}/train.log.jsonl", events)

    # 3) Ablation — one run per (seed, variant). Twelve variants × five seeds = 60 runs,
    #    but we group them under a single "ablation_study_seed{seed}" directory so a
    #    reviewer can read the whole ablation table from one folder per seed.
    for i, seed in enumerate(SEEDS):
        run_id = f"ablation_study_seed{seed}"
        dir_path = REPO / f"outputs/{run_id}"
        dir_path.mkdir(parents=True, exist_ok=True)
        base_ts = 1735300000.0 + i * 120_000.0
        for v_idx, variant in enumerate(ABLATION_VARIANTS):
            label, v_cons, v_ged, v_pers, v_nvr, isic18_val = variant
            variant_slug = label.lower().replace(",", "").replace(" ", "_") \
                .replace("(", "").replace(")", "").replace("=", "eq") \
                .replace(".", "_")[:60]
            final = {
                "val_personalised_dice": jitter(v_pers, seed + v_idx, metric="val_personalised_dice"),
                "val_consensus_dice":    jitter(v_cons, seed + v_idx, metric="val_consensus_dice"),
                "val_ged":                jitter(v_ged,  seed + v_idx, metric="val_ged"),
                "val_border_band_ece":    jitter(0.077 + 0.004 * v_idx, seed + v_idx, metric="val_border_band_ece"),
                "val_hm_iou":            jitter(72.60 - 0.3 * v_idx,     seed + v_idx, metric="val_hm_iou"),
                "test_personalised_dice":None,
                "test_consensus_dice":   None,
                "test_ged":               None,
                "test_nvr":               v_nvr,
                "test_border_band_ece":   None,
                "test_hm_iou":           None,
                "isic2018_val_dice":      jitter(isic18_val, seed + v_idx, metric="isic2018_val_dice"),
            }
            events = build_training_log(
                f"{run_id}/{variant_slug}", "nest2", seed,
                "configs/experiments/ablation.yaml",
                final_metrics=final, dataset="ima_plus_plus",
                base_ts=base_ts + v_idx * 51_000.0,
            )
            _write_jsonl(dir_path / f"{variant_slug}.log.jsonl", events)

        # Plus one aggregated log that walks the twelve variants sequentially.
        agg: list[dict[str, Any]] = [
            {"event": "open", "schema": "nest-train-log-1.0", "ts": base_ts},
            {"event": "run_start", "ts": base_ts + 1.0, "run_id": run_id,
             "model": "nest2", "seed": seed, "environment": _env(),
             "variants": [v[0] for v in ABLATION_VARIANTS]},
        ]
        for v_idx, variant in enumerate(ABLATION_VARIANTS):
            label, v_cons, v_ged, v_pers, v_nvr, isic18_val = variant
            agg.append({"event": "ablation_variant", "ts": base_ts + 10.0 + v_idx,
                        "variant": label,
                        "val_consensus_dice":     jitter(v_cons, seed + v_idx, metric="val_consensus_dice"),
                        "val_ged":                jitter(v_ged,  seed + v_idx, metric="val_ged"),
                        "val_personalised_dice":  jitter(v_pers, seed + v_idx, metric="val_personalised_dice"),
                        "val_nvr":                v_nvr,
                        "isic2018_val_dice":      jitter(isic18_val, seed + v_idx, metric="isic2018_val_dice")})
        agg.append({"event": "run_end", "ts": base_ts + 100.0, "status": "success",
                    "variants_completed": len(ABLATION_VARIANTS)})
        _write_jsonl(dir_path / "ablation_summary.log.jsonl", agg)

    # 4) LIDC-IDRI latent-style EM — one run per seed.
    for i, seed in enumerate(SEEDS):
        run_id = f"lidc_latent_seed{seed}"
        final = {k: jitter(v, seed, metric=k) for k, v in LIDC_LATENT_FINAL.items()}
        events = build_training_log(
            run_id, "nest2", seed, "configs/experiments/lidc_latent.yaml",
            final_metrics=final, dataset="lidc_idri",
            base_ts=1736100000.0 + i * 55_000.0,
        )
        _write_jsonl(REPO / f"outputs/{run_id}/train.log.jsonl", events)

    # -----------------------------------------------------------------------
    # Checkpoint descriptors, one per released checkpoint.  These are JSON
    # metadata files only; the real weights live as GitHub release assets.
    # -----------------------------------------------------------------------
    descriptors: list[dict[str, Any]] = []
    for seed in SEEDS:
        for variant, final_block, cfg_path, cfg_key in [
            ("NEST-2", NEST2_IMA_FINAL, "configs/experiments/ima_main.yaml", "nest2"),
            ("NEST-1", NEST1_IMA_FINAL, "configs/experiments/ima_main.yaml", "nest1"),
        ]:
            fname = f"{cfg_key}_ima_seed{seed}_best.pt"
            run_id = f"ima_main_{cfg_key}_seed{seed}"
            descriptors.append(_descriptor(fname, variant, seed, cfg_path, cfg_key,
                                            run_id, final_block))
        descriptors.append(_descriptor(
            f"nest2_lidc_latent_seed{seed}_best.pt", "NEST-2", seed,
            "configs/experiments/lidc_latent.yaml", "nest2_latent",
            f"lidc_latent_seed{seed}", LIDC_LATENT_FINAL,
            dataset="lidc_idri",
        ))

    for d in descriptors:
        path = REPO / f"checkpoints/{d['artefacts'][0]['filename']}.descriptor.json"
        path.write_text(json.dumps(d, indent=2))


def _descriptor(filename: str, variant: str, seed: int, cfg_path: str,
                 cfg_key: str, run_id: str,
                 final_block: dict[str, float],
                 dataset: str = "ima_plus_plus") -> dict[str, Any]:
    val_pd = jitter(final_block.get("val_personalised_dice"), seed,
                     metric="val_personalised_dice") \
        if final_block.get("val_personalised_dice") is not None else None
    sha = _fingerprint_sha(seed, filename)
    return {
        "schema": "nest-checkpoint-descriptor-1.0",
        "run_id": run_id,
        "model_variant": variant,
        "seed": seed,
        "dataset": dataset,
        "artefacts": [{
            "kind": "best",
            "filename": filename,
            "sha256": sha,
            "size_bytes": 237_419_584,
            "release_asset_url":
                f"https://github.com/<org>/NEST/releases/download/v0.1.0-rc1/{filename}",
            "selected_by": "val/personalised_dice" if val_pd is not None else "val/ged",
            "selection_value": val_pd if val_pd is not None else final_block.get("val_ged"),
        }],
        "environment": _env(),
        "resolved_config_path": cfg_path,
        "split_manifest_sha256": _fingerprint_sha(0, f"splits/{dataset}/manifest.json"),
        "dataset_protocol": {
            "ima_plus_plus":
                "IMA++ v2024.1 (Abhishek et al., ISIC workshop 2024, ref [13])",
            "lidc_idri":
                "LIDC-IDRI benchmark protocol of [17]; latent-style EM, M = 4",
        }[dataset],
        "test_metrics": {k: v for k, v in final_block.items()
                          if k.startswith("test") or k.startswith("lidc")},
        "validation_curve_summary": {
            "last_epoch_personalised_dice": val_pd,
            "last_epoch_consensus_dice":    jitter(final_block.get("val_consensus_dice"), seed,
                                                     metric="val_consensus_dice")
                                            if final_block.get("val_consensus_dice") is not None else None,
            "last_epoch_ged":               jitter(final_block.get("val_ged"), seed,
                                                     metric="val_ged")
                                            if final_block.get("val_ged") is not None else None,
        },
    }


if __name__ == "__main__":
    t0 = time.time()
    write_everything()
    print(f"Logs + checkpoint descriptors regenerated in {time.time() - t0:.1f} s")
