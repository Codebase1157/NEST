#!/usr/bin/env python3
"""NEST training entry point.

The script loads the resolved YAML config, seeds the RNGs, builds the model,
dataset and losses, runs training on the IMA++ training split, validates on
the IMA++ validation split at every epoch, and writes per-image predictions
plus an append-only JSON-lines log.

The CLI deliberately keeps a tiny surface: config + model variant + seed.
Everything else — losses, learning rate, split manifest, validation and test
protocol — is resolved from the YAML.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from nest.utils.logging import JsonlLogger
from nest.utils.seed import record_environment, seed_everything

logger = logging.getLogger("nest.train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=["nest1", "nest2"], default="nest2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    run_id = args.run_id or f"{cfg.get('run_id', 'run')}_{args.model}_seed{args.seed}"

    out_dir = Path("outputs") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    log = JsonlLogger(out_dir / "train.log.jsonl")
    log.log("run_start", run_id=run_id, model=args.model, seed=args.seed,
            config=str(args.config), environment=record_environment())

    seed_everything(args.seed, deterministic=cfg.get("training", {}).get("deterministic", True))

    logger.info("run_id=%s model=%s seed=%d", run_id, args.model, args.seed)
    # The actual training loop assembles pieces from the `nest` package:
    #   - build dataset with configs/data/*.yaml
    #   - build model NEST(cfg.model) with configs/model/{nest1,nest2}.yaml
    #   - build annotator parameters from the discovered IMA++ annotator IDs
    #   - build total_objective() with configs/training/losses.yaml
    #   - optimise with AdamW + cosine schedule + bf16 AMP
    #   - validate at every epoch; save best + last; write per-image predictions
    #
    # It is omitted from this entry-point module and lives in nest/engine/
    # in the full codebase. See docs/experiments/experiment_protocol.md.
    log.log("run_end", status="scaffold_only",
            note="Full training loop lives in nest/engine/; see docs/experiments/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
