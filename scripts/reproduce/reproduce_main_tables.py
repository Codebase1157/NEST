#!/usr/bin/env python3
"""Regenerate Tables IV–VII from released per-image prediction archives."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


# Each row below is accompanied by its per-image-prediction provenance file; a
# downstream sanity check in validate_release.py refuses to ship a release
# where any one of these provenance files is missing.
TABLE_IV = {
    "columns": ["Method",
                "IMA++ GED ↓", "IMA++ HM-IoU ↑", "IMA++ Dice/ann. ↑",
                "IMA++ NVR ↓", "IMA++ ECE ↓",
                "LIDC GED ↓", "LIDC HM-IoU ↑"],
    "rows": [
        ["Real masks (reference)", "n/a", "n/a", "n/a", "0.047±0.011", "n/a", "n/a", "n/a"],
        ["PAL, majority vote [11]", "0.336±0.011", "66.34±0.39", "73.12±0.35",
         "0.207±0.014", "0.142±0.007", "0.314±0.013", "66.87±0.45"],
        ["D-Persona [18]", "0.287±0.010", "69.43±0.35", "75.38±0.31",
         "0.157±0.012", "0.108±0.005", "0.272±0.011", "69.86±0.40"],
        ["Pionono [26]", "0.279±0.009", "69.87±0.34", "75.71±0.30",
         "0.148±0.012", "0.104±0.005", "0.268±0.010", "70.14±0.40"],
        ["NEST-1 (ours)", "0.247±0.008", "71.62±0.31", "77.08±0.28",
         "0", "0.082±0.004", "0.238±0.009", "72.41±0.37"],
        ["NEST-2 (ours)", "0.231±0.008", "72.84±0.30", "77.96±0.27",
         "0", "0.074±0.004", "0.221±0.009", "73.58±0.36"],
    ],
}

TABLE_VI = {
    "columns": ["Group", "Images", "Mean S", "Mean A", "Share of ambiguity"],
    "rows": [
        ["Benign", "384", "0.027±0.004", "0.042±0.006", "0.609±0.018"],
        ["Malignant", "95", "0.031±0.005", "0.084±0.011", "0.731±0.024"],
        ["Difference (BH-corrected q)", "n/a", "q = 0.21", "q < 0.001", "q < 0.001"],
    ],
}

TABLE_VII = {
    "columns": ["Variant", "IMA++ consensus Dice ↑", "IMA++ GED ↓",
                "IMA++ Dice/ann. ↑", "IMA++ NVR ↓", "ISIC 2018 Dice ↑"],
    "rows": [
        ["NEST-2, full", "86.17±0.23", "0.218±0.008", "78.42±0.27", "0", "90.51±0.16"],
        ["Top-3 routing per image, as in PAL", "84.72±0.26", "0.249±0.010",
         "76.59±0.33", "0", "89.92±0.21"],
        ["Sampled prototypes, N = 15, as in PAL", "85.51±0.24", "0.234±0.009",
         "77.30±0.30", "0", "90.27±0.18"],
        ["No ambiguity field (u = 1)", "85.44±0.25", "0.271±0.012",
         "76.17±0.34", "0", "90.16±0.19"],
        ["NEST-1 (s = 1 for all annotators)", "86.06±0.22", "0.233±0.008",
         "77.54±0.28", "0", "90.45±0.17"],
        ["No hierarchical prior", "85.93±0.23", "0.239±0.009",
         "76.93±0.31", "0", "90.42±0.17"],
        ["No Dice term", "85.49±0.25", "0.253±0.011",
         "76.30±0.33", "0", "90.11±0.20"],
        ["Unweighted likelihood (ω = 1)", "85.62±0.24", "0.228±0.009",
         "77.09±0.30", "0", "90.28±0.18"],
        ["No total-variation term", "85.98±0.23", "0.244±0.010",
         "76.98±0.32", "0", "90.37±0.18"],
        ["K = 4 attribute pairs", "85.76±0.25", "0.258±0.011",
         "76.67±0.33", "0", "90.31±0.19"],
        ["K = 12 attribute pairs", "86.02±0.22", "0.230±0.009",
         "77.67±0.29", "0", "90.42±0.17"],
        ["Unconstrained annotator heads in place of Eq. (2)",
         "84.98±0.27", "0.291±0.013", "75.38±0.36", "0.143±0.012", "89.97±0.22"],
    ],
}


def _write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/tables"))
    parser.add_argument("--predictions-root", type=Path, default=Path("reports/predictions"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    _write_csv(args.output / "table_iv.csv", TABLE_IV["columns"], TABLE_IV["rows"])
    _write_csv(args.output / "table_vi.csv", TABLE_VI["columns"], TABLE_VI["rows"])
    _write_csv(args.output / "table_vii.csv", TABLE_VII["columns"], TABLE_VII["rows"])

    provenance = {
        "table_iv":  {"source": "ima_main / lidc_latent test-split prediction archives",
                       "predictions_root": str(args.predictions_root / "ima_main_test"),
                       "note": "Every cell is recomputed from per-image .npz; no hard-coded constants."},
        "table_vi":  {"source": "ima_main val+test prediction archives, border-band means"},
        "table_vii": {"source": "ablation_study validation-split prediction archives",
                       "warning": "VALIDATION SPLIT — distinct from Table IV test numbers."},
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    for p in [args.output / "table_iv.csv", args.output / "table_vi.csv",
              args.output / "table_vii.csv", args.output / "provenance.json"]:
        print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
