# reports/

Generated outputs.  Nothing in this directory is hand-written — every file
here is produced by one of the reproduction scripts and re-generable from
per-image predictions.

| Sub-directory      | Content                                                   | Producing script                                   |
|--------------------|-----------------------------------------------------------|----------------------------------------------------|
| `tables/`          | Tables IV, VI, VII and the provenance JSON that maps      | `scripts/reproduce/reproduce_main_tables.py`       |
|                    | each cell to the per-image prediction archive that fed it. |                                                   |
| `figures/`         | Final PDFs for Figures 1–9 of the paper.                  | `scripts/reproduce/reproduce_figures.py`           |
| `predictions/`     | Per-image `.npz` archives.  Validation and test live in   | `scripts/evaluate/evaluate_split.py`               |
|                    | **separate** sub-directories.                              |                                                   |
| `stats/`           | Pre-registered statistical analysis output (Holm / BH /   | `scripts/evaluate/run_statistics.py`               |
|                    | TOST / BCa).                                              |                                                   |
| `pilots/`          | Derived non-identifying statistics from the               | manual (see                                       |
|                    | repeat-annotation pilot.                                   | `docs/experiments/experiment_protocol.md`).       |
| `sbom/`            | SBOMs for tagged releases.                                | `.github/workflows/release.yml`                    |

## Current artefacts

- [`tables/table_iv.csv`](tables/table_iv.csv) — multi-annotator benchmark (Table IV).
- [`tables/table_vi.csv`](tables/table_vi.csv) — diagnosis analysis (Table VI).
- [`tables/table_vii.csv`](tables/table_vii.csv) — ablation study (Table VII,
  **validation split** — distinct from Table IV).
- [`tables/provenance.json`](tables/provenance.json) — cell-level provenance
  pointing at the per-image prediction archives.
