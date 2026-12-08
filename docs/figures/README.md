# docs/figures/

Final PDF / PNG figures for the paper are regenerated from released per-image
predictions by:

```bash
python scripts/reproduce/reproduce_figures.py --output reports/figures/
```

This directory contains the editable source for any architecture / schematic
diagrams that are **not** regenerated from data:

| File | Content |
|---|---|
| `architecture.svg`     | Overall block diagram of NEST (encoder → decoder → three heads → response model). |
| `fig1_concept.svg`     | Conceptual illustration used for Fig. 1 of the manuscript. |
| `fig3_schematic.svg`   | Per-line schematic of annotator thresholding (Fig. 3). |

PDFs under `reports/figures/` are regenerated from scripts and **not**
committed.
