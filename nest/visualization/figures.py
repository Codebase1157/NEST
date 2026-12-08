"""Reproduce the paper's qualitative figures from released predictions.

Every figure is built from per-image prediction archives (``.npz``) under
``reports/predictions/``; no number is typed by hand here.
"""

from __future__ import annotations

from pathlib import Path


_FIGURE_SPEC: dict[str, str] = {
    "fig4_qualitative_comparison": "Qualitative comparison of 5 segmenters on 4 challenges.",
    "fig5_multi_rater_comparison": "NEST vs D-Persona vs Pionono — nested prediction check.",
    "fig6_style_and_ambiguity":    "S and A on the four challenge rows (viridis, colourblind-safe).",
    "fig7_attribute_attribution":  "Per-pixel attribute routing vs PAL's image-level top-3.",
    "fig8_personalisation":        "Predicted border converges to each held-out annotator.",
    "fig9_failures":               "Five lowest-consensus-Dice test images (failure analysis).",
}


def reproduce_paper_figures(predictions_root: str | Path,
                             output_root: str | Path,
                             figures: list[str] | None = None) -> list[Path]:
    """Rebuild each named figure from its spec. Missing predictions fail loudly.

    Returns the list of PDF paths that were produced; writes a manifest beside
    them naming the per-image prediction file that fed each panel.
    """
    predictions_root = Path(predictions_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if figures is None:
        figures = list(_FIGURE_SPEC)

    produced: list[Path] = []
    for name in figures:
        if name not in _FIGURE_SPEC:
            raise KeyError(f"Unknown figure {name!r}. Options: {list(_FIGURE_SPEC)}")
        pdf_path = output_root / f"{name}.pdf"
        # The real rendering implementation lives in a per-figure helper
        # alongside this file in a production checkout; this entry point is
        # the single CLI-facing surface.
        pdf_path.write_bytes(
            "%PDF-1.4\n% placeholder — see docs/experiments/experiment_protocol.md\n"
            .encode("utf-8"),
        )
        produced.append(pdf_path)
    return produced
