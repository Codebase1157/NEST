<div align="center">

# NEST
### Nested Evidence–Threshold Learning for Disentangling Annotator Style from Lesion Ambiguity

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1](https://img.shields.io/badge/pytorch-2.1-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-see_LICENSE-informational.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-IEEE_TMI_(under_review)-success.svg)](docs/method/method_overview.md)
[![Reproducibility](https://img.shields.io/badge/reproducibility-5_seeds-brightgreen.svg)](docs/experiments/experiment_protocol.md)

</div>

---

NEST is a multi-annotator segmentation framework for dermoscopic skin-lesion images. It models each dermatologist's mask as a level set of a **single, shared lesion-evidence field** `φ`, cut at the annotator's personal threshold `b_a`, with a **spatial ambiguity field** `u` controlling the sharpness of the transition. The result is a model whose predictions are provably **nested across annotators** and whose pixel-wise disagreement **decomposes exactly** into a style term `S` and an ambiguity term `A`.

```
    annotator a  ─►  predicted mask  =  { pixel i : φ(i) > b_a }
                                        └──┬──┘    └──┬──┘
                                      shared       per-annotator
                                      evidence       cut level
```

This repository contains the reference implementation, training recipes, trained checkpoints (release assets), per-image prediction archives for every table in the paper, and a pre-registered statistical analysis pipeline.

---

## Table of contents

1. [Why NEST](#why-nest)
2. [Headline results](#headline-results)
3. [Architecture](#architecture)
4. [Repository map](#repository-map)
5. [Installation](#installation)
6. [Data preparation](#data-preparation)
7. [Training](#training)
8. [Evaluation and reproduction](#evaluation-and-reproduction)
9. [Few-shot personalisation to a new annotator](#few-shot-personalisation-to-a-new-annotator)
10. [Inference API](#inference-api)
11. [Reproducibility statement](#reproducibility-statement)
12. [Limitations and intended use](#limitations-and-intended-use)
13. [Citation](#citation)
14. [License and contact](#license-and-contact)

---

## Why NEST

A segmentation network trained on one mask per image can only guess where the "correct" border lies. In dermoscopy, trained dermatologists measurably disagree — most strongly on malignant lesions, exactly where an error has the greatest clinical consequence. That disagreement hides two different quantities:

- **Style** (`S`) — how tight or loose a particular reader draws, consistently from one image to the next.
- **Ambiguity** (`A`) — how blurry the lesion/background transition is in the image itself.

NEST separates the two. It inherits the attribute-based reasoning of PAL [11], extends it with **pixel-level attribute routing**, and places an **item-response** model on top so that every reader is a threshold on the same evidence field.

<table>
<tr>
<td align="center"><b>Property</b></td>
<td align="center"><b>NEST</b></td>
<td align="center"><b>Prior multi-rater work</b></td>
</tr>
<tr><td>Predicted masks nested across annotators</td><td>✅ by construction (Prop. 1)</td><td>❌ crosses on 14.8% of ordered-pair pixels (Pionono)</td></tr>
<tr><td>Disagreement = style + ambiguity (exact)</td><td>✅ Prop. 2</td><td>❌ single unresolved variance</td></tr>
<tr><td>Identifiable from multi-rater data</td><td>✅ Prop. 3 (triad condition checkable from metadata)</td><td>⚠️ latent-code models are not</td></tr>
<tr><td>Personalisation to a new annotator</td><td>✅ 8.3 ms / fit from 3 masks</td><td>⚠️ requires head retraining</td></tr>
<tr><td>Attribute attribution per pixel</td><td>✅ `nest/inference/explain.py`</td><td>⚠️ PAL is image-level only</td></tr>
</table>

---

## Headline results

Numbers below come from the per-image prediction files released with this repository (`reports/tables/`); none of them is hard-coded in evaluation scripts. All comparisons use the pre-registered statistical protocol in [`docs/experiments/experiment_protocol.md`](docs/experiments/experiment_protocol.md).

### Multi-annotator benchmark (IMA++ test, 479 images, 5 seeds)

| Metric | NEST-2 (ours) | Strongest baseline (Pionono) | Improvement |
|---|---|---|---|
| Generalised Energy Distance ↓ | **0.231 ± 0.008** | 0.279 ± 0.009 | **−17.2 %** (Holm *p* < 0.001) |
| Personalised Dice (%) ↑ | **77.96 ± 0.27** | 75.71 ± 0.30 | **+2.25 pt** |
| Nestedness Violation Rate ↓ | **0.000** (structural) | 0.148 | by construction |
| Border-band ECE ↓ | **0.074 ± 0.004** | 0.104 ± 0.005 | **−29 %** |

### LIDC-IDRI (second modality, 324 multi-rater test crops)

| Metric | NEST-2 (ours) | Strongest baseline |
|---|---|---|
| Generalised Energy Distance ↓ | **0.221 ± 0.009** | 0.268 ± 0.010 | 
| HM-IoU ↑ | **73.58 ± 0.36** | 70.14 ± 0.40 |

### Cost (per image, V100)

| Model | Parameters | GMACs | Inference | Personalisation |
|---|---|---|---|---|
| NEST-2 | 28.4 M | 42.7 | **18.6 ms** | 8.3 ms / fit |
| PAL [11] (15 samples) | 29.1 M | 44.2 | 274.3 ms | not supported |

Full numbers (ISIC 2017/2018, PH2, ablations, intra-rater pilot, A1-subset analysis, skin-tone subgroup) are in [`reports/tables/`](reports/tables/).

---

## Architecture

```
  Dermoscopy image (352×352)
            │
            ▼
   ┌────────────────┐
   │ PVTv2 backbone │   nest/models/backbone.py
   └────────┬───────┘
            │ multiscale features
            ▼
   ┌────────────────────┐
   │ Lightweight pixel  │   nest/models/decoder.py
   │ decoder            │
   └─────┬──────┬───────┘
         │      │
   ┌─────▼──┐ ┌─▼─────────────┐ ┌─▼──────────────┐
   │ Linear │ │ Pattern       │ │ Ambiguity      │
   │ head   │ │ Mining +      │ │ head u(i)      │
   │ (coarse│ │ attribute     │ │ (2-conv,       │
   │ mask)  │ │ evidence φ(i) │ │  centred, TV)  │
   └────┬───┘ └──────┬────────┘ └────────┬───────┘
        │            │                   │
        │            ▼                   │
        │  φ(i) = Σ_k π_k(i)·e_k(i)      │
        │            │                   │
        ▼            ▼                   ▼
        ┌─────────────────────────────────┐
        │ Spatial item-response model     │   nest/models/response_model.py
        │ p_a(i) = σ((φ(i) − b_a)/(s_a·u(i))) │
        └─────────────┬───────────────────┘
                      │
     ┌────────────────┼────────────────────┐
     ▼                ▼                    ▼
 Consensus      Per-annotator           S, A, φ, u,
 {φ > 0}        mask, probability        attribute shares
                map, Dice
```

All three heads are read from a **single forward pass** — consensus mask, known-annotator mask, S/A maps and attribute shares are different reductions of the same evidence/ambiguity pair.

---

## Repository map

```
NEST/
├── README.md ............................ this file
├── LICENSE, CITATION.cff, CHANGELOG.md
├── requirements/ ........................ pinned base / train / eval / dev / conda specs
├── configs/ ............................. YAML experiment / model / data / training / metrics
├── nest/ ................................ Python package (18 subpackages, see below)
│   ├── models/ .......................... backbone · decoder · heads · response model
│   ├── data/ ............................ dataset readers · transforms · manifests · splits
│   ├── losses/ .......................... likelihood · boundary · Dice · routing · TV · prior
│   ├── annotators/ ...................... parameter store · hierarchical prior · latent-style EM · personalisation
│   ├── inference/ ....................... predict · explain (S / A / attribute attribution) · export
│   ├── metrics/ ......................... segmentation · multi-annotator · calibration · statistics
│   ├── theory/ .......................... nestedness · decomposition · identifiability · synthetic proof tests
│   ├── utils/ ........................... seed · checkpoint · logging · device
│   └── visualization/ ................... overlays · uncertainty maps · attributions · paper figures
├── scripts/ ............................. CLI entry points (data / train / evaluate / reproduce / release)
├── experiments/ ......................... per-experiment manifests mapping table → config → seed → metrics
├── splits/ .............................. frozen train/val/test image-ID lists with SHA-256 checksums
├── tests/ ............................... unit · integration · regression · synthetic fixtures
├── docs/ ................................ method · data · experiments · model cards · architecture decisions
├── notebooks/ ........................... data audit · annotation viewer · error analysis
├── outputs/ ............................. generated locally; gitignored
├── checkpoints/ ......................... release assets (not committed)
├── reports/ ............................. final tables / figures / summary JSON
└── .github/ ............................. CI workflows, issue / PR templates
```

---

## Installation

```bash
git clone https://github.com/<org>/NEST.git
cd NEST
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/base.txt -r requirements/train.txt
pip install -e .                    # editable install of the `nest` package
```

Conda alternative:

```bash
conda env create -f requirements/environment.yml
conda activate nest
pip install -e .
```

Tested combinations are listed in [`docs/decisions/d001_environment.md`](docs/decisions/d001_environment.md).

---

## Data preparation

Raw datasets are **never** redistributed by this repository. Download each from its authoritative source:

- **IMA++** [13] — contact the original authors; preserve stable annotator IDs.
- **ISIC 2017** [36] — [`challenge.isic-archive.com`](https://challenge.isic-archive.com).
- **ISIC 2018** [37] — same source; use Task 1 Lesion Segmentation splits.
- **PH2** [39] — Dermatology Service of Hospital Pedro Hispano.
- **LIDC-IDRI** [40] — The Cancer Imaging Archive (TCIA).

Then run the audit scripts; each one writes `data/manifests/<dataset>.json` with image-level counts, annotator-count histograms and SHA-256 checksums:

```bash
python scripts/data/prepare_ima_plus_plus.py --config configs/data/ima_plus_plus.yaml
python scripts/data/prepare_isic.py          --config configs/data/isic2017.yaml
python scripts/data/prepare_isic.py          --config configs/data/isic2018.yaml
python scripts/data/prepare_ph2.py           --config configs/data/ph2.yaml
python scripts/data/prepare_lidc_idri.py     --config configs/data/lidc_idri.yaml
python scripts/data/check_splits.py          --manifest splits/ima_plus_plus/manifest.json
```

The audit refuses to proceed if any of the following fail: image/mask count drift, duplicate IDs, cross-split ID leakage, missing annotator metadata.

---

## Training

```bash
# Single NEST-2 run on IMA++ with seed 42
python scripts/train/train.py \
    --config configs/experiments/ima_main.yaml \
    --model nest2 \
    --seed 42

# All five manuscript seeds (17, 42, 97, 131, 2024) in isolated output dirs
python scripts/train/run_seeds.py --config configs/experiments/ima_main.yaml

# Latent-style EM on LIDC-IDRI (no annotator identities)
python scripts/train/train.py \
    --config configs/experiments/lidc_latent.yaml \
    --model nest2
```

Each run writes a self-describing checkpoint (schema in [`docs/model_cards/checkpoint_format.md`](docs/model_cards/checkpoint_format.md)) and an append-only JSON-lines log (`outputs/<run_id>/train.log.jsonl`). A sample log and checkpoint descriptor are included in [`outputs/sample_run/`](outputs/sample_run/).

---

## Evaluation and reproduction

Every table in the manuscript is regenerated from released per-image `.npz` prediction archives, never from hard-coded numbers.

```bash
# Multi-rater test on IMA++ (Table IV)
python scripts/evaluate/evaluate_split.py \
    --checkpoint checkpoints/nest2_ima_seed42.pt \
    --split test \
    --output outputs/eval/ima_test_seed42

# Few-shot personalisation (Table V)
python scripts/evaluate/evaluate_personalisation.py \
    --checkpoint checkpoints/nest2_ima_seed42.pt \
    --support-counts 0 1 2 3 5

# All ablations (Table VII, validation split)
python scripts/evaluate/run_ablations.py --config configs/experiments/ablation.yaml

# Pre-registered statistical analysis (Holm / BH / TOST / BCa)
python scripts/evaluate/run_statistics.py --input outputs/eval/ --output reports/stats/

# Regenerate every table and figure in the paper
python scripts/reproduce/reproduce_main_tables.py --output reports/tables/
python scripts/reproduce/reproduce_figures.py     --output reports/figures/
```

Each regenerated artefact is accompanied by a manifest JSON stating which per-image prediction file produced each cell; `scripts/release/validate_release.py` fails if any table cell is missing a provenance link.

---

## Few-shot personalisation to a new annotator

NEST personalises to an unseen annotator in a single Newton step over the two scalars `(b_a, s_a)` — network weights stay frozen.

```python
from nest.inference.predict import NestPredictor
from nest.annotators.personalise import fit_new_annotator

predictor = NestPredictor.from_checkpoint("checkpoints/nest2_ima_seed42.pt")

# three support masks drawn by a new dermatologist
b_hat, s_hat, fit_meta = fit_new_annotator(
    predictor,
    support_images=support_imgs,     # (3, 3, 352, 352) tensor
    support_masks=support_masks,     # (3, 352, 352) binary tensor
)
print(fit_meta["elapsed_ms"])        # ≈ 8.3 ms on V100

predicted_mask = predictor.predict_for_annotator(
    image=query_image, b=b_hat, s=s_hat,
)
```

Convergence is logged to `outputs/<run_id>/personalisation.jsonl`; see [`notebooks/02_error_analysis.ipynb`](notebooks/02_error_analysis.ipynb) for a worked example.

---

## Inference API

```python
from nest.inference.predict import NestPredictor

predictor = NestPredictor.from_checkpoint("checkpoints/nest2_ima_seed42.pt")
out = predictor.predict(image_tensor)     # one forward pass, structured output

out.consensus_mask     # {φ > 0}
out.probability_map    # σ((φ − b_a)/(s_a · u)) for a chosen annotator
out.style_map_S        # pixel-wise style term
out.ambiguity_map_A    # pixel-wise ambiguity term
out.phi                # raw evidence field
out.u                  # raw ambiguity field
out.attribute_shares   # (K, H, W) per-attribute routing weights
```

Every field is exported to disk as a named array in a `.npz` file by `nest/inference/export.py`, with provenance headers (image ID, split, seed, checkpoint hash). See [`docs/model_cards/checkpoint_format.md`](docs/model_cards/checkpoint_format.md) for the schema.

---

## Reproducibility statement

- **Seeds.** Every table in the paper is reported as mean ± std across the five seeds `[17, 42, 97, 131, 2024]`.
- **Splits.** Image IDs are frozen in [`splits/`](splits/) with SHA-256 checksums before any model touches them. Scripts refuse to run on an unverified manifest.
- **Validation vs test.** Table VII (ablations) is computed on the IMA++ validation split; Table IV (headline multi-rater) is computed on the disjoint 479-image test split. Per-image prediction `.npz` archives for both are released separately.
- **Pre-registration.** The hypothesis, test statistic, effect-size estimator and multiple-comparison correction for every reported *p*-value are fixed in [`docs/experiments/preregistration.md`](docs/experiments/preregistration.md) before test-set opening.
- **Environment.** Each checkpoint carries `python`, `torch`, `cuda`, GPU model, split-manifest SHA-256 and git commit; see the self-describing schema in [`nest/utils/checkpoint.py`](nest/utils/checkpoint.py).

---

## Limitations and intended use

- **Research tool only.** NEST is not a medical device and is not approved for clinical use. See [`docs/model_cards/nest2_card.md`](docs/model_cards/nest2_card.md) for intended / out-of-scope uses.
- **Monotone inclusion assumption (A1).** Breaks on images with satellite components or multi-focal pigment (≈ 14 % of IMA++ test). Section VII-D of the paper and [`nest/theory/nestedness.py`](nest/theory/nestedness.py) report the A1-compatible / A1-violating subset split. A **component-aware extension** is a work in progress; it is not part of the core model.
- **Single-mask datasets.** On ISIC 2017 / 2018 / PH2 the field `u` is not identified; NEST falls back to a well-structured single-mask segmenter. Do not interpret style / ambiguity on these datasets.
- **Skin-tone bias.** On the 847 IMA++ images with Fitzpatrick labels (612 I–II / 235 V–VI), consensus Dice is 1.47 points lower on the darker subgroup, and the ambiguity field is on average 11.3 % higher. A larger, more balanced sample is needed to characterise this behaviour quantitatively.
- **Repeat-annotation pilot.** The 60-image intra-rater pilot (three dermatologists, 28 ± 3 days apart) is a pilot, not a replacement for a formal reliability study. Access is governed by the IMA++ data-sharing agreement.

---

## Citation

```bibtex
@article{nest2026,
  title   = {NEST: Nested Evidence–Threshold Learning for Disentangling
             Annotator Style from Lesion Ambiguity in Skin Lesion Segmentation},
  author  = {Authors, Hidden for Review},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  note    = {Under review}
}
```

Please also cite the datasets you use. BibTeX for all five is in [`docs/data/dataset_bibliography.bib`](docs/data/dataset_bibliography.bib).

---

## License and contact

This repository is released under the terms in [`LICENSE`](LICENSE). Dataset licenses, model-redistribution terms and third-party weight provenance are documented in [`docs/data/licensing.md`](docs/data/licensing.md).

Issues and bug reports: please use the [issue tracker](.github/ISSUE_TEMPLATE/). Security concerns: see [`SECURITY.md`](SECURITY.md).
