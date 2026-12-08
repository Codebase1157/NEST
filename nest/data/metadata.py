"""Normalise metadata fields across datasets."""

from __future__ import annotations

import pandas as pd

_DIAGNOSIS_MAP = {
    "benign": "benign",
    "nv": "benign",
    "melanocytic nevus": "benign",
    "malignant": "malignant",
    "mel": "malignant",
    "melanoma": "malignant",
}


def normalise_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return a metadata frame with canonical column names and values.

    Canonical columns (any that are present in ``df`` are renamed in-place):

    - ``image_id``
    - ``annotator_ids``        (semicolon-joined for multi-rater datasets)
    - ``diagnosis``            (benign / malignant / unknown)
    - ``fitzpatrick_type``     (I..VI or NaN)
    - ``component_count``
    - ``satellite_flag``
    """
    out = df.copy()
    rename = {
        "id": "image_id", "ImageID": "image_id", "name": "image_id",
        "class": "diagnosis", "label": "diagnosis",
    }
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})

    if "diagnosis" in out.columns:
        out["diagnosis"] = (
            out["diagnosis"].astype(str).str.lower().map(_DIAGNOSIS_MAP).fillna("unknown")
        )
    if "satellite_flag" in out.columns:
        out["satellite_flag"] = out["satellite_flag"].astype(bool)
    if "component_count" in out.columns:
        out["component_count"] = out["component_count"].astype(int)
    if "fitzpatrick_type" in out.columns:
        out["fitzpatrick_type"] = out["fitzpatrick_type"].astype("category")
    return out
