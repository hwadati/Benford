#!/usr/bin/env python3
"""
clean_and_benford_curie_neel.py

Clean an AI-extracted Curie/Néel transition-temperature dataset and perform
Benford first-digit analysis for deduplicated Curie and Néel temperatures.

Input:
    curie_neel_database_processed.csv

Outputs:
    cleaned_magnetic_transition_dataset.csv
    deduplicated_magnetic_dataset.csv
    benford_curie_neel_deduplicated.csv
    benford_curie_neel_deduplicated.png

Example:
    python clean_and_benford_curie_neel.py curie_neel_database_processed.csv --outdir results
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BENFORD = np.array([np.log10(1 + 1 / d) for d in range(1, 10)])
DIGITS = np.arange(1, 10)


def first_digit_distribution(values: Iterable[float]) -> np.ndarray:
    """Return first-significant-digit probabilities for digits 1–9."""
    digits = []

    for value in values:
        try:
            value = abs(float(value))
        except (TypeError, ValueError):
            continue

        if value <= 0 or not np.isfinite(value):
            continue

        text = f"{value:.15g}".replace(".", "").lstrip("0")
        if not text:
            continue

        digit = text[0]
        if digit in "123456789":
            digits.append(int(digit))

    counts = np.array([digits.count(d) for d in DIGITS], dtype=float)

    if counts.sum() == 0:
        return np.zeros(9)

    return counts / counts.sum()


def normalize_material_name(name: str) -> str | None:
    """
    Produce a simple normalized material key.

    This is intentionally conservative and transparent:
    - lower case
    - remove whitespace
    - normalize minus signs
    - use only the first comma/semicolon-separated name
    """
    if pd.isna(name):
        return None

    s = str(name).strip().lower()
    if not s:
        return None

    s = re.sub(r"[,;].*", "", s)
    s = s.replace("−", "-")
    s = re.sub(r"\s+", "", s)

    return s or None


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply transparent filters:
    1. Kelvin-only raw units.
    2. Numeric raw values.
    3. 0 < T < 2000 K.
    4. Strict Curie/Néel specifier.
    5. Exclude obvious nonmagnetic contexts.
    """
    required = {"raw_units", "raw_value", "specifier", "sentence", "names"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["T_K"] = pd.to_numeric(df["raw_value"], errors="coerce")

    mask_kelvin = df["raw_units"].astype(str).str.fullmatch(
        r"\s*K\s*", case=False, na=False
    )

    mask_range = (df["T_K"] > 0) & (df["T_K"] < 2000)

    spec = df["specifier"].astype(str)
    mask_spec = spec.str.contains(
        r"Curie temperature|Néel temperature|Neel temperature",
        case=False,
        na=False,
        regex=True,
    )

    # Conservative exclusions for obvious nonmagnetic transitions.
    # This does not guarantee a perfectly pure magnetic dataset.
    sentence = df["sentence"].astype(str)
    exclude_keywords = [
        "superconduct",
        "ferroelectric",
        "dielectric",
        "polarization",
        "piezoelectric",
        "electrocaloric",
        "paraelectric",
    ]
    mask_exclude = ~sentence.str.contains(
        "|".join(exclude_keywords), case=False, na=False, regex=True
    )

    cleaned = df[mask_kelvin & mask_range & mask_spec & mask_exclude].copy()
    cleaned = cleaned.sort_values("T_K", ascending=False)

    return cleaned


def deduplicate_dataset(cleaned: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate by normalized material name and transition class.

    For each material/class group, the representative temperature is the median
    of all retained records. This reduces the influence of repeatedly reported
    compounds such as BiFeO3 and elemental transition metals.
    """
    df = cleaned.copy()

    df["transition_class"] = np.where(
        df["specifier"].astype(str).str.contains("Néel|Neel", case=False, na=False),
        "Neel",
        "Curie",
    )

    df["normalized_name"] = df["names"].apply(normalize_material_name)
    df = df.dropna(subset=["normalized_name", "T_K"])

    rows = []
    for (name, transition_class), group in df.groupby(["normalized_name", "transition_class"]):
        representative = group.iloc[0]
        rows.append(
            {
                "normalized_name": name,
                "representative_name": representative["names"],
                "transition_class": transition_class,
                "median_T_K": group["T_K"].median(),
                "mean_T_K": group["T_K"].mean(),
                "n_records": len(group),
                "example_specifier": representative["specifier"],
                "example_sentence": representative["sentence"],
                "example_doi": representative["doi"] if "doi" in group.columns else "",
            }
        )

    dedup = pd.DataFrame(rows)
    dedup = dedup.sort_values("median_T_K", ascending=False)

    return dedup


def benford_analysis(dedup: pd.DataFrame) -> pd.DataFrame:
    """Compute Benford first-digit probabilities for Curie and Néel subsets."""
    curie = dedup[dedup["transition_class"] == "Curie"]
    neel = dedup[dedup["transition_class"] == "Neel"]

    curie_dist = first_digit_distribution(curie["median_T_K"])
    neel_dist = first_digit_distribution(neel["median_T_K"])

    result = pd.DataFrame(
        {
            "digit": DIGITS,
            "Benford": BENFORD,
            "Curie_deduplicated": curie_dist,
            "Neel_deduplicated": neel_dist,
            "Curie_minus_Benford": curie_dist - BENFORD,
            "Neel_minus_Benford": neel_dist - BENFORD,
        }
    )

    return result


def plot_benford(result: pd.DataFrame, outpath: Path) -> None:
    """Generate a two-panel Curie/Néel Benford figure."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    panels = [
        ("Curie temperatures", "Curie_deduplicated"),
        ("Néel temperatures", "Neel_deduplicated"),
    ]

    for ax, (title, column) in zip(axes, panels):
        ax.plot(result["digit"], result["Benford"], label="Benford", linewidth=2)
        ax.scatter(result["digit"], result[column], s=70, label="Dataset")
        ax.set_title(title)
        ax.set_xlabel("Leading digit")
        ax.set_xticks(DIGITS)
        ax.set_ylim(0, 0.34)
        ax.legend(frameon=False)

    axes[0].set_ylabel("Probability")

    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def make_summary(raw: pd.DataFrame, cleaned: pd.DataFrame, dedup: pd.DataFrame) -> pd.DataFrame:
    """Return a simple record-count summary table."""
    raw_T = pd.to_numeric(raw["raw_value"], errors="coerce")

    kelvin_only = raw["raw_units"].astype(str).str.fullmatch(
        r"\s*K\s*", case=False, na=False
    )

    plausible = kelvin_only & (raw_T > 0) & (raw_T < 2000)

    strict_spec = raw["specifier"].astype(str).str.contains(
        r"Curie temperature|Néel temperature|Neel temperature",
        case=False,
        na=False,
        regex=True,
    )

    return pd.DataFrame(
        {
            "step": [
                "raw records",
                "Kelvin-only records",
                "Kelvin-only and 0<T<2000 K",
                "strict Curie/Néel specifier",
                "after nonmagnetic keyword exclusion",
                "deduplicated material/class entries",
                "deduplicated Curie entries",
                "deduplicated Néel entries",
            ],
            "n": [
                len(raw),
                int(kelvin_only.sum()),
                int(plausible.sum()),
                int((plausible & strict_spec).sum()),
                len(cleaned),
                len(dedup),
                int((dedup["transition_class"] == "Curie").sum()),
                int((dedup["transition_class"] == "Neel").sum()),
            ],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path, help="Input processed Curie/Néel CSV")
    parser.add_argument("--outdir", type=Path, default=Path("results"), help="Output directory")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.input_csv)

    cleaned = clean_dataset(raw)
    dedup = deduplicate_dataset(cleaned)
    result = benford_analysis(dedup)
    summary = make_summary(raw, cleaned, dedup)

    cleaned_path = args.outdir / "cleaned_magnetic_transition_dataset.csv"
    dedup_path = args.outdir / "deduplicated_magnetic_dataset.csv"
    result_path = args.outdir / "benford_curie_neel_deduplicated.csv"
    summary_path = args.outdir / "cleaning_summary.csv"
    figure_path = args.outdir / "benford_curie_neel_deduplicated.png"

    cleaned.to_csv(cleaned_path, index=False)
    dedup.to_csv(dedup_path, index=False)
    result.to_csv(result_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_benford(result, figure_path)

    print("\nCleaning summary")
    print(summary.to_string(index=False))

    print("\nBenford first-digit probabilities")
    print(result.to_string(index=False))

    print("\nOutput files")
    for path in [cleaned_path, dedup_path, result_path, summary_path, figure_path]:
        print(path)


if __name__ == "__main__":
    main()
