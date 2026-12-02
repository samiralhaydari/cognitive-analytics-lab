#!/usr/bin/env python3
"""Generate a reproducible synthetic dataset for the PCA/LDA teaching lab.

This generator uses country-level reference values transcribed from the NIQ
column in the 2019 Lynn-Becker v1.3.3 table. All person-level records,
individual IQ scores, cognitive-domain scores, and demo labels are synthetic.
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED = 20261202
N_PER_NATIONALITY = 200

# NIQ column values from the 2019 table (QNW+SAS+GEO), not individual data.
# Country names and values are kept as displayed in the cited table.
REFERENCE = [
    ("Afghanistan", 82.1),
    ("Albania", 81.7),
    ("Argentina", 87.5),
    ("Australia", 99.3),
    ("Austria", 98.6),
    ("Bangladesh", 74.4),
    ("Belgium", 97.6),
    ("Brazil", 83.4),
    ("Canada", 99.4),
    ("Chile", 87.9),
    ("China", 103.9),
    ("Colombia", 83.0),
    ("Czechia", 94.9),
    ("Denmark", 97.9),
    ("Egypt", 76.3),
    ("Finland", 100.5),
    ("France", 96.9),
    ("Germany", 100.4),
    ("Ghana", 61.0),
    ("Greece", 90.7),
    ("India", 76.2),
    ("Indonesia", 78.8),
    ("Iran", 80.0),
    ("Iraq", 89.4),
    ("Ireland", 95.2),
    ("Italy", 94.2),
    ("Japan", 106.4),
    ("Kenya", 75.2),
    ("Malaysia", 87.6),
    ("Mexico", 87.7),
    ("Netherlands", 100.8),
    ("New Zealand", 98.9),
    ("Nigeria", 67.8),
    ("Pakistan", 80.1),
    ("Philippines", 81.6),
    ("Poland", 96.4),
    ("Portugal", 92.8),
    ("Russia", 96.4),
    ("Saudi Arabia", 76.5),
    ("Singapore", 106.2),
    ("South Africa", 69.8),
    ("South Korea", 102.5),
    ("Spain", 93.9),
    ("Sweden", 97.0),
    ("Thailand", 89.1),
    ("Turkey", 87.0),
    ("United Kingdom", 99.2),
    ("United States", 97.5),
    ("Vietnam", 89.5),
    ("Zimbabwe", 74.0),
]

FEATURES = [
    "iq_score",
    "verbal_reasoning",
    "quantitative_reasoning",
    "visuospatial_reasoning",
    "working_memory",
    "processing_speed",
    "attention_control",
    "executive_function",
    "inductive_reasoning",
    "cognitive_flexibility",
]

LOADINGS = {
    "verbal_reasoning": 0.78,
    "quantitative_reasoning": 0.80,
    "visuospatial_reasoning": 0.72,
    "working_memory": 0.76,
    "processing_speed": 0.66,
    "attention_control": 0.64,
    "executive_function": 0.73,
    "inductive_reasoning": 0.79,
    "cognitive_flexibility": 0.62,
}

# Small, deliberately simulated class-profile effects to give LDA a learnable
# target. They are not clinical effects or diagnostic labels.
CLASS_EFFECTS = {
    "Group A": {},
    "Group B": {
        "working_memory": 0.55,
        "attention_control": 0.45,
        "cognitive_flexibility": 0.35,
        "processing_speed": -0.20,
    },
}


def make_reference_csv() -> None:
    path = DATA_DIR / "national_iq_reference_2019.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "nationality",
            "reference_iq_mean_lynn_becker_2019",
            "source_column",
            "source_version",
            "source_url",
        ])
        for country, mean in REFERENCE:
            writer.writerow([
                country,
                f"{mean:.1f}",
                "NIQ (QNW+SAS+GEO)",
                "Lynn & Becker / NIQ v1.3.3 (2019)",
                "https://akarlin.com/iq-2019/",
            ])


def generate_rows() -> list[dict[str, object]]:
    rng = random.Random(SEED)
    rows: list[dict[str, object]] = []
    row_number = 1

    for country, reference_mean in REFERENCE:
        labels = ["Group A"] * (N_PER_NATIONALITY // 2) + [
            "Group B"
        ] * (N_PER_NATIONALITY - N_PER_NATIONALITY // 2)
        rng.shuffle(labels)

        for demo_class in labels:
            # Person-level values are generated around the published reference
            # mean, with within-group variation. They are not measured people.
            iq = rng.gauss(reference_mean, 15.0)
            g = (iq - 100.0) / 15.0
            row: dict[str, object] = {
                "participant_id": f"SYN-{row_number:05d}",
                "nationality": country,
                "reference_iq_mean_lynn_becker_2019": f"{reference_mean:.1f}",
                "iq_score": round(iq, 2),
                "demo_class": demo_class,
            }
            for feature, loading in LOADINGS.items():
                independent = rng.gauss(0.0, 1.0)
                class_shift = CLASS_EFFECTS[demo_class].get(feature, 0.0)
                z = loading * g + math.sqrt(1.0 - loading * loading) * independent + class_shift
                score = min(100.0, max(0.0, 50.0 + 15.0 * z))
                row[feature] = round(score, 2)
            rows.append(row)
            row_number += 1

    # Add controlled data-quality issues for teaching preprocessing.
    # Missing values: approximately 0.8% of all feature cells.
    for row in rows:
        for feature in FEATURES:
            if rng.random() < 0.008:
                row[feature] = ""

    # Outliers: 0.15% of the values in each feature column, intentionally
    # outside the ordinary simulated range for outlier-handling exercises.
    for feature in FEATURES:
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        n_outliers = max(1, round(len(rows) * 0.0015))
        for index in indices[:n_outliers]:
            current = rows[index][feature]
            if current == "":
                continue
            direction = -1.0 if rng.random() < 0.5 else 1.0
            magnitude = 55.0 if feature == "iq_score" else 48.0
            rows[index][feature] = round(float(current) + direction * magnitude, 2)

    # Exact duplicate rows: inject one duplicate within each of 20 selected
    # nationality/class strata so the planned 200-per-nationality and
    # 100-per-class balance is preserved.
    for country in rng.sample([name for name, _ in REFERENCE], 20):
        label = rng.choice(["Group A", "Group B"])
        candidates = [i for i, row in enumerate(rows)
                      if row["nationality"] == country and row["demo_class"] == label]
        source, target = rng.sample(candidates, 2)
        rows[target] = dict(rows[source])

    rng.shuffle(rows)
    return rows


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    make_reference_csv()
    rows = generate_rows()
    path = DATA_DIR / "synthetic_cognitive_dataset.csv"
    fieldnames = [
        "participant_id",
        "nationality",
        "reference_iq_mean_lynn_becker_2019",
        *FEATURES,
        "demo_class",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "dataset_name": "Synthetic Cognitive Analytics Teaching Dataset",
        "seed": SEED,
        "rows": len(rows),
        "nationalities": len(REFERENCE),
        "rows_per_nationality_before_duplicate_injection": N_PER_NATIONALITY,
        "numeric_features": FEATURES,
        "target": "demo_class",
        "target_classes": ["Group A", "Group B"],
        "missingness_design": "Approximately 0.8% of feature cells, MCAR-style random injection",
        "outlier_design": "Approximately 0.15% of values per feature column",
        "duplicate_design": "20 exact duplicate records injected",
        "all_individual_records_synthetic": True,
    }
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(rows):,} rows to {path}")
    print(f"Wrote {len(REFERENCE)} national reference values")


if __name__ == "__main__":
    main()
