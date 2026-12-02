#!/usr/bin/env python3
"""Sanity checks for the generated teaching dataset."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "synthetic_cognitive_dataset.csv"
with path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 10_000, f"Expected 10,000 rows, got {len(rows)}"
expected_features = [
    "iq_score", "verbal_reasoning", "quantitative_reasoning", "visuospatial_reasoning",
    "working_memory", "processing_speed", "attention_control", "executive_function",
    "inductive_reasoning", "cognitive_flexibility",
]
for feature in expected_features:
    assert feature in rows[0], f"Missing feature: {feature}"

nationalities = Counter(r["nationality"] for r in rows)
assert len(nationalities) == 50, f"Expected 50 nationalities, got {len(nationalities)}"
assert set(nationalities.values()) == {200}, f"Expected exactly 200 rows per nationality, got {set(nationalities.values())}"
class_counts = Counter(r["demo_class"] for r in rows)
assert class_counts == {"Group A": 5_000, "Group B": 5_000}, f"Unexpected class balance: {class_counts}"

missing = sum(1 for r in rows for f in expected_features if r[f] == "")
keys = [tuple(r[k] for k in rows[0].keys()) for r in rows]
duplicates = len(keys) - len(set(keys))
print(f"Rows: {len(rows):,}")
print(f"Nationalities: {len(nationalities)}")
print(f"Rows per nationality: {min(nationalities.values())}–{max(nationalities.values())}")
print(f"Demo class balance: {dict(class_counts)}")
print(f"Missing feature cells: {missing:,}")
print(f"Exact duplicate rows: {duplicates}")
print(f"Features: {len(expected_features)}")
assert duplicates >= 20, f"Expected at least 20 duplicate rows, got {duplicates}"
assert missing > 0, "Expected some missing values for preprocessing demonstrations"
print("Validation: PASS")
