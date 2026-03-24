from __future__ import annotations

from collections import Counter

from respml.core.contracts import Sample


def run_safety_checks(splits: dict[str, list[Sample]]) -> dict[str, object]:
    """Run basic leakage and class-balance checks across splits."""

    seen_ids: dict[str, str] = {}
    duplicate_ids: list[str] = []
    for split_name, items in splits.items():
        for item in items:
            prev = seen_ids.get(item.id)
            if prev is not None and prev != split_name:
                duplicate_ids.append(item.id)
            seen_ids[item.id] = split_name

    label_counts: Counter[int] = Counter()
    for item in splits.get("train", []):
        if item.label is not None:
            label_counts[int(item.label)] += 1

    total = sum(label_counts.values())
    positive_rate = (label_counts.get(1, 0) / total) if total else 0.0

    warnings: list[str] = []
    if duplicate_ids:
        warnings.append("Potential split leakage: duplicate sample ids across splits")
    if total and (positive_rate < 0.1 or positive_rate > 0.9):
        warnings.append("Class imbalance warning on train split")

    return {
        "ok": not duplicate_ids,
        "duplicate_ids": sorted(set(duplicate_ids)),
        "train_label_distribution": dict(label_counts),
        "train_positive_rate": float(positive_rate),
        "warnings": warnings,
    }
