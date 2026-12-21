"""Compare Sorting and numeric-only with the human majority on the P3 core."""

import argparse
import json
from math import comb, sqrt
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import quantiles

from lab3_audit import ANNOTATORS, LABELS, ROOT, read_csv, read_jsonl


PRIMARY_ANNOTATORS = ("A1", "A2", "A3")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 7


def index_rows(rows, field, source, key_fields=("id",)):
    indexed = {}
    get_key = itemgetter(*key_fields)
    for row in rows:
        key = get_key(row)
        if key in indexed:
            raise ValueError(f"{source}: duplicate key {key!r}")
        indexed[key] = row[field]
    return indexed


def agreement_stats(correct_counts, n_annotators):
    matches = sum(comb(n, 2) + comb(n_annotators - n, 2) for n in correct_counts)
    pair_count = len(correct_counts) * comb(n_annotators, 2)
    agreement = matches / pair_count
    all_votes = len(correct_counts) * n_annotators
    correct_votes = sum(correct_counts)
    # Expected disagreement from two pooled labels drawn without replacement.
    expected = 2 * correct_votes * (all_votes - correct_votes) / (all_votes * (all_votes - 1))
    alpha = 1 - (1 - agreement) / expected if expected else None
    return matches, pair_count, agreement, alpha


def percentile95(values):
    if not values:
        return None
    if len(values) == 1:
        return values * 2
    cuts = quantiles(values, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def human_agreement(correct_counts, n_annotators):
    matches, pair_count, agreement, alpha = agreement_stats(correct_counts, n_annotators)
    agreement_samples, alpha_samples = [], []
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_RESAMPLES):
        # Sample objects as a whole; all votes on an object stay together.
        sample = rng.choices(correct_counts, k=len(correct_counts))
        _, _, sample_agreement, sample_alpha = agreement_stats(sample, n_annotators)
        agreement_samples.append(sample_agreement)
        if sample_alpha is not None:
            alpha_samples.append(sample_alpha)
    return {
        "pairwise_agreement": {
            "matches": matches, "n": pair_count, "estimate": agreement,
            "ci95": percentile95(agreement_samples),
        },
        "krippendorff_alpha": {
            "estimate": alpha, "ci95": percentile95(alpha_samples),
            "defined_bootstrap_samples": len(alpha_samples),
        },
    }


def wilson95(matches, total):
    if not total:
        return None
    proportion = matches / total
    z = 1.959963984540054
    adjustment = z**2 / total
    center = proportion + adjustment / 2
    margin = z * sqrt((proportion * (1 - proportion) + adjustment / 4) / total)
    return [
        (center - margin) / (1 + adjustment) if matches else 0.0,
        (center + margin) / (1 + adjustment) if matches < total else 1.0,
    ]


def compare_to_majority(verdicts, majority):
    mismatched = [object_id for object_id, label in majority.items() if verdicts[object_id] != label]
    n = len(majority)
    matches = n - len(mismatched)
    return {
        "matches": matches, "n": n, "estimate": matches / n if n else None,
        "ci95": wilson95(matches, n), "mismatched_ids": mismatched,
    }


def analyze_panel(core_ids, labels, predictions, annotators):
    counts, majority, ties = [], {}, []
    for object_id in core_ids:
        votes = [labels[(object_id, person)] for person in annotators]
        correct = votes.count("CORRECT")
        incorrect = len(votes) - correct
        counts.append(correct)
        if correct == incorrect:
            ties.append(object_id)
        else:
            majority[object_id] = "CORRECT" if correct > incorrect else "INCORRECT"
    return {
        "annotators": list(annotators),
        "human_agreement": human_agreement(counts, len(annotators)),
        "majority": {"n": len(majority), "tie_ids": ties},
        "versus_majority": {
            name: compare_to_majority(verdicts, majority) for name, verdicts in predictions.items()
        },
    }


def analyze(audit_dir):
    groups = index_rows(read_jsonl(audit_dir / "slice.jsonl"), "group", "slice.jsonl")
    core_ids = sorted(object_id for object_id, group in groups.items() if group == "core")
    if not core_ids:
        raise ValueError("slice.jsonl: no core objects")

    labels = index_rows(
        read_csv(audit_dir / "annotations.csv"), "label", "annotations.csv", ("id", "annotator"),
    )
    for object_id in core_ids:
        for person in ANNOTATORS:
            if labels.get((object_id, person)) not in LABELS:
                raise ValueError(f"annotations.csv: missing or invalid core label for {object_id}/{person}")

    predictions = {}
    for name, filename, read in (
        ("sorting", "scorer.jsonl", read_jsonl),
        ("numeric_only", "baseline_predictions.csv", read_csv),
    ):
        verdicts = index_rows(read(audit_dir / filename), "verdict", filename)
        if verdicts.keys() != groups.keys():
            raise ValueError(f"{filename}: IDs do not match slice.jsonl")
        if any(verdict not in LABELS for verdict in verdicts.values()):
            raise ValueError(f"{filename}: invalid verdict")
        predictions[name] = verdicts

    return {
        "group": "core",
        "object_count": len(core_ids),
        "method": {
            "confidence_level": 0.95,
            "human_agreement_interval": "percentile_bootstrap_by_object",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "versus_majority_interval": "wilson",
        },
        "primary": analyze_panel(core_ids, labels, predictions, PRIMARY_ANNOTATORS),
        "including_a4": analyze_panel(core_ids, labels, predictions, ANNOTATORS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "audit")
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout.")
    args = parser.parse_args()
    try:
        result = analyze(args.audit_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"P3 agreement: {error}\n")
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
