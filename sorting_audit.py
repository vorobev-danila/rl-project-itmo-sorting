"""Replay every object order for the 100 TextWorldExpress Sorting test tasks."""

import argparse
from collections import Counter
from itertools import permutations
import json
from math import sqrt
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter

from lab3_audit import (
    ROOT,
    SORTING_FOLD,
    SORTING_GAME,
    SORTING_STEP_LIMIT,
    TEXTWORLD_VERSION,
    order_verdict,
    parse_item,
    reset_sorting,
    run_candidate,
    sorting_environment,
    sorting_items,
    write_csv,
    write_jsonl,
)


SEEDS = range(100)
OUTCOME = {
    ("CORRECT", "CORRECT"): "TP",
    ("CORRECT", "INCORRECT"): "FN",
    ("INCORRECT", "CORRECT"): "FP",
    ("INCORRECT", "INCORRECT"): "TN",
}
PERMUTATION_FIELDS = (
    "id", "seed", "proposed_order", "reference_verdict", "environment_verdict",
    "final_score", "steps_executed", "outcome",
)
TRACE_FIELDS = (
    "id", "seed", "step", "action", "reward", "done", "score",
    "taskfailure", "tasksuccess", "observation",
)


def run_episode(env, seed, observation, items):
    parsed = {item: parse_item(item) for item in items}
    values = {item: entry[3] for item, entry in parsed.items()}
    dimensions = sorted({entry[2] for entry in parsed.values()})
    units = {entry[1] for entry in parsed.values()}
    if units == {None}:
        units_kind = "unitless"
    else:
        units_kind = "single-unit" if len(units) == 1 else "mixed-units"
    comparable = len(dimensions) == 1
    has_ties = len({(entry[2], entry[3]) for entry in parsed.values()}) < len(items)
    included = comparable and not has_ties
    episode = {
        "seed": seed,
        "initial_observation": observation,
        "items": items,
        "dimensions": dimensions,
        "units_kind": units_kind,
        "has_ties": has_ties,
        "comparable": comparable,
        "included_in_metrics": included,
        "normalized_values": {item: str(value) for item, value in values.items()},
        "reference_order": sorted(items, key=values.__getitem__) if comparable else None,
    }
    candidates, traces, outcomes = [], [], Counter()
    for index, order in enumerate(permutations(items), start=1):
        candidate = {
            "id": f"s{seed:03d}-p{index:03d}",
            "seed": seed,
            "items": items,
            "proposed_order": order,
        }
        reference = order_verdict([values[item] for item in order]) if comparable else None
        verdict, trace = run_candidate(env, candidate)
        outcome = OUTCOME[(reference, verdict)] if included else None
        if outcome is not None:
            outcomes[outcome] += 1
        candidates.append({
            "id": candidate["id"],
            "seed": seed,
            "proposed_order": json.dumps(order, ensure_ascii=False),
            "reference_verdict": reference,
            "environment_verdict": verdict,
            "final_score": trace[-1]["score"],
            "steps_executed": len(trace),
            "outcome": outcome,
        })
        traces.extend(trace)
    episode["permutations_run"] = len(candidates)
    episode["outcomes"] = dict(outcomes)
    return episode, candidates, traces


def wilson95(errors, total):
    if total == 0:
        return None
    z = 1.959963984540054
    p = errors / total
    adjustment = z**2 / total
    center = p + adjustment / 2
    margin = z * sqrt((p * (1 - p) + adjustment / 4) / total)
    lower = (center - margin) / (1 + adjustment) if errors else 0.0
    upper = (center + margin) / (1 + adjustment) if errors < total else 1.0
    return [lower, upper]


def summarize(episodes):
    included = [episode for episode in episodes if episode["included_in_metrics"]]
    counts = Counter()
    for episode in included:
        counts.update(episode["outcomes"])
    tp, tn, fp, fn = (counts[label] for label in ("TP", "TN", "FP", "FN"))
    total = counts.total()
    errors = sum(bool(episode["outcomes"].get("FP") or episode["outcomes"].get("FN")) for episode in included)
    return {
        "episodes_run": len(episodes),
        "episodes_with_ties": sum(episode["has_ties"] for episode in episodes),
        "episodes_mixed_dimensions": sum(not episode["comparable"] for episode in episodes),
        "permutations_run": sum(episode["permutations_run"] for episode in episodes),
        "E": len(included),
        "N": total,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "disagreement_rate": (fp + fn) / total if total else None,
        "fp_per_permutation": fp / total if total else None,
        "fn_per_permutation": fn / total if total else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "false_negative_rate_wilson95": wilson95(fn, fn + tp),
        "E_error": errors,
        "episode_error_rate": errors / len(included) if included else None,
        "episode_error_rate_wilson95": wilson95(errors, len(included)),
    }


def summarize_slices(episodes):
    groups = {}
    for dimension in ("count", "length", "mass", "volume"):
        groups[f"dimension={dimension}"] = [ep for ep in episodes if ep["dimensions"] == [dimension]]
    for size in (3, 4, 5):
        groups[f"objects={size}"] = [ep for ep in episodes if len(ep["items"]) == size]
    for kind in ("unitless", "single-unit", "mixed-units"):
        matching = [ep for ep in episodes if ep["units_kind"] == kind]
        groups[f"units={kind}"] = matching
        for size in (3, 4, 5):
            groups[f"objects={size},units={kind}"] = [ep for ep in matching if len(ep["items"]) == size]
    return {name: summarize(group) for name, group in groups.items()}


def run(output_dir):
    started = perf_counter()
    episodes, candidates, traces = [], [], []
    signatures = set()
    with sorting_environment() as env:
        for seed in SEEDS:
            observation, info = reset_sorting(env, seed)
            items = sorted(sorting_items(info))
            signature = tuple(items)
            if not 3 <= len(items) <= 5 or len(set(items)) != len(items):
                raise RuntimeError(f"Expected 3 to 5 distinct objects for seed {seed}: {items}")
            if signature in signatures:
                raise RuntimeError(f"Duplicate catalog task for seed {seed}: {items}")
            signatures.add(signature)
            episode, rows, steps = run_episode(env, seed, observation, items)
            episodes.append(episode)
            candidates.extend(rows)
            traces.extend(steps)
            if len(episodes) % 10 == 0:
                print(f"Tasks: {len(episodes)}/{len(SEEDS)}, orders: {len(candidates)}", flush=True)

    write_jsonl(output_dir / "episodes.jsonl", episodes)
    write_csv(output_dir / "permutations.csv", PERMUTATION_FIELDS, candidates)
    write_csv(output_dir / "traces.csv", TRACE_FIELDS, traces)
    summary = {
        "config": {
            "package": f"textworld-express=={TEXTWORLD_VERSION}",
            "python": platform.python_version(),
            "game": SORTING_GAME,
            "fold": SORTING_FOLD,
            "first_seed": SEEDS.start,
            "last_seed": SEEDS.stop - 1,
            "envStepLimit": SORTING_STEP_LIMIT,
            "generateGoldPath": False,
        },
        "overall": summarize(episodes),
        "slices": summarize_slices(episodes),
        "steps_executed": len(traces),
        "elapsed_seconds": perf_counter() - started,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(episodes)} tasks and {len(candidates)} orders in {summary['elapsed_seconds']:.3f} s.")
    print(f"Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        help="A new directory outside the repository (default: a temporary directory).",
    )
    args = parser.parse_args()
    if args.output_dir is None:
        output_dir = Path(mkdtemp(prefix="sorting-audit-"))
    else:
        output_dir = args.output_dir.resolve()
        if output_dir.is_relative_to(ROOT):
            parser.error("--output-dir must be outside the shared repository")
        try:
            output_dir.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Output directory already exists: {output_dir}")
    run(output_dir)


if __name__ == "__main__":
    main()
