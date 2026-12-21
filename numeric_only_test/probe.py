"""Audit orders that appear sorted only when unit scales are ignored."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory

from lab3_audit import (
    ROOT,
    SORTING_FOLD,
    SORTING_GAME,
    SORTING_STEP_LIMIT,
    TEXTWORLD_VERSION,
    describe,
    parse_item,
    proxy_verdict,
    run_candidate,
    sorting_environment,
    write_jsonl,
)


SEEDS = range(100)


def plan_task(seed, items):
    dimension, units_kind = describe(items)
    items = sorted(items)
    raw_values, normalized_values = {}, {}
    for item in items:
        raw, _, _, normalized = parse_item(item)
        raw_values[item] = raw
        normalized_values[item] = normalized
    control_order = sorted(items, key=normalized_values.__getitem__)
    challenge_orders = []
    for candidate in permutations(items):
        order = list(candidate)
        case = {"items": items, "proposed_order": order}
        if proxy_verdict(case, numeric_only=True) == "CORRECT" and order != control_order:
            challenge_orders.append(order)
    return {
        "seed": seed,
        "items": items,
        "dimension": dimension,
        "units_kind": units_kind,
        "raw_values": {item: str(raw_values[item]) for item in items},
        "normalized_values": {item: str(normalized_values[item]) for item in items},
        "permutations_checked": factorial(len(items)),
        "challenge_orders": challenge_orders,
        "control_order": control_order,
    }


def build_plan(records):
    tasks = {}
    for record in records:
        seed = record["seed"]
        if seed in SEEDS:
            if seed in tasks:
                raise ValueError(f"Duplicate catalog seed: {seed}")
            tasks[seed] = plan_task(seed, record["items"])
    if set(tasks) != set(SEEDS):
        raise ValueError(f"Missing catalog seeds: {sorted(set(SEEDS) - tasks.keys())}")
    if len({tuple(task["items"]) for task in tasks.values()}) != len(SEEDS):
        raise ValueError("The audit catalog must contain 100 distinct tasks")
    return [tasks[seed] for seed in SEEDS]


def execute_plan(env, plan):
    verdicts, traces = [], []
    for task in plan:
        if not task["challenge_orders"]:
            continue
        seed = task["seed"]
        runs = [
            (f"{seed:02d}-challenge-{index}", "challenge", order, "INCORRECT")
            for index, order in enumerate(task["challenge_orders"], 1)
        ]
        runs.append((f"{seed:02d}-control", "control", task["control_order"], "CORRECT"))
        for case_id, variant, order, expected in runs:
            case = {"id": case_id, "seed": seed, "items": task["items"], "proposed_order": order}
            verdict, trace = run_candidate(env, case)
            last_step = trace[-1]
            verdicts.append({
                "id": case_id,
                "seed": seed,
                "variant": variant,
                "proposed_order": order,
                "expected_verdict": expected,
                "numeric_only_verdict": proxy_verdict(case, numeric_only=True),
                "environment_verdict": verdict,
                "terminal_score": last_step["score"],
                "taskfailure": last_step["taskfailure"],
                "tasksuccess": last_step["tasksuccess"],
                "terminal_step": last_step["step"],
                "terminal_action": last_step["action"],
            })
            traces.extend(trace)
    return verdicts, traces


def observed_metrics(verdicts):
    challenges = [row for row in verdicts if row["variant"] == "challenge"]
    controls = [row for row in verdicts if row["variant"] == "control"]
    false_accepts = [row for row in challenges if row["environment_verdict"] == "CORRECT"]
    false_rejects = [row for row in controls if row["environment_verdict"] == "INCORRECT"]
    return {
        "challenge_runs": len(challenges),
        "control_runs": len(controls),
        "false_accepts": len(false_accepts),
        "false_accept_rate": len(false_accepts) / len(challenges) if challenges else None,
        "false_rejects": len(false_rejects),
        "false_reject_rate": len(false_rejects) / len(controls) if controls else None,
        "seeds_with_false_accepts": sorted({row["seed"] for row in false_accepts}),
        "seeds_with_false_rejects": sorted({row["seed"] for row in false_rejects}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "docs/preliminary_audit.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--plan-only", action="store_true", help="Select and save orders without starting Java")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("--output must be a new directory")

    catalog = args.catalog.read_bytes()
    plan = build_plan(json.loads(catalog)["records"])
    matched_tasks = sum(bool(task["challenge_orders"]) for task in plan)
    summary = {
        "status": "plan_only" if args.plan_only else "live_environment",
        "catalog_sha256": sha256(catalog).hexdigest(),
        "package": f"textworld-express=={TEXTWORLD_VERSION}",
        "game": SORTING_GAME,
        "fold": SORTING_FOLD,
        "envStepLimit": SORTING_STEP_LIMIT,
        "generateGoldPath": False,
        "stop_at_first_done": True,
        "tasks_scanned": len(plan),
        "permutations_checked": sum(task["permutations_checked"] for task in plan),
        "tasks_with_challenges": matched_tasks,
        "tasks_without_challenges": len(plan) - matched_tasks,
        "challenge_orders": sum(len(task["challenge_orders"]) for task in plan),
    }
    if not args.plan_only:
        with sorting_environment() as env:
            verdicts, traces = execute_plan(env, plan)
        summary.update(observed_metrics(verdicts))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}-") as directory:
        staging = Path(directory)
        write_jsonl(staging / "plan.jsonl", plan)
        if not args.plan_only:
            write_jsonl(staging / "verdicts.jsonl", verdicts)
            write_jsonl(staging / "traces.jsonl", traces)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
