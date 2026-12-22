"""Independently verify the four K02 results from saved experiment files."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import permutations
import json
from math import isclose
from pathlib import Path

from lab3_audit import ROOT, read_csv, read_jsonl
from p3_agreement import analyze


# Convert to grams, metres or litres using Decimal exponents. The production
# oracle uses a different parser and Fraction values in the smallest units.
UNIT_EXPONENT = {"mg": -3, "g": 0, "kg": 3, "mm": -3, "cm": -2, "m": 0, "ml": -3, "l": 0, "": 0}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def values(item):
    quantity = item.split(maxsplit=1)[0]
    numeric = quantity.rstrip("abcdefghijklmnopqrstuvwxyz")
    magnitude = Decimal(numeric)
    return magnitude, magnitude.scaleb(UNIT_EXPONENT[quantity[len(numeric):]])


def verify_full_run(run):
    episodes = {row["seed"]: row for row in read_jsonl(run / "episodes.jsonl")}
    require(set(episodes) == set(range(100)), "Wrong episode IDs")
    reference = {}
    for seed, episode in episodes.items():
        ordered = tuple(sorted(episode["items"], key=lambda item: values(item)[1]))
        require(tuple(episode["reference_order"]) == ordered, f"Wrong reference order for seed {seed}")
        reference[seed] = ordered

    traces = defaultdict(list)
    for step in read_csv(run / "traces.csv"):
        traces[step["id"]].append(step)
    orders = defaultdict(dict)
    outcomes = Counter()
    for verdict in read_csv(run / "permutations.csv"):
        seed, case_id = int(verdict["seed"]), verdict["id"]
        order = tuple(json.loads(verdict["proposed_order"]))
        require(order not in orders[seed], f"Duplicate order for seed {seed}")
        expected = "CORRECT" if order == reference[seed] else "INCORRECT"
        require(verdict["reference_verdict"] == expected, f"Independent reference differs for {case_id}")
        steps = traces.pop(case_id)
        n_steps = int(verdict["steps_executed"])
        commands = [command for item in order for command in (f"take {item}", f"put {item} in box")]
        require(n_steps == len(steps) and n_steps > 0, f"Wrong trace length for {case_id}")
        require([s["action"] for s in steps] == commands[:n_steps], f"Wrong actions for {case_id}")
        previous_score = 0.0
        for i, step in enumerate(steps, 1):
            require(int(step["step"]) == i and int(step["seed"]) == seed, f"Mislinked trace for {case_id}")
            require((step["done"] == "True") == (i == n_steps), f"Wrong first done for {case_id}")
            score = float(step["score"])
            require(isclose(float(step["reward"]), score - previous_score, abs_tol=1e-12), f"Wrong reward for {case_id}")
            previous_score = score
        last = steps[-1]
        require(float(verdict["final_score"]) == previous_score, f"Wrong final score for {case_id}")
        actual = verdict["environment_verdict"]
        success = (previous_score == 1 and last["tasksuccess"] == "True" and last["taskfailure"] == "False")
        failure = (previous_score == -1 and last["taskfailure"] == "True" and last["tasksuccess"] == "False")
        require((actual == "CORRECT" and success) or (actual == "INCORRECT" and failure), f"Wrong verdict for {case_id}")
        outcomes[(expected, actual)] += 1
        orders[seed][order] = (actual, n_steps, previous_score, float(last["reward"]))

    require(not traces, "Unreferenced traces")
    for seed, ordered in reference.items():
        require(orders[seed].keys() == set(permutations(ordered)), f"Incomplete permutations for seed {seed}")
    totals = {
        "N": sum(outcomes.values()),
        "TP": outcomes["CORRECT", "CORRECT"], "TN": outcomes["INCORRECT", "INCORRECT"],
        "FP": outcomes["INCORRECT", "CORRECT"], "FN": outcomes["CORRECT", "INCORRECT"],
    }
    published = json.loads((run / "summary.json").read_text(encoding="utf-8"))["overall"]
    require(all(published[key] == value for key, value in totals.items()), "Full-audit summary differs")
    return reference, orders, totals


def verify_numeric(run, reference, orders):
    challenges = set()
    for seed, candidates in orders.items():
        for order in candidates:
            raw = [values(item)[0] for item in order]
            if order != reference[seed] and raw == sorted(raw):
                challenges.add((seed, "challenge", order))
    controls = {(seed, "control", reference[seed]) for seed, _, _ in challenges}
    observed = {}
    for row in read_jsonl(run / "verdicts.jsonl"):
        key = (row["seed"], row["variant"], tuple(row["proposed_order"]))
        actual, steps, score, _ = orders[row["seed"]][key[2]]
        require(key not in observed, f"Duplicate numeric-only case {key}")
        require((row["environment_verdict"], row["terminal_step"], row["terminal_score"]) ==
                (actual, steps, score), f"Live reruns disagree for {key}")
        observed[key] = actual
    require(observed.keys() == challenges | controls, "Wrong paired probe selection")
    return {"challenges": len(challenges), "controls": len(controls),
            "false_accepts": sum(observed[key] == "CORRECT" for key in challenges),
            "false_rejects": sum(observed[key] == "INCORRECT" for key in controls)}


def verify_position(run, reference, orders):
    expected = {}
    for seed, order in reference.items():
        expected[seed, "control"] = order
        expected[seed, "early_swap"] = (order[1], order[0], *order[2:])
        expected[seed, "late_swap"] = (*order[:-2], order[-1], order[-2])
    rows = read_csv(run / "cases.csv")
    require(len(rows) == len(expected), "Wrong number of error-position cases")
    for row in rows:
        seed, variant = int(row["seed"]), row["variant"]
        order = expected.pop((seed, variant))
        require(tuple(json.loads(row["proposed_order"])) == order, f"Wrong adjacent swap for {seed}/{variant}")
        actual, steps, score, reward = orders[seed][order]
        require((row["environment_verdict"], int(row["done_step"]), float(row["terminal_score"]),
                 float(row["terminal_reward"])) == (actual, steps, score, reward), f"Wrong position result for {seed}/{variant}")
    return len(rows)


def verify_manual(rows, run, reference):
    episodes = {row["seed"]: row for row in read_jsonl(run / "episodes.jsonl")}
    groups = defaultdict(list)
    for seed, episode in episodes.items():
        groups[len(episode["items"]), episode["units_kind"]].append(seed)
    sample = sorted(seed for group in groups.values() for seed in sorted(group)[:5])
    require(sorted(int(row["seed"]) for row in rows) == sample, "Review sample differs")

    for row in rows:
        seed = int(row["seed"])
        episode = episodes[seed]
        items = episode["items"]
        error = f"Manual review differs for seed {seed}"
        require(sorted(json.loads(row["source_objects"])) == sorted(items), error)
        require(int(row["object_count"]) == len(items) and row["units_kind"] == episode["units_kind"], error)
        require([row["human_dimension"]] == episode["dimensions"], error)
        require(row["reviewer"].strip() and row["reviewed_at"].strip() and row["status"] == "match", error)
        # В таблице указаны миллиграммы, миллиметры, миллилитры или штуки
        scale = 1 if episode["dimensions"] == ["count"] else 1000
        expected = {item: values(item)[1] * scale for item in items}
        for source in ("human", "proxy"):
            require(json.loads(row[f"{source}_normalized_values"]) == expected, error)
            require(tuple(json.loads(row[f"{source}_order"])) == reference[seed], error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_run", type=Path)
    parser.add_argument("numeric_run", type=Path)
    parser.add_argument("position_run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    reference, orders, totals = verify_full_run(args.full_run)
    p3_results = json.loads((ROOT / "results/p3_human_agreement.json").read_text(encoding="utf-8"))
    require(analyze(ROOT / "audit") == p3_results, "Human agreement did not reproduce")
    manual = read_csv(ROOT / "docs/manual_proxy_review.csv")
    verify_manual(manual, args.full_run, reference)
    result = {
        "full_audit": {"episodes": len(reference), **totals},
        "p3_results_reproduced": True,
        "numeric_only_live_cross_check": verify_numeric(args.numeric_run, reference, orders),
        "error_position_cases_verified": verify_position(args.position_run, reference, orders),
        "manual_review_sample_automatically_checked": len(manual),
        "manual_review_status_counts": dict(Counter(row["status"] for row in manual)),
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
