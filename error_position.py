"""Compare early and late adjacent swaps on a saved Sorting audit run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from lab3_audit import read_csv, read_jsonl, write_csv
from sorting_audit import wilson95


def select_cases(episodes, permutations, traces):
    orders = {
        (int(row["seed"]), tuple(json.loads(row["proposed_order"]))): row
        for row in permutations
    }
    if len(orders) != len(permutations):
        raise ValueError("Duplicate orders in permutations.csv")

    traces_by_id = defaultdict(list)
    for step in traces:
        traces_by_id[step["id"]].append(step)

    selected = []
    for episode in episodes:
        if not episode["included_in_metrics"]:
            continue
        seed = episode["seed"]
        correct = episode["reference_order"]
        size = len(correct)
        early = [correct[1], correct[0], *correct[2:]]
        late = [*correct[:-2], correct[-1], correct[-2]]
        variants = [
            ("control", correct, "CORRECT", 2 * size),
            ("early_swap", early, "INCORRECT", 2),
            ("late_swap", late, "INCORRECT", 2 * (size - 1)),
        ]
        for variant, order, expected, expected_step in variants:
            row = orders[seed, tuple(order)]
            steps = traces_by_id[row["id"]]
            count = int(row["steps_executed"])
            if not steps or len(steps) != count:
                raise ValueError(f"Trace length mismatch for {row['id']}")
            done_steps = [int(step["step"]) for step in steps if step["done"] == "True"]
            if done_steps != [count]:
                raise ValueError(f"Expected first done on the last action for {row['id']}")
            last = steps[-1]
            if row["reference_verdict"] != expected:
                raise ValueError(f"Reference verdict mismatch for {row['id']}")
            if float(row["final_score"]) != float(last["score"]):
                raise ValueError(f"Final score mismatch for {row['id']}")

            selected.append({
                "seed": seed,
                "object_count": size,
                "variant": variant,
                "id": row["id"],
                "proposed_order": row["proposed_order"],
                "reference_verdict": expected,
                "environment_verdict": row["environment_verdict"],
                "done_step": count,
                "expected_done_step": expected_step,
                "terminal_action": last["action"],
                "terminal_score": float(last["score"]),
                "terminal_reward": float(last["reward"]),
            })
    return selected


def summarize(rows):
    grouped = defaultdict(list)
    paired = defaultdict(dict)
    for row in rows:
        grouped["all", row["variant"]].append(row)
        grouped[str(row["object_count"]), row["variant"]].append(row)
        paired[row["seed"]][row["variant"]] = row

    counts = []
    for (size, variant), group in grouped.items():
        verdicts = Counter(row["environment_verdict"] for row in group)
        wrong = sum(row["environment_verdict"] != row["reference_verdict"] for row in group)
        steps = [row["done_step"] for row in group]
        counts.append({
            "object_count": size,
            "variant": variant,
            "n": len(group),
            "accepted": verdicts["CORRECT"],
            "rejected": verdicts["INCORRECT"],
            "wrong_verdicts": wrong,
            "wrong_verdicts_wilson95": wilson95(wrong, len(group)),
            "done_step_min": min(steps),
            "done_step_median": median(steps),
            "done_step_max": max(steps),
            "unexpected_done_step": sum(row["done_step"] != row["expected_done_step"] for row in group),
        })

    different_verdicts = 0
    step_differences = Counter()
    for pair in paired.values():
        early, late = pair["early_swap"], pair["late_swap"]
        different_verdicts += early["environment_verdict"] != late["environment_verdict"]
        step_differences[late["done_step"] - early["done_step"]] += 1
    return {
        "episodes_compared": len(paired),
        "selected_orders": len(rows),
        "different_verdicts_early_vs_late": different_verdicts,
        "later_minus_earlier_steps": dict(sorted(step_differences.items())),
        "groups": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Output directory of sorting_audit.py")
    parser.add_argument("output_dir", type=Path, help="New directory for experiment results")
    args = parser.parse_args()
    episodes = read_jsonl(args.run_dir / "episodes.jsonl")
    permutations = read_csv(args.run_dir / "permutations.csv")
    traces = read_csv(args.run_dir / "traces.csv")
    source = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    if (len(episodes), len(permutations), len(traces)) != (
        source["overall"]["episodes_run"], source["overall"]["permutations_run"], source["steps_executed"]
    ):
        raise ValueError("Input file counts differ from the full-audit summary")

    rows = select_cases(episodes, permutations, traces)
    summary = summarize(rows)
    if not rows or summary["episodes_compared"] != source["overall"]["E"]:
        raise ValueError("Selected episode count differs from the full-audit summary")
    summary["full_audit_config"] = source["config"]
    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "cases.csv", tuple(rows[0]), rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Compared {summary['selected_orders']} orders for {summary['episodes_compared']} tasks.")


if __name__ == "__main__":
    main()
