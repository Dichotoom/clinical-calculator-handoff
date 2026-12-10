#!/usr/bin/env python3
"""Reproduce the HEALTHINF 2027 paper's numerical results from scored records."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
MODELS = ("3B", "7B", "14B", "32B")
BASE = "Untouched base"
WARMUP = "Common supervised warm-up"
SFT = "Continued SFT"
GRPO = "Strict GRPO"
SEEDS = (20260924, 20260925, 20260926)
RUN_SEEDS = {BASE: (0,), WARMUP: (0,), SFT: SEEDS, GRPO: SEEDS}
TABLE_2_SEED = 20260920
ADDITIONAL_SEED = 20261205
RESAMPLES = 20_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify_checksums():
    for line in (DATA / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        require(actual == expected, f"Checksum mismatch: {name}")


def grouped_cases(case_ids, calculators):
    groups = defaultdict(list)
    for case_id in case_ids:
        groups[calculators[case_id]].append(case_id)
    return [groups[key] for key in sorted(groups)]


def cluster_interval(differences, groups, seed):
    # Match the original bootstrap: pool cases from each sampled calculator.
    counts = np.array([len(group) for group in groups])
    totals = np.array([sum(differences[i] for i in group) for group in groups])
    draws = np.random.default_rng(seed).integers(0, len(groups), (RESAMPLES, len(groups)))
    replicates = 100 * totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(replicates, (0.025, 0.975)).tolist()


def percent(scores):
    return 100 * sum(scores) / len(scores)


def point(value):
    return f"{value:.2f}"


def signed(value):
    return f"{value:+.2f}"


def display_scores(scores):
    average = point(mean(scores))
    return average if len(scores) == 1 else f"{average} ± {stdev(scores):.2f}"


def contrast(differences, groups, seed):
    return [signed(percent(differences.values())), *map(point, cluster_interval(differences, groups, seed))]


def inference_results(rows, aligned, matched, groups):
    table1, table2, interactions, mapping_changes = [], [], [], []
    for model in MODELS:
        conditions = [f"{model}_direct_c{index}" for index in range(4)]
        scores = [percent([int(rows[i][col]) for i in aligned]) for col in conditions]
        table1.append([model, *map(point, scores)])
        mapping_changes.append([model, signed(scores[3] - scores[2])])
        scratchpad_gains = {}
        for index in (2, 3):
            direct = {i: int(rows[i][conditions[index]]) for i in matched}
            scratch = {i: int(rows[i][f"{model}_scratch_c{index}"]) for i in matched}
            differences = {i: scratch[i] - direct[i] for i in matched}
            scratchpad_gains[index] = differences
            table2.append([
                model, f"C{index}", point(percent(direct.values())), point(percent(scratch.values())),
                *contrast(differences, groups, TABLE_2_SEED),
            ])
        differences = {i: scratchpad_gains[3][i] - scratchpad_gains[2][i] for i in matched}
        interactions.append([model, *contrast(differences, groups, ADDITIONAL_SEED)])
    return {
        "Table 1": table1,
        "Table 2": table2,
        "C2-to-C3 direct-answer change (pp)": mapping_changes,
        "Paired C3-minus-C2 scratchpad gains (pp and 95% CI)": interactions,
    }


def load_runs(case_ids):
    records = read_csv("adaptation_scores.csv")
    runs = defaultdict(dict)
    for row in records:
        key = (row["model"], row["checkpoint"], int(row["seed"]))
        case_id = int(row["case_id"])
        require(case_id not in runs[key], f"Duplicate adaptation score: {key}, case {case_id}")
        runs[key][case_id] = (
            int(row["input_agreement"]), row["endpoint_status"], int(row["matches_reference_output"]),
        )
    expected = {(model, arm, seed) for model in MODELS[:2]
                for arm, seeds in RUN_SEEDS.items() for seed in seeds}
    require(runs.keys() == expected, "Unexpected adaptation runs")
    require(all(run.keys() == case_ids for run in runs.values()), "Unexpected adaptation coverage")
    return runs


def endpoint_accepted(record):
    return record[1] == "accepted"


def accepted_category(record):
    agrees, _, same_output = record
    if not endpoint_accepted(record):
        return None
    if agrees:
        return "reference_agreeing"
    if same_output:
        return "reference_disagreeing_identical_output"
    return "reference_disagreeing_different_output"


def mean_case_differences(first, second, metric):
    # Pair by case and seed before the calculator-level bootstrap.
    return {
        i: sum(int(metric(a[i])) - int(metric(b[i])) for a, b in zip(first, second)) / len(first)
        for i in first[0]
    }


def adaptation_results(runs, aligned, groups):
    archive = json.loads((DATA / "historical_intervals.json").read_text(encoding="utf-8"))
    table3, archived_intervals, input_gains, cross_size = [], [], [], []
    for model in MODELS[:2]:
        for checkpoint, seeds in RUN_SEEDS.items():
            repeats = [runs[model, checkpoint, seed] for seed in seeds]
            inputs = [percent([score[0] for score in run.values()]) for run in repeats]
            endpoints = [percent([endpoint_accepted(score) for score in run.values()]) for run in repeats]
            table3.append([model, checkpoint, display_scores(inputs), display_scores(endpoints)])
            if checkpoint == WARMUP:
                warmup_input = inputs[0]
            if checkpoint in (SFT, GRPO):
                input_gains.append([model, checkpoint, signed(mean(inputs) - warmup_input)])
        sft = [runs[model, SFT, seed] for seed in SEEDS]
        grpo = [runs[model, GRPO, seed] for seed in SEEDS]
        differences = mean_case_differences(sft, grpo, lambda rec: rec[0])
        archived_intervals.append([
            model, signed(percent(differences.values())), *map(point, archive[model])
        ])

    def accepted_with_agreement(record):
        return bool(record[0]) and endpoint_accepted(record)

    def accepted_with_disagreement(record):
        return not record[0] and endpoint_accepted(record)

    for arm in (SFT, GRPO):
        small = [runs["3B", arm, seed] for seed in SEEDS]
        large = [runs["7B", arm, seed] for seed in SEEDS]
        metrics = {
            "Calculator-input accuracy": lambda rec: rec[0],
            "Deterministic endpoint accuracy": endpoint_accepted,
        }
        for name, metric in metrics.items():
            diff = mean_case_differences(small, large, metric)
            cross_size.append([arm, name, *contrast(diff, groups, ADDITIONAL_SEED)])
    decomposition = []
    for arm in (SFT, GRPO):
        small = [runs["3B", arm, seed] for seed in SEEDS]
        large = [runs["7B", arm, seed] for seed in SEEDS]
        agreeing = mean_case_differences(small, large, accepted_with_agreement)
        disagreeing = mean_case_differences(small, large, accepted_with_disagreement)
        decomposition.append([arm, signed(percent(agreeing.values())), signed(percent(disagreeing.values()))])

    before, after = runs["7B", BASE, 0], runs["7B", WARMUP, 0]
    categories = ("reference_agreeing", "reference_disagreeing_identical_output",
                  "reference_disagreeing_different_output")
    figure = []
    for label, run in ((BASE, before), (WARMUP, after)):
        counted = Counter(accepted_category(record) for record in run.values())
        counts = [counted[category] for category in categories]
        figure.append([label, *counts, sum(counts)])
    losses = Counter(after[i][1] for i in before
                     if endpoint_accepted(before[i]) and not endpoint_accepted(after[i]))
    gains = sum(not endpoint_accepted(before[i]) and endpoint_accepted(after[i]) for i in before)
    differences = mean_case_differences([after], [before], endpoint_accepted)
    return {
        "Table 3": table3,
        "Section 4.3 archived input CIs": archived_intervals,
        "Input accuracy gains over warm-up (pp)": input_gains,
        "Figure 2 counts (agreeing, disagreeing identical, disagreeing different, total)": figure,
        "7B endpoint transitions (total losses, numeric rejection, parse failure, execution failure, gains)": [
            [sum(losses.values()), losses["numeric_rejection"], losses["parse_failure"],
             losses["execution_failure"], gains]
        ],
        "7B warm-up endpoint change (pp and 95% CI)": [contrast(differences, groups, ADDITIONAL_SEED)],
        "987-case 7B sensitivity (untouched and warm-up %)": [[
            point(percent([endpoint_accepted(run[i]) for i in aligned])) for run in (before, after)
        ]],
        "Adapted 3B-minus-7B outcome differences (pp and 95% CI)": cross_size,
        "Adapted 3B-minus-7B accepted endpoints (agreeing and disagreeing, pp)": decomposition,
    }


def reproduce():
    verify_checksums()
    records = read_csv("case_scores.csv")
    rows = {int(row["case_id"]): row for row in records}
    require(len(rows) == len(records), "Duplicate case score")
    calculators = {i: int(row["calculator_cluster"]) for i, row in rows.items()}
    aligned = [i for i, row in rows.items() if row["aligned"] == "1"]
    matched = [i for i, row in rows.items() if row["matched"] == "1"]
    matched_groups = grouped_cases(matched, calculators)
    adaptation_groups = grouped_cases(rows, calculators)
    require((len(aligned), len(matched), len(rows)) == (987, 246, 1040), "Unexpected case counts")
    require((len(grouped_cases(aligned, calculators)), len(matched_groups), len(adaptation_groups))
            == (51, 51, 52), "Unexpected calculator counts")
    results = inference_results(rows, aligned, matched, matched_groups)
    results.update(adaptation_results(load_runs(rows.keys()), aligned, adaptation_groups))
    results["Exact reference executions (from saved indicators)"] = [[
        sum(int(row["reference_exact"]) for row in rows.values()), len(rows)
    ]]
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
    require(results.keys() == expected.keys(), "Output list differs from the verification fixture")
    for key, values in results.items():
        require(values == expected[key], f"Computed output differs from the verification fixture: {key}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print verified results as JSON")
    args = parser.parse_args()
    results = reproduce()
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for title, rows in results.items():
            print(f"\n{title}")
            for row in rows:
                print(" | ".join(map(str, row)))
        print("\nPASS: Tables 1–3, Figure 2 and the numerical checks match the verification fixture.")


if __name__ == "__main__":
    main()
