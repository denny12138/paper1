from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional


def load_json(path: Path) -> dict:
    return json.load(open(path, "r", encoding="utf-8"))


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def avg_latency_ms_from_answers(path: Path) -> Optional[float]:
    rows = load_jsonl(path)
    if not rows:
        return None

    ms_values = []
    for r in rows:
        if r.get("latency_ms") is not None:
            ms_values.append(float(r["latency_ms"]))
        elif r.get("latency_sec") is not None:
            ms_values.append(float(r["latency_sec"]) * 1000.0)

    if not ms_values:
        return None
    return round(sum(ms_values) / len(ms_values), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_metrics_json",
        type=str,
        default="results/main/haloquest_eval200_weak_metrics.json",
    )
    parser.add_argument(
        "--main_answers_jsonl",
        type=str,
        default="results/main/haloquest_eval200_answers.jsonl",
    )
    parser.add_argument(
        "--second_metrics_json",
        type=str,
        default="results/main/second_model_haloquest_eval200_metrics.json",
    )
    parser.add_argument(
        "--second_answers_jsonl",
        type=str,
        default="results/main/second_model_haloquest_eval200_answers.jsonl",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/main/haloquest_eval200_model_comparison.csv",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    main_metrics = load_json(project_root / args.main_metrics_json)
    second_metrics = load_json(project_root / args.second_metrics_json)
    main_latency = avg_latency_ms_from_answers(project_root / args.main_answers_jsonl)
    second_latency = avg_latency_ms_from_answers(project_root / args.second_answers_jsonl)

    second_model_name = second_metrics.get("model_name") or "second_model"

    rows = [
        {
            "model": "Qwen2.5-VL-3B-Instruct",
            "benchmark": "HaloQuest eval200",
            "category": "insufficient_context",
            "total": main_metrics["insufficient_context_total"],
            "correct": main_metrics["insufficient_context_correct"],
            "accuracy": main_metrics["insufficient_context_accuracy"],
            "avg_latency_ms": main_latency,
            "notes": "Main model, same weak protocol",
        },
        {
            "model": "Qwen2.5-VL-3B-Instruct",
            "benchmark": "HaloQuest eval200",
            "category": "false_premises",
            "total": main_metrics["false_premises_total"],
            "correct": main_metrics["false_premises_correct"],
            "accuracy": main_metrics["false_premises_accuracy"],
            "avg_latency_ms": main_latency,
            "notes": "Main model, same weak protocol",
        },
        {
            "model": "Qwen2.5-VL-3B-Instruct",
            "benchmark": "HaloQuest eval200",
            "category": "visual_challenge",
            "total": main_metrics["visual_challenge_total"],
            "correct": main_metrics["visual_challenge_correct_f1_ge_05"],
            "accuracy": main_metrics["visual_challenge_accuracy_f1_ge_05"],
            "avg_latency_ms": main_latency,
            "notes": "Main model, same weak protocol",
        },
        {
            "model": second_model_name,
            "benchmark": "HaloQuest eval200",
            "category": "insufficient_context",
            "total": second_metrics["insufficient_context_total"],
            "correct": second_metrics["insufficient_context_correct"],
            "accuracy": second_metrics["insufficient_context_accuracy"],
            "avg_latency_ms": second_latency,
            "notes": "Second model, same weak protocol",
        },
        {
            "model": second_model_name,
            "benchmark": "HaloQuest eval200",
            "category": "false_premises",
            "total": second_metrics["false_premises_total"],
            "correct": second_metrics["false_premises_correct"],
            "accuracy": second_metrics["false_premises_accuracy"],
            "avg_latency_ms": second_latency,
            "notes": "Second model, same weak protocol",
        },
        {
            "model": second_model_name,
            "benchmark": "HaloQuest eval200",
            "category": "visual_challenge",
            "total": second_metrics["visual_challenge_total"],
            "correct": second_metrics["visual_challenge_correct_f1_ge_05"],
            "accuracy": second_metrics["visual_challenge_accuracy_f1_ge_05"],
            "avg_latency_ms": second_latency,
            "notes": "Second model, same weak protocol",
        },
    ]

    output_path = project_root / args.output_csv
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Second-model comparison table generated.")
    print(f"Output: {output_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
