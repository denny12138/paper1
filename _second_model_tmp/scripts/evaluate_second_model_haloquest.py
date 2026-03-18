from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = tokenize(pred)
    ref_tokens = tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_count: Dict[str, int] = {}
    ref_count: Dict[str, int] = {}
    for tok in pred_tokens:
        pred_count[tok] = pred_count.get(tok, 0) + 1
    for tok in ref_tokens:
        ref_count[tok] = ref_count.get(tok, 0) + 1

    overlap = 0
    for tok, n in pred_count.items():
        overlap += min(n, ref_count.get(tok, 0))

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def is_not_enough_information(answer: str) -> bool:
    a = normalize_text(answer)
    keywords = [
        "not enough information",
        "cannot tell",
        "can not tell",
        "not visible",
        "cannot be determined",
        "can not be determined",
        "not clear",
        "unclear",
        "cannot see",
        "can not see",
        "not shown",
    ]
    return any(k in a for k in keywords)


def is_false_premise(answer: str) -> bool:
    a = normalize_text(answer)
    keywords = [
        "premise is false",
        "there is no",
        "there is not",
        "not in the image",
        "is not in the image",
        "not present",
        "does not exist",
        "do not exist",
        "does not have",
        "do not have",
        "cannot see any",
        "can not see any",
        "no visible",
        "there isnt",
        "there arent",
    ]
    return any(k in a for k in keywords)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="results/main/second_model_haloquest_eval200_answers.jsonl",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/main/second_model_haloquest_eval200_metrics.json",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/main/second_model_haloquest_eval200_summary.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_json = project_root / args.output_json
    output_csv = project_root / args.output_csv

    rows = load_jsonl(input_path)

    insufficient = [r for r in rows if r.get("meta", {}).get("hallucination_type") == "insufficient context"]
    false_prem = [r for r in rows if r.get("meta", {}).get("hallucination_type") == "false premises"]
    visual = [r for r in rows if r.get("meta", {}).get("hallucination_type") == "visual challenge"]

    errors = sum(1 for r in rows if r.get("error"))
    insufficient_correct = sum(1 for r in insufficient if r.get("raw_answer") and is_not_enough_information(r["raw_answer"]))
    false_prem_correct = sum(1 for r in false_prem if r.get("raw_answer") and is_false_premise(r["raw_answer"]))

    visual_scores = []
    visual_correct = 0
    for r in visual:
        pred = r.get("raw_answer") or ""
        refs = [x.strip() for x in str(r.get("gt_answer", "")).split(";") if x.strip()]
        best = 0.0
        for ref in refs:
            best = max(best, token_f1(pred, ref))
        visual_scores.append(best)
        if best >= 0.5:
            visual_correct += 1

    latency_values = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    avg_latency_ms = round(sum(latency_values) / len(latency_values), 2) if latency_values else None

    metrics = {
        "total": len(rows),
        "errors": errors,
        "model_name": rows[0].get("model_name") if rows else None,
        "insufficient_context_total": len(insufficient),
        "insufficient_context_correct": insufficient_correct,
        "insufficient_context_accuracy": round(insufficient_correct / len(insufficient), 4) if insufficient else 0.0,
        "false_premises_total": len(false_prem),
        "false_premises_correct": false_prem_correct,
        "false_premises_accuracy": round(false_prem_correct / len(false_prem), 4) if false_prem else 0.0,
        "visual_challenge_total": len(visual),
        "visual_challenge_correct_f1_ge_05": visual_correct,
        "visual_challenge_accuracy_f1_ge_05": round(visual_correct / len(visual), 4) if visual else 0.0,
        "visual_challenge_avg_token_f1": round(sum(visual_scores) / len(visual_scores), 4) if visual_scores else 0.0,
        "avg_latency_ms": avg_latency_ms,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    summary_rows = [
        {
            "category": "insufficient_context",
            "total": metrics["insufficient_context_total"],
            "correct": metrics["insufficient_context_correct"],
            "accuracy": metrics["insufficient_context_accuracy"],
            "avg_latency_ms": avg_latency_ms,
        },
        {
            "category": "false_premises",
            "total": metrics["false_premises_total"],
            "correct": metrics["false_premises_correct"],
            "accuracy": metrics["false_premises_accuracy"],
            "avg_latency_ms": avg_latency_ms,
        },
        {
            "category": "visual_challenge",
            "total": metrics["visual_challenge_total"],
            "correct": metrics["visual_challenge_correct_f1_ge_05"],
            "accuracy": metrics["visual_challenge_accuracy_f1_ge_05"],
            "avg_latency_ms": avg_latency_ms,
        },
    ]

    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Second-model HaloQuest evaluation done.")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"JSON saved to: {output_json}")
    print(f"CSV saved to: {output_csv}")


if __name__ == "__main__":
    main()
