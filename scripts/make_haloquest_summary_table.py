from pathlib import Path
import json
import csv


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_weak_metrics.json"
    output_csv = project_root / "results" / "main" / "haloquest_eval100_summary.csv"

    metrics = json.load(open(input_path, "r", encoding="utf-8"))

    rows = [
        {
            "category": "insufficient_context",
            "total": metrics["insufficient_context_total"],
            "score_name": "accuracy",
            "score": metrics["insufficient_context_accuracy"],
        },
        {
            "category": "false_premises",
            "total": metrics["false_premises_total"],
            "score_name": "accuracy",
            "score": metrics["false_premises_accuracy"],
        },
        {
            "category": "visual_challenge",
            "total": metrics["visual_challenge_total"],
            "score_name": "accuracy_f1_ge_0.5",
            "score": metrics["visual_challenge_accuracy_f1_ge_05"],
        },
        {
            "category": "visual_challenge",
            "total": metrics["visual_challenge_total"],
            "score_name": "avg_token_f1",
            "score": metrics["visual_challenge_avg_token_f1"],
        },
    ]

    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("HaloQuest 汇总表已生成。")
    print(f"输出文件: {output_csv}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()