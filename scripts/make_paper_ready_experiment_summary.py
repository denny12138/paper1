from pathlib import Path
import json
import csv


def main():
    project_root = Path(__file__).resolve().parent.parent

    pope_path = project_root / "results" / "main" / "method_summary_eval200.csv"
    halo_path = project_root / "results" / "main" / "haloquest_eval100_weak_metrics.json"
    out_path = project_root / "results" / "main" / "paper_ready_experiment_summary.csv"

    rows = []

    with open(pope_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "dataset_or_setting": "POPE exploratory eval200",
                "method_or_category": row["method"],
                "main_metric": "accuracy",
                "value": row["accuracy"],
                "notes": row["notes"],
            })

    halo = json.load(open(halo_path, "r", encoding="utf-8"))
    rows.extend([
        {
            "dataset_or_setting": "HaloQuest eval100",
            "method_or_category": "insufficient_context",
            "main_metric": "accuracy",
            "value": halo["insufficient_context_accuracy"],
            "notes": f"total={halo['insufficient_context_total']}",
        },
        {
            "dataset_or_setting": "HaloQuest eval100",
            "method_or_category": "false_premises",
            "main_metric": "accuracy",
            "value": halo["false_premises_accuracy"],
            "notes": f"total={halo['false_premises_total']}",
        },
        {
            "dataset_or_setting": "HaloQuest eval100",
            "method_or_category": "visual_challenge",
            "main_metric": "avg_token_f1",
            "value": halo["visual_challenge_avg_token_f1"],
            "notes": f"total={halo['visual_challenge_total']}",
        },
    ])

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("论文实验汇总表已生成。")
    print(f"输出文件: {out_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()