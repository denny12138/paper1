from pathlib import Path
import json
import csv


def main():
    project_root = Path(__file__).resolve().parent.parent

    output_path = project_root / "results" / "main" / "final_experiment_master_table.csv"

    halo200 = json.load(open(project_root / "results" / "main" / "haloquest_eval200_weak_metrics.json", "r", encoding="utf-8"))
    hallu_prompt = json.load(open(project_root / "results" / "ablation" / "hallusionbench_prompt_ablation_subset90.json", "r", encoding="utf-8"))

    rows = [
        {
            "experiment_block": "HaloQuest eval200",
            "setting": "insufficient_context",
            "main_metric": "accuracy",
            "value": halo200["insufficient_context_accuracy"],
            "notes": f"total={halo200['insufficient_context_total']}",
        },
        {
            "experiment_block": "HaloQuest eval200",
            "setting": "false_premises",
            "main_metric": "accuracy",
            "value": halo200["false_premises_accuracy"],
            "notes": f"total={halo200['false_premises_total']}",
        },
        {
            "experiment_block": "HaloQuest eval200",
            "setting": "visual_challenge",
            "main_metric": "avg_token_f1",
            "value": halo200["visual_challenge_avg_token_f1"],
            "notes": f"total={halo200['visual_challenge_total']}",
        },
    ]

    for r in hallu_prompt:
        rows.append({
            "experiment_block": "HallusionBench subset90 prompt ablation",
            "setting": r["prompt_mode"],
            "main_metric": "accuracy",
            "value": r["accuracy"],
            "notes": f"yes_rate={r['yes_rate']}, uncertain_rate={r['uncertain_rate']}, pred={r['pred_distribution']}",
        })

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("最终实验总表已生成。")
    print(f"输出文件: {output_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()