from pathlib import Path
import json
import csv


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "ablation" / "hallusionbench_prompt_ablation_subset90.json"
    output_path = project_root / "results" / "ablation" / "hallusionbench_prompt_ablation_subset90.csv"

    rows = json.load(open(input_path, "r", encoding="utf-8"))

    table_rows = []
    for r in rows:
        table_rows.append({
            "prompt_mode": r["prompt_mode"],
            "accuracy": r["accuracy"],
            "yes_rate": r["yes_rate"],
            "no_rate": r["no_rate"],
            "uncertain_rate": r["uncertain_rate"],
            "pred_distribution": str(r["pred_distribution"]),
            "VD_accuracy": r["category_accuracy"].get("VD"),
            "VS_accuracy": r["category_accuracy"].get("VS"),
            "avg_latency_sec": r["avg_latency_sec"],
        })

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    print("HallusionBench prompt 消融汇总表已生成。")
    print(f"输出文件: {output_path}")
    for row in table_rows:
        print(row)


if __name__ == "__main__":
    main()