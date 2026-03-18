from pathlib import Path
import json
import csv


def read_json(path: Path):
    return json.load(open(path, "r", encoding="utf-8"))


def main():
    project_root = Path(__file__).resolve().parent.parent

    baseline_path = project_root / "results" / "main" / "pope_v2_eval200_metrics.json"
    flip_path = project_root / "results" / "main" / "no_to_yes_flip_eval200.json"
    output_csv = project_root / "results" / "main" / "method_summary_eval200.csv"

    baseline = read_json(baseline_path)
    flip_results = read_json(flip_path)

    best = None
    for row in flip_results:
        if abs(row["tau_flip"] - 0.26) < 1e-9:
            best = row
            break

    if best is None:
        raise ValueError("未找到 tau_flip=0.26 的结果")

    summary = [
        {
            "method": "Qwen evidence prompt baseline",
            "accuracy": baseline["accuracy"],
            "precision_yes": baseline["precision_yes"],
            "recall_yes": baseline["recall_yes"],
            "f1_yes": baseline["f1_yes"],
            "yes_ratio": baseline["yes_ratio"],
            "notes": "No post-hoc correction",
        },
        {
            "method": "Qwen evidence + CLIP no->yes flip (tau=0.26)",
            "accuracy": best["adjusted_accuracy"],
            "precision_yes": best["precision_yes"],
            "recall_yes": best["recall_yes"],
            "f1_yes": best["f1_yes"],
            "yes_ratio": best["yes_ratio"],
            "notes": f"net_correct_gain={best['net_correct_gain']}, flipped={best['flipped_count']}",
        },
    ]

    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("方法汇总表已生成。")
    print(f"输出文件: {output_csv}")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()