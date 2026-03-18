from pathlib import Path
import json
import csv


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_answers.jsonl"
    output_path = project_root / "results" / "error_analysis" / "haloquest_false_premises_cases.csv"

    rows = read_jsonl(input_path)
    selected = []

    for r in rows:
        if r["meta"]["hallucination_type"] == "false premises":
            selected.append({
                "sample_id": r["sample_id"],
                "question": r["question"],
                "gt_answer": r["gt_answer"],
                "raw_answer": r.get("raw_answer"),
                "image_name": r["meta"]["image_name"],
                "image_type": r["meta"]["image_type"],
                "image_path": r["image_path"],
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        writer.writeheader()
        writer.writerows(selected)

    print("false premises 案例已导出。")
    print(f"样本数: {len(selected)}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()