from pathlib import Path
import json
from collections import Counter, defaultdict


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
    input_path = project_root / "results" / "main" / "hallusionbench_subset90_answers.jsonl"
    output_path = project_root / "results" / "main" / "hallusionbench_subset90_metrics.json"

    rows = read_jsonl(input_path)

    total = len(rows)
    valid = [r for r in rows if r.get("normalized_answer") in {"0", "1", "2"}]
    errors = sum(1 for r in rows if r.get("error"))
    correct = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])
    acc = round(correct / total, 4) if total else 0.0

    gt_dist = Counter(r["gt_answer"] for r in rows)
    pred_dist = Counter(r.get("normalized_answer") for r in rows)

    by_category = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in rows:
        cat = r["meta"].get("category", "unknown")
        by_category[cat]["total"] += 1
        if r.get("normalized_answer") == r["gt_answer"]:
            by_category[cat]["correct"] += 1

    metrics = {
        "total": total,
        "valid_predictions": len(valid),
        "errors": errors,
        "accuracy": acc,
        "gt_distribution": dict(gt_dist),
        "pred_distribution": dict(pred_dist),
        "category_accuracy": {
            k: round(v["correct"] / v["total"], 4) if v["total"] else 0.0
            for k, v in by_category.items()
        }
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("HallusionBench subset90 评测完成。")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"结果已保存: {output_path}")


if __name__ == "__main__":
    main()