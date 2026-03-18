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


def evaluate_rows(rows):
    total = len(rows)
    valid = [r for r in rows if r.get("normalized_answer") in {"0", "1", "2"}]
    errors = sum(1 for r in rows if r.get("error"))
    correct = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])
    acc = round(correct / total, 4) if total else 0.0

    pred_dist = Counter(r.get("normalized_answer") for r in rows)
    gt_dist = Counter(r["gt_answer"] for r in rows)

    by_category = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in rows:
        cat = r["meta"].get("category", "unknown")
        by_category[cat]["total"] += 1
        if r.get("normalized_answer") == r["gt_answer"]:
            by_category[cat]["correct"] += 1

    avg_latency = round(
        sum(r["latency_sec"] for r in rows if r.get("latency_sec") is not None) / total,
        4
    ) if total else 0.0

    return {
        "total": total,
        "valid_predictions": len(valid),
        "errors": errors,
        "accuracy": acc,
        "gt_distribution": dict(gt_dist),
        "pred_distribution": dict(pred_dist),
        "yes_rate": round(pred_dist.get("1", 0) / total, 4) if total else 0.0,
        "no_rate": round(pred_dist.get("0", 0) / total, 4) if total else 0.0,
        "uncertain_rate": round(pred_dist.get("2", 0) / total, 4) if total else 0.0,
        "avg_latency_sec": avg_latency,
        "category_accuracy": {
            k: round(v["correct"] / v["total"], 4) if v["total"] else 0.0
            for k, v in by_category.items()
        }
    }


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "results" / "ablation"
    output_json = input_dir / "hallusionbench_prompt_ablation_subset90.json"

    file_map = {
        "baseline": input_dir / "hallusionbench_baseline_subset90_answers.jsonl",
        "uncertain_strict": input_dir / "hallusionbench_uncertain_strict_subset90_answers.jsonl",
        "uncertain_permissive": input_dir / "hallusionbench_uncertain_permissive_subset90_answers.jsonl",
    }

    summary = []

    for mode, path in file_map.items():
        rows = read_jsonl(path)
        metrics = evaluate_rows(rows)
        metrics["prompt_mode"] = mode
        summary.append(metrics)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("HallusionBench prompt 消融评测完成。")
    for row in summary:
        print(
            f"prompt_mode={row['prompt_mode']} | "
            f"accuracy={row['accuracy']:.4f} | "
            f"yes_rate={row['yes_rate']:.4f} | "
            f"no_rate={row['no_rate']:.4f} | "
            f"uncertain_rate={row['uncertain_rate']:.4f} | "
            f"pred_distribution={row['pred_distribution']}"
        )

    print(f"\nJSON 已保存: {output_json}")


if __name__ == "__main__":
    main()