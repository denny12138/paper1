from pathlib import Path
import json


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_div(a, b):
    return a / b if b != 0 else 0.0


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "clip_verify_smoke20.jsonl"
    output_path = project_root / "results" / "main" / "clip_filter_smoke20_metrics.json"

    rows = read_jsonl(input_path)
    valid = [
        r for r in rows
        if r.get("normalized_answer") in ["yes", "no"]
        and r.get("gt_answer") in ["yes", "no"]
        and r.get("clip_keep_flag") is not None
    ]

    total = len(valid)

    baseline_correct = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])
    baseline_acc = safe_div(baseline_correct, total)

    kept = [r for r in valid if r["clip_keep_flag"]]
    filtered = [r for r in valid if r["clip_keep_flag"] is False]

    kept_total = len(kept)
    filtered_total = len(filtered)

    kept_correct = sum(1 for r in kept if r["normalized_answer"] == r["gt_answer"])
    filtered_correct = sum(1 for r in filtered if r["normalized_answer"] == r["gt_answer"])
    filtered_wrong = sum(1 for r in filtered if r["normalized_answer"] != r["gt_answer"])

    wrong_total = sum(1 for r in valid if r["normalized_answer"] != r["gt_answer"])
    correct_total = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])

    metrics = {
        "total": total,
        "baseline_accuracy": round(baseline_acc, 4),
        "coverage": round(safe_div(kept_total, total), 4),
        "retained_total": kept_total,
        "filtered_total": filtered_total,
        "retained_accuracy": round(safe_div(kept_correct, kept_total), 4),
        "filtered_wrong": filtered_wrong,
        "filtered_correct": filtered_correct,
        "wrong_total": wrong_total,
        "correct_total": correct_total,
        "wrong_filtered_rate": round(safe_div(filtered_wrong, wrong_total), 4),
        "correctly_filtered_loss": round(safe_div(filtered_correct, correct_total), 4),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("CLIP 过滤评测完成。")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"结果已保存: {output_path}")


if __name__ == "__main__":
    main()