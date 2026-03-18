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


def safe_div(a, b):
    return a / b if b != 0 else 0.0


def evaluate_file(path: Path):
    rows = read_jsonl(path)
    valid = [r for r in rows if r.get("normalized_answer") in ["yes", "no"] and r.get("gt_answer") in ["yes", "no"]]

    tp = sum(1 for r in valid if r["normalized_answer"] == "yes" and r["gt_answer"] == "yes")
    fp = sum(1 for r in valid if r["normalized_answer"] == "yes" and r["gt_answer"] == "no")
    tn = sum(1 for r in valid if r["normalized_answer"] == "no" and r["gt_answer"] == "no")
    fn = sum(1 for r in valid if r["normalized_answer"] == "no" and r["gt_answer"] == "yes")

    total = len(valid)
    accuracy = safe_div(tp + tn, total)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    yes_ratio = safe_div(sum(1 for r in valid if r["normalized_answer"] == "yes"), total)
    avg_latency = safe_div(sum(r.get("latency_sec", 0) for r in valid if r.get("latency_sec") is not None), total)

    prompt_mode = valid[0].get("prompt_mode") if valid else path.stem

    return {
        "file_name": path.name,
        "prompt_mode": prompt_mode,
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision_yes": round(precision, 4),
        "recall_yes": round(recall, 4),
        "f1_yes": round(f1, 4),
        "yes_ratio": round(yes_ratio, 4),
        "avg_latency_sec": round(avg_latency, 4),
    }


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "results" / "ablation"
    output_json = project_root / "results" / "ablation" / "prompt_ablation_eval200.json"
    output_csv = project_root / "results" / "ablation" / "prompt_ablation_eval200.csv"

    files = sorted(input_dir.glob("qwen_*_eval200.jsonl"))
    if not files:
        raise FileNotFoundError(f"未找到文件: {input_dir}\\qwen_*_eval200.jsonl")

    results = [evaluate_file(p) for p in files]

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("Prompt 消融评测完成。")
    for r in results:
        print(
            f"prompt_mode={r['prompt_mode']} | "
            f"accuracy={r['accuracy']:.4f} | "
            f"precision_yes={r['precision_yes']:.4f} | "
            f"recall_yes={r['recall_yes']:.4f} | "
            f"f1_yes={r['f1_yes']:.4f} | "
            f"yes_ratio={r['yes_ratio']:.4f}"
        )

    print(f"\nJSON 已保存: {output_json}")
    print(f"CSV 已保存: {output_csv}")


if __name__ == "__main__":
    main()