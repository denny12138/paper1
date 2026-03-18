from pathlib import Path
import json
import argparse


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    out_path = project_root / args.output_json

    rows = read_jsonl(input_path)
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

    metrics = {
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("评测完成。")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()