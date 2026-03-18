from pathlib import Path
import json
import csv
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


def evaluate_with_tau(rows, tau: float):
    valid = [
        r for r in rows
        if r.get("normalized_answer") in ["yes", "no"]
        and r.get("gt_answer") in ["yes", "no"]
        and r.get("clip_positive_max_score") is not None
    ]

    adjusted = []
    flipped_count = 0

    for r in valid:
        pred = r["normalized_answer"]
        pos_score = float(r["clip_positive_max_score"])

        new_pred = pred
        if pred == "no" and pos_score >= tau:
            new_pred = "yes"
            flipped_count += 1

        item = dict(r)
        item["adjusted_answer"] = new_pred
        adjusted.append(item)

    tp = sum(1 for r in adjusted if r["adjusted_answer"] == "yes" and r["gt_answer"] == "yes")
    fp = sum(1 for r in adjusted if r["adjusted_answer"] == "yes" and r["gt_answer"] == "no")
    tn = sum(1 for r in adjusted if r["adjusted_answer"] == "no" and r["gt_answer"] == "no")
    fn = sum(1 for r in adjusted if r["adjusted_answer"] == "no" and r["gt_answer"] == "yes")

    total = len(adjusted)
    accuracy = safe_div(tp + tn, total)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    yes_ratio = safe_div(sum(1 for r in adjusted if r["adjusted_answer"] == "yes"), total)

    baseline_correct = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])
    adjusted_correct = tp + tn

    return {
        "tau_flip": round(tau, 4),
        "total": total,
        "flipped_count": flipped_count,
        "baseline_accuracy": round(safe_div(baseline_correct, total), 4),
        "adjusted_accuracy": round(accuracy, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision_yes": round(precision, 4),
        "recall_yes": round(recall, 4),
        "f1_yes": round(f1, 4),
        "yes_ratio": round(yes_ratio, 4),
        "net_correct_gain": adjusted_correct - baseline_correct,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_json_path = project_root / args.output_json
    output_csv_path = project_root / args.output_csv

    rows = read_jsonl(input_path)
    tau_list = [0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30]

    results = []
    for tau in tau_list:
        results.append(evaluate_with_tau(rows, tau))

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(output_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("No->Yes 翻转阈值扫描完成。")
    for r in results:
        print(
            f"tau_flip={r['tau_flip']:.2f} | "
            f"flipped={r['flipped_count']} | "
            f"adjusted_accuracy={r['adjusted_accuracy']:.4f} | "
            f"precision_yes={r['precision_yes']:.4f} | "
            f"recall_yes={r['recall_yes']:.4f} | "
            f"f1_yes={r['f1_yes']:.4f} | "
            f"net_correct_gain={r['net_correct_gain']}"
        )

    print(f"\nJSON 已保存: {output_json_path}")
    print(f"CSV 已保存: {output_csv_path}")


if __name__ == "__main__":
    main()