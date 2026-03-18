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


def evaluate_with_tau(rows, tau: float):
    valid = [
        r for r in rows
        if r.get("normalized_answer") in ["yes", "no"]
        and r.get("gt_answer") in ["yes", "no"]
        and r.get("clip_pred") in ["yes", "no"]
        and r.get("clip_pos_score") is not None
        and r.get("clip_neg_score") is not None
    ]

    total = len(valid)

    baseline_correct = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])
    baseline_acc = safe_div(baseline_correct, total)

    kept = []
    filtered = []

    for r in valid:
        qwen_pred = r["normalized_answer"]
        clip_pred = r["clip_pred"]
        margin = abs(float(r["clip_pos_score"]) - float(r["clip_neg_score"]))

        # 只过滤 Qwen 预测为 yes，且 CLIP 反对，并且 margin 足够大的样本
        should_filter = (
            qwen_pred == "yes"
            and clip_pred == "no"
            and margin >= tau
        )

        if should_filter:
            filtered.append(r)
        else:
            kept.append(r)

    kept_total = len(kept)
    filtered_total = len(filtered)

    kept_correct = sum(1 for r in kept if r["normalized_answer"] == r["gt_answer"])
    filtered_correct = sum(1 for r in filtered if r["normalized_answer"] == r["gt_answer"])
    filtered_wrong = sum(1 for r in filtered if r["normalized_answer"] != r["gt_answer"])

    wrong_total = sum(1 for r in valid if r["normalized_answer"] != r["gt_answer"])
    correct_total = sum(1 for r in valid if r["normalized_answer"] == r["gt_answer"])

    return {
        "tau": round(tau, 4),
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


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "clip_verify_smoke20.jsonl"
    output_json_path = project_root / "results" / "main" / "clip_yes_only_threshold_sweep_smoke20.json"
    output_csv_path = project_root / "results" / "main" / "clip_yes_only_threshold_sweep_smoke20.csv"

    rows = read_jsonl(input_path)

    tau_list = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    results = []
    for tau in tau_list:
        metrics = evaluate_with_tau(rows, tau)
        results.append(metrics)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(output_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("Yes-only 阈值扫描完成。")
    for r in results:
        print(
            f"tau={r['tau']:.2f} | "
            f"coverage={r['coverage']:.4f} | "
            f"retained_accuracy={r['retained_accuracy']:.4f} | "
            f"wrong_filtered_rate={r['wrong_filtered_rate']:.4f} | "
            f"correctly_filtered_loss={r['correctly_filtered_loss']:.4f}"
        )

    print(f"\nJSON 已保存: {output_json_path}")
    print(f"CSV 已保存: {output_csv_path}")


if __name__ == "__main__":
    main()