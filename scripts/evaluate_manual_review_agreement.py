from pathlib import Path
import csv


def main():
    project_root = Path(__file__).resolve().parent.parent

    # 优先读取带 review_image_name 的新表
    input_path = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_30_with_files.csv"

    # 如果你实际上填写的是旧表，也可以改成下面这一行
    # input_path = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_30.csv"

    rows = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    valid = [r for r in rows if r["human_label"].strip()]
    agree = sum(1 for r in valid if r["auto_rule_label"].strip() == r["human_label"].strip())
    disagree = total = len(valid) - agree
    total = len(valid)
    rate = agree / total if total else 0.0

    print("人工复核一致性统计完成。")
    print(f"输入文件: {input_path}")
    print(f"已填写样本数: {total}")
    print(f"一致数: {agree}")
    print(f"不一致数: {disagree}")
    print(f"一致率: {rate:.4f}")

    # 打印不一致样本，方便你回头检查
    mismatches = [r for r in valid if r["auto_rule_label"].strip() != r["human_label"].strip()]
    if mismatches:
        print("\n不一致样本如下：")
        for r in mismatches:
            print("-" * 60)
            print("sample_id:", r.get("sample_id", ""))
            print("hallucination_type:", r.get("hallucination_type", ""))
            print("question:", r.get("question", ""))
            print("raw_answer:", r.get("raw_answer", ""))
            print("auto_rule_label:", r.get("auto_rule_label", ""))
            print("human_label:", r.get("human_label", ""))
            print("notes:", r.get("notes", ""))


if __name__ == "__main__":
    main()