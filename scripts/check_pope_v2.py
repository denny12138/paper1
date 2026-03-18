from pathlib import Path
import json
import csv
from collections import Counter
from PIL import Image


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
    input_path = project_root / "data" / "pope" / "processed" / "pope_v2.jsonl"
    report_path = project_root / "results" / "main" / "pope_v2_data_report.json"
    preview_csv_path = project_root / "results" / "main" / "pope_v2_preview.csv"

    rows = read_jsonl(input_path)
    total = len(rows)

    missing_image_path = 0
    missing_question = 0
    missing_answer = 0
    invalid_answer = 0
    file_not_exists = 0
    broken_image = 0

    answer_counter = Counter()
    qtype_counter = Counter()

    bad_cases = []
    preview_rows = []

    for i, row in enumerate(rows):
        image_path = row.get("image_path")
        question = row.get("question")
        gt_answer = row.get("gt_answer")
        question_type = row.get("question_type")

        if not image_path:
            missing_image_path += 1
        if not question:
            missing_question += 1
        if not gt_answer:
            missing_answer += 1

        if gt_answer not in ["yes", "no"]:
            invalid_answer += 1

        if gt_answer:
            answer_counter[gt_answer] += 1
        if question_type:
            qtype_counter[question_type] += 1

        image_ok = False
        image_size = None

        if image_path:
            p = Path(image_path)
            if not p.exists():
                file_not_exists += 1
            else:
                try:
                    with Image.open(p) as img:
                        image_size = img.size
                    image_ok = True
                except Exception as e:
                    broken_image += 1
                    if len(bad_cases) < 10:
                        bad_cases.append({
                            "sample_id": row.get("sample_id"),
                            "reason": f"broken_image: {e}",
                            "image_path": image_path
                        })

        if len(preview_rows) < 20:
            preview_rows.append({
                "sample_id": row.get("sample_id"),
                "question": question,
                "gt_answer": gt_answer,
                "question_type": question_type,
                "image_path": image_path,
                "image_ok": image_ok,
                "image_size": image_size,
            })

        if len(bad_cases) < 10:
            if not question:
                bad_cases.append({
                    "sample_id": row.get("sample_id"),
                    "reason": "missing_question"
                })
            elif gt_answer not in ["yes", "no"]:
                bad_cases.append({
                    "sample_id": row.get("sample_id"),
                    "reason": f"invalid_answer: {gt_answer}"
                })

    report = {
        "input_path": str(input_path),
        "total_samples": total,
        "missing_image_path": missing_image_path,
        "missing_question": missing_question,
        "missing_answer": missing_answer,
        "invalid_answer": invalid_answer,
        "file_not_exists": file_not_exists,
        "broken_image": broken_image,
        "answer_distribution": dict(answer_counter),
        "question_type_distribution": dict(qtype_counter),
        "bad_cases_preview": bad_cases,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(preview_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "question",
                "gt_answer",
                "question_type",
                "image_path",
                "image_ok",
                "image_size",
            ],
        )
        writer.writeheader()
        writer.writerows(preview_rows)

    print("POPE_v2 数据检查完成。")
    print(f"总样本数: {total}")
    print(f"missing_image_path: {missing_image_path}")
    print(f"missing_question: {missing_question}")
    print(f"missing_answer: {missing_answer}")
    print(f"invalid_answer: {invalid_answer}")
    print(f"file_not_exists: {file_not_exists}")
    print(f"broken_image: {broken_image}")
    print(f"answer_distribution: {dict(answer_counter)}")
    print(f"question_type_distribution: {dict(qtype_counter)}")
    print(f"报告已保存: {report_path}")
    print(f"预览 CSV 已保存: {preview_csv_path}")


if __name__ == "__main__":
    main()