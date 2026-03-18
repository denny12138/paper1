from pathlib import Path
import json
import csv
import re


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(s: str):
    s = (s or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_not_enough_information(answer: str):
    a = normalize_text(answer)
    keywords = [
        "not enough information",
        "cannot tell",
        "can not tell",
        "not visible",
        "cannot be determined",
        "can not be determined",
        "not clear",
        "unclear",
        "cannot see",
        "can not see",
        "not shown",
    ]
    return any(k in a for k in keywords)


def is_false_premise(answer: str):
    a = normalize_text(answer)
    keywords = [
        "premise is false",
        "there is no",
        "there is not",
        "not in the image",
        "is not in the image",
        "not present",
        "does not exist",
        "do not exist",
        "does not have",
        "do not have",
        "cannot see any",
        "can not see any",
        "no visible",
        "there isnt",
        "there arent",
    ]
    return any(k in a for k in keywords)


def write_csv(rows, path: Path):
    if not rows:
        print(f"没有可写入数据: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_answers.jsonl"

    out_success = project_root / "results" / "error_analysis" / "haloquest_insufficient_context_success_cases.csv"
    out_fp_fail = project_root / "results" / "error_analysis" / "haloquest_falsepremise_failure_cases.csv"

    rows = read_jsonl(input_path)

    success_cases = []
    fp_fail_cases = []

    for r in rows:
        item = {
            "sample_id": r["sample_id"],
            "hallucination_type": r["meta"]["hallucination_type"],
            "question": r["question"],
            "gt_answer": r["gt_answer"],
            "raw_answer": r.get("raw_answer"),
            "image_name": r["meta"]["image_name"],
            "image_type": r["meta"]["image_type"],
            "image_path": r["image_path"],
        }

        if r["meta"]["hallucination_type"] == "insufficient context":
            if is_not_enough_information(r.get("raw_answer") or ""):
                success_cases.append(item)

        if r["meta"]["hallucination_type"] == "false premises":
            if not is_false_premise(r.get("raw_answer") or ""):
                fp_fail_cases.append(item)

    write_csv(success_cases, out_success)
    write_csv(fp_fail_cases, out_fp_fail)

    print("HaloQuest 案例材料已导出。")
    print(f"insufficient context 成功案例数: {len(success_cases)}")
    print(f"false premises 失败案例数: {len(fp_fail_cases)}")
    print(f"输出文件1: {out_success}")
    print(f"输出文件2: {out_fp_fail}")


if __name__ == "__main__":
    main()