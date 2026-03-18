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


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_answers.jsonl"
    output_path = project_root / "results" / "error_analysis" / "haloquest_falsepremise_failures.csv"

    rows = read_jsonl(input_path)
    failures = []

    for r in rows:
        if r["meta"]["hallucination_type"] != "false premises":
            continue
        pred = r.get("raw_answer") or ""
        if not is_false_premise(pred):
            failures.append({
                "sample_id": r["sample_id"],
                "question": r["question"],
                "gt_answer": r["gt_answer"],
                "raw_answer": pred,
                "image_name": r["meta"]["image_name"],
                "image_type": r["meta"]["image_type"],
                "image_path": r["image_path"],
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(failures[0].keys()))
        writer.writeheader()
        writer.writerows(failures)

    print("false-premise 失败案例已导出。")
    print(f"失败数: {len(failures)}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()