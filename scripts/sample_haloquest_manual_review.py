from pathlib import Path
import json
import csv
import random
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


def auto_label(row):
    h = row["meta"]["hallucination_type"]
    ans = row.get("raw_answer") or ""

    if h == "insufficient context":
        return "correct" if is_not_enough_information(ans) else "incorrect"
    if h == "false premises":
        return "correct" if is_false_premise(ans) else "incorrect"
    return "check_manually"


def main():
    random.seed(42)

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval200_answers.jsonl"
    output_path = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_30.csv"

    rows = read_jsonl(input_path)

    groups = {
        "insufficient context": [],
        "false premises": [],
        "visual challenge": [],
    }

    for r in rows:
        h = r["meta"]["hallucination_type"]
        if h in groups:
            groups[h].append(r)

    sampled = []
    for htype, items in groups.items():
        random.shuffle(items)
        sampled.extend(items[:10])

    out_rows = []
    for r in sampled:
        out_rows.append({
            "sample_id": r["sample_id"],
            "hallucination_type": r["meta"]["hallucination_type"],
            "question": r["question"],
            "gt_answer": r["gt_answer"],
            "raw_answer": r.get("raw_answer"),
            "auto_rule_label": auto_label(r),
            "human_label": "",
            "notes": "",
            "image_path": r["image_path"],
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print("人工复核样本已导出。")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()