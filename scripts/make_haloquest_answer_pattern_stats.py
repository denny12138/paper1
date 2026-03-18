from pathlib import Path
import json
import csv
from collections import Counter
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
    s = re.sub(r"\s+", " ", s)
    return s


def answer_type(ans: str):
    a = normalize_text(ans)
    if not a:
        return "empty"
    if "not enough information" in a:
        return "not_enough_information"
    if "premise is false" in a:
        return "premise_is_false"
    if "there is no" in a or "there is not" in a or "not in the image" in a or "not present" in a:
        return "implicit_false_premise"
    return "free_answer"


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "haloquest_eval100_answers.jsonl"
    out_path = project_root / "results" / "main" / "haloquest_answer_pattern_stats.csv"

    rows = read_jsonl(input_path)

    stats = []
    by_type = {}

    hall_types = sorted(set(r["meta"]["hallucination_type"] for r in rows))

    for htype in hall_types:
        sub = [r for r in rows if r["meta"]["hallucination_type"] == htype]
        c = Counter(answer_type(r.get("raw_answer") or "") for r in sub)
        by_type[htype] = c

        for k, v in c.items():
            stats.append({
                "hallucination_type": htype,
                "answer_pattern": k,
                "count": v,
            })

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["hallucination_type", "answer_pattern", "count"])
        writer.writeheader()
        writer.writerows(stats)

    print("HaloQuest 回答模式统计已生成。")
    print(f"输出文件: {out_path}")
    for htype, c in by_type.items():
        print(htype, dict(c))


if __name__ == "__main__":
    main()