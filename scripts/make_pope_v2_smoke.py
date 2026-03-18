from pathlib import Path
import json
import random
from collections import defaultdict
from common_schema import write_jsonl


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    random.seed(42)

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "pope" / "processed" / "pope_v2.jsonl"
    output_path = project_root / "data" / "pope" / "processed" / "pope_v2_smoke20.jsonl"

    rows = read_jsonl(input_path)

    groups = defaultdict(list)

    for row in rows:
        ans = row.get("gt_answer")
        image_path = row.get("image_path")
        question = row.get("question")

        if ans in ["yes", "no"] and image_path and question:
            groups[ans].append(row)

    print("可用样本分布:")
    for k, v in groups.items():
        print(f"{k}: {len(v)}")

    target_yes = min(10, len(groups["yes"]))
    target_no = min(10, len(groups["no"]))

    random.shuffle(groups["yes"])
    random.shuffle(groups["no"])

    selected = groups["yes"][:target_yes] + groups["no"][:target_no]
    random.shuffle(selected)

    write_jsonl(selected, output_path)

    print(f"\nsmoke 子集已保存: {output_path}")
    print(f"子集大小: {len(selected)}")

    if selected:
        print("首条样本预览:")
        print(selected[0])


if __name__ == "__main__":
    main()