from pathlib import Path
import json
import random
from collections import defaultdict


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    random.seed(42)

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "haloquest" / "processed" / "haloquest_eval.jsonl"
    output_path = project_root / "data" / "haloquest" / "processed" / "haloquest_eval100.jsonl"

    rows = read_jsonl(input_path)

    groups = defaultdict(list)
    for row in rows:
        if row.get("image_path"):
            htype = row.get("meta", {}).get("hallucination_type", "unknown")
            groups[htype].append(row)

    print("可用样本分布:")
    for k, v in groups.items():
        print(f"{k}: {len(v)}")

    selected = []
    target_total = 100
    group_names = list(groups.keys())
    per_group = target_total // len(group_names)

    for g in group_names:
        random.shuffle(groups[g])
        selected.extend(groups[g][:per_group])

    remaining = target_total - len(selected)
    leftovers = []
    for g in group_names:
        leftovers.extend(groups[g][per_group:])

    random.shuffle(leftovers)
    selected.extend(leftovers[:remaining])

    random.shuffle(selected)
    write_jsonl(selected, output_path)

    print(f"\nHaloQuest eval100 已保存: {output_path}")
    print(f"子集大小: {len(selected)}")
    if selected:
        print("首条样本预览:")
        print(selected[0])


if __name__ == "__main__":
    main()