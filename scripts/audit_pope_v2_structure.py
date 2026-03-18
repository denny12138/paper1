from pathlib import Path
import json
import csv
from collections import defaultdict, Counter


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def basename_only(path_str):
    return Path(path_str).name if path_str else None


def write_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "pope" / "processed" / "pope_v2.jsonl"

    rows = read_jsonl(input_path)
    print(f"总样本数: {len(rows)}")

    # 1) 审计 (image_basename, target_object) 是否对应多个标签
    pair_map = defaultdict(list)

    for r in rows:
        image_base = basename_only(r.get("image_path"))
        target_object = r.get("meta", {}).get("target_object")
        gt = r.get("gt_answer")

        key = (image_base, target_object)
        pair_map[key].append({
            "sample_id": r.get("sample_id"),
            "image_path": r.get("image_path"),
            "image_base": image_base,
            "target_object": target_object,
            "gt_answer": gt,
            "question": r.get("question"),
        })

    contradictory_pairs = []
    duplicated_pairs = []
    label_pattern_counter = Counter()

    for key, items in pair_map.items():
        labels = sorted(set(x["gt_answer"] for x in items))
        count = len(items)

        if count > 1:
            duplicated_pairs.append({
                "image_base": key[0],
                "target_object": key[1],
                "count": count,
                "labels": "|".join(labels),
            })

        label_pattern_counter[f"count={count}, labels={labels}"] += 1

        if len(labels) > 1:
            for item in items:
                contradictory_pairs.append(item)

    dup_out = project_root / "results" / "full1000" / "audit_duplicate_pairs.csv"
    contra_out = project_root / "results" / "full1000" / "audit_contradictory_pairs.csv"
    summary_out = project_root / "results" / "full1000" / "audit_pair_pattern_summary.csv"

    write_csv(duplicated_pairs, dup_out)
    write_csv(contradictory_pairs, contra_out)

    summary_rows = [{"pattern": k, "count": v} for k, v in label_pattern_counter.items()]
    write_csv(summary_rows, summary_out)

    print(f"\n重复 pair 数: {len(duplicated_pairs)}")
    print(f"矛盾 pair 样本数: {len(contradictory_pairs)}")
    print(f"重复 pair 文件: {dup_out}")
    print(f"矛盾 pair 文件: {contra_out}")
    print(f"pair 模式汇总文件: {summary_out}")

    print("\nTop pair patterns:")
    for k, v in label_pattern_counter.most_common(10):
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()