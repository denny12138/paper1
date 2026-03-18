from pathlib import Path
import json
import random


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_image_path(hb_root: Path, filename: str):
    candidates = [
        hb_root / filename,
        hb_root / "hallusion_bench" / filename,
        hb_root / "hallusion_bench" / "VD" / filename,
        hb_root / "hallusion_bench" / "VS" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    return None


def main():
    random.seed(42)

    project_root = Path(__file__).resolve().parent.parent
    hb_root = project_root / "data" / "hallusionbench" / "raw" / "HallusionBench"
    json_path = hb_root / "HallusionBench.json"
    output_path = project_root / "data" / "hallusionbench" / "processed" / "hallusionbench_subset50.jsonl"

    data = read_json(json_path)

    valid = []
    missing = 0

    for i, row in enumerate(data):
        filename = str(row.get("filename", "")).strip()
        gt_answer = str(row.get("gt_answer", "")).strip()
        question = str(row.get("question", "")).strip()

        if not filename or not question or gt_answer not in {"0", "1", "2"}:
            continue

        image_path = resolve_image_path(hb_root, filename)
        if image_path is None:
            missing += 1
            continue

        valid.append({
            "sample_id": f"hallusionbench_{i:06d}",
            "dataset_name": "hallusionbench",
            "image_path": str(image_path),
            "question": question,
            "gt_answer": gt_answer,
            "question_type": "yesno_uncertain",
            "meta": {
                "category": row.get("category"),
                "subcategory": row.get("subcategory"),
                "visual_input": row.get("visual_input"),
                "set_id": row.get("set_id"),
                "figure_id": row.get("figure_id"),
                "question_id": row.get("question_id"),
                "gt_answer_details": row.get("gt_answer_details"),
                "filename": filename,
            }
        })

    print(f"原始样本数: {len(data)}")
    print(f"可用样本数: {len(valid)}")
    print(f"缺图样本数: {missing}")

    random.shuffle(valid)
    subset = valid[:50]

    write_jsonl(subset, output_path)

    print("\nHallusionBench subset50 已保存。")
    print(f"输出文件: {output_path}")
    print(f"子集大小: {len(subset)}")
    if subset:
        print("首条样本预览:")
        print(subset[0])


if __name__ == "__main__":
    main()