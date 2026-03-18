from pathlib import Path
import pandas as pd
import json


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "haloquest" / "raw" / "haloquest_official" / "haloquest-eval.csv"
    image_dir = project_root / "data" / "haloquest" / "images" / "eval"
    output_path = project_root / "data" / "haloquest" / "processed" / "haloquest_eval.jsonl"

    df = pd.read_csv(csv_path)
    rows = []

    missing_image = 0

    for i, row in df.iterrows():
        image_name = str(row["image_name"]).strip()
        image_path = image_dir / image_name

        if not image_path.exists():
            missing_image += 1
            image_path_value = None
        else:
            image_path_value = str(image_path)

        item = {
            "sample_id": f"haloquest_eval_{i:06d}",
            "dataset_name": "haloquest",
            "image_path": image_path_value,
            "question": str(row["question"]).strip(),
            "gt_answer": str(row["groundtruth responses"]).strip(),
            "question_type": "freeform",
            "meta": {
                "row_id": int(row["Unnamed: 0"]),
                "image_name": image_name,
                "url": str(row["url"]).strip(),
                "image_type": str(row["image type"]).strip(),
                "hallucination_type": str(row["hallucination type"]).strip(),
                "split": str(row["split"]).strip(),
            },
        }
        rows.append(item)

    write_jsonl(rows, output_path)

    print("HaloQuest eval 转换完成。")
    print(f"总样本数: {len(rows)}")
    print(f"缺失 image_path 数: {missing_image}")
    print(f"输出文件: {output_path}")
    if rows:
        print("首条预览:")
        print(rows[0])


if __name__ == "__main__":
    main()