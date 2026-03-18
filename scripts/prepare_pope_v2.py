from pathlib import Path
import json
from common_schema import write_jsonl


def normalize_answer(ans):
    if ans is None:
        return None
    text = str(ans).strip().lower()
    if text in ["yes", "no"]:
        return text
    return text


def main():
    project_root = Path(__file__).resolve().parent.parent
    pope_root = project_root / "data" / "pope" / "raw" / "POPE_official"
    ann_path = pope_root / "POPEv2" / "dataset" / "annotations.json"
    images_root = pope_root / "POPEv2" / "dataset" / "images"
    output_path = project_root / "data" / "pope" / "processed" / "pope_v2.jsonl"

    print("加载 annotations.json ...")
    annotations = json.load(open(ann_path, "r", encoding="utf-8"))
    print(f"原始标注数: {len(annotations)}")

    print("建立本地图片索引 ...")
    image_index = {}
    for p in images_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
            image_index[p.name] = str(p.resolve())

    print(f"本地图片数量: {len(image_index)}")

    records = []
    missing = 0

    for i, ann in enumerate(annotations):
        raw_image_name = str(ann.get("image_name", "")).strip()
        image_name = Path(raw_image_name).name
        image_path = image_index.get(image_name)

        if image_path is None:
            missing += 1

        record = {
            "sample_id": f"popev2_{i:06d}",
            "dataset_name": "pope_v2",
            "image_path": image_path,
            "question": ann.get("query"),
            "gt_answer": normalize_answer(ann.get("label")),
            "question_type": "yesno",
            "meta": {
                "split_category": "pope_v2",
                "image_id": ann.get("image_id"),
                "image_name": raw_image_name,
                "target_object": ann.get("target_object"),
            }
        }
        records.append(record)

    write_jsonl(records, output_path)

    print(f"[完成] 输出文件: {output_path}")
    print(f"输出样本数: {len(records)}")
    print(f"缺失 image_path 数量: {missing}")
    if records:
        print("首条样本预览:")
        print(records[0])


if __name__ == "__main__":
    main()