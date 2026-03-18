from pathlib import Path
import json
from common_schema import write_jsonl


QUESTION_KEYS = ["question", "text", "prompt", "query"]
ANSWER_KEYS = ["label", "answer", "gt_answer", "target"]
ID_KEYS = ["question_id", "sample_id", "id"]
IMAGE_REF_KEYS = ["image", "image_id", "img_id", "coco_id", "image_idx"]


def load_json_or_jsonl(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for k in ["data", "annotations", "items", "samples"]:
                if k in data and isinstance(data[k], list):
                    return data[k]
            return [data]
    except json.JSONDecodeError:
        pass

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def pick_first(existing_dict, keys):
    for key in keys:
        if key in existing_dict and existing_dict[key] is not None:
            return existing_dict[key]
    return None


def normalize_answer(ans):
    if ans is None:
        return None
    return str(ans).strip().lower()


def detect_split_category(file_name: str):
    lower_name = file_name.lower()
    if "random" in lower_name:
        return "random"
    if "popular" in lower_name:
        return "popular"
    if "adversarial" in lower_name:
        return "adversarial"
    return "unknown"


def add_alias(index: dict, alias: str, real_path: str):
    if alias:
        index[alias] = real_path


def build_local_image_index(images_root: Path):
    """
    为同一张图片建立多种别名，解决：
    1. 000000310196.jpg
    2. COCO_val2014_000000310196.jpg
    3. COCO_train2014_000000310196.jpg
    4. 000000310196
    """
    index = {}

    if not images_root.exists():
        return index

    for p in images_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
            continue

        real_path = str(p.resolve())
        name = p.name
        stem = p.stem

        add_alias(index, name, real_path)
        add_alias(index, stem, real_path)

        add_alias(index, f"COCO_val2014_{name}", real_path)
        add_alias(index, f"COCO_train2014_{name}", real_path)
        add_alias(index, f"/images/{name}", real_path)

    return index


def resolve_image_path(example, local_image_index):
    image_ref = pick_first(example, IMAGE_REF_KEYS)
    if image_ref is None:
        return None

    if isinstance(image_ref, dict):
        if "path" in image_ref:
            image_ref = image_ref["path"]
        elif "file_name" in image_ref:
            image_ref = image_ref["file_name"]
        elif "image_name" in image_ref:
            image_ref = image_ref["image_name"]
        elif "image_id" in image_ref:
            image_ref = image_ref["image_id"]

    image_ref = str(image_ref).strip()

    # 直接命中
    if image_ref in local_image_index:
        return local_image_index[image_ref]

    # 取 basename 再试
    base_name = Path(image_ref).name
    if base_name in local_image_index:
        return local_image_index[base_name]

    # 去掉 COCO 前缀再试
    if base_name.startswith("COCO_val2014_"):
        stripped = base_name.replace("COCO_val2014_", "", 1)
        if stripped in local_image_index:
            return local_image_index[stripped]
        if Path(stripped).stem in local_image_index:
            return local_image_index[Path(stripped).stem]

    if base_name.startswith("COCO_train2014_"):
        stripped = base_name.replace("COCO_train2014_", "", 1)
        if stripped in local_image_index:
            return local_image_index[stripped]
        if Path(stripped).stem in local_image_index:
            return local_image_index[Path(stripped).stem]

    # stem 再试
    stem = Path(base_name).stem
    if stem in local_image_index:
        return local_image_index[stem]

    return None


def convert_one(example, idx, split_category, source_file, local_image_index):
    question = pick_first(example, QUESTION_KEYS)
    answer = pick_first(example, ANSWER_KEYS)
    sample_id = pick_first(example, ID_KEYS)
    image_path = resolve_image_path(example, local_image_index)

    record = {
        "sample_id": str(sample_id) if sample_id is not None else f"{split_category}_{idx:06d}",
        "dataset_name": "pope",
        "image_path": image_path,
        "question": question,
        "gt_answer": normalize_answer(answer),
        "question_type": "yesno",
        "meta": {
            "split_category": split_category,
            "source_file": source_file,
            "raw_keys": list(example.keys()),
            "raw_example": {k: str(v)[:300] for k, v in example.items()},
        },
    }
    return record


def main():
    project_root = Path(__file__).resolve().parent.parent
    pope_root = project_root / "data" / "pope" / "raw" / "POPE_official"
    output_root = project_root / "data" / "pope" / "processed"
    output_root.mkdir(parents=True, exist_ok=True)

    images_root = pope_root / "POPEv2" / "dataset" / "images"
    coco_output_root = pope_root / "output" / "coco"

    print("建立本地图片索引 ...")
    local_image_index = build_local_image_index(images_root)
    print(f"本地图片索引数量: {len(local_image_index)}")

    input_files = sorted(coco_output_root.glob("*.json"))
    print("待处理文件:")
    for p in input_files:
        print(" -", p.name)

    for input_file in input_files:
        split_category = detect_split_category(input_file.name)
        raw_records = load_json_or_jsonl(input_file)

        print(f"\n处理文件: {input_file.name}")
        print(f"原始样本数: {len(raw_records)}")

        converted = []
        for idx, example in enumerate(raw_records):
            rec = convert_one(
                example=example,
                idx=idx,
                split_category=split_category,
                source_file=input_file.name,
                local_image_index=local_image_index,
            )
            converted.append(rec)

        output_path = output_root / f"pope_coco_{split_category}.jsonl"
        write_jsonl(converted, output_path)

        missing_images = sum(1 for x in converted if not x["image_path"])
        print(f"[完成] 输出文件: {output_path}")
        print(f"缺失 image_path 数量: {missing_images}")

        if converted:
            print("首条样本预览:")
            print(converted[0])

    print("\nPOPE 官方数据转换完成。")


if __name__ == "__main__":
    main()