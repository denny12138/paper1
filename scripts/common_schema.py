from pathlib import Path
import json
from typing import Dict, Any


REQUIRED_FIELDS = [
    "sample_id",
    "dataset_name",
    "image_path",
    "question",
    "gt_answer",
    "question_type",
    "meta",
]


def ensure_parent_dir(file_path: str | Path) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {}
    for key in REQUIRED_FIELDS:
        if key not in record:
            if key == "meta":
                normalized[key] = {}
            else:
                normalized[key] = None
        else:
            normalized[key] = record[key]
    return normalized


def write_jsonl(records, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(normalize_record(record), ensure_ascii=False) + "\n")


def read_jsonl(input_path: str | Path):
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)