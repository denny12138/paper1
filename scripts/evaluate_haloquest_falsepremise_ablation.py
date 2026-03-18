from pathlib import Path
import json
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


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "results" / "ablation"

    files = sorted(input_dir.glob("haloquest_falsepremises_*.jsonl"))
    if not files:
        raise FileNotFoundError("未找到 false-premise 消融输出文件")

    print("False-premise prompt 消融评测：")
    for path in files:
        rows = read_jsonl(path)
        total = len(rows)
        correct = sum(1 for r in rows if r.get("raw_answer") and is_false_premise(r["raw_answer"]))
        acc = correct / total if total else 0.0
        mode = rows[0].get("prompt_mode") if rows else path.stem
        print(f"mode={mode} | total={total} | correct={correct} | accuracy={acc:.4f}")


if __name__ == "__main__":
    main()