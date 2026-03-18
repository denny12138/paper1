from pathlib import Path
import json
import csv


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "results" / "main" / "best_flip_eval200_tau026.jsonl"
    good_csv = project_root / "results" / "error_analysis" / "flip_corrected_cases_tau026.csv"
    bad_csv = project_root / "results" / "error_analysis" / "flip_wrong_cases_tau026.csv"

    rows = read_jsonl(input_path)

    corrected = []
    worsened = []

    for r in rows:
        if not r.get("flipped_no_to_yes"):
            continue

        item = {
            "sample_id": r.get("sample_id"),
            "question": r.get("question"),
            "gt_answer": r.get("gt_answer"),
            "original_answer": r.get("normalized_answer"),
            "adjusted_answer": r.get("adjusted_answer"),
            "clip_positive_max_score": r.get("clip_positive_max_score"),
            "target_object": r.get("meta", {}).get("target_object"),
            "image_path": r.get("image_path"),
        }

        if r.get("normalized_answer") != r.get("gt_answer") and r.get("adjusted_answer") == r.get("gt_answer"):
            corrected.append(item)

        if r.get("normalized_answer") == r.get("gt_answer") and r.get("adjusted_answer") != r.get("gt_answer"):
            worsened.append(item)

    good_csv.parent.mkdir(parents=True, exist_ok=True)

    if corrected:
        with open(good_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(corrected[0].keys()))
            writer.writeheader()
            writer.writerows(corrected)

    if worsened:
        with open(bad_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(worsened[0].keys()))
            writer.writeheader()
            writer.writerows(worsened)

    print("翻转案例分析完成。")
    print(f"纠正成功案例数: {len(corrected)}")
    print(f"纠正失败/误翻案例数: {len(worsened)}")
    print(f"成功案例文件: {good_csv}")
    print(f"失败案例文件: {bad_csv}")


if __name__ == "__main__":
    main()