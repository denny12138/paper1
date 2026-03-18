from pathlib import Path
import json
import argparse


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_jsonl", type=str, required=True)
    parser.add_argument("--answers_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / args.data_jsonl
    ans_path = project_root / args.answers_jsonl
    out_path = project_root / args.output_jsonl

    data_rows = read_jsonl(data_path)
    ans_rows = read_jsonl(ans_path)

    ans_map = {r["sample_id"]: r for r in ans_rows}

    merged = []
    missing_answers = 0

    for row in data_rows:
        sid = row["sample_id"]
        ans = ans_map.get(sid)

        merged_row = dict(row)

        if ans is None:
            missing_answers += 1
            merged_row["raw_answer"] = None
            merged_row["normalized_answer"] = None
            merged_row["latency_sec"] = None
            merged_row["model_name"] = None
            merged_row["error"] = "missing_answer_record"
        else:
            merged_row["raw_answer"] = ans.get("raw_answer")
            merged_row["normalized_answer"] = ans.get("normalized_answer")
            merged_row["latency_sec"] = ans.get("latency_sec")
            merged_row["model_name"] = ans.get("model_name")
            merged_row["error"] = ans.get("error")

        merged.append(merged_row)

    write_jsonl(merged, out_path)

    print("合并完成。")
    print(f"原始样本数: {len(data_rows)}")
    print(f"回答样本数: {len(ans_rows)}")
    print(f"missing_answers: {missing_answers}")
    print(f"输出文件: {out_path}")


if __name__ == "__main__":
    main()