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
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--tau_flip", type=float, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_path = project_root / args.output_jsonl

    rows = read_jsonl(input_path)
    outputs = []
    flipped_count = 0

    for row in rows:
        new_row = dict(row)
        orig_pred = row.get("normalized_answer")
        pos_score = row.get("clip_positive_max_score")

        adjusted = orig_pred
        flipped = False

        if orig_pred == "no" and pos_score is not None and float(pos_score) >= args.tau_flip:
            adjusted = "yes"
            flipped = True
            flipped_count += 1

        new_row["best_tau_flip"] = args.tau_flip
        new_row["adjusted_answer"] = adjusted
        new_row["flipped_no_to_yes"] = flipped
        outputs.append(new_row)

    write_jsonl(outputs, output_path)

    print("最佳翻转结果已生成。")
    print(f"tau_flip: {args.tau_flip}")
    print(f"总样本数: {len(outputs)}")
    print(f"翻转数量: {flipped_count}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()