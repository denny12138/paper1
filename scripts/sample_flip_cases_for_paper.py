from pathlib import Path
import csv
import random


def read_csv(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def write_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    random.seed(42)
    project_root = Path(__file__).resolve().parent.parent

    corrected_path = project_root / "results" / "error_analysis" / "flip_corrected_cases_tau026.csv"
    wrong_path = project_root / "results" / "error_analysis" / "flip_wrong_cases_tau026.csv"

    corrected_rows = read_csv(corrected_path)
    wrong_rows = read_csv(wrong_path)

    corrected_sample = random.sample(corrected_rows, min(8, len(corrected_rows)))
    wrong_sample = random.sample(wrong_rows, min(8, len(wrong_rows)))

    corrected_out = project_root / "results" / "error_analysis" / "flip_corrected_sample_tau026.csv"
    wrong_out = project_root / "results" / "error_analysis" / "flip_wrong_sample_tau026.csv"

    write_csv(corrected_sample, corrected_out)
    write_csv(wrong_sample, wrong_out)

    print("论文案例抽样完成。")
    print(f"成功案例抽样数: {len(corrected_sample)}")
    print(f"误翻案例抽样数: {len(wrong_sample)}")
    print(f"成功样本文件: {corrected_out}")
    print(f"失败样本文件: {wrong_out}")


if __name__ == "__main__":
    main()