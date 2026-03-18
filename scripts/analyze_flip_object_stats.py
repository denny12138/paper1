from pathlib import Path
import csv
from collections import Counter


def read_csv(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def write_counter_csv(counter, path: Path, field_name="target_object"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([field_name, "count"])
        for key, value in counter.most_common():
            writer.writerow([key, value])


def main():
    project_root = Path(__file__).resolve().parent.parent

    corrected_path = project_root / "results" / "error_analysis" / "flip_corrected_cases_tau026.csv"
    wrong_path = project_root / "results" / "error_analysis" / "flip_wrong_cases_tau026.csv"

    corrected_rows = read_csv(corrected_path)
    wrong_rows = read_csv(wrong_path)

    corrected_counter = Counter(r["target_object"] for r in corrected_rows)
    wrong_counter = Counter(r["target_object"] for r in wrong_rows)

    corrected_out = project_root / "results" / "error_analysis" / "flip_corrected_object_stats_tau026.csv"
    wrong_out = project_root / "results" / "error_analysis" / "flip_wrong_object_stats_tau026.csv"

    write_counter_csv(corrected_counter, corrected_out)
    write_counter_csv(wrong_counter, wrong_out)

    print("对象级错误分析完成。")
    print(f"纠偏成功案例数: {len(corrected_rows)}")
    print(f"误翻案例数: {len(wrong_rows)}")

    print("\n纠偏成功 Top 10 对象:")
    for k, v in corrected_counter.most_common(10):
        print(f"{k}: {v}")

    print("\n误翻 Top 10 对象:")
    for k, v in wrong_counter.most_common(10):
        print(f"{k}: {v}")

    print(f"\n成功对象统计文件: {corrected_out}")
    print(f"误翻对象统计文件: {wrong_out}")


if __name__ == "__main__":
    main()