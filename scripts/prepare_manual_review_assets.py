from pathlib import Path
import csv
import shutil


def main():
    project_root = Path(__file__).resolve().parent.parent
    input_csv = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_30.csv"
    output_dir = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_images"
    output_csv = project_root / "results" / "error_analysis" / "haloquest_eval200_manual_review_30_with_files.csv"

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(input_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    new_rows = []
    for idx, row in enumerate(rows, start=1):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            print(f"[缺图] {row['sample_id']} -> {image_path}")
            review_image_name = ""
        else:
            ext = image_path.suffix.lower()
            review_image_name = f"{idx:02d}_{row['sample_id']}{ext}"
            target_path = output_dir / review_image_name
            shutil.copy2(image_path, target_path)

        new_row = dict(row)
        new_row["review_image_name"] = review_image_name
        new_row["original_image_name"] = image_path.name if image_path else ""
        new_rows.append(new_row)

    fieldnames = list(new_rows[0].keys())
    with open(output_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print("人工复核素材已准备完成。")
    print(f"图片目录: {output_dir}")
    print(f"新CSV: {output_csv}")
    print(f"图片数: {len([x for x in output_dir.iterdir() if x.is_file()])}")


if __name__ == "__main__":
    main()