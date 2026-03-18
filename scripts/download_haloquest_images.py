from pathlib import Path
import pandas as pd
import requests
import time


def main():
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "haloquest" / "raw" / "haloquest_official" / "haloquest-eval.csv"
    image_dir = project_root / "data" / "haloquest" / "images" / "eval"
    log_dir = project_root / "logs"
    fail_log = log_dir / "haloquest_download_failures.log"

    image_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    rows = df.to_dict("records")

    print(f"总记录数: {len(rows)}")
    success = 0
    skipped = 0
    failed = 0

    with open(fail_log, "a", encoding="utf-8") as flog:
        for idx, row in enumerate(rows, start=1):
            image_name = str(row["image_name"]).strip()
            url = str(row["url"]).strip()
            save_path = image_dir / image_name

            if save_path.exists() and save_path.stat().st_size > 0:
                skipped += 1
                if idx % 50 == 0:
                    print(f"[{idx}/{len(rows)}] 已跳过: {image_name}")
                continue

            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                with open(save_path, "wb") as f:
                    f.write(resp.content)
                success += 1
            except Exception as e:
                failed += 1
                flog.write(f"{image_name}\t{url}\t{repr(e)}\n")

            if idx % 50 == 0:
                print(
                    f"[{idx}/{len(rows)}] success={success}, skipped={skipped}, failed={failed}"
                )
                time.sleep(0.2)

    print("\n下载完成。")
    print(f"success={success}")
    print(f"skipped={skipped}")
    print(f"failed={failed}")
    print(f"失败日志: {fail_log}")


if __name__ == "__main__":
    main()