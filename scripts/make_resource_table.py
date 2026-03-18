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


def mean_latency(rows):
    vals = [r["latency_sec"] for r in rows if r.get("latency_sec") is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def total_latency(rows):
    vals = [r["latency_sec"] for r in rows if r.get("latency_sec") is not None]
    return round(sum(vals), 4) if vals else None


def main():
    project_root = Path(__file__).resolve().parent.parent

    pope_path = project_root / "results" / "main" / "qwen_eval200_answers.jsonl"
    halo_path = project_root / "results" / "main" / "haloquest_eval100_answers.jsonl"
    out_path = project_root / "results" / "main" / "resource_summary.csv"

    pope_rows = read_jsonl(pope_path)
    halo_rows = read_jsonl(halo_path)

    rows = [
        {
            "setting": "POPE eval200 Qwen inference",
            "samples": len(pope_rows),
            "avg_latency_sec": mean_latency(pope_rows),
            "total_time_sec": total_latency(pope_rows),
            "device": "NVIDIA GeForce RTX 4060 Laptop GPU (8GB)",
            "python": "3.11.14",
            "torch": "2.10.0+cu126",
            "model": "Qwen2.5-VL-3B-Instruct",
        },
        {
            "setting": "HaloQuest eval100 Qwen inference",
            "samples": len(halo_rows),
            "avg_latency_sec": mean_latency(halo_rows),
            "total_time_sec": total_latency(halo_rows),
            "device": "NVIDIA GeForce RTX 4060 Laptop GPU (8GB)",
            "python": "3.11.14",
            "torch": "2.10.0+cu126",
            "model": "Qwen2.5-VL-3B-Instruct",
        },
    ]

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("资源统计表已生成。")
    print(f"输出文件: {out_path}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()