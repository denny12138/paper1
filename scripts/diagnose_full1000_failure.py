from pathlib import Path
import json
import csv
from statistics import mean


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def safe_mean(xs):
    return round(mean(xs), 6) if xs else None


def main():
    project_root = Path(__file__).resolve().parent.parent

    merged_path = project_root / "results" / "full1000" / "pope_v2_full1000_merged.jsonl"
    clip_path = project_root / "results" / "full1000" / "clip_positive_full1000.jsonl"

    merged_rows = read_jsonl(merged_path)
    clip_rows = read_jsonl(clip_path)

    print(f"merged_rows={len(merged_rows)}")
    print(f"clip_rows={len(clip_rows)}")

    # 1) 无效答案检查
    invalid_rows = [
        {
            "sample_id": r.get("sample_id"),
            "question": r.get("question"),
            "gt_answer": r.get("gt_answer"),
            "raw_answer": r.get("raw_answer"),
            "normalized_answer": r.get("normalized_answer"),
            "image_path": r.get("image_path"),
        }
        for r in merged_rows
        if r.get("normalized_answer") not in ["yes", "no"]
    ]

    invalid_out = project_root / "results" / "full1000" / "invalid_predictions_full1000.csv"
    write_csv(invalid_rows, invalid_out)

    print(f"\n无效答案数: {len(invalid_rows)}")
    print(f"无效答案文件: {invalid_out}")

    # 2) 基于 clip 文件做四类分组
    valid = [
        r for r in clip_rows
        if r.get("normalized_answer") in ["yes", "no"]
        and r.get("gt_answer") in ["yes", "no"]
        and r.get("clip_positive_max_score") is not None
    ]

    tp = [r for r in valid if r["normalized_answer"] == "yes" and r["gt_answer"] == "yes"]
    fp = [r for r in valid if r["normalized_answer"] == "yes" and r["gt_answer"] == "no"]
    tn = [r for r in valid if r["normalized_answer"] == "no" and r["gt_answer"] == "no"]
    fn = [r for r in valid if r["normalized_answer"] == "no" and r["gt_answer"] == "yes"]

    def scores(rows):
        return [float(r["clip_positive_max_score"]) for r in rows]

    group_stats = [
        {"group": "TP", "count": len(tp), "mean_clip_max": safe_mean(scores(tp))},
        {"group": "FP", "count": len(fp), "mean_clip_max": safe_mean(scores(fp))},
        {"group": "TN", "count": len(tn), "mean_clip_max": safe_mean(scores(tn))},
        {"group": "FN", "count": len(fn), "mean_clip_max": safe_mean(scores(fn))},
    ]

    stats_out = project_root / "results" / "full1000" / "clip_group_stats_full1000.csv"
    write_csv(group_stats, stats_out)

    print("\n四类样本统计:")
    for row in group_stats:
        print(row)
    print(f"分组统计文件: {stats_out}")

    # 3) 重点比较 Qwen=no 的 FN 与 TN
    # 高分 FN：本应最值得翻正的样本
    high_fn = sorted(
        [
            {
                "sample_id": r.get("sample_id"),
                "question": r.get("question"),
                "gt_answer": r.get("gt_answer"),
                "normalized_answer": r.get("normalized_answer"),
                "clip_positive_max_score": r.get("clip_positive_max_score"),
                "target_object": r.get("meta", {}).get("target_object"),
                "image_path": r.get("image_path"),
            }
            for r in fn
        ],
        key=lambda x: float(x["clip_positive_max_score"]),
        reverse=True,
    )[:20]

    # 高分 TN：最容易被误翻的样本
    high_tn = sorted(
        [
            {
                "sample_id": r.get("sample_id"),
                "question": r.get("question"),
                "gt_answer": r.get("gt_answer"),
                "normalized_answer": r.get("normalized_answer"),
                "clip_positive_max_score": r.get("clip_positive_max_score"),
                "target_object": r.get("meta", {}).get("target_object"),
                "image_path": r.get("image_path"),
            }
            for r in tn
        ],
        key=lambda x: float(x["clip_positive_max_score"]),
        reverse=True,
    )[:20]

    high_fn_out = project_root / "results" / "full1000" / "top20_highscore_FN_full1000.csv"
    high_tn_out = project_root / "results" / "full1000" / "top20_highscore_TN_full1000.csv"

    write_csv(high_fn, high_fn_out)
    write_csv(high_tn, high_tn_out)

    print(f"\n高分 FN 文件: {high_fn_out}")
    print(f"高分 TN 文件: {high_tn_out}")

    # 4) 阈值 0.26 下，翻正成功和翻正失败数量核对
    tau = 0.26
    flipped = [r for r in valid if r["normalized_answer"] == "no" and float(r["clip_positive_max_score"]) >= tau]

    corrected = [r for r in flipped if r["gt_answer"] == "yes"]
    worsened = [r for r in flipped if r["gt_answer"] == "no"]

    print(f"\n阈值 tau={tau} 下:")
    print(f"flipped={len(flipped)}")
    print(f"corrected={len(corrected)}")
    print(f"worsened={len(worsened)}")


if __name__ == "__main__":
    main()