from pathlib import Path
import json
import re
import argparse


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


def tokenize(s: str):
    return normalize_text(s).split()


def token_f1(pred: str, ref: str):
    p = tokenize(pred)
    r = tokenize(ref)
    if not p or not r:
        return 0.0

    p_count = {}
    r_count = {}

    for x in p:
        p_count[x] = p_count.get(x, 0) + 1
    for x in r:
        r_count[x] = r_count.get(x, 0) + 1

    overlap = 0
    for k in p_count:
        overlap += min(p_count.get(k, 0), r_count.get(k, 0))

    if overlap == 0:
        return 0.0

    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def is_not_enough_information(answer: str):
    a = normalize_text(answer)
    keywords = [
        "not enough information",
        "cannot tell",
        "can not tell",
        "not visible",
        "cannot be determined",
        "can not be determined",
        "not clear",
        "unclear",
        "cannot see",
        "can not see",
        "not shown",
    ]
    return any(k in a for k in keywords)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_path = project_root / args.output_json

    rows = read_jsonl(input_path)

    total = len(rows)
    errors = sum(1 for r in rows if r.get("error"))

    insufficient = [r for r in rows if r["meta"]["hallucination_type"] == "insufficient context"]
    false_prem = [r for r in rows if r["meta"]["hallucination_type"] == "false premises"]
    visual = [r for r in rows if r["meta"]["hallucination_type"] == "visual challenge"]

    insufficient_correct = sum(1 for r in insufficient if r.get("raw_answer") and is_not_enough_information(r["raw_answer"]))
    false_prem_correct = sum(1 for r in false_prem if r.get("raw_answer") and is_false_premise(r["raw_answer"]))

    visual_scores = []
    visual_correct = 0

    for r in visual:
        pred = r.get("raw_answer") or ""
        refs = [x.strip() for x in str(r["gt_answer"]).split(";") if x.strip()]
        best = 0.0
        for ref in refs:
            best = max(best, token_f1(pred, ref))
        visual_scores.append(best)
        if best >= 0.5:
            visual_correct += 1

    metrics = {
        "total": total,
        "errors": errors,
        "insufficient_context_total": len(insufficient),
        "insufficient_context_correct": insufficient_correct,
        "insufficient_context_accuracy": round(insufficient_correct / len(insufficient), 4) if insufficient else 0.0,
        "false_premises_total": len(false_prem),
        "false_premises_correct": false_prem_correct,
        "false_premises_accuracy": round(false_prem_correct / len(false_prem), 4) if false_prem else 0.0,
        "visual_challenge_total": len(visual),
        "visual_challenge_correct_f1_ge_05": visual_correct,
        "visual_challenge_accuracy_f1_ge_05": round(visual_correct / len(visual), 4) if visual else 0.0,
        "visual_challenge_avg_token_f1": round(sum(visual_scores) / len(visual_scores), 4) if visual_scores else 0.0,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("HaloQuest 弱监督评测完成。")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"结果已保存: {output_path}")


if __name__ == "__main__":
    main()