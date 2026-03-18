from pathlib import Path
import json
import argparse
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor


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


def build_hypotheses(target_object: str):
    obj = str(target_object).strip()
    pos = f"There is a {obj} in the image."
    neg = f"There is no {obj} in the image."
    return pos, neg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="results/main/pope_v2_smoke20_merged.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="results/main/clip_verify_smoke1.jsonl")
    parser.add_argument("--max_samples", type=int, default=1)
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_path = project_root / args.output_jsonl

    rows = read_jsonl(input_path)[: args.max_samples]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"CLIP 模型: {args.clip_model_name}")

    processor = CLIPProcessor.from_pretrained(args.clip_model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(args.clip_model_name, local_files_only=True).to(device)
    model.eval()

    outputs = []

    for idx, row in enumerate(rows, start=1):
        target_object = row.get("meta", {}).get("target_object")
        image_path = row.get("image_path")
        qwen_pred = row.get("normalized_answer")

        result = dict(row)
        result["clip_pos_hypothesis"] = None
        result["clip_neg_hypothesis"] = None
        result["clip_pos_score"] = None
        result["clip_neg_score"] = None
        result["clip_pred"] = None
        result["clip_keep_flag"] = None
        result["clip_error"] = None

        print(f"\n[{idx}/{len(rows)}] sample_id={row.get('sample_id')}")
        print(f"question={row.get('question')}")
        print(f"qwen_pred={qwen_pred}, gt={row.get('gt_answer')}, target_object={target_object}")

        try:
            pos_h, neg_h = build_hypotheses(target_object)
            result["clip_pos_hypothesis"] = pos_h
            result["clip_neg_hypothesis"] = neg_h

            image = Image.open(image_path).convert("RGB")
            inputs = processor(
                text=[pos_h, neg_h],
                images=image,
                return_tensors="pt",
                padding=True,
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs_model = model(**inputs)
                logits = outputs_model.logits_per_image[0]
                probs = logits.softmax(dim=0)

            pos_score = float(probs[0].item())
            neg_score = float(probs[1].item())

            result["clip_pos_score"] = round(pos_score, 6)
            result["clip_neg_score"] = round(neg_score, 6)
            result["clip_pred"] = "yes" if pos_score >= neg_score else "no"

            if qwen_pred in ["yes", "no"]:
                result["clip_keep_flag"] = (qwen_pred == result["clip_pred"])
            else:
                result["clip_keep_flag"] = False

            print(f"pos_score={result['clip_pos_score']}")
            print(f"neg_score={result['clip_neg_score']}")
            print(f"clip_pred={result['clip_pred']}")
            print(f"clip_keep_flag={result['clip_keep_flag']}")

        except Exception as e:
            result["clip_error"] = repr(e)
            print("clip_error:", result["clip_error"])

        outputs.append(result)
        write_jsonl(outputs, output_path)

    print("\nCLIP 验证完成。")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()