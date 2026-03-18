from pathlib import Path
import json
import argparse
from PIL import Image
import torch
import torch.nn.functional as F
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


def normalize_object_text(target_object: str):
    obj = str(target_object).strip().lower()

    mapping = {
        "hair drier": "hair dryer",
        "tv": "television",
        "cell phone": "cellphone",
    }

    return mapping.get(obj, obj)


def build_positive_prompts(target_object: str):
    obj = normalize_object_text(target_object)
    return [
        obj,
        f"photo with {obj}",
        f"image containing {obj}",
        f"{obj} visible",
        f"there is {obj} in the image",
    ]


def mean_score(scores):
    return sum(scores) / len(scores) if scores else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="results/main/pope_v2_smoke20_merged.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="results/main/clip_positive_smoke20.jsonl")
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_path = project_root / args.output_jsonl

    rows = read_jsonl(input_path)[: args.max_samples]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"CLIP 模型: {args.clip_model_name}")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"样本数: {len(rows)}")

    processor = CLIPProcessor.from_pretrained(args.clip_model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(args.clip_model_name, local_files_only=True).to(device)
    model.eval()

    outputs = []

    for idx, row in enumerate(rows, start=1):
        target_object = row.get("meta", {}).get("target_object")
        image_path = row.get("image_path")
        qwen_pred = row.get("normalized_answer")

        result = dict(row)
        result["clip_positive_prompts"] = None
        result["clip_positive_scores"] = None
        result["clip_positive_mean_score"] = None
        result["clip_positive_max_score"] = None
        result["clip_positive_error"] = None

        print(f"\n[{idx}/{len(rows)}] sample_id={row.get('sample_id')}")
        print(f"question={row.get('question')}")
        print(f"qwen_pred={qwen_pred}, gt={row.get('gt_answer')}, target_object={target_object}")

        try:
            prompts = build_positive_prompts(target_object)
            result["clip_positive_prompts"] = prompts

            image = Image.open(image_path).convert("RGB")

            scores = []
            for prompt in prompts:
                inputs = processor(
                    text=[prompt],
                    images=image,
                    return_tensors="pt",
                    padding=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs_model = model(**inputs)
                    image_embeds = outputs_model.image_embeds
                    text_embeds = outputs_model.text_embeds

                    image_embeds = F.normalize(image_embeds, dim=-1)
                    text_embeds = F.normalize(text_embeds, dim=-1)

                    sim = torch.sum(image_embeds * text_embeds, dim=-1).item()

                scores.append(float(sim))

            result["clip_positive_scores"] = [round(s, 6) for s in scores]
            result["clip_positive_mean_score"] = round(mean_score(scores), 6)
            result["clip_positive_max_score"] = round(max(scores), 6)

            print(f"positive_scores={result['clip_positive_scores']}")
            print(f"positive_mean_score={result['clip_positive_mean_score']}")
            print(f"positive_max_score={result['clip_positive_max_score']}")

        except Exception as e:
            result["clip_positive_error"] = repr(e)
            print("clip_positive_error:", result["clip_positive_error"])

        outputs.append(result)
        write_jsonl(outputs, output_path)

    print("\n正向证据打分完成。")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()