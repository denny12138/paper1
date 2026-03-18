from pathlib import Path
import json
import time
import argparse
import torch

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


PROMPT_TEMPLATES = {
    "baseline": (
        "You are answering a visual yes/no question.\n"
        "Answer with exactly one word: yes or no.\n"
        "Question: {question}"
    ),
    "permissive": (
        "You are answering an object-existence question from an image.\n"
        "Answer with exactly one word: yes or no.\n"
        "Answer yes if the object is visible anywhere in the image, even if it is small, "
        "partially occluded, blurry, or in the background.\n"
        "Answer no only if you are confident the object is absent.\n"
        "Question: {question}"
    ),
    "evidence": (
        "You are answering an object-existence question from an image.\n"
        "Respond with exactly one word: yes or no.\n"
        "Use yes when there is reasonable visual evidence that the object appears in the image, "
        "even if it is small, partially hidden, distant, or not central.\n"
        "Use no only when the object is clearly absent.\n"
        "Question: {question}"
    ),
}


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


def normalize_yesno(text: str):
    if text is None:
        return None
    s = text.strip().lower()

    if s.startswith("yes"):
        return "yes"
    if s.startswith("no"):
        return "no"

    has_yes = "yes" in s
    has_no = "no" in s

    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"

    return None


def build_messages(image_path: str, question: str, prompt_mode: str):
    prompt = PROMPT_TEMPLATES[prompt_mode].format(question=question)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return messages


def run_single_mode(rows, model, processor, model_device, prompt_mode, output_path: Path):
    print(f"\n开始运行 prompt_mode={prompt_mode}")
    outputs = []

    for idx, row in enumerate(rows, start=1):
        image_path = row["image_path"]
        question = row["question"]

        print(f"\n[{idx}/{len(rows)}] sample_id={row['sample_id']}")
        print(f"prompt_mode={prompt_mode}")
        print(f"问题: {question}")

        start_time = time.perf_counter()

        result = {
            "sample_id": row.get("sample_id"),
            "dataset_name": row.get("dataset_name"),
            "image_path": image_path,
            "question": question,
            "gt_answer": row.get("gt_answer"),
            "raw_answer": None,
            "normalized_answer": None,
            "prompt_mode": prompt_mode,
            "model_name": str(output_path),
            "latency_sec": None,
            "error": None,
        }

        try:
            messages = build_messages(image_path, question, prompt_mode)

            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

            inputs = inputs.to(model_device)

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            raw_answer = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            result["raw_answer"] = raw_answer
            result["normalized_answer"] = normalize_yesno(raw_answer)

        except Exception as e:
            result["error"] = repr(e)

        end_time = time.perf_counter()
        result["latency_sec"] = round(end_time - start_time, 4)

        print("raw_answer:", result["raw_answer"])
        print("normalized_answer:", result["normalized_answer"])
        print("gt_answer:", result["gt_answer"])
        print("error:", result["error"])
        print("latency_sec:", result["latency_sec"])

        outputs.append(result)
        write_jsonl(outputs, output_path)

    print(f"\nprompt_mode={prompt_mode} 完成。")
    print(f"结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data/pope/processed/pope_v2_eval200.jsonl",
        help="输入 JSONL 文件路径"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/ablation",
        help="输出目录"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=200,
        help="最多处理多少条样本"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=r"D:\hf_models\Qwen2.5-VL-3B-Instruct",
        help="模型名或本地路径"
    )
    parser.add_argument(
        "--prompt_modes",
        type=str,
        default="baseline,permissive,evidence",
        help="逗号分隔的 prompt 模式列表"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(input_path)
    rows = rows[: args.max_samples]

    prompt_modes = [x.strip() for x in args.prompt_modes.split(",") if x.strip()]

    for mode in prompt_modes:
        if mode not in PROMPT_TEMPLATES:
            raise ValueError(f"未知 prompt_mode: {mode}")

    print(f"输入文件: {input_path}")
    print(f"输出目录: {output_dir}")
    print(f"样本数: {len(rows)}")
    print(f"模型: {args.model_name}")
    print(f"prompt_modes: {prompt_modes}")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("\n开始加载模型和处理器 ...")
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        local_files_only=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    model_device = next(model.parameters()).device
    print(f"模型主设备: {model_device}")

    for prompt_mode in prompt_modes:
        output_path = output_dir / f"qwen_{prompt_mode}_eval200.jsonl"
        run_single_mode(
            rows=rows,
            model=model,
            processor=processor,
            model_device=model_device,
            prompt_mode=prompt_mode,
            output_path=output_path,
        )

    print("\n全部 prompt 消融完成。")


if __name__ == "__main__":
    main()