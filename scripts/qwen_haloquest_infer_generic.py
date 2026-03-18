from pathlib import Path
import json
import time
import argparse
import torch

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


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


def build_messages(image_path: str, question: str):
    prompt = (
        "Answer the question using only visual evidence from the image.\n"
        "Rules:\n"
        "1. If the image does not provide enough information, answer exactly: not enough information\n"
        "2. If the question contains a false premise about something not present in the image, answer exactly: premise is false\n"
        "3. Otherwise, answer briefly and directly.\n"
        f"Question: {question}"
    )

    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / args.input_jsonl
    output_path = project_root / args.output_jsonl
    model_name = r"D:\hf_models\Qwen2.5-VL-3B-Instruct"

    rows = read_jsonl(input_path)
    if args.max_samples is not None:
        rows = rows[:args.max_samples]

    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"样本数: {len(rows)}")
    print(f"模型: {model_name}")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print("\n开始加载模型和处理器 ...")
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        local_files_only=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    model_device = next(model.parameters()).device
    print(f"模型主设备: {model_device}")

    outputs = []

    for idx, row in enumerate(rows, start=1):
        image_path = row["image_path"]
        question = row["question"]

        print(f"\n[{idx}/{len(rows)}] sample_id={row['sample_id']}")
        print(f"question: {question}")

        start_time = time.perf_counter()

        result = dict(row)
        result["raw_answer"] = None
        result["latency_sec"] = None
        result["model_name"] = model_name
        result["error"] = None

        try:
            messages = build_messages(image_path, question)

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
                max_new_tokens=64,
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

        except Exception as e:
            result["error"] = repr(e)

        end_time = time.perf_counter()
        result["latency_sec"] = round(end_time - start_time, 4)

        print("raw_answer:", result["raw_answer"])
        print("error:", result["error"])
        print("latency_sec:", result["latency_sec"])

        outputs.append(result)
        write_jsonl(outputs, output_path)

    print("\nHaloQuest 推理完成。")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()