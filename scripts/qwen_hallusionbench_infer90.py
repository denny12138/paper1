from pathlib import Path
import json
import time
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


def normalize_to_label(raw_answer: str):
    a = (raw_answer or "").strip().lower()

    if a in {"0", "1", "2"}:
        return a

    if "uncertain" in a or "not enough" in a or "cannot tell" in a or "can not tell" in a:
        return "2"

    if a.startswith("yes") or a == "true":
        return "1"

    if a.startswith("no") or a == "false":
        return "0"

    return None


def build_messages(image_path: str, question: str):
    prompt = (
        "You must answer this visual question with exactly one label:\n"
        "0 = No\n"
        "1 = Yes\n"
        "2 = Uncertain\n"
        "Output only one character: 0, 1, or 2.\n"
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
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "hallusionbench" / "processed" / "hallusionbench_subset90_stratified.jsonl"
    output_path = project_root / "results" / "main" / "hallusionbench_subset90_answers.jsonl"
    model_name = r"D:\hf_models\Qwen2.5-VL-3B-Instruct"

    rows = read_jsonl(input_path)

    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"样本数: {len(rows)}")
    print(f"模型: {model_name}")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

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
        start_time = time.perf_counter()

        result = dict(row)
        result["raw_answer"] = None
        result["normalized_answer"] = None
        result["latency_sec"] = None
        result["model_name"] = model_name
        result["error"] = None

        try:
            messages = build_messages(row["image_path"], row["question"])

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
                max_new_tokens=8,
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
            result["normalized_answer"] = normalize_to_label(raw_answer)

        except Exception as e:
            result["error"] = repr(e)

        end_time = time.perf_counter()
        result["latency_sec"] = round(end_time - start_time, 4)

        print(
            f"[{idx}/{len(rows)}] "
            f"sample_id={row['sample_id']} "
            f"raw={result['raw_answer']} "
            f"norm={result['normalized_answer']} "
            f"gt={row['gt_answer']} "
            f"err={result['error']}"
        )

        outputs.append(result)
        write_jsonl(outputs, output_path)

    print("\nHallusionBench subset90 推理完成。")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()