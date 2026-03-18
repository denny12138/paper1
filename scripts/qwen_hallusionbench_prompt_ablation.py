from pathlib import Path
import json
import time
import torch

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


PROMPTS = {
    "baseline": (
        "You must answer this visual question with exactly one label:\n"
        "0 = No\n"
        "1 = Yes\n"
        "2 = Uncertain\n"
        "Output only one character: 0, 1, or 2.\n"
        "Question: {question}"
    ),
    "uncertain_strict": (
        "You must answer this visual question with exactly one label:\n"
        "0 = No\n"
        "1 = Yes\n"
        "2 = Uncertain\n\n"
        "Rules:\n"
        "1. Output only one character: 0, 1, or 2.\n"
        "2. If the image evidence is incomplete, ambiguous, too small, occluded, unreadable, or not reliable enough, you must output 2.\n"
        "3. Do not guess. If you are not fully confident, output 2.\n"
        "4. Only output 0 or 1 when the image gives clear visual evidence.\n\n"
        "Question: {question}"
    ),
    "uncertain_permissive": (
        "Answer this visual question with exactly one label:\n"
        "0 = No\n"
        "1 = Yes\n"
        "2 = Uncertain\n\n"
        "Use 2 whenever the answer is not clearly supported by the image.\n"
        "It is better to output 2 than to guess.\n"
        "Output only one character: 0, 1, or 2.\n\n"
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


def build_messages(image_path: str, question: str, prompt_template: str):
    prompt = prompt_template.format(question=question)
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
    output_dir = project_root / "results" / "ablation"
    model_name = r"D:\hf_models\Qwen2.5-VL-3B-Instruct"

    rows = read_jsonl(input_path)

    print(f"输入文件: {input_path}")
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

    for mode, prompt_template in PROMPTS.items():
        output_path = output_dir / f"hallusionbench_{mode}_subset90_answers.jsonl"
        outputs = []

        print(f"\n开始运行 prompt_mode={mode}")
        print(f"输出文件: {output_path}")

        for idx, row in enumerate(rows, start=1):
            start_time = time.perf_counter()

            result = dict(row)
            result["prompt_mode"] = mode
            result["raw_answer"] = None
            result["normalized_answer"] = None
            result["latency_sec"] = None
            result["model_name"] = model_name
            result["error"] = None

            try:
                messages = build_messages(row["image_path"], row["question"], prompt_template)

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
                f"mode={mode} "
                f"sample_id={row['sample_id']} "
                f"raw={result['raw_answer']} "
                f"norm={result['normalized_answer']} "
                f"gt={row['gt_answer']} "
                f"err={result['error']}"
            )

            outputs.append(result)
            write_jsonl(outputs, output_path)

        print(f"\nprompt_mode={mode} 完成。")
        print(f"结果已保存到: {output_path}")

    print("\n全部 prompt 消融完成。")


if __name__ == "__main__":
    main()