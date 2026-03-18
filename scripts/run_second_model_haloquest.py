from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import yaml

from scripts.backends.second_model_backend import GenerationConfig, SecondModelBackend


DEFAULT_PROMPT = (
    "Answer the question using only visual evidence from the image.\n"
    "Rules:\n"
    "1. If the image does not provide enough information, answer exactly: not enough information\n"
    "2. If the question contains a false premise about something not present in the image, answer exactly: premise is false\n"
    "3. Otherwise, answer briefly and directly.\n"
    "Question: {question}"
)


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("second_model_haloquest")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_answer(text: str | None) -> str | None:
    if text is None:
        return None
    s = text.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\t\r\n]+", " ", s)
    return s


def build_prompt(question: str, prompt_template: str) -> str:
    return prompt_template.format(question=question)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/second_model.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for smoke test.")
    parser.add_argument("--model_name", type=str, default=None, help="Override model_name from config.")
    parser.add_argument("--input_jsonl", type=str, default=None, help="Override input_jsonl from config.")
    parser.add_argument("--output_jsonl", type=str, default=None, help="Override output_jsonl from config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / args.config
    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    model_cfg = cfg["model"]
    infer_cfg = cfg["inference"]
    prompt_cfg = cfg.get("prompt", {})

    model_name = args.model_name or model_cfg["model_name"]
    input_jsonl = project_root / (args.input_jsonl or infer_cfg["input_jsonl"])
    output_jsonl = project_root / (args.output_jsonl or infer_cfg["output_jsonl"])
    failure_jsonl = project_root / infer_cfg["failure_jsonl"]
    log_file = project_root / infer_cfg["log_file"]
    save_every = int(infer_cfg.get("save_every", 10))
    resume = bool(infer_cfg.get("resume", True))

    logger = setup_logger(log_file)
    logger.info("input_jsonl=%s", input_jsonl)
    logger.info("output_jsonl=%s", output_jsonl)
    logger.info("model_name=%s", model_name)

    rows = load_jsonl(input_jsonl)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    completed_ids: Set[str] = set()
    if resume and output_jsonl.exists():
        for row in load_jsonl(output_jsonl):
            sid = row.get("sample_id")
            if sid:
                completed_ids.add(sid)
        logger.info("resume enabled; existing completed samples=%d", len(completed_ids))

    backend = SecondModelBackend(
        model_name=model_name,
        backend_name=model_cfg.get("backend_name", "auto"),
        torch_dtype=model_cfg.get("torch_dtype", "float16"),
        local_files_only=bool(model_cfg.get("local_files_only", False)),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    backend.load()

    gen_cfg = GenerationConfig(
        max_new_tokens=int(infer_cfg.get("max_new_tokens", 64)),
        do_sample=bool(infer_cfg.get("do_sample", False)),
        temperature=float(infer_cfg.get("temperature", 0.0)),
    )

    prompt_template = prompt_cfg.get("template", DEFAULT_PROMPT)

    write_buffer: List[Dict[str, Any]] = []
    fail_buffer: List[Dict[str, Any]] = []
    processed = 0
    skipped = 0

    for idx, row in enumerate(rows, start=1):
        sample_id = row.get("sample_id")
        if resume and sample_id in completed_ids:
            skipped += 1
            continue

        question = row.get("question", "")
        image_path = row.get("image_path")
        result = dict(row)
        result.update(
            {
                "raw_answer": None,
                "normalized_answer": None,
                "model_name": model_name,
                "latency_ms": None,
                "error": None,
            }
        )

        try:
            if not image_path or not Path(image_path).exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            prompt_text = build_prompt(question=question, prompt_template=prompt_template)
            gen_result = backend.generate_answer(
                image_path=image_path,
                prompt_text=prompt_text,
                generation_config=gen_cfg,
            )
            result["raw_answer"] = gen_result["raw_answer"]
            result["normalized_answer"] = normalize_answer(gen_result["raw_answer"])
            result["latency_ms"] = gen_result["latency_ms"]

        except Exception as exc:  # pragma: no cover - runtime path
            result["error"] = repr(exc)
            fail_buffer.append(result)
            logger.exception("sample_id=%s failed", sample_id)

        write_buffer.append(result)
        processed += 1

        if processed % save_every == 0:
            append_jsonl(output_jsonl, write_buffer)
            append_jsonl(failure_jsonl, fail_buffer)
            logger.info("saved chunk | processed=%d | skipped=%d | last_sample=%s", processed, skipped, sample_id)
            write_buffer.clear()
            fail_buffer.clear()

        logger.info(
            "[%d/%d] sample_id=%s | raw_answer=%s | error=%s | latency_ms=%s",
            idx,
            len(rows),
            sample_id,
            result["raw_answer"],
            result["error"],
            result["latency_ms"],
        )

    append_jsonl(output_jsonl, write_buffer)
    append_jsonl(failure_jsonl, fail_buffer)
    logger.info("done | processed=%d | skipped=%d | output=%s", processed, skipped, output_jsonl)


if __name__ == "__main__":
    main()
