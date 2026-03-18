from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: Optional[float] = None


class SecondModelBackend:
    def __init__(
        self,
        model_name: str,
        backend_name: str = "smolvlm2",
        device: str = "cuda",
        torch_dtype: str = "float16",
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        **kwargs,
    ):
        self.model_name = model_name
        self.backend_name = backend_name
        self.device = device
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.extra_kwargs = kwargs

        if torch_dtype == "float16":
            self.dtype = torch.float16
        elif torch_dtype == "bfloat16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32

        self.processor = None
        self.model = None
        self.model_device = None

    def load(self):
        print(f"[INFO] Loading second model: {self.model_name}")
        print(f"[INFO] backend_name={self.backend_name}")
        print(f"[INFO] local_files_only={self.local_files_only}")

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )
        self.model.eval()

        self.model_device = next(self.model.parameters()).device
        print(f"[INFO] Model loaded on device: {self.model_device}")

    @staticmethod
    def build_default_prompt(question: str) -> str:
        return (
            "Answer the visual question using only the image.\n"
            "If the image does not provide enough information, answer exactly: not enough information\n"
            "If the question contains a false premise, answer exactly: premise is false\n"
            "Otherwise, answer briefly and directly.\n\n"
            f"Question: {question}"
        )

    @staticmethod
    def normalize_answer(raw_answer: Optional[str]) -> Optional[str]:
        if raw_answer is None:
            return None

        text = raw_answer.strip().lower()
        text = re.sub(r"\s+", " ", text)

        if not text:
            return None

        if "premise is false" in text:
            return "premise is false"

        if "not enough information" in text:
            return "not enough information"

        return text

    def _run_generation(
        self,
        image_path: str,
        full_prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not loaded. Call load() first.")

        start = time.perf_counter()

        raw_answer = None
        normalized_answer = None
        error = None

        try:
            image = Image.open(image_path).convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": full_prompt},
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
            )

            inputs = self.processor(
                text=text,
                images=[image],
                return_tensors="pt",
            )
            inputs = {k: v.to(self.model_device) for k, v in inputs.items()}

            generate_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample and temperature is not None:
                generate_kwargs["temperature"] = temperature

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    **generate_kwargs,
                )

            prompt_len = inputs["input_ids"].shape[1]
            generated_text = self.processor.batch_decode(
                generated_ids[:, prompt_len:],
                skip_special_tokens=True,
            )[0]

            raw_answer = generated_text.strip()
            normalized_answer = self.normalize_answer(raw_answer)

        except Exception as e:
            error = repr(e)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "raw_answer": raw_answer,
            "normalized_answer": normalized_answer,
            "latency_ms": latency_ms,
            "error": error,
        }

    def generate_answer(
        self,
        image_path: str,
        question: Optional[str] = None,
        prompt: Optional[str] = None,
        prompt_text: Optional[str] = None,
        prompt_template: Optional[str] = None,
        generation_config: Optional[Any] = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        # 兼容 run script 传 generation_config 的情况
        if generation_config is not None:
            max_new_tokens = getattr(generation_config, "max_new_tokens", max_new_tokens)
            do_sample = getattr(generation_config, "do_sample", do_sample)
            temperature = getattr(generation_config, "temperature", temperature)

        # 兼容不同字段名
        if question is None:
            question = kwargs.get("query") or kwargs.get("question_text")

        if prompt is None:
            prompt = kwargs.get("full_prompt")

        if prompt_text is None:
            prompt_text = kwargs.get("text_prompt")

        # 优先级：显式 prompt > prompt_text > question
        if prompt is not None:
            full_prompt = prompt
        elif prompt_text is not None:
            full_prompt = prompt_text
        elif question is not None:
            if prompt_template:
                full_prompt = prompt_template.format(question=question)
            else:
                full_prompt = self.build_default_prompt(question)
        else:
            raise ValueError("generate_answer requires at least one of: question / prompt / prompt_text")

        return self._run_generation(
            image_path=image_path,
            full_prompt=full_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
        )