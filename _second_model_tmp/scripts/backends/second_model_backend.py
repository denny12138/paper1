from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForVision2Seq,
    AutoProcessor,
)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 0.0


class SecondModelBackend:
    """Minimal backend wrapper for a second local VLM.

    Priority is stable local inference on a single RTX 4060 Laptop 8GB.
    Currently supports:
    - SmolVLM2-2.2B-Instruct (recommended)
    - SmolVLM-500M-Instruct (fallback)
    """

    def __init__(
        self,
        model_name: str,
        backend_name: str = "auto",
        torch_dtype: str = "float16",
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name = model_name
        self.backend_name = self._resolve_backend_name(model_name, backend_name)
        self.torch_dtype = self._resolve_dtype(torch_dtype)
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code

        self.processor = None
        self.model = None
        self.model_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _resolve_dtype(dtype_name: str) -> torch.dtype:
        name = str(dtype_name).lower()
        if name in {"float16", "fp16", "half"}:
            return torch.float16
        if name in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if name in {"float32", "fp32"}:
            return torch.float32
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")

    @staticmethod
    def _resolve_backend_name(model_name: str, backend_name: str) -> str:
        if backend_name and backend_name != "auto":
            return backend_name
        lower = model_name.lower()
        if "smolvlm2" in lower:
            return "smolvlm2"
        if "smolvlm" in lower:
            return "smolvlm"
        raise ValueError(
            "Cannot auto-resolve backend_name. Please set backend_name to one of: "
            "smolvlm2, smolvlm"
        )

    def load(self) -> None:
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
        )

        model_load_errors = []
        load_attempts = []
        if self.backend_name == "smolvlm2":
            load_attempts = [AutoModelForImageTextToText, AutoModelForVision2Seq]
        elif self.backend_name == "smolvlm":
            load_attempts = [AutoModelForVision2Seq, AutoModelForImageTextToText]
        else:
            load_attempts = [AutoModelForImageTextToText, AutoModelForVision2Seq]

        for loader in load_attempts:
            try:
                self.model = loader.from_pretrained(
                    self.model_name,
                    torch_dtype=self.torch_dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    low_cpu_mem_usage=True,
                    trust_remote_code=self.trust_remote_code,
                    local_files_only=self.local_files_only,
                )
                break
            except Exception as exc:  # pragma: no cover - runtime fallback path
                model_load_errors.append(f"{loader.__name__}: {repr(exc)}")

        if self.model is None:
            raise RuntimeError(
                "Failed to load second model backend. Tried loaders: "
                + " | ".join(model_load_errors)
            )

        self.model.eval()
        try:
            self.model_device = next(self.model.parameters()).device
        except Exception:
            self.model_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _build_messages(prompt_text: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

    def _prepare_inputs(self, image_path: str, prompt_text: str) -> Dict[str, Any]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Backend not loaded. Call load() first.")

        image = Image.open(image_path).convert("RGB")
        messages = self._build_messages(prompt_text)

        try:
            chat_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            chat_text = prompt_text

        inputs = self.processor(
            text=[chat_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )

        moved_inputs: Dict[str, Any] = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                moved_inputs[key] = value.to(self.model_device)
            else:
                moved_inputs[key] = value
        return moved_inputs

    def generate_answer(
        self,
        image_path: str,
        prompt_text: str,
        generation_config: GenerationConfig,
    ) -> Dict[str, Any]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Backend not loaded. Call load() first.")

        start = time.perf_counter()
        inputs = self._prepare_inputs(image_path=image_path, prompt_text=prompt_text)

        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": generation_config.max_new_tokens,
            "do_sample": generation_config.do_sample,
        }
        if generation_config.do_sample and generation_config.temperature > 0:
            generate_kwargs["temperature"] = generation_config.temperature

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generate_kwargs)

        input_length = 0
        if "input_ids" in inputs:
            input_length = int(inputs["input_ids"].shape[1])

        if input_length > 0:
            trimmed = output_ids[:, input_length:]
        else:
            trimmed = output_ids

        raw_answer = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "raw_answer": raw_answer,
            "latency_ms": latency_ms,
        }
