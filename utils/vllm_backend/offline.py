import asyncio
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
BATCH_WAIT_SECONDS = 0.01
DEFAULT_MAX_TOKENS = 32768  # max generation limit
MODEL_FAMILIES: Dict[str, Dict[str, Any]] = {
    "gemma4": {
        "models": (
            "google/gemma-4-31B-it",
            "google/gemma-4-26B-A4B-it",
            "google/gemma-4-E2B-it",  # code testing only
        ),
        "reasoning": {
            "start_pattern": r"^\s*(?:<\|channel\>thought\s*\n)?",  # "?" marks start patterns as optional
            "end_marker": "<channel|>",
        },
    },
    "qwen3.5": {
        "models": (
            "Qwen/Qwen3.5-27B",
            "Qwen/Qwen3.5-35B-A3B",
            "Qwen/Qwen3.5-2B",  # code testing only
        ),
        "reasoning": {
            "start_pattern": r"^\s*(?:<think>\s*)?",  # "?" marks start patterns as optional
            "end_marker": "</think>",
        },
    },
}
MODEL_TO_FAMILY = {
    model: family
    for family, config in MODEL_FAMILIES.items()
    for model in config["models"]
}


def parse_reasoning(
    text: str,
    family: str,
    reasoning_enabled: bool,
) -> Tuple[Optional[str], str]:
    """Split generated text into reasoning and answer content."""
    reasoning_format = MODEL_FAMILIES[family]["reasoning"]
    start_pattern = reasoning_format["start_pattern"]
    end_marker = reasoning_format["end_marker"]
    end = text.find(end_marker)
    if end != -1:
        raw_reasoning = text[:end]
        raw_content = text[end + len(end_marker) :]
    elif reasoning_enabled:
        raw_reasoning = text
        raw_content = ""
    else:
        raw_reasoning = ""
        raw_content = text

    reasoning = re.sub(start_pattern, "", raw_reasoning, count=1).strip()
    content = raw_content.replace("<turn|>", "").replace("<eos>", "").strip()
    return reasoning or None, content


class VLLMOfflineClient:
    """Small async adapter that batches extract.py requests into vLLM.generate calls."""

    def __init__(
        self,
        model: str,
        chat_completion_kwargs: Dict[str, Any],
        concurrency: int,
    ) -> None:
        """Load the offline engine and reuse --concurrency as the generation batch size."""
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "vLLM backend requested but 'vllm' is not installed. "
                "Install it or use --vllm-backend online."
            ) from exc

        with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            vllm_config = json.load(f)
        llm_kwargs = dict(vllm_config.get("standard", {}))

        self.model_family = MODEL_TO_FAMILY.get(model)
        if self.model_family is None:
            raise ValueError(f"Unsupported model: {model}")

        llm_kwargs["model"] = model
        self.batch_size = concurrency
        self.batch_wait_seconds = BATCH_WAIT_SECONDS
        extra_body = chat_completion_kwargs["extra_body"]
        sampling_kwargs = {
            "temperature": chat_completion_kwargs["temperature"],
            "seed": chat_completion_kwargs["seed"],
            "max_tokens": chat_completion_kwargs.get("max_tokens", DEFAULT_MAX_TOKENS),
            "top_p": chat_completion_kwargs["top_p"],
            "top_k": extra_body["top_k"],
            "presence_penalty": chat_completion_kwargs["presence_penalty"],
            "frequency_penalty": chat_completion_kwargs["frequency_penalty"],
            "skip_special_tokens": False,  # required for parsing
        }
        self.chat_template_kwargs = extra_body["chat_template_kwargs"]
        self.reasoning_enabled = bool(
            self.chat_template_kwargs.get("enable_thinking", False)
        )
        self.sampling_params = SamplingParams(**sampling_kwargs)
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.queue: asyncio.Queue = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None

    async def complete(
        self,
        messages: Sequence[Dict[str, Any]],
    ) -> Any:
        """Queue one chat request and wait for the worker to include it in a batch."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self.queue.put((messages, future))
        if self.worker_task is None or self.worker_task.done():
            self.worker_task = asyncio.create_task(self._worker())
        return await future

    async def _worker(self) -> None:
        """Collect queued requests, run one batched vLLM call, and resolve futures."""
        while True:
            first = await self.queue.get()
            if self.batch_wait_seconds > 0:
                await asyncio.sleep(self.batch_wait_seconds)
            batch = [first]
            while len(batch) < self.batch_size and not self.queue.empty():
                batch.append(self.queue.get_nowait())

            prompts = [self._render_prompt(messages) for messages, _future in batch]
            try:
                outputs = await asyncio.to_thread(
                    self.llm.generate, prompts, self.sampling_params
                )
            except Exception as exc:
                for _messages, future in batch:
                    if not future.done():
                        future.set_exception(exc)
                continue

            if len(outputs) != len(batch):
                exc = RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for {len(batch)} prompts."
                )
                for _messages, future in batch:
                    if not future.done():
                        future.set_exception(exc)
                continue

            for (_messages, future), output in zip(batch, outputs):
                if future.cancelled() or future.done():
                    continue

                try:
                    output_items = getattr(output, "outputs", None) or []
                    first = output_items[0] if output_items else None

                    if first is not None and getattr(first, "token_ids", None):
                        raw_output = self.tokenizer.decode(
                            first.token_ids,
                            skip_special_tokens=False,
                        )
                    else:
                        raw_output = first.text if first is not None else ""

                    future.set_result(self._response(raw_output, self._usage(output)))

                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)

    def _render_prompt(self, messages: Sequence[Dict[str, Any]]) -> str:
        """Apply the model chat template before passing prompts to vLLM.generate."""
        return self.tokenizer.apply_chat_template(
            [self._normalize_message(message) for message in messages],
            tokenize=False,
            add_generation_prompt=True,
            **self.chat_template_kwargs,
        )

    @staticmethod
    def _normalize_message(message: Dict[str, Any]) -> Dict[str, str]:
        """Convert OpenAI typed content blocks into tokenizer-friendly message strings."""
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return {"role": str(message.get("role", "")), "content": str(content)}

    def _response(self, raw_output: str, usage: Dict[str, int]) -> Any:
        """Return an OpenAI-shaped response so extract.py can parse both backends alike."""
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self._content(raw_output))
                ),
            ],
            usage=SimpleNamespace(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
        )

    def _content(self, raw_output: str) -> str:
        """Strip model-specific reasoning text and keep only the answer content."""
        _reasoning, content = parse_reasoning(
            raw_output,
            self.model_family,
            self.reasoning_enabled,
        )
        return content

    @staticmethod
    def _usage(output: Any) -> Dict[str, int]:
        """Approximate OpenAI usage fields from vLLM token id metadata."""
        output_items = getattr(output, "outputs", None) or []
        first_output = output_items[0] if output_items else None
        prompt_token_ids = getattr(output, "prompt_token_ids", None) or []
        completion_token_ids = (
            getattr(first_output, "token_ids", None)
            if first_output is not None
            else None
        ) or []
        usage = {
            "prompt_tokens": len(prompt_token_ids),
            "completion_tokens": len(completion_token_ids),
        }
        return usage if usage["prompt_tokens"] or usage["completion_tokens"] else {}
