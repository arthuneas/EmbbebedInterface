"""Provedor de LLM em nuvem via Groq Cloud (AsyncGroq sobre aceleradores LPU)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from groq import AsyncGroq

from pipeline.config import DEFAULT_SYSTEM_PROMPT, PipelineConfig, require_env
from pipeline.LLM.base import LLMProvider, LLMResponse, build_user_message
from pipeline.LLM.web_search import WebSearcher


class GroqLLM(LLMProvider):
    """Cliente assíncrono para inferência de baixa latência na Groq Cloud."""

    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "qwen/qwen3.8-27b",
        max_tokens: int = 90,
        temperature: float = 0.5,
        timeout_seconds: float = 15.0,
        reasoning_effort: str | None = "none",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.reasoning_effort = reasoning_effort
        self.system_prompt = system_prompt
        if client is not None:
            self._client = client
        else:
            resolved_key = api_key or require_env("GROQ_API_KEY")
            self._client = AsyncGroq(api_key=resolved_key, timeout=timeout_seconds)

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "GroqLLM":
        return cls(
            model=config.groq_model,
            max_tokens=config.llm_max_tokens,
            temperature=config.llm_temperature,
            timeout_seconds=config.llm_timeout_seconds,
            reasoning_effort=config.groq_reasoning_effort,
            system_prompt=config.system_prompt,
        )

    async def generate(
        self,
        prompt: str,
        *,
        web_context: str = "",
        system_prompt: str | None = None,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system_prompt or self.system_prompt},
            {"role": "user", "content": build_user_message(prompt, web_context)},
        ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        start = time.perf_counter()
        response = await self._client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - start

        choices = getattr(response, "choices", None) or []
        content = (choices[0].message.content or "").strip() if choices else ""
        if not content:
            raise RuntimeError("API Groq retornou resposta vazia.")

        return LLMResponse(
            text=content,
            provider=self.name,
            model=self.model,
            elapsed_seconds=elapsed,
        )


async def _run_cli(prompt: str, use_web: bool) -> None:
    config = PipelineConfig()
    web_context = ""
    if use_web:
        searcher = WebSearcher.from_config(config)
        search_res = await searcher.search_async(prompt)
        web_context = search_res.context
        print(f"[Busca Web]: {search_res.elapsed_seconds:.2f}s ({len(web_context)} chars)")

    llm = GroqLLM.from_config(config)
    res = await llm.generate(prompt, web_context=web_context)
    print(f"[Groq ({res.model})]: {res.elapsed_seconds:.2f}s")
    print(f"[Resposta]: {res.text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Testa inferência via Groq Cloud.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Me fale sobre o capítulo 2 de Deltarune",
        help="Pergunta para enviar ao modelo.",
    )
    parser.add_argument("--no-web", action="store_true", help="Desativa busca DDGS.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args.prompt, use_web=not args.no_web))


if __name__ == "__main__":
    main()
