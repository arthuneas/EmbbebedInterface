"""Provedor de LLM local offline via Ollama (Llama 3.1 / 3.2 / Gemma 2)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.config import DEFAULT_SYSTEM_PROMPT, PipelineConfig
from pipeline.LLM.base import LLMProvider, LLMResponse, build_user_message
from pipeline.LLM.web_search import WebSearcher


class OllamaLLM(LLMProvider):
    """Wrapper assíncrono para execução local de modelos quantizados via Ollama."""

    name = "ollama"

    def __init__(
        self,
        model: str = "gemma2:2b",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        ollama_module: Any | None = None,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        if ollama_module is not None:
            self._ollama = ollama_module
        else:
            try:
                import ollama as ollama_mod
            except ImportError as exc:
                raise ImportError(
                    "Dependência opcional 'ollama' não instalada no .venv. "
                    "Instale com: pip install ollama"
                ) from exc
            self._ollama = ollama_mod

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "OllamaLLM":
        return cls(
            model=config.ollama_model,
            system_prompt=config.system_prompt,
        )

    def _chat_sync(self, messages: list[dict[str, str]]) -> str:
        response = self._ollama.chat(model=self.model, messages=messages)
        if isinstance(response, dict):
            content = response.get("message", {}).get("content", "")
        else:
            message = getattr(response, "message", None)
            content = getattr(message, "content", "") if message is not None else ""
        text = str(content or "").strip()
        if not text:
            raise RuntimeError(f"Ollama ({self.model}) retornou resposta vazia.")
        return text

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

        start = time.perf_counter()
        text = await asyncio.to_thread(self._chat_sync, messages)
        elapsed = time.perf_counter() - start

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            elapsed_seconds=elapsed,
        )


async def _run_cli(prompt: str, model: str, use_web: bool) -> None:
    config = PipelineConfig()
    web_context = ""
    if use_web:
        searcher = WebSearcher.from_config(config)
        search_res = await searcher.search_async(prompt)
        web_context = search_res.context
        print(f"[Busca Web]: {search_res.elapsed_seconds:.2f}s ({len(web_context)} chars)")

    llm = OllamaLLM(model=model, system_prompt=config.system_prompt)
    res = await llm.generate(prompt, web_context=web_context)
    print(f"[Ollama ({res.model})]: {res.elapsed_seconds:.2f}s")
    print(f"[Resposta]: {res.text}")


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(description="Testa inferência local via Ollama.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Me fale sobre Deltarune capítulo 5",
        help="Pergunta para enviar ao modelo local.",
    )
    parser.add_argument("--model", default=config.ollama_model, help="Nome do modelo Ollama.")
    parser.add_argument("--no-web", action="store_true", help="Desativa busca DDGS.")
    args = parser.parse_args()
    asyncio.run(_run_cli(args.prompt, model=args.model, use_web=not args.no_web))


if __name__ == "__main__":
    main()
