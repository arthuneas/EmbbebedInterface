"""Provedor de LLM em nuvem via Google Gemini (com fallback seguro sem busca Google)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.config import DEFAULT_SYSTEM_PROMPT, PipelineConfig, require_env
from pipeline.LLM.base import LLMProvider, LLMResponse, build_user_message

logger = logging.getLogger(__name__)


class GeminiLLM(LLMProvider):
    """Cliente Google Gemini com suporte opcional a busca integrada e fallback offline."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.8-flash",
        temperature: float = 0.7,
        enable_google_search: bool = True,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.enable_google_search = enable_google_search
        self.system_prompt = system_prompt

        if client is not None:
            self._client = client
            self._types = None
        else:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ImportError(
                    "Dependência opcional 'google-genai' não instalada no .venv. "
                    "Instale com: pip install google-genai"
                ) from exc
            resolved_key = api_key or require_env("GEMINI_API_KEY")
            self._client = genai.Client(api_key=resolved_key)
            self._types = types

    @classmethod
    def from_config(cls, config: PipelineConfig, *, enable_google_search: bool = True) -> "GeminiLLM":
        return cls(
            model=config.gemini_model,
            temperature=config.llm_temperature,
            enable_google_search=enable_google_search,
            system_prompt=config.system_prompt,
        )

    def _build_config(self, system_instruction: str, *, with_search: bool) -> Any:
        if self._types is None:
            cfg: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": self.temperature,
            }
            if with_search:
                cfg["tools"] = [{"google_search": {}}]
            return cfg

        if with_search:
            return self._types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.temperature,
                tools=[{"google_search": {}}],
            )
        return self._types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
        )

    def _generate_sync(self, content_prompt: str, system_instruction: str) -> tuple[str, bool]:
        if self.enable_google_search:
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=content_prompt,
                    config=self._build_config(system_instruction, with_search=True),
                )
                text = (getattr(response, "text", None) or "").strip()
                if text:
                    return text, False
            except Exception as exc:
                logger.warning(
                    "Gemini com Google Search falhou (%s); tentando sem busca web.",
                    exc,
                )

        response = self._client.models.generate_content(
            model=self.model,
            contents=content_prompt,
            config=self._build_config(system_instruction, with_search=False),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError("API Gemini retornou resposta vazia.")
        return text, self.enable_google_search

    async def generate(
        self,
        prompt: str,
        *,
        web_context: str = "",
        system_prompt: str | None = None,
    ) -> LLMResponse:
        user_content = build_user_message(prompt, web_context)
        sys_instruction = system_prompt or self.system_prompt

        start = time.perf_counter()
        text, used_fallback = await asyncio.to_thread(
            self._generate_sync,
            user_content,
            sys_instruction,
        )
        elapsed = time.perf_counter() - start

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            elapsed_seconds=elapsed,
            used_fallback=used_fallback,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Testa inferência via Google Gemini.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Qual o último álbum da Ariana Grande?",
        help="Pergunta para enviar ao modelo.",
    )
    parser.add_argument("--no-search", action="store_true", help="Desativa Google Search nativo.")
    args = parser.parse_args()

    llm = GeminiLLM.from_config(PipelineConfig(), enable_google_search=not args.no_search)
    res = asyncio.run(llm.generate(args.prompt))
    print(f"[Gemini ({res.model})]: {res.elapsed_seconds:.2f}s (fallback={res.used_fallback})")
    print(f"[Resposta]: {res.text}")


if __name__ == "__main__":
    main()
