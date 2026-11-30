"""Interfaces comuns para provedores de LLM e cadeia de fallback automático."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    """Resposta padronizada de qualquer provedor de LLM (nuvem ou local)."""

    text: str
    provider: str
    model: str
    elapsed_seconds: float
    used_fallback: bool = False


def build_user_message(prompt: str, web_context: str = "") -> str:
    """Monta a mensagem do usuário injetando contexto web apenas quando disponível."""
    clean_prompt = prompt.strip()
    clean_context = web_context.strip()
    if not clean_context:
        return clean_prompt
    return (
        f"Informações atualizadas da internet:\n{clean_context}\n\n"
        f"Pergunta: {clean_prompt}"
    )


class LLMProvider(ABC):
    """Contrato assíncrono comum para provedores de modelo de linguagem."""

    name: str = "llm"

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        web_context: str = "",
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Gera resposta textual para a pergunta do usuário."""


class FallbackLLM(LLMProvider):
    """Executa provedores de LLM em ordem, fazendo fallback automático em falhas."""

    name = "fallback"

    def __init__(self, providers: Sequence[LLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackLLM requer pelo menos um provedor.")
        self._providers = list(providers)

    async def generate(
        self,
        prompt: str,
        *,
        web_context: str = "",
        system_prompt: str | None = None,
    ) -> LLMResponse:
        errors: list[str] = []
        for idx, provider in enumerate(self._providers):
            try:
                response = await provider.generate(
                    prompt,
                    web_context=web_context,
                    system_prompt=system_prompt,
                )
                if not response.text.strip():
                    raise RuntimeError(f"Provedor '{provider.name}' retornou resposta vazia.")
                if idx > 0:
                    return replace(response, used_fallback=True)
                return response
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
                logger.warning("Falha no provedor LLM '%s': %s", provider.name, exc)

        raise RuntimeError(
            "Todos os provedores de LLM falharam: " + " | ".join(errors)
        )
