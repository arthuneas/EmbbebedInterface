"""Busca web em tempo real (DuckDuckGo/DDGS) com roteamento condicional de intenção."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from ddgs import DDGS

from pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)

# Termos que normalmente indicam necessidade de dados recentes/tempo real
_TEMPORAL_OR_CURRENT_PATTERN = re.compile(
    r"\b("
    r"hoje|agora|ontem|amanh[ãa]|atual|atualmente|recente|recentemente|"
    r"últim[oa]s?|nov[oa]\s+(?:álbum|filme|jogo|vers[ãa]o|temporada|epis[óo]dio|cap[íi]tulo)|"
    r"not[íi]cias?|placar|campe[ãa]o|campeonato|jogo\s+d[eo]|"
    r"pre[çc]o|cota[çc][ãa]o|d[óo]lar|bitcoin|"
    r"tempo|clima|previs[ãa]o|temperatura|chover|"
    r"presidente|prefeit[oa]|governador|"
    r"lan[çc]amento|lan[çc]ou|estreia|quando\s+(?:sai|lan[çc]a)|"
    r"202[4-9]|203[0-9]"
    r")\b",
    flags=re.IGNORECASE,
)


def needs_web_search(query: str) -> bool:
    """Retorna True quando a pergunta sugere informação recente ou em tempo real."""
    if not query or not query.strip():
        return False
    return bool(_TEMPORAL_OR_CURRENT_PATTERN.search(query))


@dataclass(frozen=True)
class WebSearchResult:
    """Resultado estruturado da consulta web (RAG leve)."""

    context: str
    elapsed_seconds: float
    triggered: bool
    error: str | None = None


class WebSearcher:
    """Cliente DuckDuckGo com timeout curto, truncamento e fallback seguro."""

    def __init__(
        self,
        timeout_seconds: float = 2.0,
        region: str = "br-pt",
        max_results: int = 2,
        max_chars: int = 400,
        ddgs_factory: Any | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.region = region
        self.max_results = max_results
        self.max_chars = max_chars
        self._ddgs_factory = ddgs_factory or DDGS

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "WebSearcher":
        return cls(
            timeout_seconds=config.web_timeout_seconds,
            region=config.web_region,
            max_results=config.web_max_results,
            max_chars=config.web_max_chars,
        )

    def search(self, query: str) -> WebSearchResult:
        """Executa busca síncrona com degradação elegante em caso de erro/timeout."""
        clean_query = query.strip()
        if not clean_query:
            return WebSearchResult(context="", elapsed_seconds=0.0, triggered=False)

        start = time.perf_counter()
        try:
            with self._ddgs_factory(timeout=self.timeout_seconds) as ddgs:
                results = ddgs.text(
                    clean_query,
                    region=self.region,
                    max_results=self.max_results,
                )
                snippets = [
                    str(item.get("body", "")).strip()
                    for item in (results or [])
                    if isinstance(item, dict) and item.get("body")
                ]
            context = " ".join(snippets)[: self.max_chars].strip()
            return WebSearchResult(
                context=context,
                elapsed_seconds=time.perf_counter() - start,
                triggered=True,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            logger.warning("Busca web falhou (seguindo sem internet): %s", exc)
            return WebSearchResult(
                context="",
                elapsed_seconds=elapsed,
                triggered=True,
                error=str(exc),
            )

    async def search_async(self, query: str) -> WebSearchResult:
        """Executa a busca web em thread separada sem bloquear o event loop."""
        return await asyncio.to_thread(self.search, query)
