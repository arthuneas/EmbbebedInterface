"""Seleção dinâmica de modelo Ollama conforme a memória RAM disponível."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

logger = logging.getLogger(__name__)


def _extract_model_names(list_response: Any) -> set[str]:
    """Extrai nomes de modelos de forma compatível com ollama<=0.3 (dict) e >=0.4 (objeto)."""
    models = list_response.get("models", []) if isinstance(list_response, dict) else getattr(list_response, "models", [])
    names: set[str] = set()
    for item in models or []:
        name = item.get("model") if isinstance(item, dict) else getattr(item, "model", None)
        if name:
            names.add(str(name))
    return names


def select_model_name(ram_gb: float, threshold_gb: float = 8.0) -> str:
    """Retorna 'llama3.1' para máquinas com >= threshold_gb de RAM, ou 'gemma2:2b'."""
    return "llama3.1" if ram_gb >= threshold_gb else "gemma2:2b"


def choose_download_model(
    threshold_gb: float = 8.0,
    ollama_module: Any | None = None,
    psutil_module: Any | None = None,
) -> str:
    """Inspeciona a RAM do sistema, seleciona o modelo ideal e baixa via Ollama se ausente."""
    if psutil_module is None:
        try:
            import psutil as psutil_module
        except ImportError as exc:
            raise ImportError(
                "Dependência opcional 'psutil' não instalada no .venv. "
                "Instale com: pip install psutil"
            ) from exc

    if ollama_module is None:
        try:
            import ollama as ollama_module
        except ImportError as exc:
            raise ImportError(
                "Dependência opcional 'ollama' não instalada no .venv. "
                "Instale com: pip install ollama"
            ) from exc

    total_ram_gb = psutil_module.virtual_memory().total / (1024 ** 3)
    model = select_model_name(total_ram_gb, threshold_gb=threshold_gb)
    logger.info("RAM total: %.2f GB -> modelo selecionado: %s", total_ram_gb, model)

    installed = _extract_model_names(ollama_module.list())
    if model not in installed and f"{model}:latest" not in installed:
        logger.info("Modelo '%s' não encontrado localmente; iniciando download via Ollama...", model)
        ollama_module.pull(model)

    return model


def main() -> None:
    import asyncio
    from pipeline.LLM.LlmLocal.llmLocal import OllamaLLM

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    model = choose_download_model()
    llm = OllamaLLM(model=model)
    res = asyncio.run(llm.generate("Qual o último álbum da Ariana Grande?"))
    print(f"[Ollama ({res.model})]: {res.elapsed_seconds:.2f}s")
    print(f"[Resposta]: {res.text}")


if __name__ == "__main__":
    main()
